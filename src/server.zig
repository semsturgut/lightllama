const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const Allocator = std.mem.Allocator;

const gguf = @import("gguf.zig");
const quant = @import("quant.zig");
const tokenizer = @import("tokenizer.zig");
const sampler = @import("sampler.zig");
const qwen4 = @import("qwen4.zig");
const agent = @import("agent.zig");
const metal = if (builtin.os.tag == .macos) @import("metal.zig") else struct {};
const vision = if (builtin.os.tag == .macos) @import("vision.zig") else struct {};

pub const GenParams = struct {
    max_tokens: usize = 256,
    temperature: f32 = 0.0,
    top_k: usize = 20,
    top_p: f32 = 0.95,
    min_p: f32 = 0.0,
    repeat_penalty: f32 = 1.0,
    presence_penalty: f32 = 0.0,
    repeat_last_n: usize = 64,
    think_budget: usize = 0, // 0 = unlimited; >0 cleanly closes </think> after N thinking tokens
    seed: u64 = 0, // 0 = auto fresh entropy seed per generation; non-zero = deterministic reproducible seed
    mtp_k: usize = 2,
    use_spec: bool = true,
    show_progress: bool = false,
    check_interrupt: bool = false,
    stop_seqs: []const []const u8 = &.{},
};

// Async-signal-safe Ctrl-C (SIGINT) flag for interrupting active REPL generation without exiting!
var g_repl_interrupted = std.atomic.Value(bool).init(false);

fn handleReplSigint(_: std.posix.SIG) callconv(.c) void {
    g_repl_interrupted.store(true, .release);
}

fn isReplInterrupted() bool {
    return g_repl_interrupted.load(.acquire);
}

pub const GenStats = struct {
    prompt_tokens: usize = 0,
    cached_tokens: usize = 0,
    prefill_tokens: usize = 0,
    completion_tokens: usize = 0,
    prefill_ms: f64 = 0.0,
    prefill_gpu_ms: f64 = 0.0,
    decode_ms: f64 = 0.0,
    decode_gpu_ms: f64 = 0.0,
    spec_accepted: usize = 0,
    finish_reason: []const u8 = "stop",
};

pub const ToolCallMsg = struct {
    id: []const u8 = "",
    name: []const u8,
    arguments_json: []const u8,
};

pub const ChatMessage = struct {
    role: []const u8,
    content: []const u8,
    tool_calls: []const ToolCallMsg = &.{},
};

/// Returns the largest prefix length of `bytes` that ends on a complete UTF-8 codepoint boundary.
/// Any trailing 1..3 bytes of an incomplete multi-byte character remain buffered until the next token.
pub fn validUtf8PrefixLen(bytes: []const u8) usize {
    if (bytes.len == 0) return 0;
    // Scan at most 3 bytes back from the end for a leading byte of an incomplete sequence.
    const max_back = @min(bytes.len, 3);
    var back: usize = 1;
    while (back <= max_back) : (back += 1) {
        const b = bytes[bytes.len - back];
        if (b < 0x80) return bytes.len; // ASCII -> complete
        if ((b & 0xC0) == 0xC0) {
            // Leading byte found at `bytes.len - back`
            const seq_len: usize = if ((b & 0xE0) == 0xC0)
                2
            else if ((b & 0xF0) == 0xE0)
                3
            else if ((b & 0xF8) == 0xF0)
                4
            else
                return bytes.len; // invalid byte, flush as-is
            if (back < seq_len) return bytes.len - back;
            return bytes.len;
        }
    }
    return bytes.len;
}

/// Write a JSON-escaped string (including surrounding quotes) to `w`, sanitizing any invalid UTF-8 bytes
/// so downstream strict JSON parsers (e.g. `executeTool`) can never fail on stray model bytes.
pub fn writeJsonString(w: *Io.Writer, s: []const u8) !void {
    try w.writeByte('"');
    var i: usize = 0;
    while (i < s.len) {
        const ch = s[i];
        switch (ch) {
            '"' => {
                try w.writeAll("\\\"");
                i += 1;
            },
            '\\' => {
                try w.writeAll("\\\\");
                i += 1;
            },
            '\n' => {
                try w.writeAll("\\n");
                i += 1;
            },
            '\r' => {
                try w.writeAll("\\r");
                i += 1;
            },
            '\t' => {
                try w.writeAll("\\t");
                i += 1;
            },
            0x08 => {
                try w.writeAll("\\b");
                i += 1;
            },
            0x0c => {
                try w.writeAll("\\f");
                i += 1;
            },
            else => {
                if (ch < 0x20) {
                    try w.print("\\u{x:0>4}", .{ch});
                    i += 1;
                } else if (ch < 0x80) {
                    try w.writeByte(ch);
                    i += 1;
                } else {
                    const seq_len = std.unicode.utf8ByteSequenceLength(ch) catch 0;
                    if (seq_len >= 2 and i + seq_len <= s.len and std.unicode.utf8ValidateSlice(s[i .. i + seq_len])) {
                        try w.writeAll(s[i .. i + seq_len]);
                        i += seq_len;
                    } else {
                        try w.writeByte('?');
                        i += 1;
                    }
                }
            },
        }
    }
    try w.writeByte('"');
}

/// Write any `std.json.Value` as compact JSON to `w`.
fn writeJsonValue(w: *Io.Writer, val: std.json.Value) !void {
    switch (val) {
        .null => try w.writeAll("null"),
        .bool => |b| try w.writeAll(if (b) "true" else "false"),
        .integer => |i| try w.print("{d}", .{i}),
        .float => |f| try w.print("{d}", .{f}),
        .number_string => |s| try w.writeAll(s),
        .string => |s| try writeJsonString(w, s),
        .array => |arr| {
            try w.writeByte('[');
            for (arr.items, 0..) |item, idx| {
                if (idx > 0) try w.writeByte(',');
                try writeJsonValue(w, item);
            }
            try w.writeByte(']');
        },
        .object => |obj| {
            try w.writeByte('{');
            var it = obj.iterator();
            var first = true;
            while (it.next()) |kv| {
                if (!first) try w.writeByte(',');
                first = false;
                try writeJsonString(w, kv.key_ptr.*);
                try w.writeByte(':');
                try writeJsonValue(w, kv.value_ptr.*);
            }
            try w.writeByte('}');
        },
    }
}

/// Format an array of ChatMessages (and optional OpenAI tool JSON specs) into official Qwen4 ChatML format.
pub const ReasoningEffort = enum {
    off,
    low,
    high,

    pub fn label(self: ReasoningEffort) []const u8 {
        return switch (self) {
            .off => "off",
            .low => "low",
            .high => "high",
        };
    }

    pub fn fromNoThink(no_think: bool) ReasoningEffort {
        return if (no_think) .off else .high;
    }
};

pub fn formatChatPromptWithEffort(
    allocator: Allocator,
    messages: []const ChatMessage,
    tools_json: []const []const u8,
    effort: ReasoningEffort,
) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(allocator);

    try buf.appendSlice(allocator, "<|im_start|>system\nReasoning effort is set to ");
    try buf.appendSlice(allocator, effort.label());
    try buf.appendSlice(allocator, ".");
    if (tools_json.len > 0) {
        try buf.appendSlice(allocator,
            "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n" ++
                "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
        );
        for (tools_json) |tj| {
            try buf.appendSlice(allocator, tj);
            try buf.append(allocator, '\n');
        }
        try buf.appendSlice(allocator,
            "</tools>\n\nIf you choose to call a function, use exactly this format:\n" ++
                "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>",
        );
    }
    try buf.appendSlice(allocator, "<|im_end|>\n");

    for (messages) |msg| {
        const eff_role = if (std.mem.eql(u8, msg.role, "developer")) "system" else msg.role;
        try buf.appendSlice(allocator, "<|im_start|>");
        try buf.appendSlice(allocator, eff_role);
        try buf.append(allocator, '\n');
        if (std.mem.eql(u8, eff_role, "assistant")) {
            const lead_trimmed = std.mem.trimStart(u8, msg.content, " \t\r\n");
            if (std.mem.startsWith(u8, lead_trimmed, "<think>")) {
                try buf.appendSlice(allocator, msg.content);
            } else if (std.mem.indexOf(u8, msg.content, "</think>") != null) {
                // Generated in --think / low-think mode (prompt already had opening `<think>`): restore exact prefix!
                try buf.appendSlice(allocator, "<think>");
                try buf.appendSlice(allocator, msg.content);
            } else {
                try buf.appendSlice(allocator, "<think></think>\n");
                try buf.appendSlice(allocator, msg.content);
            }
            for (msg.tool_calls) |tc| {
                try buf.appendSlice(allocator, "<tool_call>\n<function=");
                try buf.appendSlice(allocator, tc.name);
                try buf.appendSlice(allocator, ">\n");
                if (tc.arguments_json.len > 0) {
                    if (std.json.parseFromSlice(std.json.Value, allocator, tc.arguments_json, .{})) |parsed_args| {
                        defer parsed_args.deinit();
                        if (parsed_args.value == .object) {
                            var it = parsed_args.value.object.iterator();
                            while (it.next()) |kv| {
                                try buf.appendSlice(allocator, "<parameter=");
                                try buf.appendSlice(allocator, kv.key_ptr.*);
                                try buf.appendSlice(allocator, ">\n");
                                if (kv.value_ptr.* == .string) {
                                    try buf.appendSlice(allocator, kv.value_ptr.string);
                                } else {
                                    var aw: Io.Writer.Allocating = .init(allocator);
                                    defer aw.deinit();
                                    try writeJsonValue(&aw.writer, kv.value_ptr.*);
                                    try buf.appendSlice(allocator, aw.written());
                                }
                                try buf.appendSlice(allocator, "\n</parameter>\n");
                            }
                        }
                    } else |_| {}
                }
                try buf.appendSlice(allocator, "</function>\n</tool_call>");
            }
            try buf.appendSlice(allocator, "<|im_end|>\n");
        } else if (std.mem.eql(u8, eff_role, "tool")) {
            try buf.appendSlice(allocator, msg.content);
            try buf.appendSlice(allocator, "\n<|im_end|>\n");
        } else {
            try buf.appendSlice(allocator, msg.content);
            try buf.appendSlice(allocator, "<|im_end|>\n");
        }
    }
    try buf.appendSlice(allocator, "<|im_start|>assistant\n<think>");
    if (effort == .off) {
        try buf.appendSlice(allocator, "</think>\n");
    }
    return buf.toOwnedSlice(allocator);
}

pub fn formatChatPromptWithTools(
    allocator: Allocator,
    messages: []const ChatMessage,
    tools_json: []const []const u8,
    no_think: bool,
) ![]u8 {
    return formatChatPromptWithEffort(allocator, messages, tools_json, ReasoningEffort.fromNoThink(no_think));
}

/// Format an array of ChatMessages into Qwen4 ChatML format.
pub fn formatChatPrompt(
    allocator: Allocator,
    messages: []const ChatMessage,
    no_think: bool,
) ![]u8 {
    return formatChatPromptWithTools(allocator, messages, &.{}, no_think);
}

pub const ParsedToolCall = struct {
    name: []u8,
    arguments_json: []u8,

    pub fn deinit(self: *ParsedToolCall, allocator: Allocator) void {
        allocator.free(self.name);
        allocator.free(self.arguments_json);
    }
};

pub const ParsedAssistantReply = struct {
    visible_text: []u8,
    tool_calls: []ParsedToolCall,
    truncated_tool_call: bool = false,

    pub fn deinit(self: *ParsedAssistantReply, allocator: Allocator) void {
        allocator.free(self.visible_text);
        for (self.tool_calls) |*tc| tc.deinit(allocator);
        allocator.free(self.tool_calls);
    }
};

/// Find the next genuine `<tool_call>` tag starting at or after `from`, ignoring inline-code/quoted prose mentions like `` `<tool_call>` ``.
fn findRealToolCallTag(buf: []const u8, from: usize) ?usize {
    var cur = from;
    while (cur < buf.len) {
        const rel = std.mem.indexOf(u8, buf[cur..], "<tool_call>") orelse return null;
        const abs = cur + rel;
        const prev_ok = (abs == 0) or (buf[abs - 1] != '`' and buf[abs - 1] != '"' and buf[abs - 1] != '\'' and buf[abs - 1] != '\\');
        const after = abs + "<tool_call>".len;
        const next_ok = (after >= buf.len) or (buf[after] != '`' and buf[after] != '"' and buf[after] != '\'');
        if (prev_ok and next_ok) return abs;
        cur = after;
    }
    return null;
}

/// Parses Qwen4 `<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>`
/// (and fallback JSON `<tool_call>{"name":...,"arguments":...}</tool_call>`) into OpenAI tool calls!
/// Safely rejects truncated `<tool_call>` blocks missing closing `</tool_call>` / `</parameter>`
/// instead of emitting half-parsed calls missing `content`.
pub fn parseQwen4ToolCalls(allocator: Allocator, raw: []const u8) !ParsedAssistantReply {
    var vis: std.ArrayList(u8) = .empty;
    errdefer vis.deinit(allocator);
    var calls: std.ArrayList(ParsedToolCall) = .empty;
    errdefer {
        for (calls.items) |*tc| tc.deinit(allocator);
        calls.deinit(allocator);
    }
    var truncated_tc = false;

    var pos: usize = 0;
    while (pos < raw.len) {
        const abs = findRealToolCallTag(raw, pos) orelse {
            try vis.appendSlice(allocator, raw[pos..]);
            break;
        };
        const body_start = abs + "<tool_call>".len;
        const end_rel = std.mem.indexOf(u8, raw[body_start..], "</tool_call>") orelse {
            const rem = std.mem.trim(u8, raw[body_start..], " \t\r\n");
            if (rem.len < 24 or std.mem.startsWith(u8, rem, "<function=")) {
                try vis.appendSlice(allocator, raw[pos..abs]);
                truncated_tc = true;
                break;
            }
            try vis.appendSlice(allocator, raw[pos..body_start]);
            pos = body_start;
            continue;
        };
        try vis.appendSlice(allocator, raw[pos..abs]);
        const block = std.mem.trim(u8, raw[body_start .. body_start + end_rel], " \t\r\n");
        pos = @min(raw.len, body_start + end_rel + "</tool_call>".len);

        if (std.mem.indexOf(u8, block, "<function=")) |fn_s| {
            const name_start = fn_s + "<function=".len;
            const name_end_rel = std.mem.indexOfScalar(u8, block[name_start..], '>') orelse continue;
            const fn_name = std.mem.trim(u8, block[name_start .. name_start + name_end_rel], " \t\r\n");
            if (fn_name.len == 0) continue;

            const params_region_start = name_start + name_end_rel + 1;
            const fn_end_rel = std.mem.indexOf(u8, block[params_region_start..], "</function>") orelse (block.len - params_region_start);
            const params_region = block[params_region_start .. params_region_start + fn_end_rel];

            var aw: Io.Writer.Allocating = .init(allocator);
            defer aw.deinit();
            const jw = &aw.writer;
            try jw.writeByte('{');
            var ppos: usize = 0;
            var first_param = true;
            while (ppos < params_region.len) {
                const ps_rel = std.mem.indexOf(u8, params_region[ppos..], "<parameter=") orelse break;
                const k_start = ppos + ps_rel + "<parameter=".len;
                const k_end_rel = std.mem.indexOfScalar(u8, params_region[k_start..], '>') orelse break;
                const pkey = std.mem.trim(u8, params_region[k_start .. k_start + k_end_rel], " \t\r\n");
                const v_start = k_start + k_end_rel + 1;
                const pe_rel = std.mem.indexOf(u8, params_region[v_start..], "</parameter>") orelse break;
                var pval = params_region[v_start .. v_start + pe_rel];
                // Strip the single template newline right after '>' and before '</parameter>'
                if (pval.len > 0 and pval[0] == '\r') pval = pval[1..];
                if (pval.len > 0 and pval[0] == '\n') pval = pval[1..];
                if (pval.len > 0 and pval[pval.len - 1] == '\n') pval = pval[0 .. pval.len - 1];
                if (pval.len > 0 and pval[pval.len - 1] == '\r') pval = pval[0 .. pval.len - 1];

                if (!first_param) try jw.writeByte(',');
                first_param = false;
                try writeJsonString(jw, pkey);
                try jw.writeByte(':');
                // Preserve valid JSON primitives/arrays/objects (except bare strings which aren't quoted)
                const vtrim = std.mem.trim(u8, pval, " \t\r\n");
                const maybe_json = vtrim.len > 0 and (vtrim[0] == '{' or vtrim[0] == '[' or
                    std.mem.eql(u8, vtrim, "true") or std.mem.eql(u8, vtrim, "false") or std.mem.eql(u8, vtrim, "null") or
                    (vtrim[0] == '-' or (vtrim[0] >= '0' and vtrim[0] <= '9')));
                var wrote_raw = false;
                if (maybe_json) {
                    if (std.json.parseFromSlice(std.json.Value, allocator, vtrim, .{})) |pv| {
                        pv.deinit();
                        try jw.writeAll(vtrim);
                        wrote_raw = true;
                    } else |_| {}
                }
                if (!wrote_raw) {
                    try writeJsonString(jw, pval);
                }
                ppos = v_start + pe_rel + "</parameter>".len;
            }
            try jw.writeByte('}');

            try calls.append(allocator, .{
                .name = try allocator.dupe(u8, fn_name),
                .arguments_json = try allocator.dupe(u8, aw.written()),
            });
        } else if (block.len > 0 and block[0] == '{') {
            // Fallback JSON format: {"name": "...", "arguments": {...}}
            if (std.json.parseFromSlice(std.json.Value, allocator, block, .{})) |pv| {
                defer pv.deinit();
                if (pv.value == .object) {
                    if (pv.value.object.get("name")) |nv| {
                        if (nv == .string and nv.string.len > 0) {
                            var aw: Io.Writer.Allocating = .init(allocator);
                            defer aw.deinit();
                            if (pv.value.object.get("arguments")) |av| {
                                if (av == .string) {
                                    try aw.writer.writeAll(av.string);
                                } else {
                                    try writeJsonValue(&aw.writer, av);
                                }
                            } else {
                                try aw.writer.writeAll("{}");
                            }
                            try calls.append(allocator, .{
                                .name = try allocator.dupe(u8, nv.string),
                                .arguments_json = try allocator.dupe(u8, aw.written()),
                            });
                        }
                    }
                }
            } else |_| {}
        }
    }

    return .{
        .visible_text = try vis.toOwnedSlice(allocator),
        .tool_calls = try calls.toOwnedSlice(allocator),
        .truncated_tool_call = truncated_tc,
    };
}

pub const TURBO_CALIB_TEXT =
    "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n" ++
    "<|im_start|>user\nWrite a Zig binary search, explain inclusion-exclusion for 1..1000 divisible by 3 or 5 not 15, " ++
    "compute 7^100 mod 13 using Fermat's Little Theorem, and summarize Apple Silicon Metal GPU optimization in Chinese.<|im_end|>\n" ++
    "<|im_start|>assistant\n<think></think>" ++
    "```zig\npub fn binarySearch(comptime T: type, items: []const T, target: T) ?usize {\n" ++
    "    var lo: usize = 0; var hi: usize = items.len;\n" ++
    "    while (lo < hi) { const mid = lo + (hi - lo) / 2; if (items[mid] == target) return mid; if (items[mid] < target) lo = mid + 1 else hi = mid; }\n" ++
    "    return null;\n}\n```\n" ++
    "```python\ndef solve(n: int) -> int:\n    return n // 3 + n // 5 - 2 * (n // 15)\n```\n" ++
    "Math: 100 = 12 * 8 + 4, 7^2 = 49 = 10 mod 13, 7^4 = 100 = 9 mod 13. Final answer: 401 and 9.\n" ++
    "中文说明：在 Apple M4 统一内存架构下，通过硬件 simdgroup_matrix 矩阵乘、热点专家常驻缓存与投机解码，可以大幅提升本地大模型推理吞吐与代码生成效率。<|im_end|>\n";

/// Detects degenerate verbatim token loops (e.g. a 4..64 token pattern repeating 4x consecutively),
/// preventing models from burning max_tokens in an infinite loop on dense SVG/HTML.
pub fn hasDegenerateRepeatLoop(tokens: []const u32) bool {
    const n = tokens.len;
    var period: usize = 4;
    while (period <= 64) : (period += 1) {
        if (n < period * 4) break;
        const tail = tokens[n - period .. n];
        if (std.mem.eql(u32, tail, tokens[n - period * 2 .. n - period]) and
            std.mem.eql(u32, tail, tokens[n - period * 3 .. n - period * 2]) and
            std.mem.eql(u32, tail, tokens[n - period * 4 .. n - period * 3]))
        {
            return true;
        }
    }
    return false;
}

/// UTF-8-safe head+tail truncation for oversized HTTP `role: "tool"` / `role: "user"` payloads (keeps 25% head + 75% tail
/// so time-series JSONs like CoinGecko `market_chart` preserve schema at the start and the most recent entries at the end!).
fn headTailTruncateUtf8(allocator: Allocator, text: []const u8, target_bytes: usize) ![]u8 {
    if (text.len <= target_bytes or target_bytes < 256) return allocator.dupe(u8, text);
    const keep_head_raw = target_bytes / 4;
    const keep_tail_raw = target_bytes - keep_head_raw;
    const keep_head = validUtf8PrefixLen(text[0..@min(keep_head_raw, text.len)]);
    var tail_start = text.len - @min(keep_tail_raw, text.len);
    // Advance tail_start to a valid UTF-8 leading byte (skip continuation bytes 10xxxxxx)
    while (tail_start < text.len and (text[tail_start] & 0xC0) == 0x80) : (tail_start += 1) {}
    if (tail_start <= keep_head) return allocator.dupe(u8, text);
    const dropped = tail_start - keep_head;
    return std.fmt.allocPrint(
        allocator,
        "{s}\n... [truncated {d} middle bytes by AirMind server to fit context window; kept start + most recent tail] ...\n{s}",
        .{ text[0..keep_head], dropped, text[tail_start..] },
    );
}

const FittedHttpPrompt = struct { prompt_str: []u8, prompt_ids: []u32, orig_tokens: usize };

/// Automatically shrink oversized `role: "tool"` (and if still needed, long `user`) messages in-place when an HTTP
/// request would otherwise fail with HTTP 400 `Prompt exceeds context window`.
fn fitHttpChatPromptToCtx(
    allocator: Allocator,
    tok: *const tokenizer.Tokenizer,
    msgs: []ChatMessage,
    tools_json: []const []const u8,
    no_think: bool,
    max_ctx: usize,
) !FittedHttpPrompt {
    var prompt_str = try formatChatPromptWithTools(allocator, msgs, tools_json, no_think);
    errdefer allocator.free(prompt_str);
    var prompt_ids = try tok.encode(allocator, prompt_str);
    errdefer allocator.free(prompt_ids);
    const orig_tokens = prompt_ids.len;

    const safe_limit: usize = if (max_ctx > 512) max_ctx - 384 else max_ctx;
    if (prompt_ids.len <= safe_limit) {
        return .{ .prompt_str = prompt_str, .prompt_ids = prompt_ids, .orig_tokens = orig_tokens };
    }

    var pass: usize = 0;
    while (prompt_ids.len > safe_limit and pass < 6) : (pass += 1) {
        // Find the largest trimmable message (prefer `role == "tool"` first, then non-system `user`)
        var best_idx: ?usize = null;
        var best_len: usize = 1024;
        for (msgs, 0..) |m, idx| {
            const is_tool = std.mem.eql(u8, m.role, "tool");
            const is_user = std.mem.eql(u8, m.role, "user");
            if ((pass < 4 and is_tool) or (pass >= 4 and (is_tool or is_user))) {
                if (m.content.len > best_len) {
                    best_len = m.content.len;
                    best_idx = idx;
                }
            }
        }
        const bi = best_idx orelse break;
        const excess_tok = prompt_ids.len - safe_limit;
        // Estimate this message's byte-to-token ratio proportionally so we keep as much recent tail as fits!
        const est_msg_tok = @max(@as(usize, 1), (best_len * prompt_ids.len) / @max(@as(usize, 1), prompt_str.len));
        const target_bytes = if (est_msg_tok > excess_tok + 128)
            @max(@as(usize, 1024), (best_len * (est_msg_tok - excess_tok)) / est_msg_tok)
        else
            @max(@as(usize, 1024), best_len / 4);
        const shrunk = try headTailTruncateUtf8(allocator, msgs[bi].content, target_bytes);
        allocator.free(msgs[bi].content);
        msgs[bi].content = shrunk;

        allocator.free(prompt_str);
        allocator.free(prompt_ids);
        prompt_str = try formatChatPromptWithTools(allocator, msgs, tools_json, no_think);
        prompt_ids = try tok.encode(allocator, prompt_str);
    }

    return .{ .prompt_str = prompt_str, .prompt_ids = prompt_ids, .orig_tokens = orig_tokens };
}

/// Unified resident inference session with exact token-prefix KV/GDN state caching.
pub const Session = struct {
    allocator: Allocator,
    tok: *const tokenizer.Tokenizer,
    cfg: qwen4.Config,
    max_ctx: usize,
    use_gpu: bool,
    cpu_weights: ?qwen4.Weights = null,
    cpu_state: ?qwen4.RunState = null,
    cpu_pool: ?*quant.ThreadPool = null,
    gpu_eng: if (builtin.os.tag == .macos) ?metal.MetalEngine else ?void = null,
    /// Exact sequence of tokens already fed into the engine (`fed_tokens.items.len == engine.pos`).
    fed_tokens: std.ArrayList(u32) = .empty,
    /// Saved background state snapshot (protects Main Agent's multi-thousand-token KV/GDN cache
    /// when `fx` safety reviewer or title helper interleaves a different prompt in `serve` mode!).
    enable_snapshots: bool = false,
    /// Model weight fingerprint for automatic disk-persisted HTTP system+tools prefix caching.
    model_fp: u64 = 0,
    /// Monotonic counter mixed with high-res clock nanoseconds to derive fresh per-turn random seeds when `params.seed == 0`.
    rng_nonce: u64 = 0,
    saved_tokens: std.ArrayList(u32) = .empty,
    saved_snap: if (builtin.os.tag == .macos) ?metal.MetalEngine.StateSnapshot else ?void = null,
    /// Pre-decode checkpoint saved right after any large (>=256 tok) prefill so even a 1-byte
    /// formatting diff in the assistant's tool_calls reply never wipes a 4,500-token system prompt!
    prompt_tokens_snap: std.ArrayList(u32) = .empty,
    prompt_snap: if (builtin.os.tag == .macos) ?metal.MetalEngine.StateSnapshot else ?void = null,

    prompt_logits: std.ArrayList(f32) = .empty,
    prompt_argmax: u32 = 0,

    pub fn init(
        allocator: Allocator,
        model: *const gguf.GgufModel,
        tok: *const tokenizer.Tokenizer,
        cfg: qwen4.Config,
        max_ctx: usize,
        use_gpu: bool,
        n_threads: usize,
        enable_mtp: bool,
        cache_mb_override: usize,
        turbo_mode: bool,
    ) !Session {
        var s = Session{
            .allocator = allocator,
            .tok = tok,
            .cfg = cfg,
            .max_ctx = max_ctx,
            .use_gpu = use_gpu and (builtin.os.tag == .macos),
        };
        if (builtin.os.tag == .macos and s.use_gpu) {
            // Big-RAM Macs (max_ctx >= 32K, i.e. 24GB/32GB/48GB+) use 1024-tok prefill chunks to amortize
            // 19.1 GiB 4-bit MoE weights 4x better; 16 GiB Macs (24K default) use 512-tok chunks.
            const prefill_hint: usize = if (max_ctx >= 32768)
                @min(metal.PREFILL_CHUNK, max_ctx)
            else
                @min(@as(usize, 512), max_ctx);
            var eng = try metal.MetalEngine.init(allocator, model, cfg, max_ctx, enable_mtp, prefill_hint, cache_mb_override);
            errdefer eng.deinit();
            if (turbo_mode and eng.exp_cache != null) {
                eng.setTurboMode(true);
            }
            try eng.initMtpShortlist(tok);
            s.gpu_eng = eng;
        } else {
            s.cpu_weights = try qwen4.Weights.load(allocator, model, &s.cfg);
            s.cpu_state = try qwen4.RunState.init(allocator, s.cfg, max_ctx);
            s.cpu_pool = try quant.ThreadPool.init(allocator, n_threads);
        }
        return s;
    }

    pub fn deinit(self: *Session) void {
        self.fed_tokens.deinit(self.allocator);
        self.saved_tokens.deinit(self.allocator);
        self.prompt_tokens_snap.deinit(self.allocator);
        self.prompt_logits.deinit(self.allocator);
        if (builtin.os.tag == .macos) {
            if (self.saved_snap) |*sn| sn.deinit(self.allocator);
            if (self.prompt_snap) |*sn| sn.deinit(self.allocator);
            if (self.gpu_eng) |*g| g.deinit();
        }
        if (self.cpu_pool) |p| p.deinit();
        if (self.cpu_state) |*st| st.deinit();
        if (self.cpu_weights) |*w| w.deinit();
    }

    pub fn reset(self: *Session) void {
        self.fed_tokens.clearRetainingCapacity();
        if (builtin.os.tag == .macos) {
            if (self.gpu_eng) |*g| g.reset();
        }
        if (self.cpu_state) |*st| st.reset();
    }

    pub fn currentPos(self: *const Session) usize {
        return self.fed_tokens.items.len;
    }

    /// Runs a 1-token warmup forward pass and resets state so macOS Metal wires the
    /// weight pages into the GPU IOMMU table once at boot (making Request #1 instant!).
    /// Extract the byte length of ALL leading static `system`+`<tools>` blocks in a ChatML prompt
    /// (stopping cleanly before `<fx-turn-context>`, `<env>`, or the first `<|im_start|>user\n`).
    pub fn findStaticSystemPrefixEnd(prompt_str: []const u8) ?usize {
        if (!std.mem.startsWith(u8, prompt_str, "<|im_start|>system\n")) return null;
        const user_pos = std.mem.indexOf(u8, prompt_str, "<|im_start|>user\n") orelse return null;
        const sys_region = prompt_str[0..user_pos];
        // Stop cleanly right before dynamic per-session context blocks (`fx` `<fx-turn-context>` or Claude Code `<env>`)
        // so the static multi-thousand-token system+tools block hits 100% across restarts, working directories, and dates!
        if (std.mem.indexOf(u8, sys_region, "<fx-turn-context>")) |dyn_pos| {
            return dyn_pos;
        }
        if (std.mem.indexOf(u8, sys_region, "<env>")) |dyn_pos| {
            return dyn_pos;
        }
        return user_pos;
    }

    /// Extract the L2 project/session prefix boundary: extends past `<env>` and any leading `<system-reminder>...</system-reminder>`
    /// blocks at the start of the first `user` turn (so repeat cold-start "hello" in the same repo skips ALL ~9,900 setup tokens!).
    pub fn findExtendedSystemPrefixEnd(prompt_str: []const u8) ?usize {
        if (!std.mem.startsWith(u8, prompt_str, "<|im_start|>system\n")) return null;
        const user_tag = "<|im_start|>user\n";
        const user_pos = std.mem.indexOf(u8, prompt_str, user_tag) orelse return null;
        var pos = user_pos + user_tag.len;
        const user_end = std.mem.indexOfPos(u8, prompt_str, pos, "<|im_end|>") orelse prompt_str.len;
        var last_rem_end: ?usize = null;
        while (pos < user_end) {
            // Skip whitespace/newlines between leading <system-reminder> blocks
            while (pos < user_end and (prompt_str[pos] == ' ' or prompt_str[pos] == '\n' or prompt_str[pos] == '\r' or prompt_str[pos] == '\t')) : (pos += 1) {}
            if (pos >= user_end) break;
            if (std.mem.startsWith(u8, prompt_str[pos..user_end], "<system-reminder>")) {
                const close_tag = "</system-reminder>";
                if (std.mem.indexOfPos(u8, prompt_str[0..user_end], pos, close_tag)) |ce| {
                    pos = ce + close_tag.len;
                    last_rem_end = pos;
                    continue;
                }
            }
            break;
        }
        // Only extend past `user_pos` if there was an actual leading `<system-reminder>` block
        // AND real user text follows it (never cache the user's own prompt message!).
        if (last_rem_end) |re| {
            var rem_after = re;
            while (rem_after < user_end and (prompt_str[rem_after] == ' ' or prompt_str[rem_after] == '\n' or prompt_str[rem_after] == '\r' or prompt_str[rem_after] == '\t')) : (rem_after += 1) {}
            if (rem_after < user_end) return re;
        }
        return user_pos;
    }

    fn computePrefixCacheKey(self: *const Session, prefix_ids: []const u32, model_fp: u64) u64 {
        var hasher = std.hash.Wyhash.init(model_fp);
        hasher.update(std.mem.asBytes(&self.cfg.n_layer));
        hasher.update(std.mem.asBytes(&self.cfg.n_embd));
        const has_mtp_flag: u8 = if (builtin.os.tag == .macos and self.use_gpu and self.gpu_eng.?.mtp != null) 1 else 0;
        hasher.update(&.{has_mtp_flag});
        if (builtin.os.tag == .macos and self.use_gpu) {
            const eng = &self.gpu_eng.?;
            // A wrapped raw index snapshot uses physical ring order.
            if (eng.has_qsa_indexer and prefix_ids.len > eng.idx_raw_ring_size) {
                hasher.update(std.mem.asBytes(&eng.idx_raw_ring_size));
            }
        }
        hasher.update(std.mem.sliceAsBytes(prefix_ids));
        return hasher.final();
    }

    fn tryRestorePrefixFromDisk(self: *Session, io: Io, prefix_ids: []const u32, model_fp: u64) !bool {
        if (builtin.os.tag != .macos or !self.use_gpu) return false;
        if (prefix_ids.len == 0 or prefix_ids.len + 16 >= self.max_ctx) return false;
        const fp = self.computePrefixCacheKey(prefix_ids, model_fp);
        var path_buf: [128]u8 = undefined;
        const cache_path = try std.fmt.bufPrint(&path_buf, "/tmp/airmind_prefix_{x:0>16}.zqs", .{fp});
        const eng = &self.gpu_eng.?;
        const mtp_active = (eng.mtp != null);
        if (try metal.MetalEngine.StateSnapshot.readFromFile(self.allocator, io, cache_path, fp, self.max_ctx)) |snap_val| {
            var snap = snap_val;
            defer snap.deinit(self.allocator);
            const mtp_ok = !mtp_active or (snap.mtp_kv_k.len > 0 and snap.mtp_h.len > 0);
            if (mtp_ok and snap.tok_history.len == prefix_ids.len and std.mem.eql(u32, snap.tok_history, prefix_ids)) {
                eng.restoreSnapshot(&snap);
                self.fed_tokens.clearRetainingCapacity();
                try self.fed_tokens.appendSlice(self.allocator, prefix_ids);
                return true;
            }
        }
        return false;
    }

    fn prefillAndSavePrefixDelta(self: *Session, io: Io, prefix_ids: []const u32, model_fp: u64) !void {
        if (builtin.os.tag != .macos or !self.use_gpu) return;
        const eng = &self.gpu_eng.?;
        const mtp_active = (eng.mtp != null);
        const start_off: usize = if (self.fed_tokens.items.len <= prefix_ids.len and
            std.mem.eql(u32, self.fed_tokens.items, prefix_ids[0..self.fed_tokens.items.len]))
            self.fed_tokens.items.len
        else blk_rst: {
            self.reset();
            break :blk_rst 0;
        };

        const tail = prefix_ids[start_off..];
        const max_chunk = if (tail.len <= 8) metal.MAX_BATCH else eng.maxPrefillChunk();
        var p_off: usize = 0;
        while (p_off < tail.len) {
            const chunk = @min(max_chunk, tail.len - p_off);
            const abs_off = start_off + p_off;
            if (chunk == 1) {
                _ = try eng.forwardToken(tail[p_off], false, false);
                if (mtp_active) {
                    if (abs_off > 0) _ = eng.mtpFeedKv(tail[p_off], 0, abs_off - 1);
                    eng.saveTrunkH(0);
                }
            } else if (chunk <= metal.MAX_BATCH) {
                _ = try eng.forwardBatch(tail[p_off .. p_off + chunk], .none);
                if (mtp_active) _ = eng.mtpFeedKvBatch(tail[p_off .. p_off + chunk], abs_off);
                eng.commitBatch(chunk);
            } else {
                _ = try eng.forwardPrefillChunk(tail[p_off .. p_off + chunk], false);
                if (mtp_active) _ = eng.mtpFeedKvBatch(tail[p_off .. p_off + chunk], abs_off);
            }
            try self.fed_tokens.appendSlice(self.allocator, tail[p_off .. p_off + chunk]);
            p_off += chunk;
        }

        const fp = self.computePrefixCacheKey(prefix_ids, model_fp);
        var path_buf: [128]u8 = undefined;
        const cache_path = try std.fmt.bufPrint(&path_buf, "/tmp/airmind_prefix_{x:0>16}.zqs", .{fp});
        if (eng.saveSnapshot(self.allocator)) |snap_val| {
            var snap = snap_val;
            defer snap.deinit(self.allocator);
            snap.writeToFile(io, cache_path, fp) catch {};
        } else |_| {}
    }

    /// Ensure a static system+tools prefix is loaded into GPU KV/GDN cache (restoring from disk in ~50 ms if cached,
    /// or prefilling + persisting to `/tmp/airmind_prefix_<hash>.zqs` on the very first miss).
    /// Supports 2-tier caching:
    ///   - L1 (cross-repo static tools+system before `<env>`): ~8,600 tok, shared across all dirs/dates
    ///   - L2 (repo-level prefix including `<env>` + leading `<system-reminder>`): ~9,900 tok, makes cold-start "hello" instant!
    pub fn ensureServePrefixCached(self: *Session, io: Io, prompt_str: []const u8, full_prompt_ids: []const u32) !bool {
        if (builtin.os.tag != .macos or !self.use_gpu or self.model_fp == 0) return false;
        if (self.hasExactPromptSnapshot(full_prompt_ids)) return false;
        const cut_l1 = findStaticSystemPrefixEnd(prompt_str) orelse return false;
        if (cut_l1 < 1024) return false; // only worth disk-caching substantial system+tool prompts (~500+ tok)

        const l1_ids = try self.tok.encode(self.allocator, prompt_str[0..cut_l1]);
        defer self.allocator.free(l1_ids);
        if (l1_ids.len < 512 or l1_ids.len + 16 >= self.max_ctx) return false;
        if (full_prompt_ids.len <= l1_ids.len or !std.mem.eql(u32, full_prompt_ids[0..l1_ids.len], l1_ids)) return false;

        // Optional L2 extended prefix (covers `<env>` + leading `<system-reminder>` blocks when >= 64 extra tokens)
        var l2_ids_opt: ?[]u32 = null;
        defer if (l2_ids_opt) |buf| self.allocator.free(buf);
        if (findExtendedSystemPrefixEnd(prompt_str)) |cut_l2| {
            if (cut_l2 > cut_l1 + 128) {
                const cand = try self.tok.encode(self.allocator, prompt_str[0..cut_l2]);
                if (cand.len >= l1_ids.len + 64 and
                    cand.len + 16 < self.max_ctx and
                    full_prompt_ids.len > cand.len and
                    std.mem.eql(u32, full_prompt_ids[0..cand.len], cand))
                {
                    l2_ids_opt = cand;
                } else {
                    self.allocator.free(cand);
                }
            }
        }
        const target_len = if (l2_ids_opt) |l2| l2.len else l1_ids.len;

        // Skip disk restore if `Session.generate` will reuse an in-RAM slot at least as long as `target_len`!
        const active_will_reuse = (self.fed_tokens.items.len >= target_len) and
            (self.fed_tokens.items.len < full_prompt_ids.len) and
            std.mem.eql(u32, self.fed_tokens.items, full_prompt_ids[0..self.fed_tokens.items.len]);
        if (active_will_reuse) return false;

        const saved_will_reuse = (self.saved_snap != null) and
            (self.saved_tokens.items.len >= target_len) and
            (self.saved_tokens.items.len < full_prompt_ids.len) and
            std.mem.eql(u32, self.saved_tokens.items, full_prompt_ids[0..self.saved_tokens.items.len]);
        if (saved_will_reuse) return false;

        const prompt_will_reuse = (self.prompt_snap != null) and
            (self.prompt_tokens_snap.items.len >= target_len) and
            (self.prompt_tokens_snap.items.len < full_prompt_ids.len) and
            std.mem.eql(u32, self.prompt_tokens_snap.items, full_prompt_ids[0..self.prompt_tokens_snap.items.len]);
        if (prompt_will_reuse) return false;

        // Preserve the most recent active long conversation (>= 1024 tok) in `saved_snap` before loading prefix cache,
        // so an obsolete longer previous session never prevents saving the current active conversation!
        if (self.enable_snapshots and self.fed_tokens.items.len >= 1024) {
            if (self.gpu_eng.?.saveSnapshot(self.allocator)) |snap| {
                if (self.saved_snap) |*old| old.deinit(self.allocator);
                self.saved_snap = snap;
                self.saved_tokens.clearRetainingCapacity();
                try self.saved_tokens.appendSlice(self.allocator, self.fed_tokens.items);
            } else |_| {}
        }

        const t0 = Io.Clock.awake.now(io);
        // Fast path 1: try restoring L2 (full repo+reminder prefix) directly from disk in ~60ms!
        if (l2_ids_opt) |l2_ids| {
            if (try self.tryRestorePrefixFromDisk(io, l2_ids, self.model_fp)) {
                const dt_ms = @as(f64, @floatFromInt(t0.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e6;
                std.debug.print("[airmind-serve] Restored {d} L2 repo+system tokens from disk cache in {d:.0}ms!\n", .{ l2_ids.len, dt_ms });
                return true;
            }
        }

        // Fast path 2: try restoring L1 (cross-repo static tools+system) from disk, else compute & save L1!
        const l1_from_disk = try self.tryRestorePrefixFromDisk(io, l1_ids, self.model_fp);
        if (l1_from_disk) {
            const dt_ms = @as(f64, @floatFromInt(t0.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e6;
            std.debug.print("[airmind-serve] Restored {d} static system+tool tokens from disk cache in {d:.0}ms!\n", .{ l1_ids.len, dt_ms });
        } else {
            try self.prefillAndSavePrefixDelta(io, l1_ids, self.model_fp);
            const dt_ms = @as(f64, @floatFromInt(t0.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e6;
            std.debug.print("[airmind-serve] Saved {d} static system+tool tokens to disk cache ({d:.1}s) for instant future cold starts.\n", .{ l1_ids.len, dt_ms / 1000.0 });
        }

        // Incrementally extend L1 -> L2 (~1-2s once per repo state) and persist L2 for instant future cold starts!
        if (l2_ids_opt) |l2_ids| {
            const t_l2 = Io.Clock.awake.now(io);
            try self.prefillAndSavePrefixDelta(io, l2_ids, self.model_fp);
            const dt_l2 = @as(f64, @floatFromInt(t_l2.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e6;
            std.debug.print("[airmind-serve] Saved {d} L2 repo+system tokens (+{d} tok in {d:.1}s) to disk cache.\n", .{
                l2_ids.len, l2_ids.len - l1_ids.len, dt_l2 / 1000.0,
            });
        }
        return l1_from_disk;
    }

    /// Pre-fills a static prefix (e.g. Agent system prompt + tool schemas) into KV/GDN cache at startup
    /// so the user's very first message gets an instant cache hit!
    /// Uses an automatic disk snapshot cache under `/tmp/airmind_prefix_<fp>.zqs` (~85 MiB) so repeat
    /// launches restore all 1,100+ tokens in ~40 ms instead of re-prefilling for 8-16 seconds!
    pub fn prefillPrefix(self: *Session, io: Io, prefix_ids: []const u32, model_fp: u64, show_progress: bool) !bool {
        if (prefix_ids.len == 0 or prefix_ids.len + 16 >= self.max_ctx) return false;
        self.reset();
        const t0 = Io.Clock.awake.now(io);

        const fp = self.computePrefixCacheKey(prefix_ids, model_fp);

        var path_buf: [128]u8 = undefined;
        const cache_path = try std.fmt.bufPrint(&path_buf, "/tmp/airmind_prefix_{x:0>16}.zqs", .{fp});

        if (builtin.os.tag == .macos and self.use_gpu) {
            const eng = &self.gpu_eng.?;
            const mtp_active = (eng.mtp != null);

            // Fast path: restore pre-warmed KV+GDN(+MTP) snapshot from disk (~15-50 ms!)
            if (try metal.MetalEngine.StateSnapshot.readFromFile(self.allocator, io, cache_path, fp, self.max_ctx)) |snap_val| {
                var snap = snap_val;
                defer snap.deinit(self.allocator);
                const mtp_ok = !mtp_active or (snap.mtp_kv_k.len > 0 and snap.mtp_h.len > 0);
                if (mtp_ok and snap.tok_history.len == prefix_ids.len and std.mem.eql(u32, snap.tok_history, prefix_ids)) {
                    eng.restoreSnapshot(&snap);
                    self.fed_tokens.clearRetainingCapacity();
                    try self.fed_tokens.appendSlice(self.allocator, prefix_ids);
                    return true;
                }
            }

            const max_chunk = if (prefix_ids.len <= 8) metal.MAX_BATCH else eng.maxPrefillChunk();
            var p_off: usize = 0;
            while (p_off < prefix_ids.len) {
                if (show_progress) printProgressBar("Warming up agent cache", p_off, prefix_ids.len, t0, io);
                const chunk = @min(max_chunk, prefix_ids.len - p_off);
                if (chunk == 1) {
                    _ = try eng.forwardToken(prefix_ids[p_off], false, false);
                    if (mtp_active) {
                        if (p_off > 0) _ = eng.mtpFeedKv(prefix_ids[p_off], 0, p_off - 1);
                        eng.saveTrunkH(0);
                    }
                } else if (chunk <= metal.MAX_BATCH) {
                    _ = try eng.forwardBatch(prefix_ids[p_off .. p_off + chunk], .none);
                    if (mtp_active) _ = eng.mtpFeedKvBatch(prefix_ids[p_off .. p_off + chunk], p_off);
                    eng.commitBatch(chunk);
                } else {
                    _ = try eng.forwardPrefillChunk(prefix_ids[p_off .. p_off + chunk], false);
                    if (mtp_active) _ = eng.mtpFeedKvBatch(prefix_ids[p_off .. p_off + chunk], p_off);
                }
                try self.fed_tokens.appendSlice(self.allocator, prefix_ids[p_off .. p_off + chunk]);
                p_off += chunk;
            }
            if (show_progress) {
                printProgressBar("Warming up agent cache", prefix_ids.len, prefix_ids.len, t0, io);
                std.debug.print("\n", .{});
            }

            // Persist snapshot to disk for instant ~40ms future launches!
            if (eng.saveSnapshot(self.allocator)) |snap_val| {
                var snap = snap_val;
                defer snap.deinit(self.allocator);
                snap.writeToFile(io, cache_path, fp) catch {};
            } else |_| {}
            return false;
        } else {
            const weights = &self.cpu_weights.?;
            const state = &self.cpu_state.?;
            const pool = self.cpu_pool.?;
            for (prefix_ids, 0..) |tid, idx| {
                if (show_progress and (idx % 32 == 0)) printProgressBar("Warming up agent cache", idx, prefix_ids.len, t0, io);
                _ = try qwen4.forwardToken(weights, state, pool, tid, false);
                try self.fed_tokens.append(self.allocator, tid);
            }
            if (show_progress) {
                printProgressBar("Warming up agent cache", prefix_ids.len, prefix_ids.len, t0, io);
                std.debug.print("\n", .{});
            }
            return false;
        }
    }

    fn printProgressBar(label: []const u8, done: usize, total: usize, t0: Io.Timestamp, io: Io) void {
        const pct: usize = if (total > 0) @min(@as(usize, 100), (done * 100) / total) else 100;
        const bar_w: usize = 20;
        const filled: usize = (pct * bar_w) / 100;
        var bar_buf: [bar_w * 3]u8 = undefined;
        var pos: usize = 0;
        for (0..bar_w) |i| {
            const ch: []const u8 = if (i < filled) "█" else "░";
            @memcpy(bar_buf[pos .. pos + 3], ch);
            pos += 3;
        }
        const elapsed_s = @as(f64, @floatFromInt(t0.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
        std.debug.print("\r\x1b[2m[airmind] {s}: [{s}] {d:3}% ({d}/{d} tok, {d:.1}s)\x1b[0m\x1b[K", .{
            label, bar_buf[0..pos], pct, done, total, elapsed_s,
        });
    }

    pub fn warmup(self: *Session) !void {
        if (builtin.os.tag == .macos) {
            if (self.gpu_eng) |*g| {
                _ = try g.forwardToken(0, true, true);
                g.reset();
            }
        }
        self.fed_tokens.clearRetainingCapacity();
    }

    fn hasExactPromptSnapshot(self: *const Session, tokens: []const u32) bool {
        if (builtin.os.tag != .macos or !self.use_gpu) return false;
        return self.enable_snapshots and self.prompt_snap != null and
            self.gpu_eng.?.embed_override == null and self.prompt_logits.items.len == self.cfg.n_vocab and
            std.mem.eql(u32, self.prompt_tokens_snap.items, tokens);
    }

    /// Generate completion for `full_prompt_ids`, automatically reusing cached prefix state
    /// when `self.fed_tokens` is a strict prefix of `full_prompt_ids`!
    /// Invokes `onChunk(ctx, utf8_bytes)` for each valid UTF-8 piece as it is generated.
    pub fn generate(
        self: *Session,
        io: Io,
        full_prompt_ids: []const u32,
        params: GenParams,
        cb_ctx: anytype,
        comptime onChunk: fn (@TypeOf(cb_ctx), []const u8) anyerror!void,
    ) !GenStats {
        if (full_prompt_ids.len == 0) return error.EmptyPrompt;
        if (full_prompt_ids.len >= self.max_ctx) return error.ContextFull;

        var stats = GenStats{
            .prompt_tokens = full_prompt_ids.len,
        };

        // Check if our current engine state is an exact strict prefix of full_prompt_ids.
        // Because GDN recurrent state cannot rewind to an arbitrary earlier prefix without replay,
        // we reuse state iff ALL of `self.fed_tokens` match the prefix of `full_prompt_ids`
        // AND there is at least 1 new prompt token to feed (so we obtain logits for the last prompt token).
        const exact_prompt_hit = self.hasExactPromptSnapshot(full_prompt_ids);
        const can_reuse = !exact_prompt_hit and (self.fed_tokens.items.len > 0) and
            (self.fed_tokens.items.len < full_prompt_ids.len) and
            std.mem.eql(u32, self.fed_tokens.items, full_prompt_ids[0..self.fed_tokens.items.len]);

        if (!can_reuse) {
            const can_restore_saved = !exact_prompt_hit and (builtin.os.tag == .macos and self.use_gpu) and
                (self.saved_snap != null) and
                (self.saved_tokens.items.len > 0) and
                (self.saved_tokens.items.len < full_prompt_ids.len) and
                std.mem.eql(u32, self.saved_tokens.items, full_prompt_ids[0..self.saved_tokens.items.len]);
            const can_restore_prompt = (builtin.os.tag == .macos and self.use_gpu) and
                (self.prompt_snap != null) and
                (self.prompt_tokens_snap.items.len > 0) and
                (exact_prompt_hit or
                    (self.prompt_tokens_snap.items.len < full_prompt_ids.len and
                        std.mem.eql(u32, self.prompt_tokens_snap.items, full_prompt_ids[0..self.prompt_tokens_snap.items.len])));

            if (self.enable_snapshots and builtin.os.tag == .macos and self.use_gpu) {
                const eng = &self.gpu_eng.?;
                if (can_restore_saved) {
                    const cur_has_state = self.fed_tokens.items.len > 0;
                    const new_saved_snap = if (cur_has_state) try eng.saveSnapshot(self.allocator) else null;
                    var old_snap = self.saved_snap.?;
                    eng.restoreSnapshot(&old_snap);
                    old_snap.deinit(self.allocator);
                    self.saved_snap = new_saved_snap;

                    const tmp_toks = self.fed_tokens;
                    self.fed_tokens = self.saved_tokens;
                    self.saved_tokens = tmp_toks;
                    if (!cur_has_state) self.saved_tokens.clearRetainingCapacity();
                } else if (can_restore_prompt) {
                    // Restore pre-decode checkpoint (preserves the entire 4,500+ tok system+history prompt!)
                    eng.restoreSnapshot(&self.prompt_snap.?);
                    self.fed_tokens.clearRetainingCapacity();
                    try self.fed_tokens.appendSlice(self.allocator, self.prompt_tokens_snap.items);
                } else {
                    if (self.saved_tokens.items.len > 0) {
                        var m_s: usize = 0;
                        const lim_s = @min(self.saved_tokens.items.len, full_prompt_ids.len);
                        while (m_s < lim_s and self.saved_tokens.items[m_s] == full_prompt_ids[m_s]) : (m_s += 1) {}
                        std.debug.print("[airmind-serve] saved_snap diff at tok {d}/{d} (new={d})\n", .{ m_s, self.saved_tokens.items.len, full_prompt_ids.len });
                    }
                    // Always preserve the most recent active long conversation (>= 1024 tok) in `saved_snap`
                    // when a short background request (e.g. Claude Code 200-tok helper) interrupts it,
                    // even if `saved_snap` previously held an older, longer finished session!
                    if (self.fed_tokens.items.len >= 1024 or (self.fed_tokens.items.len > 0 and self.fed_tokens.items.len >= self.saved_tokens.items.len)) {
                        if (self.saved_snap) |*old| old.deinit(self.allocator);
                        self.saved_snap = try eng.saveSnapshot(self.allocator);
                        self.saved_tokens.clearRetainingCapacity();
                        try self.saved_tokens.appendSlice(self.allocator, self.fed_tokens.items);
                    }
                    self.reset();
                }
            } else {
                self.reset();
            }
        }
        const start_idx = self.fed_tokens.items.len;
        stats.cached_tokens = start_idx;
        const new_prompt = full_prompt_ids[start_idx..];
        stats.prefill_tokens = new_prompt.len;

        const max_gen = @min(params.max_tokens, self.max_ctx - full_prompt_ids.len);
        if (max_gen == 0) {
            stats.finish_reason = "length";
            return stats;
        }

        const eff_seed: u64 = if (params.seed != 0) params.seed else blk_seed: {
            self.rng_nonce +%= 1;
            const ns: u64 = @bitCast(@as(i64, @truncate(Io.Clock.awake.now(io).nanoseconds)));
            var z: u64 = ns ^ (self.rng_nonce *% 0x9e3779b97f4a7c15) ^ @as(u64, @intFromPtr(self));
            z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
            z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
            z = z ^ (z >> 31);
            break :blk_seed if (z == 0) 1 else z;
        };
        var samp = sampler.Sampler.init(.{
            .temperature = params.temperature,
            .top_k = params.top_k,
            .top_p = params.top_p,
            .min_p = params.min_p,
            .repeat_penalty = params.repeat_penalty,
            .presence_penalty = params.presence_penalty,
            .repeat_last_n = params.repeat_last_n,
            .seed = eff_seed,
        });
        const greedy = samp.isPureGreedy();

        // Detect bounded thinking (`--think-budget <N>`) when prompt ends with `<think>`
        var think_close_id: ?u32 = null;
        var in_think_budget = false;
        if (params.think_budget > 0) {
            const open_ids = try self.tok.encode(self.allocator, "<think>");
            defer self.allocator.free(open_ids);
            const close_ids = try self.tok.encode(self.allocator, "</think>");
            defer self.allocator.free(close_ids);
            if (open_ids.len == 1 and close_ids.len == 1 and
                full_prompt_ids.len > 0 and full_prompt_ids[full_prompt_ids.len - 1] == open_ids[0])
            {
                think_close_id = close_ids[0];
                in_think_budget = true;
            }
        }

        var gen_tokens: std.ArrayList(u32) = .empty;
        defer gen_tokens.deinit(self.allocator);

        // UTF-8 staging buffer + rolling tail buffer for stop-sequence matching
        var utf8_pending: std.ArrayList(u8) = .empty;
        defer utf8_pending.deinit(self.allocator);
        var tok_bytes: std.ArrayList(u8) = .empty;
        defer tok_bytes.deinit(self.allocator);
        var generated_text: std.ArrayList(u8) = .empty;
        defer generated_text.deinit(self.allocator);

        const max_stop_len = blk: {
            var m: usize = 0;
            for (params.stop_seqs) |sq| m = @max(m, sq.len);
            break :blk m;
        };

        var emitted_len: usize = 0;

        if (builtin.os.tag == .macos and self.use_gpu) {
            const eng = &self.gpu_eng.?;
            const t0 = Io.Clock.awake.now(io);
            var first_next_id: u32 = if (new_prompt.len == 0) self.prompt_argmax else 0;
            var last_logits: []const f32 = if (new_prompt.len == 0) self.prompt_logits.items else &.{};
            var gpu_prefill_s: f64 = 0.0;

            // Native blk.40 MTP works for BOTH greedy (temp=0) AND sampling (temp>0 via exact Leviathan verification)!
            const use_mtp = params.use_spec and params.mtp_k > 0 and eng.mtp != null;
            const show_pre_prog = params.show_progress and new_prompt.len > 64;
            const max_chunk = if (new_prompt.len <= 8) metal.MAX_BATCH else eng.maxPrefillChunk();
            var p_off: usize = 0;
            while (p_off < new_prompt.len) {
                if (params.check_interrupt and isReplInterrupted()) {
                    if (show_pre_prog) std.debug.print("\r\x1b[K", .{});
                    stats.finish_reason = "interrupted";
                    return stats;
                }
                if (show_pre_prog) printProgressBar("Reading context", p_off, new_prompt.len, t0, io);
                const chunk = @min(max_chunk, new_prompt.len - p_off);
                const is_last = (p_off + chunk == new_prompt.len);
                const abs_off = start_idx + p_off;
                if (chunk == 1) {
                    const st = try eng.forwardToken(new_prompt[p_off], is_last, is_last and (greedy or self.enable_snapshots));
                    gpu_prefill_s += st.gpu_seconds;
                    if (use_mtp) {
                        if (abs_off > 0) gpu_prefill_s += eng.mtpFeedKv(new_prompt[p_off], 0, abs_off - 1);
                        eng.saveTrunkH(0);
                    } else if (is_last) {
                        eng.saveTrunkH(0);
                    }
                    if (is_last) {
                        first_next_id = st.argmax_id;
                        last_logits = st.logits;
                    }
                } else if (chunk <= metal.MAX_BATCH) {
                    const br = try eng.forwardBatch(new_prompt[p_off .. p_off + chunk], if (is_last) .last_only else .none);
                    gpu_prefill_s += br.gpu_seconds;
                    if (use_mtp) {
                        gpu_prefill_s += eng.mtpFeedKvBatch(new_prompt[p_off .. p_off + chunk], abs_off);
                    } else if (is_last) {
                        eng.saveTrunkH(chunk - 1);
                    }
                    if (is_last) {
                        first_next_id = br.argmax_ids[chunk - 1];
                        const lp: [*]const f32 = @ptrCast(@alignCast(eng.logitsPtr()));
                        last_logits = lp[0..self.cfg.n_vocab];
                    }
                    eng.commitBatch(chunk);
                } else {
                    const pr = try eng.forwardPrefillChunk(new_prompt[p_off .. p_off + chunk], is_last);
                    gpu_prefill_s += pr.gpu_seconds;
                    if (use_mtp) {
                        gpu_prefill_s += eng.mtpFeedKvBatch(new_prompt[p_off .. p_off + chunk], abs_off);
                    } else if (is_last) {
                        eng.saveTrunkH(chunk - 1);
                    }
                    if (is_last) {
                        first_next_id = pr.argmax_id;
                        const lp: [*]const f32 = @ptrCast(@alignCast(eng.logitsPtr()));
                        last_logits = lp[0..self.cfg.n_vocab];
                    }
                }
                try self.fed_tokens.appendSlice(self.allocator, new_prompt[p_off .. p_off + chunk]);
                p_off += chunk;
            }

            const t1 = Io.Clock.awake.now(io);
            if (show_pre_prog) {
                std.debug.print("\r\x1b[K", .{});
            }
            stats.prefill_ms = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6;
            stats.prefill_gpu_ms = gpu_prefill_s * 1000.0;

            // Keep raw logits with the checkpoint so exact retries can sample with fresh request settings.
            if (self.enable_snapshots and new_prompt.len > 0 and
                (self.fed_tokens.items.len >= 1024 or
                    (self.fed_tokens.items.len >= 512 and self.fed_tokens.items.len >= self.prompt_tokens_snap.items.len)))
            {
                try self.prompt_tokens_snap.ensureTotalCapacity(self.allocator, self.fed_tokens.items.len);
                try self.prompt_logits.ensureTotalCapacity(self.allocator, last_logits.len);
                if (self.prompt_snap) |*old| old.deinit(self.allocator);
                self.prompt_snap = null;
                self.prompt_snap = try eng.saveSnapshot(self.allocator);
                self.prompt_tokens_snap.clearRetainingCapacity();
                self.prompt_tokens_snap.appendSliceAssumeCapacity(self.fed_tokens.items);
                self.prompt_logits.clearRetainingCapacity();
                if (eng.embed_override == null) {
                    self.prompt_logits.appendSliceAssumeCapacity(last_logits);
                    self.prompt_argmax = first_next_id;
                }
            }

            const t_dec0 = Io.Clock.awake.now(io);
            var gpu_dec_s: f64 = 0.0;
            var cur_tok: u32 = if (greedy) first_next_id else try samp.sampleWithHistory(self.allocator, last_logits, gen_tokens.items);
            var gen_count: usize = 0;
            var stopped_by_seq = false;

            while (gen_count < max_gen) {
                if (params.check_interrupt and isReplInterrupted()) {
                    stats.finish_reason = "interrupted";
                    break;
                }
                if (cur_tok == self.tok.eos_id or (self.tok.im_end_id != null and cur_tok == self.tok.im_end_id.?)) {
                    stats.finish_reason = "stop";
                    break;
                }

                // Bounded thinking guard: cleanly close `</think>` if thinking hits `think_budget`!
                if (in_think_budget) {
                    if (cur_tok == think_close_id.?) {
                        in_think_budget = false;
                    } else if (gen_count >= params.think_budget) {
                        cur_tok = think_close_id.?;
                        in_think_budget = false;
                    }
                }

                // Emit token cur_tok
                tok_bytes.clearRetainingCapacity();
                try self.tok.decodeToken(cur_tok, &tok_bytes, self.allocator);
                try generated_text.appendSlice(self.allocator, tok_bytes.items);
                try gen_tokens.append(self.allocator, cur_tok);
                gen_count += 1;

                if (try flushSafeChunk(
                    self.allocator,
                    generated_text.items,
                    &emitted_len,
                    max_stop_len,
                    params.stop_seqs,
                    false,
                    cb_ctx,
                    onChunk,
                )) {
                    stopped_by_seq = true;
                    stats.finish_reason = "stop";
                    break;
                }

                if (gen_count >= max_gen) {
                    stats.finish_reason = "length";
                    break;
                }
                if (gen_count >= 64 and (gen_count % 8 == 0) and hasDegenerateRepeatLoop(gen_tokens.items)) {
                    stats.finish_reason = "repeat_loop";
                    break;
                }

                // Zero-RAM N-gram Speculative Decoding (works for BOTH greedy AND stochastic temp/min_p/repeat_penalty!)
                // + optional Native blk.40 MTP when greedy & enabled
                var draft_buf: [metal.MAX_BATCH]u32 = undefined;
                const max_d: usize = @min(@as(usize, metal.MAX_BATCH - 1), max_gen - gen_count);
                var n_draft: usize = 0;
                var used_mtp_draft = false;
                var used_ngram = false;
                // Zero-RAM N-gram Speculative Decoding: auto-enabled on fast IQ2-sized resident models (<14 GiB)
                // where forwardBatch(M=3..4) beats M=1; on 19 GiB 4-bit models, require explicit `--spec` to avoid batch regression!
                const is_iq2_resident = (eng.exp_cache == null) and (eng.total_gpu_bytes < @as(usize, 14) * 1024 * 1024 * 1024);
                std.debug.print("[SPEC-DBG] exp_cache={any} greedy={any} use_mtp={any} max_d={d} stop_len={d} gen={d}/{d}\n", .{ eng.exp_cache != null, greedy, use_mtp, max_d, max_stop_len, gen_count, max_gen });
                const can_zero_ram_ngram = ((is_iq2_resident or params.use_spec) and eng.exp_cache == null and max_stop_len == 0 and max_d > 0 and !in_think_budget);
                if (can_zero_ram_ngram) {
                    const min_ng: usize = if (use_mtp and params.use_spec) 3 else 2;
                    const n_ng = eng.draftNgramMin(cur_tok, draft_buf[1 .. 1 + max_d], min_ng);
                    if (n_ng >= 2) {
                        n_draft = n_ng;
                        used_ngram = true;
                    } else if (use_mtp and params.use_spec) {
                        const adaptive_max: usize = @min(max_d, if (params.mtp_k == 2) 3 else params.mtp_k);
                        const mr = eng.draftMtpAdaptive(cur_tok, draft_buf[1 .. 1 + adaptive_max], adaptive_max, params.mtp_k >= 2);
                        gpu_dec_s += mr.gpu_seconds;
                        n_draft = mr.n_draft;
                        used_mtp_draft = (mr.n_draft > 0);
                    } else if (greedy and params.use_spec and n_ng > 0) {
                        n_draft = n_ng;
                        used_ngram = true;
                    }
                } else if (params.use_spec and max_d > 0 and (greedy or use_mtp)) {
                    const min_ng: usize = if (use_mtp) 3 else 2;
                    const n_ng = if (max_stop_len == 0) eng.draftNgramMin(cur_tok, draft_buf[1 .. 1 + max_d], min_ng) else 0;
                    if (n_ng >= 2) {
                        n_draft = n_ng;
                        used_ngram = true;
                    } else if (use_mtp) {
                        const adaptive_max: usize = @min(max_d, if (params.mtp_k == 2) 3 else params.mtp_k);
                        const mr = eng.draftMtpAdaptive(cur_tok, draft_buf[1 .. 1 + adaptive_max], adaptive_max, params.mtp_k >= 2);
                        gpu_dec_s += mr.gpu_seconds;
                        n_draft = mr.n_draft;
                        used_mtp_draft = (mr.n_draft > 0);
                    } else if (greedy and n_ng > 0) {
                        n_draft = n_ng;
                        used_ngram = true;
                    }
                }

                if (n_draft > 0) {
                    draft_buf[0] = cur_tok;
                    const M = 1 + n_draft;
                    const pre_pos = eng.pos;
                    const br = try eng.forwardBatch(draft_buf[0..M], .all);
                    gpu_dec_s += br.gpu_seconds;

                    var n_match: usize = 0;
                    var next_after_batch: u32 = 0;
                    if (greedy) {
                        while (n_match < n_draft) : (n_match += 1) {
                            if (br.argmax_ids[n_match] != draft_buf[1 + n_match]) {
                                if (n_match == 0 and used_mtp_draft) std.debug.print("[MTP-DBG] step0: draft={d} main={d} MISMATCH\n", .{ draft_buf[1 + n_match], br.argmax_ids[n_match] });
                                break;
                            }
                        }
                        next_after_batch = br.argmax_ids[n_match];
                    } else {
                        // Exact distribution-preserving Leviathan verification on GPU batch logits[0..M]!
                        const all_logits: [*]const f32 = @ptrCast(@alignCast(eng.logitsPtr()));
                        const nv = self.cfg.n_vocab;
                        const orig_gen_len = gen_tokens.items.len;
                        var rejected = false;
                        while (n_match < n_draft) : (n_match += 1) {
                            const row_logits = all_logits[n_match * nv .. (n_match + 1) * nv];
                            const vr = try samp.verifyDraftWithHistory(self.allocator, row_logits, gen_tokens.items, draft_buf[1 + n_match]);
                            if (vr.accepted) {
                                try gen_tokens.append(self.allocator, draft_buf[1 + n_match]);
                            } else {
                                next_after_batch = vr.token;
                                rejected = true;
                                break;
                            }
                        }
                        if (!rejected) {
                            const bonus_logits = all_logits[n_draft * nv .. (n_draft + 1) * nv];
                            next_after_batch = try samp.sampleWithHistory(self.allocator, bonus_logits, gen_tokens.items);
                        }
                        // Restore gen_tokens length; accepted tokens are re-appended cleanly in the emission loop below
                        gen_tokens.shrinkRetainingCapacity(orig_gen_len);
                    }

                    if (used_mtp_draft) std.debug.print("[MTP-DBG] accepted={d}/{d}\n", .{ n_match, n_draft });

                    if (used_ngram and use_mtp) {
                        gpu_dec_s += eng.mtpFeedKvBatch(draft_buf[0 .. 1 + n_match], pre_pos);
                    } else {
                        eng.saveTrunkH(n_match);
                    }

                    var hit_stop = false;
                    var emitted_accepted: usize = 0;
                    for (0..n_match) |k| {
                        const acc_tok = draft_buf[1 + k];
                        if (acc_tok == self.tok.eos_id or (self.tok.im_end_id != null and acc_tok == self.tok.im_end_id.?)) {
                            hit_stop = true;
                            stats.finish_reason = "stop";
                            break;
                        }
                        if (in_think_budget and acc_tok == think_close_id.?) {
                            in_think_budget = false;
                        }
                        tok_bytes.clearRetainingCapacity();
                        try self.tok.decodeToken(acc_tok, &tok_bytes, self.allocator);
                        try generated_text.appendSlice(self.allocator, tok_bytes.items);
                        try gen_tokens.append(self.allocator, acc_tok);
                        gen_count += 1;
                        emitted_accepted += 1;
                        stats.spec_accepted += 1;
                        if (try flushSafeChunk(
                            self.allocator,
                            generated_text.items,
                            &emitted_len,
                            max_stop_len,
                            params.stop_seqs,
                            false,
                            cb_ctx,
                            onChunk,
                        )) {
                            stopped_by_seq = true;
                            hit_stop = true;
                            stats.finish_reason = "stop";
                            break;
                        }
                        if (gen_count >= max_gen) {
                            hit_stop = true;
                            stats.finish_reason = "length";
                            break;
                        }
                    }

                    const n_keep = 1 + emitted_accepted;
                    if (n_keep == M) {
                        eng.commitBatch(M);
                        try self.fed_tokens.appendSlice(self.allocator, draft_buf[0..M]);
                    } else {
                        gpu_dec_s += eng.rollbackBatch(n_keep);
                        try self.fed_tokens.appendSlice(self.allocator, draft_buf[0..n_keep]);
                    }
                    if (hit_stop) break;
                    cur_tok = next_after_batch;
                } else {
                    const step = try eng.forwardToken(cur_tok, true, greedy);
                    gpu_dec_s += step.gpu_seconds;
                    try self.fed_tokens.append(self.allocator, cur_tok);
                    cur_tok = if (greedy) step.argmax_id else try samp.sampleWithHistory(self.allocator, step.logits, gen_tokens.items);
                }
            }

            if (!stopped_by_seq) {
                _ = try flushSafeChunk(
                    self.allocator,
                    generated_text.items,
                    &emitted_len,
                    max_stop_len,
                    params.stop_seqs,
                    true,
                    cb_ctx,
                    onChunk,
                );
            }

            const t_dec1 = Io.Clock.awake.now(io);
            stats.completion_tokens = gen_count;
            stats.decode_ms = @as(f64, @floatFromInt(t_dec0.durationTo(t_dec1).nanoseconds)) / 1e6;
            stats.decode_gpu_ms = gpu_dec_s * 1000.0;
            return stats;
        } else {
            // Pure-Zig CPU engine fallback
            const weights = &self.cpu_weights.?;
            const state = &self.cpu_state.?;
            const pool = self.cpu_pool.?;
            const t0 = Io.Clock.awake.now(io);
            var logits: []const f32 = &.{};
            for (new_prompt, 0..) |tid, idx| {
                if (params.check_interrupt and isReplInterrupted()) {
                    stats.finish_reason = "interrupted";
                    return stats;
                }
                const is_last = (idx + 1 == new_prompt.len);
                logits = try qwen4.forwardToken(weights, state, pool, tid, is_last);
                try self.fed_tokens.append(self.allocator, tid);
            }
            const t1 = Io.Clock.awake.now(io);
            stats.prefill_ms = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6;

            const t_dec0 = Io.Clock.awake.now(io);
            var cur_tok = try samp.sampleWithHistory(self.allocator, logits, gen_tokens.items);
            var gen_count: usize = 0;
            var stopped_by_seq = false;

            while (gen_count < max_gen) {
                if (params.check_interrupt and isReplInterrupted()) {
                    stats.finish_reason = "interrupted";
                    break;
                }
                if (cur_tok == self.tok.eos_id or (self.tok.im_end_id != null and cur_tok == self.tok.im_end_id.?)) {
                    stats.finish_reason = "stop";
                    break;
                }
                if (in_think_budget) {
                    if (cur_tok == think_close_id.?) {
                        in_think_budget = false;
                    } else if (gen_count >= params.think_budget) {
                        cur_tok = think_close_id.?;
                        in_think_budget = false;
                    }
                }
                tok_bytes.clearRetainingCapacity();
                try self.tok.decodeToken(cur_tok, &tok_bytes, self.allocator);
                try generated_text.appendSlice(self.allocator, tok_bytes.items);
                try gen_tokens.append(self.allocator, cur_tok);
                gen_count += 1;

                if (try flushSafeChunk(
                    self.allocator,
                    generated_text.items,
                    &emitted_len,
                    max_stop_len,
                    params.stop_seqs,
                    false,
                    cb_ctx,
                    onChunk,
                )) {
                    stopped_by_seq = true;
                    stats.finish_reason = "stop";
                    break;
                }
                if (gen_count >= max_gen) {
                    stats.finish_reason = "length";
                    break;
                }
                logits = try qwen4.forwardToken(weights, state, pool, cur_tok, true);
                try self.fed_tokens.append(self.allocator, cur_tok);
                cur_tok = try samp.sampleWithHistory(self.allocator, logits, gen_tokens.items);
            }

            if (!stopped_by_seq) {
                _ = try flushSafeChunk(
                    self.allocator,
                    generated_text.items,
                    &emitted_len,
                    max_stop_len,
                    params.stop_seqs,
                    true,
                    cb_ctx,
                    onChunk,
                );
            }

            const t_dec1 = Io.Clock.awake.now(io);
            stats.completion_tokens = gen_count;
            stats.decode_ms = @as(f64, @floatFromInt(t_dec0.durationTo(t_dec1).nanoseconds)) / 1e6;
            return stats;
        }
    }
};

/// Emits complete UTF-8 text from `full_text[*emitted_len..]`, holding back up to `max_stop_len - 1`
/// bytes when stop sequences are configured so stop markers are never leaked to the caller.
/// Returns `true` if a stop sequence matched.
fn flushSafeChunk(
    allocator: Allocator,
    full_text: []const u8,
    emitted_len: *usize,
    max_stop_len: usize,
    stop_seqs: []const []const u8,
    is_final: bool,
    cb_ctx: anytype,
    comptime onChunk: fn (@TypeOf(cb_ctx), []const u8) anyerror!void,
) !bool {
    _ = allocator;
    const unemitted = full_text[emitted_len.*..];

    // Check if any stop sequence appears anywhere inside unemitted text
    if (stop_seqs.len > 0) {
        var earliest: ?usize = null;
        for (stop_seqs) |sq| {
            if (sq.len == 0) continue;
            if (std.mem.indexOf(u8, unemitted, sq)) |idx| {
                if (earliest == null or idx < earliest.?) earliest = idx;
            }
        }
        if (earliest) |cut| {
            const to_emit = unemitted[0..cut];
            if (to_emit.len > 0) {
                try onChunk(cb_ctx, to_emit);
                emitted_len.* += to_emit.len;
            }
            return true;
        }
    }

    if (is_final) {
        if (unemitted.len > 0) {
            try onChunk(cb_ctx, unemitted);
            emitted_len.* += unemitted.len;
        }
        return false;
    }

    const holdback = if (max_stop_len > 1) max_stop_len - 1 else 0;
    if (unemitted.len <= holdback) return false;
    const avail = unemitted[0 .. unemitted.len - holdback];
    const safe_n = validUtf8PrefixLen(avail);
    if (safe_n > 0) {
        try onChunk(cb_ctx, avail[0..safe_n]);
        emitted_len.* += safe_n;
    }
    return false;
}

// ============================================================================
// Resident Interactive Multi-Turn Coding Agent REPL (`airmind repl` / `airmind agent`)
// ============================================================================

fn freeChatMessage(allocator: Allocator, m: ChatMessage) void {
    allocator.free(m.content);
    for (m.tool_calls) |tc| {
        allocator.free(tc.name);
        allocator.free(tc.arguments_json);
    }
    if (m.tool_calls.len > 0) allocator.free(m.tool_calls);
}

fn freeChatHistory(allocator: Allocator, history: *std.ArrayList(ChatMessage)) void {
    for (history.items) |m| freeChatMessage(allocator, m);
    history.clearRetainingCapacity();
}

/// Two-stage automatic context compaction for long agent sessions:
/// Stage 1: Shrink older verbose `role="tool"` outputs (keeping latest 2 verbatim) AND shrink older large
///          `assistant.tool_calls` payloads (e.g. multi-KB `write_file` source already saved to disk!).
/// Stage 2: If `drop_oldest` is true, drop the oldest non-system user/assistant/tool turn(s) while keeping
///          system prompt + the most recent messages so the session never dead-ends on `context full`.
pub fn compactHistoryStage(allocator: Allocator, history: *std.ArrayList(ChatMessage), drop_oldest: bool) !usize {
    var freed_bytes: usize = 0;

    // Stage 1a: Compact older tool outputs (>220 bytes), preserving the latest 2 tool messages
    // Stage 1b: Compact older large assistant tool_call arguments (e.g. `write_file` > 400 bytes), preserving the latest 1 assistant message
    var tool_seen: usize = 0;
    var asst_seen: usize = 0;
    var idx: usize = history.items.len;
    while (idx > 0) {
        idx -= 1;
        const m = &history.items[idx];
        if (std.mem.eql(u8, m.role, "tool")) {
            tool_seen += 1;
            if (tool_seen > 2 and m.content.len > 220) {
                const keep = validUtf8PrefixLen(m.content[0..@min(m.content.len, 140)]);
                const compact = try std.fmt.allocPrint(allocator, "[compacted earlier tool output ({d} bytes): {s}...]", .{ m.content.len, m.content[0..keep] });
                freed_bytes += m.content.len - @min(m.content.len, compact.len);
                allocator.free(m.content);
                m.content = compact;
            }
        } else if (std.mem.eql(u8, m.role, "assistant")) {
            asst_seen += 1;
            if (asst_seen > 1 and m.tool_calls.len > 0) {
                const mut_tcs: []ToolCallMsg = @constCast(m.tool_calls);
                for (mut_tcs) |*tc| {
                    if (tc.arguments_json.len > 400 and (std.mem.eql(u8, tc.name, "write_file") or std.mem.eql(u8, tc.name, "edit_file"))) {
                        var path_val: []const u8 = "file";
                        if (std.json.parseFromSlice(std.json.Value, allocator, tc.arguments_json, .{})) |pv| {
                            defer pv.deinit();
                            if (pv.value == .object) {
                                if (pv.value.object.get("path")) |pp| {
                                    if (pp == .string) path_val = pp.string;
                                }
                            }
                            const compact_args = try std.fmt.allocPrint(
                                allocator,
                                "{{\"path\":\"{s}\",\"summary\":\"[omitted {d} bytes already applied on disk]\"}}",
                                .{ path_val, tc.arguments_json.len },
                            );
                            freed_bytes += tc.arguments_json.len - @min(tc.arguments_json.len, compact_args.len);
                            allocator.free(tc.arguments_json);
                            tc.arguments_json = compact_args;
                        } else |_| {}
                    }
                }
            }
        }
    }

    if (!drop_oldest) return freed_bytes;

    // Stage 2: Drop oldest non-system turn (from index 1 up to next user message, keeping at least last 3 msgs)
    const start_idx: usize = if (history.items.len > 0 and std.mem.eql(u8, history.items[0].role, "system")) 1 else 0;
    if (history.items.len > start_idx + 3) {
        var drop_end = start_idx + 1;
        while (drop_end + 3 < history.items.len and !std.mem.eql(u8, history.items[drop_end].role, "user")) : (drop_end += 1) {}
        var d: usize = start_idx;
        while (d < drop_end) : (d += 1) {
            freed_bytes += history.items[start_idx].content.len;
            for (history.items[start_idx].tool_calls) |tc| freed_bytes += tc.arguments_json.len;
            freeChatMessage(allocator, history.orderedRemove(start_idx));
        }
    }
    return freed_bytes;
}

/// Removes the last complete UTF-8 codepoint from `buf` (handles 1..4 byte UTF-8 / Chinese CJK cleanly).
pub fn utf8PopLastCodepoint(buf: *std.ArrayList(u8)) bool {
    if (buf.items.len == 0) return false;
    const prev = utf8PrevBoundary(buf.items, buf.items.len);
    buf.shrinkRetainingCapacity(prev);
    return true;
}

pub fn utf8PrevBoundary(slice: []const u8, pos: usize) usize {
    if (pos == 0 or slice.len == 0) return 0;
    var i = @min(pos, slice.len) - 1;
    while (i > 0 and (slice[i] & 0xC0) == 0x80) : (i -= 1) {}
    return i;
}

pub fn utf8NextBoundary(slice: []const u8, pos: usize) usize {
    if (pos >= slice.len) return slice.len;
    const b = slice[pos];
    const seq_len: usize = if (b < 0x80) 1 else if ((b & 0xE0) == 0xC0) 2 else if ((b & 0xF0) == 0xE0) 3 else if ((b & 0xF8) == 0xF0) 4 else 1;
    return @min(slice.len, pos + seq_len);
}

/// Terminal display width of a Unicode codepoint (2 columns for CJK / Fullwidth / Emoji, 1 for ASCII/Latin).
pub fn codepointDisplayWidth(cp: u21) usize {
    if (cp == 0) return 0;
    // Combining diacritical marks
    if ((cp >= 0x0300 and cp <= 0x036F) or (cp >= 0xFE00 and cp <= 0xFE0F) or cp == 0x200D) return 0;
    // East Asian Wide / Fullwidth + CJK + Hangul + Kana + Common Emoji
    if ((cp >= 0x1100 and cp <= 0x115F) or
        (cp >= 0x2E80 and cp <= 0x303E) or
        (cp >= 0x3041 and cp <= 0x33FF) or
        (cp >= 0x3400 and cp <= 0x4DBF) or
        (cp >= 0x4E00 and cp <= 0x9FFF) or
        (cp >= 0xA000 and cp <= 0xA4CF) or
        (cp >= 0xAC00 and cp <= 0xD7A3) or
        (cp >= 0xF900 and cp <= 0xFAFF) or
        (cp >= 0xFE10 and cp <= 0xFE6F) or
        (cp >= 0xFF00 and cp <= 0xFF60) or
        (cp >= 0xFFE0 and cp <= 0xFFE6) or
        (cp >= 0x1F300 and cp <= 0x1FAFF) or
        (cp >= 0x20000 and cp <= 0x3FFFF))
    {
        return 2;
    }
    return 1;
}

pub fn utf8DisplayWidth(slice: []const u8) usize {
    var cols: usize = 0;
    var i: usize = 0;
    while (i < slice.len) {
        // Skip ANSI CSI escape sequences (e.g. `\x1b[1;38;5;183m`) so colored prompts align cursor accurately!
        if (slice[i] == 0x1B and i + 1 < slice.len and slice[i + 1] == '[') {
            i += 2;
            while (i < slice.len and !(slice[i] >= '@' and slice[i] <= '~')) : (i += 1) {}
            if (i < slice.len) i += 1;
            continue;
        }
        const next = utf8NextBoundary(slice, i);
        const cp = std.unicode.utf8Decode(slice[i..next]) catch {
            cols += 1;
            i = next;
            continue;
        };
        cols += codepointDisplayWidth(cp);
        i = next;
    }
    return cols;
}

const TermSize = struct { rows: usize, cols: usize };

fn getTerminalSize() TermSize {
    if (builtin.os.tag == .macos) {
        var ws: std.c.winsize = .{ .row = 24, .col = 80, .xpixel = 0, .ypixel = 0 };
        if (std.c.ioctl(1, std.c.T.IOCGWINSZ, @intFromPtr(&ws)) == 0) {
            return .{
                .rows = if (ws.row >= 6) @intCast(ws.row) else 24,
                .cols = if (ws.col >= 20) @intCast(ws.col) else 80,
            };
        }
    }
    return .{ .rows = 24, .cols = 80 };
}

const VisualPos = struct { row: usize, col: usize, deferred_wrap: bool };

/// Exact VT100 visual cursor position tracker supporting explicit `\n`, ANSI CSI escapes,
/// wide CJK/emoji characters, and deferred end-of-line wrapping.
pub fn calcVisualPos(prompt_w: usize, text: []const u8, term_cols: usize) VisualPos {
    const cols = @max(term_cols, 1);
    var row: usize = if (prompt_w > 0) (prompt_w - 1) / cols else 0;
    var col: usize = if (prompt_w > 0) ((prompt_w - 1) % cols) + 1 else 0;
    var dw: bool = (prompt_w > 0 and col == cols);

    var i: usize = 0;
    while (i < text.len) {
        if (text[i] == '\n') {
            row += 1;
            col = 0;
            dw = false;
            i += 1;
            continue;
        }
        if (text[i] == 0x1B and i + 1 < text.len and text[i + 1] == '[') {
            i += 2;
            while (i < text.len and !(text[i] >= '@' and text[i] <= '~')) : (i += 1) {}
            if (i < text.len) i += 1;
            continue;
        }
        const next = utf8NextBoundary(text, i);
        const cp = std.unicode.utf8Decode(text[i..next]) catch {
            if (dw or col + 1 > cols) {
                row += 1;
                col = 0;
                dw = false;
            }
            col += 1;
            if (col == cols) dw = true;
            i = next;
            continue;
        };
        const w = codepointDisplayWidth(cp);
        if (w > 0) {
            if (dw or col + w > cols) {
                row += 1;
                col = 0;
                dw = false;
            }
            col += w;
            if (col >= cols) {
                col = cols;
                dw = true;
            }
        }
        i = next;
    }
    return .{ .row = row, .col = col, .deferred_wrap = dw };
}

fn readLineRaw(allocator: Allocator, stdin: *Io.Reader, line_buf: *std.ArrayList(u8)) !bool {
    line_buf.clearRetainingCapacity();
    var got_eof = false;
    while (true) {
        const b = stdin.takeByte() catch |err| switch (err) {
            error.EndOfStream => {
                got_eof = true;
                break;
            },
            else => return err,
        };
        if (b == '\n') break;
        if (b != '\r') try line_buf.append(allocator, b);
    }
    return got_eof and line_buf.items.len == 0;
}

/// Full-featured single & multi-line wrapping UTF-8 / CJK redraw with exact cursor positioning!
/// Automatically collapses oversized pastes (> terminal viewport height) into a clean preview
/// with live tail editing so terminal scrollback is never corrupted.
fn redrawInteractiveLine(
    out: *Io.Writer,
    prompt: []const u8,
    content: []const u8,
    cursor: usize,
    prev_cursor_row: *usize,
) !void {
    const ts = getTerminalSize();
    const term_cols = ts.cols;
    const max_vis_rows: usize = @min(if (ts.rows > 4) ts.rows - 4 else 8, 14);

    // Move back up to the first row of our prompt
    if (prev_cursor_row.* > 0) {
        try out.print("\x1b[{d}A", .{prev_cursor_row.*});
    }
    // Clear from start of prompt row through all wrapped lines below
    try out.writeAll("\r\x1b[J");

    const prompt_w = utf8DisplayWidth(prompt);
    const full_end = calcVisualPos(prompt_w, content, term_cols);

    if (full_end.row <= max_vis_rows) {
        try out.writeAll(prompt);
        try out.writeAll(content);

        const cur_pos = calcVisualPos(prompt_w, content[0..@min(cursor, content.len)], term_cols);
        const end_row = full_end.row;
        // When cursor sits at deferred wrap (col == term_cols) and there is still text ahead,
        // or at end of buffer, place cursor on the exact physical row/col.
        const cur_row = if (cur_pos.deferred_wrap and cursor < content.len) cur_pos.row + 1 else cur_pos.row;
        const cur_col = if (cur_pos.deferred_wrap and cursor < content.len) 0 else if (cur_pos.deferred_wrap) term_cols - 1 else cur_pos.col;

        if (end_row > cur_row) {
            try out.print("\x1b[{d}A", .{end_row - cur_row});
        } else if (cur_row > end_row) {
            try out.print("\x1b[{d}B", .{cur_row - end_row});
        }
        try out.writeAll("\r");
        if (cur_col > 0) {
            try out.print("\x1b[{d}C", .{cur_col});
        }
        prev_cursor_row.* = cur_row;
        try out.flush();
        return;
    }

    // Viewport-safe compact preview for tall multi-line pastes (> max_vis_rows visual rows):
    // show first line + dim paste summary + last 3 lines (so typing/backspacing at the end stays live!).
    const total_lines = std.mem.count(u8, content, "\n") + 1;
    const first_nl = std.mem.indexOfScalar(u8, content, '\n') orelse content.len;
    var first_line = content[0..first_nl];
    const max_first_bytes = @min(first_line.len, @max(term_cols -| (prompt_w + 4), 16));
    var f_end: usize = 0;
    while (f_end < max_first_bytes) {
        const nxt = utf8NextBoundary(first_line, f_end);
        if (nxt > max_first_bytes) break;
        f_end = nxt;
    }
    first_line = first_line[0..f_end];

    // Find start of last 3 lines (capped to ~3*term_cols bytes so tail never overflows viewport)
    var tail_start: usize = content.len;
    var tail_nl: usize = 0;
    while (tail_start > 0) {
        if (content[tail_start - 1] == '\n') {
            tail_nl += 1;
            if (tail_nl >= 3) break;
        }
        tail_start -= 1;
    }
    const max_tail_bytes = @max(term_cols * 2, 120);
    if (content.len - tail_start > max_tail_bytes) {
        var cut = content.len - max_tail_bytes;
        while (cut < content.len and (content[cut] & 0xC0) == 0x80) : (cut += 1) {}
        tail_start = cut;
    }
    const tail_slice = content[tail_start..];

    var hdr_buf: [160]u8 = undefined;
    const hdr = std.fmt.bufPrint(
        &hdr_buf,
        "\n\x1b[38;5;242m  ... [{d} lines, {d} bytes pasted — Enter to send, Ctrl-C to clear] ...\x1b[0m\n",
        .{ total_lines, content.len },
    ) catch "\n  ... [pasted] ...\n";

    try out.writeAll(prompt);
    try out.writeAll(first_line);
    if (f_end < first_nl) try out.writeAll("...");
    try out.writeAll(hdr);
    try out.writeAll(tail_slice);

    // Compute exact rendered visual end row + cursor row inside tail_slice
    const p1 = calcVisualPos(prompt_w, first_line, term_cols);
    var prefix_rows = p1.row + 2; // 2 newlines inside `hdr`
    _ = &prefix_rows;
    const tail_end = calcVisualPos(0, tail_slice, term_cols);
    const total_vis_end_row = prefix_rows + tail_end.row;

    const vis_cur_off = if (cursor >= tail_start) cursor - tail_start else tail_slice.len;
    const tail_cur = calcVisualPos(0, tail_slice[0..@min(vis_cur_off, tail_slice.len)], term_cols);
    const cur_row = prefix_rows + (if (tail_cur.deferred_wrap and vis_cur_off < tail_slice.len) tail_cur.row + 1 else tail_cur.row);
    const cur_col = if (tail_cur.deferred_wrap and vis_cur_off < tail_slice.len) 0 else if (tail_cur.deferred_wrap) term_cols - 1 else tail_cur.col;

    if (total_vis_end_row > cur_row) {
        try out.print("\x1b[{d}A", .{total_vis_end_row - cur_row});
    } else if (cur_row > total_vis_end_row) {
        try out.print("\x1b[{d}B", .{cur_row - total_vis_end_row});
    }
    try out.writeAll("\r");
    if (cur_col > 0) {
        try out.print("\x1b[{d}C", .{cur_col});
    }
    prev_cursor_row.* = cur_row;
    try out.flush();
}

/// UTF-8 / CJK-aware interactive line editor using POSIX `termios` raw mode on TTYs.
/// Supports Left/Right/Home/End cursor navigation across wrapped Chinese+English lines,
/// mid-line insert/Backspace/Forward-Delete, Option+Left/Right word jump, Up/Down history,
/// Ctrl-A/E/K/U/W, and Ctrl-C (cancels line without killing resident model).
const ReadLineResult = enum {
    line,
    eof,
    toggle_details,
    paste_image,
};

/// Background TTY raw-key watcher active while the Agent is prefilling, thinking, running tools, or streaming.
/// Uses a dedicated 20ms poll thread so pressing `Ctrl-O` (0x0F) responds within <=20ms even while the main
/// thread is blocked inside GPU prefill or network tool calls (e.g. `web_search` / `web_fetch`), and costs
/// zero syscalls per token on the hot decode path! Keeps `ISIG = true` so Ctrl-C SIGINT still works normally.
const LiveKeyWatcher = struct {
    active: bool = false,
    orig: if (builtin.os.tag == .windows) void else std.posix.termios = undefined,
    stop_flag: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    paused_flag: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    in_stream_flag: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    details_flag: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    thread: ?std.Thread = null,

    fn start(self: *LiveKeyWatcher, initial_details: bool) void {
        self.details_flag.store(initial_details, .release);
        self.stop_flag.store(false, .release);
        self.paused_flag.store(false, .release);
        self.in_stream_flag.store(false, .release);
        if (builtin.os.tag == .windows or std.c.isatty(0) == 0) return;
        const orig = std.posix.tcgetattr(0) catch return;
        var raw = orig;
        raw.lflag.ICANON = false;
        raw.lflag.ECHO = false;
        raw.lflag.IEXTEN = false; // Crucial on macOS/BSD: prevents kernel from swallowing Ctrl-O (0x0F) as VDISCARD!
        raw.lflag.ISIG = true; // Keep Ctrl-C SIGINT working during generation!
        raw.cc[@intFromEnum(std.posix.V.MIN)] = 0;
        raw.cc[@intFromEnum(std.posix.V.TIME)] = 0;
        std.posix.tcsetattr(0, .NOW, raw) catch return;
        self.orig = orig;
        self.active = true;
        self.thread = std.Thread.spawn(.{}, watchLoop, .{self}) catch null;
    }

    fn watchLoop(self: *LiveKeyWatcher) void {
        if (builtin.os.tag == .windows) return;
        var pfds = [_]std.posix.pollfd{.{ .fd = 0, .events = std.posix.POLL.IN, .revents = 0 }};
        while (!self.stop_flag.load(.acquire)) {
            if (self.paused_flag.load(.acquire)) {
                _ = std.posix.poll(&.{}, 15) catch {};
                continue;
            }
            const rc = std.posix.poll(&pfds, 20) catch break;
            if (rc <= 0 or (pfds[0].revents & std.posix.POLL.IN) == 0) continue;
            if (self.paused_flag.load(.acquire) or self.stop_flag.load(.acquire)) continue;
            var ch: [1]u8 = undefined;
            const n = std.c.read(0, &ch, 1);
            if (n <= 0) continue;
            if (ch[0] == 0x0F) {
                const prev = self.details_flag.load(.acquire);
                const next = !prev;
                self.details_flag.store(next, .release);
                // If main thread is blocked in prefill or a network/shell tool, emit instant visual feedback!
                if (!self.in_stream_flag.load(.acquire)) {
                    std.debug.print("\r\x1b[K\x1b[38;5;81m[details: {s}]\x1b[0m\n", .{
                        if (next) "expanded" else "collapsed",
                    });
                }
            }
        }
    }

    fn setStreaming(self: *LiveKeyWatcher, streaming: bool) void {
        self.in_stream_flag.store(streaming, .release);
    }

    fn desiredDetails(self: *const LiveKeyWatcher) bool {
        return self.details_flag.load(.acquire);
    }

    fn pause(self: *LiveKeyWatcher) void {
        if (builtin.os.tag == .windows or !self.active or self.paused_flag.load(.acquire)) return;
        self.paused_flag.store(true, .release);
        _ = std.posix.poll(&.{}, 25) catch {}; // Ensure poll() cycle yields stdin before approval prompt reads it
        std.posix.tcsetattr(0, .NOW, self.orig) catch {};
    }

    fn resumeWatch(self: *LiveKeyWatcher) void {
        if (builtin.os.tag == .windows or !self.active or !self.paused_flag.load(.acquire)) return;
        var raw = self.orig;
        raw.lflag.ICANON = false;
        raw.lflag.ECHO = false;
        raw.lflag.IEXTEN = false;
        raw.lflag.ISIG = true;
        raw.cc[@intFromEnum(std.posix.V.MIN)] = 0;
        raw.cc[@intFromEnum(std.posix.V.TIME)] = 0;
        std.posix.tcsetattr(0, .NOW, raw) catch {};
        self.paused_flag.store(false, .release);
    }

    fn deinit(self: *LiveKeyWatcher) void {
        if (builtin.os.tag == .windows or !self.active) return;
        self.stop_flag.store(true, .release);
        if (self.thread) |t| {
            t.join();
            self.thread = null;
        }
        std.posix.tcsetattr(0, .NOW, self.orig) catch {};
        self.active = false;
    }
};

fn readLineInteractive(
    allocator: Allocator,
    stdin: *Io.Reader,
    out: *Io.Writer,
    prompt: []const u8,
    line_buf: *std.ArrayList(u8),
    cmd_history: []const []const u8,
) !ReadLineResult {
    if (builtin.os.tag == .windows or std.c.isatty(0) == 0) {
        try out.writeAll(prompt);
        try out.flush();
        return if (try readLineRaw(allocator, stdin, line_buf)) .eof else .line;
    }

    const orig = std.posix.tcgetattr(0) catch {
        try out.writeAll(prompt);
        try out.flush();
        return if (try readLineRaw(allocator, stdin, line_buf)) .eof else .line;
    };
    var raw = orig;
    raw.iflag.ICRNL = false;
    raw.lflag.ICANON = false;
    raw.lflag.ECHO = false;
    raw.lflag.ISIG = false;
    raw.lflag.IEXTEN = false;
    raw.cc[@intFromEnum(std.posix.V.MIN)] = 1;
    raw.cc[@intFromEnum(std.posix.V.TIME)] = 0;

    std.posix.tcsetattr(0, .FLUSH, raw) catch {
        try out.writeAll(prompt);
        try out.flush();
        return if (try readLineRaw(allocator, stdin, line_buf)) .eof else .line;
    };
    defer std.posix.tcsetattr(0, .FLUSH, orig) catch {};

    // Enable XTerm Bracketed Paste Mode so multi-line clipboard pastes arrive wrapped in
    // ESC[200~ ... ESC[201~ and keep all embedded newlines inside a single prompt!
    try out.writeAll("\x1b[?2004h");
    try out.flush();
    defer {
        out.writeAll("\x1b[?2004l") catch {};
        out.flush() catch {};
    }

    line_buf.clearRetainingCapacity();
    var cursor: usize = 0;
    var prev_cursor_row: usize = 0;
    var hist_idx: usize = cmd_history.len;
    var unread_byte: ?u8 = null;
    try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);

    const hasNextByteQuick = struct {
        fn check(r: *Io.Reader, timeout_ms: i32) bool {
            if (r.buffered().len > 0) return true;
            if (builtin.os.tag == .windows) return false;
            var pfd = [_]std.posix.pollfd{.{ .fd = 0, .events = std.posix.POLL.IN, .revents = 0 }};
            const rc = std.posix.poll(&pfd, timeout_ms) catch 0;
            return rc > 0 and (pfd[0].revents & std.posix.POLL.IN) != 0;
        }
    }.check;

    while (true) {
        const b = if (unread_byte) |ub| blk_ub: {
            unread_byte = null;
            break :blk_ub ub;
        } else stdin.takeByte() catch |err| switch (err) {
            error.EndOfStream => return if (line_buf.items.len == 0) .eof else .line,
            else => return err,
        };

        switch (b) {
            '\r' => {
                // Trailing backslash `\` + Enter inserts a literal newline (universal multi-line continuation)
                if (cursor > 0 and line_buf.items[cursor - 1] == '\\') {
                    line_buf.items[cursor - 1] = '\n';
                    try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                    continue;
                }
                // Move cursor to end of wrapped input before emitting newline
                cursor = line_buf.items.len;
                try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                try out.writeAll("\n");
                try out.flush();
                return .line;
            },
            '\n' => {
                // In raw mode with ICRNL=false, Enter sends `\r` (0x0D) while Ctrl-J sends `\n` (0x0A):
                // insert a literal newline into the multi-line prompt buffer!
                try line_buf.insert(allocator, cursor, '\n');
                cursor += 1;
                try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
            },
            0x01 => { // Ctrl-A: move to start of line
                if (cursor > 0) {
                    cursor = 0;
                    try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                }
            },
            0x02 => { // Ctrl-B: move left one UTF-8 char
                if (cursor > 0) {
                    cursor = utf8PrevBoundary(line_buf.items, cursor);
                    try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                }
            },
            0x03 => { // Ctrl-C: cancel current line without terminating resident engine
                cursor = line_buf.items.len;
                try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                line_buf.clearRetainingCapacity();
                try out.writeAll("^C\n");
                try out.flush();
                return .line;
            },
            0x04 => { // Ctrl-D: EOF on empty line, forward-delete when non-empty
                if (line_buf.items.len == 0) return .eof;
                if (cursor < line_buf.items.len) {
                    const next = utf8NextBoundary(line_buf.items, cursor);
                    line_buf.replaceRangeAssumeCapacity(cursor, next - cursor, &.{});
                    try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                }
            },
            0x0F => { // Ctrl-O: toggle agent execution details (thinking + tool args/outputs)
                if (line_buf.items.len == 0) {
                    // Erase the empty prompt line in-place so toggling doesn't leave orphan `Agent>` lines!
                    try out.writeAll("\r\x1b[K");
                } else {
                    cursor = line_buf.items.len;
                    try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                    try out.writeAll("\n");
                }
                try out.flush();
                return .toggle_details;
            },
            0x16 => { // Ctrl-V: attach image from macOS clipboard (screenshot / copied image)
                cursor = line_buf.items.len;
                try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                try out.writeAll("\n");
                try out.flush();
                return .paste_image;
            },
            0x05 => { // Ctrl-E: move to end of line
                if (cursor < line_buf.items.len) {
                    cursor = line_buf.items.len;
                    try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                }
            },
            0x06 => { // Ctrl-F: move right one UTF-8 char
                if (cursor < line_buf.items.len) {
                    cursor = utf8NextBoundary(line_buf.items, cursor);
                    try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                }
            },
            0x0B => { // Ctrl-K: kill from cursor to end of line
                if (cursor < line_buf.items.len) {
                    line_buf.shrinkRetainingCapacity(cursor);
                    try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                }
            },
            0x7F, 0x08 => { // Backspace / DEL: erase one complete UTF-8 codepoint before cursor
                if (cursor > 0) {
                    const prev = utf8PrevBoundary(line_buf.items, cursor);
                    line_buf.replaceRangeAssumeCapacity(prev, cursor - prev, &.{});
                    cursor = prev;
                    try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                }
            },
            0x15 => { // Ctrl-U: delete from start of line to cursor (or clear whole line)
                if (cursor > 0) {
                    line_buf.replaceRangeAssumeCapacity(0, cursor, &.{});
                    cursor = 0;
                    try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                } else if (line_buf.items.len > 0) {
                    line_buf.clearRetainingCapacity();
                    try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                }
            },
            0x17 => { // Ctrl-W: delete previous word before cursor
                if (cursor > 0) {
                    var p = cursor;
                    while (p > 0 and line_buf.items[p - 1] == ' ') p = utf8PrevBoundary(line_buf.items, p);
                    while (p > 0 and line_buf.items[p - 1] != ' ') p = utf8PrevBoundary(line_buf.items, p);
                    line_buf.replaceRangeAssumeCapacity(p, cursor - p, &.{});
                    cursor = p;
                    try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                }
            },
            0x1B => { // ANSI Escape sequences: Bracketed Paste, Shift/Option+Enter, arrows, Home/End, Delete
                // Terminal escape sequences arrive as a single atomic burst (<1ms).
                // A 5ms timeout cleanly ignores a standalone ESC key (even if followed quickly by Enter!).
                if (!hasNextByteQuick(stdin, 5)) continue;
                const b1 = stdin.takeByte() catch continue;
                if (b1 == '[') {
                    // Collect valid CSI parameter/intermediate bytes (0x20..0x3F) until final byte (0x40..0x7E).
                    // Never swallow control bytes like `\r` if a malformed/incomplete CSI sequence arrives!
                    var param_buf: [24]u8 = undefined;
                    var param_len: usize = 0;
                    var final_b: u8 = 0;
                    while (hasNextByteQuick(stdin, 5)) {
                        const nb = stdin.takeByte() catch break;
                        if (nb >= 0x40 and nb <= 0x7E) {
                            final_b = nb;
                            break;
                        }
                        if (nb < 0x20 or nb > 0x3F) {
                            // Unexpected control byte (e.g. '\r'): abort CSI and push it back so Enter is never lost!
                            unread_byte = nb;
                            break;
                        }
                        if (param_len < param_buf.len) {
                            param_buf[param_len] = nb;
                            param_len += 1;
                        }
                    }
                    if (final_b == 0) continue;
                    const params = param_buf[0..param_len];

                    if (final_b == '~' and std.mem.eql(u8, params, "200")) {
                        // Bracketed Paste start (`ESC [ 200 ~`): bulk-read until `ESC [ 201 ~`
                        var paste_buf: std.ArrayList(u8) = .empty;
                        defer paste_buf.deinit(allocator);
                        var prev_cr = false;
                        const end_seq = "\x1b[201~";
                        var match_len: usize = 0;
                        while (true) {
                            const pb = stdin.takeByte() catch break;
                            if (pb == end_seq[match_len]) {
                                match_len += 1;
                                if (match_len == end_seq.len) break;
                                continue;
                            }
                            // Flush any partial prefix of end_seq that didn't complete
                            if (match_len > 0) {
                                for (end_seq[0..match_len]) |eb| {
                                    if (eb >= 0x20) try paste_buf.append(allocator, eb);
                                }
                                match_len = 0;
                                if (pb == end_seq[0]) {
                                    match_len = 1;
                                    continue;
                                }
                            }
                            if (pb == '\r') {
                                try paste_buf.append(allocator, '\n');
                                prev_cr = true;
                            } else if (pb == '\n') {
                                if (!prev_cr) try paste_buf.append(allocator, '\n');
                                prev_cr = false;
                            } else if (pb == '\t') {
                                prev_cr = false;
                                try paste_buf.appendSlice(allocator, "    ");
                            } else if (pb >= 0x20) {
                                prev_cr = false;
                                try paste_buf.append(allocator, pb);
                            } else {
                                prev_cr = false;
                            }
                        }
                        if (paste_buf.items.len > 0) {
                            try line_buf.insertSlice(allocator, cursor, paste_buf.items);
                            cursor += paste_buf.items.len;
                            try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                        } else if (builtin.os.tag == .macos) {
                            // Empty Bracketed Paste (`ESC[200~ESC[201~`): sent by Ghostty/Kitty/WezTerm on Cmd+V
                            // when the macOS clipboard holds an image instead of plain text!
                            cursor = line_buf.items.len;
                            try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                            try out.writeAll("\n");
                            try out.flush();
                            return .paste_image;
                        }
                    } else if (final_b == 'u' and (std.mem.eql(u8, params, "118;9") or std.mem.eql(u8, params, "86;9") or std.mem.eql(u8, params, "118;5"))) {
                        // CSI-u / Kitty keyboard protocol Cmd+V or Ctrl+V -> attach clipboard image!
                        cursor = line_buf.items.len;
                        try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                        try out.writeAll("\n");
                        try out.flush();
                        return .paste_image;
                    } else if ((final_b == 'u' and (std.mem.eql(u8, params, "13;2") or std.mem.eql(u8, params, "13;3") or std.mem.eql(u8, params, "13;5"))) or
                        (final_b == '~' and std.mem.eql(u8, params, "27;2;13")))
                    {
                        // Shift+Enter / Option+Enter / Ctrl+Enter (Kitty / CSI-u / xterm modifyOtherKeys) -> newline
                        try line_buf.insert(allocator, cursor, '\n');
                        cursor += 1;
                        try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                    } else if (params.len == 0) {
                        switch (final_b) {
                            'A' => { // Up arrow (history)
                                if (cmd_history.len > 0) {
                                    if (hist_idx > 0) hist_idx -= 1;
                                    line_buf.clearRetainingCapacity();
                                    try line_buf.appendSlice(allocator, cmd_history[hist_idx]);
                                    cursor = line_buf.items.len;
                                    try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                                }
                            },
                            'B' => { // Down arrow (history)
                                line_buf.clearRetainingCapacity();
                                if (hist_idx + 1 < cmd_history.len) {
                                    hist_idx += 1;
                                    try line_buf.appendSlice(allocator, cmd_history[hist_idx]);
                                } else {
                                    hist_idx = cmd_history.len;
                                }
                                cursor = line_buf.items.len;
                                try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                            },
                            'C' => { // Right arrow
                                if (cursor < line_buf.items.len) {
                                    cursor = utf8NextBoundary(line_buf.items, cursor);
                                    try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                                }
                            },
                            'D' => { // Left arrow
                                if (cursor > 0) {
                                    cursor = utf8PrevBoundary(line_buf.items, cursor);
                                    try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                                }
                            },
                            'H' => { // Home
                                if (cursor > 0) {
                                    cursor = 0;
                                    try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                                }
                            },
                            'F' => { // End
                                if (cursor < line_buf.items.len) {
                                    cursor = line_buf.items.len;
                                    try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                                }
                            },
                            else => {},
                        }
                    } else if (final_b == '~' and std.mem.eql(u8, params, "3")) {
                        // Forward Delete: ESC [ 3 ~
                        if (cursor < line_buf.items.len) {
                            const next = utf8NextBoundary(line_buf.items, cursor);
                            line_buf.replaceRangeAssumeCapacity(cursor, next - cursor, &.{});
                            try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                        }
                    } else if (final_b == '~' and std.mem.eql(u8, params, "1")) {
                        if (cursor > 0) {
                            cursor = 0;
                            try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                        }
                    } else if (final_b == '~' and std.mem.eql(u8, params, "4")) {
                        if (cursor < line_buf.items.len) {
                            cursor = line_buf.items.len;
                            try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                        }
                    } else if (std.mem.startsWith(u8, params, "1;") and final_b == 'D' and cursor > 0) {
                        // Modified Left (Option/Ctrl+Left): word jump left
                        while (cursor > 0 and (line_buf.items[cursor - 1] == ' ' or line_buf.items[cursor - 1] == '\n')) cursor = utf8PrevBoundary(line_buf.items, cursor);
                        while (cursor > 0 and line_buf.items[cursor - 1] != ' ' and line_buf.items[cursor - 1] != '\n') cursor = utf8PrevBoundary(line_buf.items, cursor);
                        try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                    } else if (std.mem.startsWith(u8, params, "1;") and final_b == 'C' and cursor < line_buf.items.len) {
                        // Modified Right (Option/Ctrl+Right): word jump right
                        while (cursor < line_buf.items.len and line_buf.items[cursor] != ' ' and line_buf.items[cursor] != '\n') cursor = utf8NextBoundary(line_buf.items, cursor);
                        while (cursor < line_buf.items.len and (line_buf.items[cursor] == ' ' or line_buf.items[cursor] == '\n')) cursor = utf8NextBoundary(line_buf.items, cursor);
                        try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                    }
                } else if (b1 == '\r' or b1 == '\n') {
                    // Option+Enter (macOS Terminal / iTerm2 Meta-Enter): insert literal newline
                    try line_buf.insert(allocator, cursor, '\n');
                    cursor += 1;
                    try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                } else if (b1 == 'O') {
                    if (!hasNextByteQuick(stdin, 5)) continue;
                    const b2 = stdin.takeByte() catch continue;
                    if (b2 == 'H' and cursor > 0) {
                        cursor = 0;
                        try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                    } else if (b2 == 'F' and cursor < line_buf.items.len) {
                        cursor = line_buf.items.len;
                        try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                    } else if (b2 < 0x20) {
                        unread_byte = b2;
                    }
                } else if (b1 == 'b' and cursor > 0) { // macOS Option+Left sends ESC b
                    while (cursor > 0 and (line_buf.items[cursor - 1] == ' ' or line_buf.items[cursor - 1] == '\n')) cursor = utf8PrevBoundary(line_buf.items, cursor);
                    while (cursor > 0 and line_buf.items[cursor - 1] != ' ' and line_buf.items[cursor - 1] != '\n') cursor = utf8PrevBoundary(line_buf.items, cursor);
                    try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                } else if (b1 == 'f' and cursor < line_buf.items.len) { // macOS Option+Right sends ESC f
                    while (cursor < line_buf.items.len and line_buf.items[cursor] != ' ' and line_buf.items[cursor] != '\n') cursor = utf8NextBoundary(line_buf.items, cursor);
                    while (cursor < line_buf.items.len and (line_buf.items[cursor] == ' ' or line_buf.items[cursor] == '\n')) cursor = utf8NextBoundary(line_buf.items, cursor);
                    try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                }
            },
            else => {
                if (b >= 0x20) {
                    var seq: [4]u8 = undefined;
                    const seq_len: usize = if (b < 0x80) 1 else if ((b & 0xE0) == 0xC0) 2 else if ((b & 0xF0) == 0xE0) 3 else if ((b & 0xF8) == 0xF0) 4 else 1;
                    seq[0] = b;
                    var got: usize = 1;
                    while (got < seq_len) {
                        if (!hasNextByteQuick(stdin, 10)) break;
                        const nb = stdin.takeByte() catch break;
                        if ((nb & 0xC0) != 0x80) {
                            // Not a valid UTF-8 continuation byte (e.g. '\r'): push it back so Enter is NEVER swallowed!
                            unread_byte = nb;
                            break;
                        }
                        seq[got] = nb;
                        got += 1;
                    }
                    if (got == seq_len and std.unicode.utf8ValidateSlice(seq[0..got])) {
                        try line_buf.insertSlice(allocator, cursor, seq[0..got]);
                        cursor += got;
                        try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                    }
                }
            },
        }
    }
}

pub fn runRepl(
    allocator: Allocator,
    io: Io,
    session: *Session,
    out: *Io.Writer,
    base_params: GenParams,
    initial_effort: ReasoningEffort,
    system_prompt: ?[]const u8,
    initial_agent_mode: bool,
    initial_yolo: bool,
    model_fp: u64,
) !void {
    var effort = initial_effort;
    var agent_mode = initial_agent_mode;
    var yolo_mode = initial_yolo;
    var history: std.ArrayList(ChatMessage) = .empty;
    defer {
        freeChatHistory(allocator, &history);
        history.deinit(allocator);
    }

    // Install SIGINT handler so Ctrl-C interrupts active generation/prefill/tool loops without exiting the REPL!
    var old_sigint: std.posix.Sigaction = undefined;
    if (builtin.os.tag != .windows) {
        const sa = std.posix.Sigaction{
            .handler = .{ .handler = handleReplSigint },
            .mask = std.posix.sigemptyset(),
            .flags = std.posix.SA.RESTART,
        };
        std.posix.sigaction(std.posix.SIG.INT, &sa, &old_sigint);
    }
    defer if (builtin.os.tag != .windows) {
        std.posix.sigaction(std.posix.SIG.INT, &old_sigint, null);
    };

    const resetSystemPrompt = struct {
        fn init(alloc: Allocator, hist: *std.ArrayList(ChatMessage), sp: ?[]const u8, is_agent: bool) !void {
            if (is_agent) {
                const asp = try agent.buildAgentSystemPrompt(alloc, sp);
                try hist.append(alloc, .{ .role = "system", .content = asp });
            } else if (sp) |s| {
                try hist.append(alloc, .{ .role = "system", .content = try alloc.dupe(u8, s) });
            }
        }
    }.init;
    try resetSystemPrompt(allocator, &history, system_prompt, agent_mode);

    var synced_hist_len: usize = 0;
    var need_close_assistant: bool = false;
    var interrupt_close_prefix: []const u8 = "";

    // Pre-fill static system prompt + tools into GPU KV/GDN cache right at startup so the first "hello" replies instantly!
    if (agent_mode) {
        const pre_prompt = try formatChatPromptWithEffort(allocator, history.items, &agent.AGENT_TOOLS_JSON, effort);
        defer allocator.free(pre_prompt);
        // Strip the trailing `<|im_start|>assistant\n<think>...` suffix so it stops cleanly right after system `<|im_end|>\n`!
        const suffix = if (effort == .off) "<|im_start|>assistant\n<think></think>\n" else "<|im_start|>assistant\n<think>";
        const static_prefix = if (std.mem.endsWith(u8, pre_prompt, suffix))
            pre_prompt[0 .. pre_prompt.len - suffix.len]
        else
            pre_prompt;
        const pre_ids = try session.tok.encode(allocator, static_prefix);
        defer allocator.free(pre_ids);
        const t_p0 = Io.Clock.awake.now(io);
        const from_disk = try session.prefillPrefix(io, pre_ids, model_fp, true);
        if (session.fed_tokens.items.len == pre_ids.len and pre_ids.len > 0) {
            synced_hist_len = history.items.len;
            need_close_assistant = false;
        }
        const pre_ms = @as(f64, @floatFromInt(t_p0.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e6;
        const th_err = agent.Theme.detect(2);
        if (from_disk) {
            std.debug.print("{s}[airmind-agent]{s} {s}Restored {d} cached system+tool tokens from disk in {d:.0}ms (instant!){s}\n", .{
                th_err.dim, th_err.reset, th_err.cyan_b, pre_ids.len, pre_ms, th_err.reset,
            });
        } else {
            std.debug.print("{s}[airmind-agent]{s} {s}Ready! Pre-cached {d} system+tool tokens in {d:.1}s (saved for instant future launches){s}\n", .{
                th_err.dim, th_err.reset, th_err.green_b, pre_ids.len, pre_ms / 1000.0, th_err.reset,
            });
        }
    }

    const th = agent.Theme.detect(1);
    var cwd_buf: [512]u8 = undefined;
    const cwd_str = agent.getCwdBuf(&cwd_buf);
    try out.print(
        \\{s}AirMind{s} local coding agent REPL {s}(backend={s}, ctx={d}, think={s}, agent={s}, yolo={s}){s}
        \\{s}Workspace:{s} {s}
        \\{s}Tools:{s} {s}list_files, read_outline, read_file, grep_files, web_search, web_fetch, plot_chart{s} {s}(auto){s} | {s}write_file, edit_file, run_shell{s} {s}(approve){s}
        \\{s}Commands: /agent | /yolo | /think | /details | /paste | /image <path> | /compact | /clear | /stats | /quit (Ctrl-O: details, Ctrl-V: paste image){s}
        \\
    , .{
        th.cyan_b, th.reset, th.dim,
        if (session.use_gpu) "metal" else "cpu",
        session.max_ctx,
        effort.label(),
        if (agent_mode) "on" else "off",
        if (yolo_mode) "on" else "off",
        th.reset,
        th.dim, th.reset, cwd_str,
        th.dim, th.reset, th.blue, th.reset, th.dim, th.reset, th.gold_b, th.reset, th.dim, th.reset,
        th.dim, th.reset,
    });
    try out.flush();

    var stdin_buf: [4096]u8 = undefined;
    var stdin_reader_impl: Io.File.Reader = .init(.stdin(), io, &stdin_buf);
    const stdin = &stdin_reader_impl.interface;

    var line_buf: std.ArrayList(u8) = .empty;
    defer line_buf.deinit(allocator);
    var cmd_history: std.ArrayList([]u8) = .empty;
    defer {
        for (cmd_history.items) |h| allocator.free(h);
        cmd_history.deinit(allocator);
    }
    var last_stats: ?GenStats = null;
    var show_details: bool = false;
    var expanded_prompt_rows: usize = 0; // Visual rows of last Ctrl-O expanded block (for in-place collapse!)
    var last_turn_inline_rows: usize = 0; // Visual rows of last turn if it rendered inline thinking/tool boxes
    var last_turn_trace: std.ArrayList(u8) = .empty;
    defer last_turn_trace.deinit(allocator);
    var turn_screen_buf: std.ArrayList(u8) = .empty;
    defer turn_screen_buf.deinit(allocator);
    var turn_compact_buf: std.ArrayList(u8) = .empty;
    defer turn_compact_buf.deinit(allocator);

    // Lazy native Qwen4 Vision Encoder (loads models/mmproj-F16.gguf on first image paste/drag; 0 RAM for pure text!)
    var vis_enc: if (builtin.os.tag == .macos) ?vision.VisionEncoder else ?void = null;
    defer if (builtin.os.tag == .macos) {
        if (vis_enc) |*v| v.deinit();
    };
    var pending_img: if (builtin.os.tag == .macos) ?vision.VisionEmbedding else ?void = null;
    defer if (builtin.os.tag == .macos) {
        if (pending_img) |*p| p.deinit(allocator);
    };
    const img_max_pixels: u32 = if (session.max_ctx >= 32768) (768 * 768) else (512 * 512);

    var prompt_buf: [80]u8 = undefined;
    while (true) {
        try out.writeAll("\n");
        try out.flush();
        const has_img_attached = if (builtin.os.tag == .macos) (pending_img != null) else false;
        const prompt_label = try std.fmt.bufPrint(&prompt_buf, "{s}{s}{s}{s}", .{
            th.purple_b,
            if (agent_mode) "Agent" else "You",
            if (has_img_attached) " [img]> " else "> ",
            th.reset,
        });

        const rl_res = try readLineInteractive(allocator, stdin, out, prompt_label, &line_buf, cmd_history.items);
        if (rl_res == .eof) {
            try out.writeAll("\nBye.\n");
            try out.flush();
            break;
        }
        if (rl_res == .paste_image) {
            if (builtin.os.tag == .macos) {
                if (session.gpu_eng) |*gpu| {
                    if (vis_enc == null) {
                        if (vision.discoverMmprojPath(allocator, io)) |mp| {
                            defer allocator.free(mp);
                            vis_enc = vision.VisionEncoder.init(allocator, io, gpu, mp) catch |err| blk_ve: {
                                try out.print("{s}[vision error] Failed to load {s}: {s}{s}\n", .{ th.red_b, mp, @errorName(err), th.reset });
                                break :blk_ve null;
                            };
                        } else {
                            try out.print("{s}[vision] mmproj-F16.gguf not found. Download it with: airmind setup --mmproj{s}\n", .{ th.gold_b, th.reset });
                        }
                    }
                    if (vis_enc) |*ve| {
                        if (ve.encodeClipboard(img_max_pixels)) |emb| {
                            if (pending_img) |*old| old.deinit(allocator);
                            pending_img = emb;
                            try out.print("{s}[image attached: clipboard {d}x{d} -> {d} vision tokens ({d:.0}ms); type your question and press Enter]{s}\n", .{
                                th.cyan, emb.img_w, emb.img_h, emb.n_tokens, emb.encode_ms, th.reset,
                            });
                        } else |err| {
                            try out.print("{s}[vision] Clipboard has no image ({s}). Copy an image/screenshot first, or drag an image file path here.{s}\n", .{
                                th.gold_b, @errorName(err), th.reset,
                            });
                        }
                    }
                } else {
                    try out.print("{s}[vision] Image analysis requires Metal GPU mode.{s}\n", .{ th.gold_b, th.reset });
                }
            } else {
                try out.writeAll("[vision] Clipboard image paste is supported on macOS Metal builds.\n");
            }
            try out.flush();
            continue;
        }
        if (rl_res == .toggle_details) {
            show_details = !show_details;
            const ts = getTerminalSize();
            const is_tty_out = (builtin.os.tag != .windows and std.c.isatty(1) != 0);
            const prompt_pad_rows: usize = if (line_buf.items.len == 0) 1 else 2;
            if (!show_details and expanded_prompt_rows > 0 and is_tty_out) {
                // In-place collapse of a freshly expanded `Last Turn Execution Details` block
                const up_rows = expanded_prompt_rows + prompt_pad_rows;
                if (up_rows < ts.rows) {
                    try out.print("\x1b[{d}A\r\x1b[J", .{up_rows});
                }
                expanded_prompt_rows = 0;
            } else if (!show_details and last_turn_inline_rows > 0 and is_tty_out) {
                // In-place collapse of the just-finished turn that had inline [thinking] / tool output boxes!
                // Rewrites the turn cleanly in compact form (tool 1-liners + final answer + stats), hiding details.
                const up_rows = last_turn_inline_rows + prompt_pad_rows;
                if (up_rows < ts.rows) {
                    try out.print("\x1b[{d}A\r\x1b[J", .{up_rows});
                    try out.writeAll(turn_compact_buf.items);
                }
                last_turn_inline_rows = 0;
                expanded_prompt_rows = 0;
            } else {
                expanded_prompt_rows = 0;
            }
            if (show_details) {
                var blk_aw: Io.Writer.Allocating = .init(allocator);
                defer blk_aw.deinit();
                try blk_aw.writer.print("{s}[execution details (Ctrl-O): expanded]{s}\n", .{ th.cyan, th.reset });
                if (last_turn_trace.items.len > 0) {
                    try blk_aw.writer.print("{s}── Last Turn Execution Details ──{s}\n", .{ th.dim, th.reset });
                    // Cap displayed trace to half-screen (<=18 rows) so the previous answer stays visible above AND Ctrl-O always collapses cleanly in-place!
                    const max_trace_rows: usize = @min(@as(usize, 18), if (ts.rows > 12) ts.rows / 2 else 6);
                    var used_rows: usize = 0;
                    var hidden_lines: usize = 0;
                    var lit = std.mem.splitScalar(u8, last_turn_trace.items, '\n');
                    while (lit.next()) |ln| {
                        // Skip trailing empty element after final '\n'
                        if (ln.len == 0 and lit.peek() == null) break;
                        const ln_rows: usize = calcVisualPos(0, ln, ts.cols).row + 1;
                        if (used_rows + ln_rows <= max_trace_rows) {
                            try blk_aw.writer.writeAll(ln);
                            try blk_aw.writer.writeAll("\x1b[0m\n");
                            used_rows += ln_rows;
                        } else {
                            hidden_lines += 1;
                        }
                    }
                    if (hidden_lines > 0) {
                        try blk_aw.writer.print("{s}... (+{d} more lines clipped to fit terminal height){s}\n", .{ th.dim, hidden_lines, th.reset });
                    }
                    try blk_aw.writer.print("{s}─────────────────────────────────{s}\n", .{ th.dim, th.reset });
                } else {
                    try blk_aw.writer.print("{s}(no execution details recorded yet; future turns will stream thinking & tool outputs){s}\n", .{ th.dim, th.reset });
                }
                const rendered = blk_aw.written();
                try out.writeAll(rendered);
                const vis_rows = calcVisualPos(0, rendered, ts.cols).row;
                if (is_tty_out and vis_rows > 0) {
                    expanded_prompt_rows = @min(vis_rows, if (ts.rows > 3) ts.rows - 3 else 1);
                }
            } else {
                try out.print("{s}[execution details (Ctrl-O): collapsed]{s}\n", .{ th.cyan, th.reset });
            }
            try out.flush();
            continue;
        }
        // Any non-toggle input clears the in-place collapse anchors
        expanded_prompt_rows = 0;
        last_turn_inline_rows = 0;

        const trimmed = std.mem.trim(u8, line_buf.items, " \t\r\n");
        if (trimmed.len == 0) continue;
        if (cmd_history.items.len == 0 or !std.mem.eql(u8, cmd_history.items[cmd_history.items.len - 1], trimmed)) {
            if (cmd_history.items.len >= 50) {
                allocator.free(cmd_history.orderedRemove(0));
            }
            try cmd_history.append(allocator, try allocator.dupe(u8, trimmed));
        }

        if (std.mem.eql(u8, trimmed, "/quit") or std.mem.eql(u8, trimmed, "/exit")) {
            try out.writeAll("Bye.\n");
            try out.flush();
            break;
        }
        if (std.mem.eql(u8, trimmed, "/clear") or std.mem.eql(u8, trimmed, "/reset")) {
            session.reset();
            synced_hist_len = 0;
            need_close_assistant = false;
            interrupt_close_prefix = "";
            freeChatHistory(allocator, &history);
            try resetSystemPrompt(allocator, &history, system_prompt, agent_mode);
            if (agent_mode) {
                const pre_p = try formatChatPromptWithEffort(allocator, history.items, &agent.AGENT_TOOLS_JSON, effort);
                defer allocator.free(pre_p);
                const sfx = if (effort == .off) "<|im_start|>assistant\n<think></think>\n" else "<|im_start|>assistant\n<think>";
                const spref = if (std.mem.endsWith(u8, pre_p, sfx)) pre_p[0 .. pre_p.len - sfx.len] else pre_p;
                const pids = try session.tok.encode(allocator, spref);
                defer allocator.free(pids);
                _ = session.prefillPrefix(io, pids, model_fp, false) catch false;
                if (session.fed_tokens.items.len == pids.len and pids.len > 0) {
                    synced_hist_len = history.items.len;
                }
            }
            try out.writeAll("[context cleared (system cache ready)]\n");
            try out.flush();
            continue;
        }
        if (std.mem.eql(u8, trimmed, "/think")) {
            effort = switch (effort) {
                .off => .low,
                .low => .high,
                .high => .off,
            };
            synced_hist_len = 0;
            need_close_assistant = false;
            try out.print("[thinking mode: {s}{s}]\n", .{
                effort.label(),
                if (effort == .low) " (balanced, max 384 think tok)" else "",
            });
            try out.flush();
            continue;
        }
        if (std.mem.eql(u8, trimmed, "/agent")) {
            agent_mode = !agent_mode;
            session.reset();
            synced_hist_len = 0;
            need_close_assistant = false;
            freeChatHistory(allocator, &history);
            try resetSystemPrompt(allocator, &history, system_prompt, agent_mode);
            try out.print("[agent tools: {s} (context reset)]\n", .{if (agent_mode) "on" else "off"});
            try out.flush();
            continue;
        }
        if (std.mem.eql(u8, trimmed, "/yolo")) {
            yolo_mode = !yolo_mode;
            try out.print("[yolo auto-approve: {s}]\n", .{if (yolo_mode) "on" else "off"});
            try out.flush();
            continue;
        }
        if (std.mem.eql(u8, trimmed, "/stats")) {
            try out.print("[ctx: {d}/{d} tokens | agent={s} | yolo={s}", .{
                session.currentPos(), session.max_ctx,
                if (agent_mode) "on" else "off", if (yolo_mode) "on" else "off",
            });
            if (last_stats) |st| {
                const pre_tps = if (st.prefill_ms > 0) @as(f64, @floatFromInt(st.prefill_tokens)) / (st.prefill_ms / 1000.0) else 0.0;
                const dec_tps = if (st.decode_ms > 0) @as(f64, @floatFromInt(st.completion_tokens)) / (st.decode_ms / 1000.0) else 0.0;
                try out.print(" | last turn: cached={d}, prefill={d} tok ({d:.1} tok/s), decode={d} tok ({d:.1} tok/s)", .{
                    st.cached_tokens, st.prefill_tokens, pre_tps, st.completion_tokens, dec_tps,
                });
            }
            try out.writeAll("]\n");
            try out.flush();
            continue;
        }
        if (std.mem.eql(u8, trimmed, "/compact")) {
            const b1 = try compactHistoryStage(allocator, &history, true);
            session.reset();
            synced_hist_len = 0;
            need_close_assistant = false;
            interrupt_close_prefix = "";
            try out.print("[compacted history: freed ~{d} bytes, {d} messages kept]\n", .{ b1, history.items.len });
            try out.flush();
            continue;
        }
        if (std.mem.eql(u8, trimmed, "/details") or std.mem.eql(u8, trimmed, "/verbose")) {
            show_details = !show_details;
            try out.print("{s}[execution details (Ctrl-O): {s}]{s}\n", .{
                th.cyan,
                if (show_details) "expanded" else "collapsed",
                th.reset,
            });
            if (show_details and last_turn_trace.items.len > 0) {
                try out.print("{s}── Last Turn Execution Details ──{s}\n{s}{s}─────────────────────────────────{s}\n", .{
                    th.dim, th.reset, last_turn_trace.items, th.dim, th.reset,
                });
            }
            try out.flush();
            continue;
        }
        if (std.mem.eql(u8, trimmed, "/help")) {
            try out.writeAll("Commands: /agent (toggle tools), /yolo (auto-approve writes/shell), /think, /details (or Ctrl-O: toggle thinking & tool details), /paste (or Ctrl-V: attach clipboard image), /image <path> [question], /compact, /clear, /stats, /quit\n");
            try out.flush();
            continue;
        }

        // Multimodal image commands: `/paste [question]`, `/image <path> [question]`, or dragging an image file path directly!
        var effective_prompt: []const u8 = trimmed;
        if (builtin.os.tag == .macos) {
            const is_paste_cmd = std.mem.eql(u8, trimmed, "/paste") or std.mem.startsWith(u8, trimmed, "/paste ");
            const is_image_cmd = std.mem.startsWith(u8, trimmed, "/image ");
            var auto_img_path: ?[]u8 = null;
            defer if (auto_img_path) |p| allocator.free(p);
            var auto_img_rest: []const u8 = "";

            if (is_image_cmd) {
                const after = std.mem.trim(u8, trimmed["/image ".len..], " \t");
                if (try vision.extractLeadingImagePath(allocator, after)) |ex| {
                    auto_img_path = ex.path;
                    auto_img_rest = ex.rest;
                } else {
                    try out.print("{s}[vision] Usage: /image /path/to/photo.png [question]{s}\n", .{ th.gold_b, th.reset });
                    try out.flush();
                    continue;
                }
            } else if (!is_paste_cmd and trimmed[0] != '/') {
                if (try vision.extractLeadingImagePath(allocator, trimmed)) |ex| {
                    if (Io.Dir.cwd().access(io, ex.path, .{})) |_| {
                        auto_img_path = ex.path;
                        auto_img_rest = ex.rest;
                    } else |_| {
                        allocator.free(ex.path);
                    }
                }
            } else if (!is_paste_cmd and trimmed[0] == '/' and vision.hasImageExtension(trimmed)) {
                // Dragged absolute path like `/Users/me/Desktop/foo.png` with no extra text
                if (try vision.extractLeadingImagePath(allocator, trimmed)) |ex| {
                    if (Io.Dir.cwd().access(io, ex.path, .{})) |_| {
                        auto_img_path = ex.path;
                        auto_img_rest = ex.rest;
                    } else |_| {
                        allocator.free(ex.path);
                    }
                }
            } else if (!is_paste_cmd and trimmed[0] == '/') {
                // Dragged absolute path followed by question, e.g. `/Users/me/foo.png what is this?`
                if (try vision.extractLeadingImagePath(allocator, trimmed)) |ex| {
                    if (Io.Dir.cwd().access(io, ex.path, .{})) |_| {
                        auto_img_path = ex.path;
                        auto_img_rest = ex.rest;
                    } else |_| {
                        allocator.free(ex.path);
                    }
                }
            }

            if (is_paste_cmd or auto_img_path != null) {
                if (session.gpu_eng) |*gpu| {
                    if (vis_enc == null) {
                        if (vision.discoverMmprojPath(allocator, io)) |mp| {
                            defer allocator.free(mp);
                            vis_enc = vision.VisionEncoder.init(allocator, io, gpu, mp) catch |err| blk_ve2: {
                                try out.print("{s}[vision error] Failed to load {s}: {s}{s}\n", .{ th.red_b, mp, @errorName(err), th.reset });
                                break :blk_ve2 null;
                            };
                        } else {
                            try out.print("{s}[vision] mmproj-F16.gguf not found. Download it with: airmind setup --mmproj{s}\n", .{ th.gold_b, th.reset });
                        }
                    }
                    if (vis_enc) |*ve| {
                        const enc_res = if (auto_img_path) |p|
                            ve.encodeImageFile(p, img_max_pixels)
                        else
                            ve.encodeClipboard(img_max_pixels);
                        if (enc_res) |emb| {
                            if (pending_img) |*old| old.deinit(allocator);
                            pending_img = emb;
                            const src_label: []const u8 = if (auto_img_path) |p| p else "clipboard";
                            try out.print("{s}[image attached: {s} {d}x{d} -> {d} vision tokens ({d:.0}ms)]{s}\n", .{
                                th.cyan, src_label, emb.img_w, emb.img_h, emb.n_tokens, emb.encode_ms, th.reset,
                            });
                            try out.flush();
                            const tail_q = if (is_paste_cmd)
                                std.mem.trim(u8, trimmed["/paste".len..], " \t")
                            else
                                auto_img_rest;
                            if (tail_q.len == 0) {
                                // Image attached; wait for user to type their question!
                                continue;
                            }
                            effective_prompt = tail_q;
                        } else |err| {
                            try out.print("{s}[vision] Failed to load image ({s}).{s}\n", .{ th.gold_b, @errorName(err), th.reset });
                            try out.flush();
                            continue;
                        }
                    } else {
                        try out.flush();
                        continue;
                    }
                } else {
                    try out.print("{s}[vision] Image analysis requires Metal GPU mode.{s}\n", .{ th.gold_b, th.reset });
                    try out.flush();
                    continue;
                }
            }
        }

        const user_msg_content = if (builtin.os.tag == .macos and pending_img != null)
            try std.fmt.allocPrint(allocator, "<|vision_start|><|image_pad|><|vision_end|>\n{s}", .{effective_prompt})
        else
            try allocator.dupe(u8, effective_prompt);
        try history.append(allocator, .{ .role = "user", .content = user_msg_content });
        last_turn_trace.clearRetainingCapacity();
        turn_screen_buf.clearRetainingCapacity();
        turn_compact_buf.clearRetainingCapacity();
        var turn_had_inline_details: bool = false;

        var repl_params_turn_reset = false;
        _ = &repl_params_turn_reset;
        g_repl_interrupted.store(false, .release);

        const max_tool_steps: usize = if (agent_mode) 12 else 1;
        var step_idx: usize = 0;
        var total_tool_calls: usize = 0;
        var readonly_calls: usize = 0;
        var retry_used: usize = 0;
        var boost_repeat_penalty = false;

        // Watch for live `Ctrl-O` (toggle execution details mid-turn) via background 20ms poll thread!
        var key_watcher = LiveKeyWatcher{};
        key_watcher.start(show_details);
        defer {
            show_details = key_watcher.desiredDetails();
            key_watcher.deinit();
        }

        while (step_idx < max_tool_steps) : (step_idx += 1) {
            const tools_slice: []const []const u8 = if (agent_mode) &agent.AGENT_TOOLS_JSON else &.{};
            var prompt_str: []u8 = &.{};
            var prompt_ids: []u32 = &.{};

            // Fast incremental token append: reuse exact `session.fed_tokens` prefix and ONLY tokenize new user/tool turns!
            // Eliminates random `cached 0` resets caused by BPE boundary re-merging, trailing newlines, or XML tool_call reformatting!
            const can_incremental = (synced_hist_len > 0) and
                (synced_hist_len <= history.items.len) and
                (session.fed_tokens.items.len > 0);
            const pre_fed_len = session.fed_tokens.items.len;
            if (can_incremental) {
                var dbuf: std.ArrayList(u8) = .empty;
                defer dbuf.deinit(allocator);
                if (need_close_assistant) {
                    if (interrupt_close_prefix.len > 0) {
                        try dbuf.appendSlice(allocator, interrupt_close_prefix);
                    }
                    try dbuf.appendSlice(allocator, "<|im_end|>\n");
                }
                for (history.items[synced_hist_len..]) |msg| {
                    const eff_role = if (std.mem.eql(u8, msg.role, "developer")) "system" else msg.role;
                    try dbuf.appendSlice(allocator, "<|im_start|>");
                    try dbuf.appendSlice(allocator, eff_role);
                    try dbuf.append(allocator, '\n');
                    try dbuf.appendSlice(allocator, msg.content);
                    if (std.mem.eql(u8, eff_role, "tool")) {
                        try dbuf.appendSlice(allocator, "\n<|im_end|>\n");
                    } else {
                        try dbuf.appendSlice(allocator, "<|im_end|>\n");
                    }
                }
                try dbuf.appendSlice(allocator, "<|im_start|>assistant\n<think>");
                if (effort == .off) {
                    try dbuf.appendSlice(allocator, "</think>\n");
                }
                const delta_ids = try session.tok.encode(allocator, dbuf.items);
                defer allocator.free(delta_ids);
                const combined = try allocator.alloc(u32, session.fed_tokens.items.len + delta_ids.len);
                @memcpy(combined[0..session.fed_tokens.items.len], session.fed_tokens.items);
                @memcpy(combined[session.fed_tokens.items.len..], delta_ids);
                prompt_ids = combined;
            } else {
                prompt_str = try formatChatPromptWithEffort(allocator, history.items, tools_slice, effort);
                prompt_ids = try session.tok.encode(allocator, prompt_str);
            }

            // Hysteresis auto-compaction: trigger at 82% of max_ctx, compact down to <=55% so we don't thrash every turn!
            const high_water: usize = (session.max_ctx * 82) / 100;
            const low_target: usize = (session.max_ctx * 55) / 100;
            if (prompt_ids.len >= high_water) {
                synced_hist_len = 0;
                need_close_assistant = false;
                interrupt_close_prefix = "";
                const before_toks = prompt_ids.len;
                // Stage 1: shrink old verbose tool outputs + large already-written `write_file` args
                _ = try compactHistoryStage(allocator, &history, false);
                if (prompt_str.len > 0) allocator.free(prompt_str);
                allocator.free(prompt_ids);
                prompt_str = try formatChatPromptWithEffort(allocator, history.items, tools_slice, effort);
                prompt_ids = try session.tok.encode(allocator, prompt_str);

                // Stage 2: drop oldest non-system turns until comfortable (<= low_target = 55% of max_ctx!)
                var drops: usize = 0;
                while (prompt_ids.len > low_target and drops < 16) : (drops += 1) {
                    const freed = try compactHistoryStage(allocator, &history, true);
                    if (freed == 0) break;
                    allocator.free(prompt_str);
                    allocator.free(prompt_ids);
                    prompt_str = try formatChatPromptWithEffort(allocator, history.items, tools_slice, effort);
                    prompt_ids = try session.tok.encode(allocator, prompt_str);
                }
                if (prompt_ids.len < before_toks) {
                    std.debug.print("\n{s}[airmind-agent] Context auto-compacted: {d} -> {d}/{d} tok{s}\n", .{
                        th.dim, before_toks, prompt_ids.len, session.max_ctx, th.reset,
                    });
                }
            }
            defer if (prompt_str.len > 0) allocator.free(prompt_str);
            defer allocator.free(prompt_ids);

            if (prompt_ids.len + 32 >= session.max_ctx) {
                try out.print("[context full ({d}/{d}) even after compaction, use /clear to reset]\n", .{ prompt_ids.len, session.max_ctx });
                try out.flush();
                if (step_idx == 0) {
                    freeChatMessage(allocator, history.pop().?);
                }
                break;
            }

            // Expand single `<|image_pad|>` token into `N_img` tokens and bind VisionEncoder embeddings for step 0!
            var active_img_emb: if (builtin.os.tag == .macos) ?vision.VisionEmbedding else ?void = null;
            defer if (builtin.os.tag == .macos) {
                if (session.gpu_eng) |*gpu| gpu.clearEmbeddingOverride();
                if (active_img_emb) |*im| im.deinit(allocator);
            };
            if (builtin.os.tag == .macos and step_idx == 0) {
                if (pending_img) |emb| {
                    pending_img = null;
                    active_img_emb = emb;
                    const pad_toks = try session.tok.encode(allocator, "<|image_pad|>");
                    defer allocator.free(pad_toks);
                    const img_pad_id: u32 = if (pad_toks.len == 1) pad_toks[0] else 248056;
                    if (std.mem.lastIndexOfScalar(u32, prompt_ids, img_pad_id)) |img_pos| {
                        const extra = emb.n_tokens - 1;
                        const expanded = try allocator.alloc(u32, prompt_ids.len + extra);
                        @memcpy(expanded[0..img_pos], prompt_ids[0..img_pos]);
                        @memset(expanded[img_pos .. img_pos + emb.n_tokens], img_pad_id);
                        @memcpy(expanded[img_pos + emb.n_tokens ..], prompt_ids[img_pos + 1 ..]);
                        allocator.free(prompt_ids);
                        prompt_ids = expanded;
                        if (session.gpu_eng) |*gpu| {
                            gpu.setEmbeddingOverride(img_pos, emb.n_tokens, emb.data);
                        }
                    }
                }
            }

            var raw_reply: std.ArrayList(u8) = .empty;
            defer raw_reply.deinit(allocator);
            var streamed_len: usize = 0;
            var printed_visible: bool = false;
            var in_think: bool = (effort != .off);
            var think_chunks: usize = 0;
            var in_tool_call: bool = false;
            var tc_start_pos: usize = 0;
            var tc_chunks: usize = 0;
            var tc_spinner_shown: bool = false;
            var t_tc_start = Io.Clock.awake.now(io);

            var repl_params = base_params;
            repl_params.show_progress = true;
            repl_params.check_interrupt = true;
            if (effort == .low and repl_params.think_budget == 0) {
                repl_params.think_budget = 384;
            } else if (effort == .off) {
                repl_params.think_budget = 0;
            }
            if (boost_repeat_penalty) {
                repl_params.repeat_penalty = @max(repl_params.repeat_penalty, @as(f32, 1.12));
            }

            const ReplCb = struct {
                out: *Io.Writer,
                io: Io,
                raw_reply: *std.ArrayList(u8),
                allocator: Allocator,
                has_tools: bool,
                show_details: *bool,
                key_watcher: *LiveKeyWatcher,
                think_header_printed: *bool,
                think_streamed: *usize,
                think_vis_start: *usize,
                think_screen_mark: *usize,
                tool_expanded_rows: *usize,
                tool_screen_mark: *usize,
                turn_screen_buf: *std.ArrayList(u8),
                turn_compact_buf: *std.ArrayList(u8),
                turn_had_inline_details: *bool,
                streamed_len: *usize,
                printed_visible: *bool,
                in_think: *bool,
                think_chunks: *usize,
                in_tool_call: *bool,
                tc_start_pos: *usize,
                tc_chunks: *usize,
                tc_spinner_shown: *bool,
                t_start: *Io.Timestamp,

                fn renderThinkSpinner(ctx: @This()) void {
                    const frames = [_][]const u8{ "⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏" };
                    const frame = frames[ctx.think_chunks.* % frames.len];
                    const elapsed_s = @as(f64, @floatFromInt(ctx.t_start.*.durationTo(Io.Clock.awake.now(ctx.io)).nanoseconds)) / 1e9;
                    std.debug.print("\r\x1b[2m{s} Thinking ({d} tok, {d:.1}s, Ctrl-O for details)...\x1b[0m\x1b[K", .{
                        frame, ctx.think_chunks.*, elapsed_s,
                    });
                    ctx.tc_spinner_shown.* = true;
                }

                fn renderToolSpinner(ctx: @This()) void {
                    const frames = [_][]const u8{ "⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏" };
                    const frame = frames[ctx.tc_chunks.* % frames.len];
                    const tc_slice = ctx.raw_reply.items[ctx.tc_start_pos.*..];
                    var fn_name: []const u8 = "tool";
                    if (std.mem.indexOf(u8, tc_slice, "<function=")) |fs| {
                        const ns = fs + "<function=".len;
                        if (std.mem.indexOfScalar(u8, tc_slice[ns..], '>')) |ne| {
                            if (ne > 0 and ne <= 32) fn_name = tc_slice[ns .. ns + ne];
                        }
                    }
                    const n_lines = std.mem.count(u8, tc_slice, "\n");
                    const elapsed_s = @as(f64, @floatFromInt(ctx.t_start.*.durationTo(Io.Clock.awake.now(ctx.io)).nanoseconds)) / 1e9;
                    std.debug.print("\r\x1b[2m{s} Preparing {s} ({d} bytes, {d} lines, {d:.1}s, Ctrl-O for details)...\x1b[0m\x1b[K", .{
                        frame, fn_name, tc_slice.len, n_lines, elapsed_s,
                    });
                    ctx.tc_spinner_shown.* = true;
                }

                fn handleLiveToggle(ctx: @This()) !void {
                    const desired = ctx.key_watcher.desiredDetails();
                    if (desired == ctx.show_details.*) return;
                    ctx.show_details.* = desired;
                    if (ctx.tc_spinner_shown.*) {
                        std.debug.print("\r\x1b[K", .{});
                        ctx.tc_spinner_shown.* = false;
                    }
                    const ts = getTerminalSize();
                    const is_tty_out = (builtin.os.tag != .windows and std.c.isatty(1) != 0);
                    if (ctx.show_details.*) {
                        if (ctx.in_think.*) {
                            // Immediately flush all accumulated thinking from start and stream the rest live!
                            if (!ctx.think_header_printed.*) {
                                ctx.think_screen_mark.* = ctx.turn_screen_buf.items.len;
                                try ctx.out.writeAll("\x1b[2m[thinking] ");
                                try ctx.turn_screen_buf.appendSlice(ctx.allocator, "\x1b[2m[thinking] ");
                                ctx.think_header_printed.* = true;
                                ctx.turn_had_inline_details.* = true;
                                ctx.think_streamed.* = 0;
                                ctx.think_vis_start.* = 0;
                            }
                            const hold_t: usize = "</think>".len;
                            if (ctx.raw_reply.items.len > ctx.think_streamed.* + hold_t) {
                                const safe_t = validUtf8PrefixLen(ctx.raw_reply.items[ctx.think_streamed.* .. ctx.raw_reply.items.len - hold_t]);
                                if (safe_t > 0) {
                                    const s = ctx.raw_reply.items[ctx.think_streamed.* .. ctx.think_streamed.* + safe_t];
                                    try ctx.out.writeAll(s);
                                    try ctx.turn_screen_buf.appendSlice(ctx.allocator, s);
                                    ctx.think_streamed.* += safe_t;
                                }
                            }
                            try ctx.out.flush();
                        } else if (ctx.in_tool_call.*) {
                            ctx.tool_screen_mark.* = ctx.turn_screen_buf.items.len;
                            const tc_slice = ctx.raw_reply.items[ctx.tc_start_pos.*..];
                            var tw: Io.Writer.Allocating = .init(ctx.allocator);
                            defer tw.deinit();
                            try tw.writer.print("\x1b[2m[details expanded — preparing tool]\n{s}\x1b[0m\n", .{tc_slice});
                            try ctx.out.writeAll(tw.written());
                            try ctx.turn_screen_buf.appendSlice(ctx.allocator, tw.written());
                            ctx.turn_had_inline_details.* = true;
                            try ctx.out.flush();
                            const vr = calcVisualPos(0, tw.written(), ts.cols).row;
                            ctx.tool_expanded_rows.* = if (is_tty_out and vr + 2 < ts.rows) vr else 0;
                        } else {
                            std.debug.print("\x1b[38;5;81m[details: expanded]\x1b[0m\n", .{});
                            try ctx.turn_screen_buf.appendSlice(ctx.allocator, "[details: expanded]\n");
                        }
                    } else {
                        if (ctx.in_think.* and ctx.think_header_printed.*) {
                            // In-place collapse: erase the streamed `[thinking] ...` block (clamped to viewport height)
                            const printed = ctx.raw_reply.items[ctx.think_vis_start.*..ctx.think_streamed.*];
                            const vp = calcVisualPos("[thinking] ".len, printed, ts.cols);
                            if (is_tty_out) {
                                const up = @min(vp.row, if (ts.rows > 2) ts.rows - 2 else 0);
                                try ctx.out.writeAll("\x1b[0m");
                                if (up > 0) try ctx.out.print("\x1b[{d}A", .{up});
                                try ctx.out.writeAll("\r\x1b[J");
                                ctx.turn_screen_buf.shrinkRetainingCapacity(ctx.think_screen_mark.*);
                            } else {
                                try ctx.out.writeAll("\x1b[0m\n\x1b[38;5;81m[details: collapsed]\x1b[0m\n");
                                try ctx.turn_screen_buf.appendSlice(ctx.allocator, "\n[details: collapsed]\n");
                            }
                            try ctx.out.flush();
                            ctx.think_header_printed.* = false;
                            ctx.renderThinkSpinner();
                        } else if (ctx.in_tool_call.*) {
                            if (ctx.tool_expanded_rows.* > 0 and is_tty_out) {
                                try ctx.out.print("\x1b[{d}A\r\x1b[J", .{ctx.tool_expanded_rows.*});
                                ctx.tool_expanded_rows.* = 0;
                                ctx.turn_screen_buf.shrinkRetainingCapacity(ctx.tool_screen_mark.*);
                            } else {
                                try ctx.out.writeAll("\x1b[38;5;81m[details: collapsed]\x1b[0m\n");
                                try ctx.turn_screen_buf.appendSlice(ctx.allocator, "[details: collapsed]\n");
                            }
                            try ctx.out.flush();
                            ctx.renderToolSpinner();
                        } else {
                            std.debug.print("\x1b[38;5;81m[details: collapsed]\x1b[0m\n", .{});
                            try ctx.turn_screen_buf.appendSlice(ctx.allocator, "[details: collapsed]\n");
                        }
                    }
                }

                fn onChunk(ctx: @This(), chunk: []const u8) !void {
                    if (!ctx.key_watcher.in_stream_flag.load(.acquire)) {
                        ctx.key_watcher.setStreaming(true);
                    }
                    try ctx.raw_reply.appendSlice(ctx.allocator, chunk);
                    try ctx.handleLiveToggle();
                    if (ctx.in_think.*) {
                        ctx.think_chunks.* += 1;
                        if (ctx.think_chunks.* == 1) {
                            ctx.t_start.* = Io.Clock.awake.now(ctx.io);
                        }
                        const full_t = ctx.raw_reply.items;
                        if (std.mem.indexOf(u8, full_t, "</think>")) |end_idx| {
                            if (ctx.show_details.*) {
                                if (!ctx.think_header_printed.* and end_idx > 0) {
                                    ctx.think_screen_mark.* = ctx.turn_screen_buf.items.len;
                                    try ctx.out.writeAll("\x1b[2m[thinking] ");
                                    try ctx.turn_screen_buf.appendSlice(ctx.allocator, "\x1b[2m[thinking] ");
                                    ctx.think_header_printed.* = true;
                                    ctx.turn_had_inline_details.* = true;
                                }
                                if (end_idx > ctx.think_streamed.*) {
                                    const s = full_t[ctx.think_streamed.*..end_idx];
                                    try ctx.out.writeAll(s);
                                    try ctx.turn_screen_buf.appendSlice(ctx.allocator, s);
                                    ctx.think_streamed.* = end_idx;
                                }
                                if (ctx.think_header_printed.*) {
                                    try ctx.out.writeAll("\x1b[0m\n");
                                    try ctx.turn_screen_buf.appendSlice(ctx.allocator, "\x1b[0m\n");
                                    try ctx.out.flush();
                                }
                            } else if (ctx.tc_spinner_shown.*) {
                                std.debug.print("\r\x1b[K", .{});
                                ctx.tc_spinner_shown.* = false;
                            }
                            ctx.in_think.* = false;
                            var after = end_idx + "</think>".len;
                            while (after < full_t.len and (full_t[after] == '\r' or full_t[after] == '\n')) : (after += 1) {}
                            ctx.streamed_len.* = after;
                        } else {
                            if (ctx.show_details.*) {
                                if (!ctx.think_header_printed.*) {
                                    ctx.think_screen_mark.* = ctx.turn_screen_buf.items.len;
                                    try ctx.out.writeAll("\x1b[2m[thinking] ");
                                    try ctx.turn_screen_buf.appendSlice(ctx.allocator, "\x1b[2m[thinking] ");
                                    ctx.think_header_printed.* = true;
                                    ctx.turn_had_inline_details.* = true;
                                }
                                // Hold back up to 8 bytes so a split `</think>` tag isn't printed raw
                                const hold_t: usize = "</think>".len;
                                if (full_t.len > ctx.think_streamed.* + hold_t) {
                                    const safe_t = validUtf8PrefixLen(full_t[ctx.think_streamed.* .. full_t.len - hold_t]);
                                    if (safe_t > 0) {
                                        const s = full_t[ctx.think_streamed.* .. ctx.think_streamed.* + safe_t];
                                        try ctx.out.writeAll(s);
                                        try ctx.turn_screen_buf.appendSlice(ctx.allocator, s);
                                        try ctx.out.flush();
                                        ctx.think_streamed.* += safe_t;
                                    }
                                }
                            } else if (ctx.think_chunks.* == 1 or (ctx.think_chunks.* % 3 == 0)) {
                                ctx.renderThinkSpinner();
                            }
                            return;
                        }
                    }
                    if (!ctx.in_tool_call.* and ctx.tc_spinner_shown.*) {
                        std.debug.print("\r\x1b[K", .{});
                        ctx.tc_spinner_shown.* = false;
                    }
                    if (!ctx.has_tools) {
                        const tail_p = ctx.raw_reply.items[ctx.streamed_len.*..];
                        if (tail_p.len > 0) {
                            try ctx.out.writeAll(tail_p);
                            try ctx.turn_screen_buf.appendSlice(ctx.allocator, tail_p);
                            try ctx.turn_compact_buf.appendSlice(ctx.allocator, tail_p);
                            try ctx.out.flush();
                            ctx.streamed_len.* = ctx.raw_reply.items.len;
                            ctx.printed_visible.* = true;
                        }
                        return;
                    }
                    if (ctx.in_tool_call.*) {
                        ctx.tc_chunks.* += 1;
                        if (ctx.tc_chunks.* == 1 or (ctx.tc_chunks.* % 3 == 0)) {
                            ctx.renderToolSpinner();
                        }
                        return;
                    }
                    const full = ctx.raw_reply.items;
                    const tail = full[ctx.streamed_len.*..];
                    if (findRealToolCallTag(full, ctx.streamed_len.*)) |tc_abs| {
                        const tc_rel = tc_abs - ctx.streamed_len.*;
                        if (tc_rel > 0) {
                            try ctx.out.writeAll(tail[0..tc_rel]);
                            try ctx.turn_screen_buf.appendSlice(ctx.allocator, tail[0..tc_rel]);
                            try ctx.turn_compact_buf.appendSlice(ctx.allocator, tail[0..tc_rel]);
                            try ctx.out.flush();
                            ctx.streamed_len.* += tc_rel;
                            ctx.printed_visible.* = true;
                        }
                        if (ctx.printed_visible.* and ctx.streamed_len.* > 0 and ctx.raw_reply.items[ctx.streamed_len.* - 1] != '\n') {
                            try ctx.out.writeAll("\n");
                            try ctx.turn_screen_buf.appendSlice(ctx.allocator, "\n");
                            try ctx.turn_compact_buf.appendSlice(ctx.allocator, "\n");
                            try ctx.out.flush();
                        }
                        ctx.in_tool_call.* = true;
                        ctx.tc_start_pos.* = ctx.streamed_len.*;
                        ctx.tc_chunks.* = 1;
                        ctx.t_start.* = Io.Clock.awake.now(ctx.io);
                        ctx.renderToolSpinner();
                        return;
                    }
                    const hold: usize = "<tool_call>".len + 2;
                    if (tail.len > hold) {
                        const safe = validUtf8PrefixLen(tail[0 .. tail.len - hold]);
                        if (safe > 0) {
                            try ctx.out.writeAll(tail[0..safe]);
                            try ctx.turn_screen_buf.appendSlice(ctx.allocator, tail[0..safe]);
                            try ctx.turn_compact_buf.appendSlice(ctx.allocator, tail[0..safe]);
                            try ctx.out.flush();
                            ctx.streamed_len.* += safe;
                            ctx.printed_visible.* = true;
                        }
                    }
                }
            };

            var think_header_printed: bool = false;
            var think_streamed: usize = 0;
            var think_vis_start: usize = 0;
            var think_screen_mark: usize = 0;
            var tool_expanded_rows: usize = 0;
            var tool_screen_mark: usize = 0;
            show_details = key_watcher.desiredDetails();
            // Instant feedback right after Enter so short-prefill PLE lookups never look unresponsive!
            if (step_idx == 0 and !show_details) {
                std.debug.print("\r\x1b[2m⠋ {s}...\x1b[0m\x1b[K", .{if (effort != .off) "Thinking" else "Working"});
                tc_spinner_shown = true;
            }
            // Keep in_stream_flag=false during prefill so background thread gives <=20ms feedback!
            key_watcher.setStreaming(false);
            const st = try session.generate(io, prompt_ids, repl_params, ReplCb{
                .out = out,
                .io = io,
                .raw_reply = &raw_reply,
                .allocator = allocator,
                .has_tools = agent_mode,
                .show_details = &show_details,
                .key_watcher = &key_watcher,
                .think_header_printed = &think_header_printed,
                .think_streamed = &think_streamed,
                .think_vis_start = &think_vis_start,
                .think_screen_mark = &think_screen_mark,
                .tool_expanded_rows = &tool_expanded_rows,
                .tool_screen_mark = &tool_screen_mark,
                .turn_screen_buf = &turn_screen_buf,
                .turn_compact_buf = &turn_compact_buf,
                .turn_had_inline_details = &turn_had_inline_details,
                .streamed_len = &streamed_len,
                .printed_visible = &printed_visible,
                .in_think = &in_think,
                .think_chunks = &think_chunks,
                .in_tool_call = &in_tool_call,
                .tc_start_pos = &tc_start_pos,
                .tc_chunks = &tc_chunks,
                .tc_spinner_shown = &tc_spinner_shown,
                .t_start = &t_tc_start,
            }, ReplCb.onChunk);
            key_watcher.setStreaming(false);
            show_details = key_watcher.desiredDetails();
            if (tc_spinner_shown) {
                std.debug.print("\r\x1b[K", .{});
            }
            if (show_details and think_header_printed and in_think) {
                try out.writeAll("\x1b[0m\n");
                try out.flush();
            }
            // Capture thinking trace for Ctrl-O instant expand/collapse!
            if (std.mem.indexOf(u8, raw_reply.items, "</think>")) |th_end| {
                const th_txt = std.mem.trim(u8, raw_reply.items[0..th_end], " \t\r\n");
                if (th_txt.len > 0) {
                    const cap = @min(th_txt.len, 1500);
                    const safe_c = validUtf8PrefixLen(th_txt[0..cap]);
                    try last_turn_trace.appendSlice(allocator, "\x1b[2m[thinking]\n");
                    try last_turn_trace.appendSlice(allocator, th_txt[0..safe_c]);
                    if (safe_c < th_txt.len) try last_turn_trace.appendSlice(allocator, " ...");
                    try last_turn_trace.appendSlice(allocator, "\x1b[0m\n");
                }
            }
            last_stats = st;

            if (std.mem.eql(u8, st.finish_reason, "interrupted") or isReplInterrupted()) {
                g_repl_interrupted.store(false, .release);
                if (!in_tool_call and streamed_len < raw_reply.items.len) {
                    try out.writeAll(raw_reply.items[streamed_len..]);
                }
                const prefill_finished = (session.fed_tokens.items.len >= prompt_ids.len);
                if (!prefill_finished and session.fed_tokens.items.len == pre_fed_len) {
                    // Interrupted before a single new token entered the GPU: drop unsubmitted user msg & keep 100% cache intact!
                    if (step_idx == 0 and history.items.len > 1) {
                        freeChatMessage(allocator, history.pop().?);
                    }
                } else {
                    const partial_vis = if (in_tool_call)
                        std.mem.trim(u8, raw_reply.items[0..@min(tc_start_pos, raw_reply.items.len)], " \t\r\n")
                    else
                        std.mem.trim(u8, raw_reply.items, " \t\r\n");
                    const saved_reply = if (partial_vis.len > 0)
                        try std.fmt.allocPrint(allocator, "{s}\n[interrupted by user]", .{partial_vis})
                    else
                        try allocator.dupe(u8, "[interrupted by user]");
                    try history.append(allocator, .{ .role = "assistant", .content = saved_reply });

                    // Preserve 100% of GPU KV+GDN cache across Ctrl-C!
                    // Next turn appends a clean closing suffix onto `session.fed_tokens` instead of wiping & re-prefilling history!
                    if (prefill_finished) {
                        synced_hist_len = history.items.len;
                        need_close_assistant = true;
                        interrupt_close_prefix = if (in_think)
                            "</think>\n[interrupted by user]"
                        else if (in_tool_call)
                            "</function>\n</tool_call>\n[interrupted by user]"
                        else
                            "\n[interrupted by user]";
                    } else {
                        // Mid-prefill interrupt after >=1 chunk: close partial user turn cleanly so prior cache stays valid!
                        synced_hist_len = history.items.len;
                        need_close_assistant = true;
                        interrupt_close_prefix = "\n[interrupted by user]<|im_end|>\n<|im_start|>assistant\n<think></think>\nInterrupted.";
                    }
                }
                try out.print("\n{s}[interrupted — back to prompt]{s}\n", .{ th.gold_b, th.reset });
                try out.flush();
                break;
            }
            // Normal non-interrupted completion clears any prior interrupt closing prefix
            interrupt_close_prefix = "";

            if (!agent_mode) {
                try history.append(allocator, .{ .role = "assistant", .content = try allocator.dupe(u8, raw_reply.items) });
                if (std.mem.eql(u8, st.finish_reason, "stop")) {
                    synced_hist_len = history.items.len;
                    need_close_assistant = true;
                } else {
                    synced_hist_len = 0;
                    need_close_assistant = false;
                }
                const pre_tps = if (st.prefill_ms > 0) @as(f64, @floatFromInt(st.prefill_tokens)) / (st.prefill_ms / 1000.0) else 0.0;
                const dec_tps = if (st.decode_ms > 0) @as(f64, @floatFromInt(st.completion_tokens)) / (st.decode_ms / 1000.0) else 0.0;
                const stats_line = try std.fmt.allocPrint(allocator, "\n{s}[cached {d} | prefill {d} tok @ {d:.1} tok/s | decode {d} tok @ {d:.1} tok/s | ctx {d}/{d}]{s}\n", .{
                    th.dim, st.cached_tokens, st.prefill_tokens, pre_tps, st.completion_tokens, dec_tps, session.currentPos(), session.max_ctx, th.reset,
                });
                defer allocator.free(stats_line);
                try out.writeAll(stats_line);
                try turn_screen_buf.appendSlice(allocator, stats_line);
                try turn_compact_buf.appendSlice(allocator, stats_line);
                if (turn_had_inline_details) {
                    last_turn_inline_rows = calcVisualPos(0, turn_screen_buf.items, getTerminalSize().cols).row;
                }
                try out.flush();
                break;
            }

            // Only parse tool calls AFTER `</think>` so any example `<tool_call>` mentioned inside
            // thinking scratchpad (especially if closed mid-thought by `think_budget`) is never executed!
            const split_repl = splitThinkReply(raw_reply.items, effort != .off);
            var parsed_reply = try parseQwen4ToolCalls(allocator, split_repl.visible);
            defer parsed_reply.deinit(allocator);

            if (parsed_reply.tool_calls.len == 0) {
                const hit_repeat = std.mem.eql(u8, st.finish_reason, "repeat_loop");
                if ((parsed_reply.truncated_tool_call or hit_repeat) and retry_used < 1 and step_idx + 1 < max_tool_steps) {
                    retry_used += 1;
                    if (hit_repeat) {
                        boost_repeat_penalty = true;
                        try out.print("\n{s}[retry] detected repetition loop at {d} tokens; retrying once (repeat_penalty=1.12)...{s}\n", .{
                            th.gold_b, st.completion_tokens, th.reset,
                        });
                    } else {
                        try out.print("\n{s}[retry] tool_call truncated at {d}/{d} tokens (max_tokens); retrying once cleanly...{s}\n", .{
                            th.gold_b, st.completion_tokens, repl_params.max_tokens, th.reset,
                        });
                    }
                    try out.flush();
                    try history.append(allocator, .{
                        .role = "assistant",
                        .content = try allocator.dupe(u8, if (hit_repeat)
                            "(previous attempt got stuck in a repetition loop and was cancelled)"
                        else
                            "(previous tool_call was truncated by the single-turn token limit before closing)"),
                    });
                    try history.append(allocator, .{
                        .role = "user",
                        .content = try allocator.dupe(u8, if (hit_repeat)
                            "Your previous response got stuck repeating itself. Please answer my previous request directly and concisely in the same language, without repetitive lists or patterns."
                        else
                            "Your previous tool_call hit the single-turn output token limit before closing </tool_call>. Please write a complete, self-contained version that fits cleanly within one tool call (or split into smaller files)."),
                    });
                    synced_hist_len = 0;
                    need_close_assistant = false;
                    interrupt_close_prefix = "";
                    continue;
                }
                if (in_tool_call and (std.mem.eql(u8, st.finish_reason, "length") or hit_repeat)) {
                    try out.print("\n{s}[warning] tool_call stopped ({s}); try default mode or split the file into smaller steps.{s}\n", .{
                        th.red_b, st.finish_reason, th.reset,
                    });
                } else if (!in_tool_call and streamed_len < raw_reply.items.len) {
                    const rem = raw_reply.items[streamed_len..];
                    const clean_rem = if (in_think) std.mem.trim(u8, rem, " \t\r\n") else rem;
                    if (clean_rem.len > 0) {
                        try out.writeAll(clean_rem);
                        try turn_screen_buf.appendSlice(allocator, clean_rem);
                        try turn_compact_buf.appendSlice(allocator, clean_rem);
                    }
                }
                try history.append(allocator, .{ .role = "assistant", .content = try allocator.dupe(u8, raw_reply.items) });
                if (std.mem.eql(u8, st.finish_reason, "stop")) {
                    synced_hist_len = history.items.len;
                    need_close_assistant = true;
                } else {
                    synced_hist_len = 0;
                    need_close_assistant = false;
                }
                const pre_tps = if (st.prefill_ms > 0) @as(f64, @floatFromInt(st.prefill_tokens)) / (st.prefill_ms / 1000.0) else 0.0;
                const dec_tps = if (st.decode_ms > 0) @as(f64, @floatFromInt(st.completion_tokens)) / (st.decode_ms / 1000.0) else 0.0;
                var st_aw: Io.Writer.Allocating = .init(allocator);
                defer st_aw.deinit();
                try st_aw.writer.print("\n{s}[cached {d} | prefill {d} tok @ {d:.1} tok/s | decode {d} tok @ {d:.1} tok/s", .{
                    th.dim, st.cached_tokens, st.prefill_tokens, pre_tps, st.completion_tokens, dec_tps,
                });
                if (st.spec_accepted > 0) {
                    try st_aw.writer.print(" {s}(+{d} spec){s}", .{ th.cyan, st.spec_accepted, th.dim });
                }
                try st_aw.writer.print(" | tools {d} | ctx {d}/{d}]{s}\n", .{
                    total_tool_calls, session.currentPos(), session.max_ctx, th.reset,
                });
                try out.writeAll(st_aw.written());
                try turn_screen_buf.appendSlice(allocator, st_aw.written());
                try turn_compact_buf.appendSlice(allocator, st_aw.written());
                if (turn_had_inline_details) {
                    last_turn_inline_rows = calcVisualPos(0, turn_screen_buf.items, getTerminalSize().cols).row;
                }
                try out.flush();
                break;
            }

            // Record assistant message with structured tool_calls (matches exact Qwen4 template for 100% prefix cache hit!)
            var tc_msgs = try allocator.alloc(ToolCallMsg, parsed_reply.tool_calls.len);
            errdefer allocator.free(tc_msgs);
            for (parsed_reply.tool_calls, 0..) |tc, ti| {
                tc_msgs[ti] = .{
                    .name = try allocator.dupe(u8, tc.name),
                    .arguments_json = try allocator.dupe(u8, tc.arguments_json),
                };
            }
            try history.append(allocator, .{
                .role = "assistant",
                .content = try allocator.dupe(u8, std.mem.trimEnd(u8, parsed_reply.visible_text, " \t\r\n")),
                .tool_calls = tc_msgs,
            });
            if (std.mem.eql(u8, st.finish_reason, "stop")) {
                synced_hist_len = history.items.len;
                need_close_assistant = true;
            } else {
                synced_hist_len = 0;
                need_close_assistant = false;
            }

            if (printed_visible) {
                try out.writeAll("\n");
                try turn_screen_buf.appendSlice(allocator, "\n");
                try turn_compact_buf.appendSlice(allocator, "\n");
            }

            // Execute each tool call and append `role: "tool"` result
            var interrupted_in_tools = false;
            for (parsed_reply.tool_calls, 0..) |tc, tc_i| {
                if (isReplInterrupted()) {
                    interrupted_in_tools = true;
                    break;
                }
                total_tool_calls += 1;
                if (!agent.isMutatingTool(tc.name)) readonly_calls += 1;
                const preview = try agent.formatToolPreview(allocator, tc.name, tc.arguments_json);
                defer allocator.free(preview);

                var approved = true;
                if (agent.isMutatingTool(tc.name) and !yolo_mode) {
                    key_watcher.pause();
                    defer key_watcher.resumeWatch();
                    const app_hdr = try std.fmt.allocPrint(allocator, "{s}[approve]{s} {s}\n  {s}Allow? [y]es / [n]o / [a]lways:{s} ", .{ th.gold_b, th.reset, preview, th.cyan, th.reset });
                    defer allocator.free(app_hdr);
                    try out.writeAll(app_hdr);
                    try out.flush();
                    var ans_buf: std.ArrayList(u8) = .empty;
                    defer ans_buf.deinit(allocator);
                    const eof_ans = try readLineRaw(allocator, stdin, &ans_buf);
                    const ans = std.mem.trim(u8, ans_buf.items, " \t\r\n");
                    try turn_screen_buf.appendSlice(allocator, app_hdr);
                    try turn_screen_buf.appendSlice(allocator, ans);
                    try turn_screen_buf.appendSlice(allocator, "\n");
                    try turn_compact_buf.appendSlice(allocator, app_hdr);
                    try turn_compact_buf.appendSlice(allocator, ans);
                    try turn_compact_buf.appendSlice(allocator, "\n");
                    if (!eof_ans and ans.len > 0 and (ans[0] == 'a' or ans[0] == 'A')) {
                        yolo_mode = true;
                        approved = true;
                    } else if (!eof_ans and ans.len > 0 and (ans[0] == 'y' or ans[0] == 'Y')) {
                        approved = true;
                    } else {
                        approved = false;
                    }
                } else {
                    const tool_hdr = try std.fmt.allocPrint(allocator, "{s}[tool]{s} {s}\n", .{ th.gold_b, th.reset, preview });
                    defer allocator.free(tool_hdr);
                    try out.writeAll(tool_hdr);
                    try turn_screen_buf.appendSlice(allocator, tool_hdr);
                    try turn_compact_buf.appendSlice(allocator, tool_hdr);
                    try out.flush();
                }

                if (!approved) {
                    const dec_ln = try std.fmt.allocPrint(allocator, "  {s}-> declined by user{s}\n", .{ th.red_b, th.reset });
                    defer allocator.free(dec_ln);
                    try out.writeAll(dec_ln);
                    try turn_screen_buf.appendSlice(allocator, dec_ln);
                    try turn_compact_buf.appendSlice(allocator, dec_ln);
                    try out.flush();
                    try history.append(allocator, .{
                        .role = "tool",
                        .content = try allocator.dupe(u8, "Error: tool execution declined by user."),
                    });
                } else {
                    var res = try agent.executeTool(allocator, io, tc.name, tc.arguments_json);
                    defer res.deinit(allocator);
                    // Sync any live Ctrl-O toggle that fired while the tool was running!
                    show_details = key_watcher.desiredDetails();
                    const res_ln = try std.fmt.allocPrint(allocator, "  {s}-> {s}:{s} {s}{s}{s}\n", .{
                        if (res.ok) th.green_b else th.red_b,
                        if (res.ok) "ok" else "err",
                        th.reset,
                        th.dim,
                        res.summary,
                        th.reset,
                    });
                    defer allocator.free(res_ln);
                    try out.writeAll(res_ln);
                    try turn_screen_buf.appendSlice(allocator, res_ln);
                    try turn_compact_buf.appendSlice(allocator, res_ln);
                    // Record full tool call + output into `last_turn_trace` for Ctrl-O toggle, and print inline if expanded!
                    {
                        const cap_args = validUtf8PrefixLen(tc.arguments_json[0..@min(tc.arguments_json.len, 600)]);
                        const cap_out = validUtf8PrefixLen(res.output[0..@min(res.output.len, 1800)]);
                        const trace_entry = try std.fmt.allocPrint(allocator, "{s}[tool] {s}({s}{s}) -> {s}{s}\n{s}{s}{s}\n", .{
                            th.cyan,
                            tc.name,
                            tc.arguments_json[0..cap_args],
                            if (cap_args < tc.arguments_json.len) "..." else "",
                            res.summary,
                            th.reset,
                            th.dim,
                            res.output[0..cap_out],
                            if (cap_out < res.output.len) "\n... (truncated)\x1b[0m" else "\x1b[0m",
                        });
                        defer allocator.free(trace_entry);
                        try last_turn_trace.appendSlice(allocator, trace_entry);
                        if (show_details and res.output.len > 0) {
                            turn_had_inline_details = true;
                            const ts_box = getTerminalSize();
                            const max_box_lines: usize = @min(@as(usize, 18), if (ts_box.rows > 16) ts_box.rows / 2 else 8);
                            var box_aw: Io.Writer.Allocating = .init(allocator);
                            defer box_aw.deinit();
                            try box_aw.writer.print("{s}  ┌─ tool output ({s}) ─{s}\n", .{ th.dim, tc.name, th.reset });
                            var line_it = std.mem.splitScalar(u8, res.output[0..cap_out], '\n');
                            var shown_lines: usize = 0;
                            while (line_it.next()) |ln| {
                                if (shown_lines >= max_box_lines) {
                                    try box_aw.writer.print("{s}  │ ... (truncated; {d} bytes total){s}\n", .{ th.dim, res.output.len, th.reset });
                                    break;
                                }
                                try box_aw.writer.print("{s}  │ {s}{s}\n", .{ th.dim, ln, th.reset });
                                shown_lines += 1;
                            }
                            try box_aw.writer.print("{s}  └────────────────────{s}\n", .{ th.dim, th.reset });
                            try out.writeAll(box_aw.written());
                            try turn_screen_buf.appendSlice(allocator, box_aw.written());
                        }
                    }
                    if (res.display) |disp| {
                        try out.writeAll("\n");
                        try out.writeAll(disp);
                        try out.writeAll("\n");
                        try turn_screen_buf.appendSlice(allocator, "\n");
                        try turn_screen_buf.appendSlice(allocator, disp);
                        try turn_screen_buf.appendSlice(allocator, "\n");
                        try turn_compact_buf.appendSlice(allocator, "\n");
                        try turn_compact_buf.appendSlice(allocator, disp);
                        try turn_compact_buf.appendSlice(allocator, "\n");
                    }
                    try out.flush();
                    // Prevent runaway read loops (tighter on 12K 16GB Macs, roomier on 64K 48GB Macs)
                    const is_last_tc = (tc_i + 1 == parsed_reply.tool_calls.len);
                    const readonly_cap: usize = if (session.max_ctx >= 32768) 8 else 5;
                    const tool_content = if (is_last_tc and readonly_calls >= readonly_cap and !agent.isMutatingTool(tc.name))
                        try std.fmt.allocPrint(allocator, "{s}\n\n[Note: You have already read {d} items in this turn. Synthesize your answer directly now without calling read_file again unless strictly necessary.]", .{ res.output, readonly_calls })
                    else
                        try allocator.dupe(u8, res.output);
                    try history.append(allocator, .{
                        .role = "tool",
                        .content = tool_content,
                    });
                }
            }
            if (interrupted_in_tools or isReplInterrupted()) {
                g_repl_interrupted.store(false, .release);
                try out.print("\n{s}[interrupted — back to prompt]{s}\n", .{ th.gold_b, th.reset });
                try out.flush();
                break;
            }
        }
    }
}

// ============================================================================
// Resident OpenAI-Compatible HTTP/1.1 Server (`airmind serve`)
// ============================================================================

const HttpRequest = struct {
    method: []const u8,
    path: []const u8,
    body: []const u8,
    raw_buf: []u8,

    fn deinit(self: *HttpRequest, allocator: Allocator) void {
        allocator.free(self.raw_buf);
    }
};

fn readHttpRequest(allocator: Allocator, reader: *Io.Reader) !?HttpRequest {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(allocator);

    // 1. Read until "\r\n\r\n" (cap headers at 64 KiB)
    var header_end: ?usize = null;
    while (buf.items.len < 65536) {
        const b = reader.takeByte() catch |err| switch (err) {
            error.EndOfStream => {
                if (buf.items.len == 0) {
                    buf.deinit(allocator);
                    return null;
                }
                break;
            },
            else => return err,
        };
        try buf.append(allocator, b);
        if (buf.items.len >= 4 and std.mem.eql(u8, buf.items[buf.items.len - 4 ..], "\r\n\r\n")) {
            header_end = buf.items.len;
            break;
        }
    }
    const hdr_end = header_end orelse return error.InvalidHttpHeaders;

    // 2. Parse request line: METHOD PATH HTTP/1.x
    const header_text = buf.items[0..hdr_end];
    const line_end = std.mem.indexOf(u8, header_text, "\r\n") orelse return error.InvalidHttpRequest;
    const req_line = header_text[0..line_end];
    var parts = std.mem.splitScalar(u8, req_line, ' ');
    const method_slice = parts.next() orelse return error.InvalidHttpRequest;
    const path_raw = parts.next() orelse return error.InvalidHttpRequest;
    const method_off = @intFromPtr(method_slice.ptr) - @intFromPtr(buf.items.ptr);
    const method_len = method_slice.len;
    const path_off = @intFromPtr(path_raw.ptr) - @intFromPtr(buf.items.ptr);
    const path_no_q = if (std.mem.indexOfScalar(u8, path_raw, '?')) |q| path_raw[0..q] else path_raw;
    const path_len = path_no_q.len;

    // 3. Parse Content-Length / Transfer-Encoding: chunked (case-insensitive)
    var content_len: usize = 0;
    var is_chunked = false;
    var lines = std.mem.splitSequence(u8, header_text[line_end + 2 ..], "\r\n");
    while (lines.next()) |ln| {
        if (ln.len == 0) break;
        if (std.mem.indexOfScalar(u8, ln, ':')) |colon| {
            const name = std.mem.trim(u8, ln[0..colon], " \t");
            const val = std.mem.trim(u8, ln[colon + 1 ..], " \t");
            if (std.ascii.eqlIgnoreCase(name, "content-length")) {
                content_len = std.fmt.parseInt(usize, val, 10) catch 0;
            } else if (std.ascii.eqlIgnoreCase(name, "transfer-encoding")) {
                if (std.ascii.eqlIgnoreCase(val, "chunked") or std.mem.indexOf(u8, val, "chunked") != null) is_chunked = true;
            }
        }
    }
    if (content_len > 24 * 1024 * 1024) return error.BodyTooLarge;

    // 4. Read exact body bytes (supporting both Content-Length and Transfer-Encoding: chunked!)
    const body_start = buf.items.len;
    if (is_chunked) {
        var total_read: usize = 0;
        while (true) {
            var sz_buf: [32]u8 = undefined;
            var sz_len: usize = 0;
            while (true) {
                const b = try reader.takeByte();
                if (b == '\n') break;
                if (b != '\r' and sz_len < sz_buf.len) {
                    sz_buf[sz_len] = b;
                    sz_len += 1;
                }
            }
            const hex_str = std.mem.trim(u8, std.mem.sliceTo(sz_buf[0..sz_len], ';'), " \t");
            const chunk_sz = std.fmt.parseInt(usize, hex_str, 16) catch return error.InvalidHttpRequest;
            if (chunk_sz == 0) {
                // Consume trailing CRLF after 0-length terminator
                _ = reader.takeByte() catch {};
                _ = reader.takeByte() catch {};
                break;
            }
            if (total_read + chunk_sz > 24 * 1024 * 1024) return error.BodyTooLarge;
            try buf.ensureUnusedCapacity(allocator, chunk_sz);
            for (0..chunk_sz) |_| {
                try buf.append(allocator, try reader.takeByte());
            }
            total_read += chunk_sz;
            // Consume chunk trailing CRLF
            _ = try reader.takeByte();
            _ = try reader.takeByte();
        }
        content_len = total_read;
    } else {
        try buf.ensureTotalCapacity(allocator, body_start + content_len);
        for (0..content_len) |_| {
            const b = try reader.takeByte();
            try buf.append(allocator, b);
        }
    }

    const raw = try buf.toOwnedSlice(allocator);
    return HttpRequest{
        .method = raw[method_off .. method_off + method_len],
        .path = raw[path_off .. path_off + path_len],
        .body = raw[body_start .. body_start + content_len],
        .raw_buf = raw,
    };
}

fn sendJsonResponse(w: *Io.Writer, status_line: []const u8, body: []const u8) !void {
    try w.print(
        "HTTP/1.1 {s}\r\n" ++
            "Content-Type: application/json; charset=utf-8\r\n" ++
            "Content-Length: {d}\r\n" ++
            "Access-Control-Allow-Origin: *\r\n" ++
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n" ++
            "Access-Control-Allow-Headers: Content-Type, Authorization\r\n" ++
            "Connection: close\r\n\r\n",
        .{ status_line, body.len },
    );
    try w.writeAll(body);
    try w.flush();
}

fn sendSseHeaders(w: *Io.Writer) !void {
    try w.writeAll(
        "HTTP/1.1 200 OK\r\n" ++
            "Content-Type: text/event-stream; charset=utf-8\r\n" ++
            "Cache-Control: no-cache\r\n" ++
            "Access-Control-Allow-Origin: *\r\n" ++
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n" ++
            "Access-Control-Allow-Headers: Content-Type, Authorization\r\n" ++
            "Connection: close\r\n\r\n",
    );
    try w.flush();
}

/// Decode a raw base64 string or `data:image/...;base64,...` data URI into image bytes.
pub fn decodeBase64Image(allocator: Allocator, raw_in: []const u8) !?[]u8 {
    var src = std.mem.trim(u8, raw_in, " \t\r\n");
    if (std.mem.startsWith(u8, src, "data:")) {
        const comma = std.mem.indexOfScalar(u8, src, ',') orelse return null;
        if (std.mem.indexOf(u8, src[0..comma], ";base64") == null) return null;
        src = src[comma + 1 ..];
    }
    if (src.len == 0) return null;
    // Strip embedded whitespace/newlines (some HTTP clients wrap base64 at 76 cols)
    var clean: std.ArrayList(u8) = .empty;
    defer clean.deinit(allocator);
    try clean.ensureTotalCapacity(allocator, src.len);
    for (src) |ch| {
        if (ch != ' ' and ch != '\t' and ch != '\r' and ch != '\n') {
            try clean.append(allocator, ch);
        }
    }
    if (clean.items.len == 0) return null;
    const dec_len = std.base64.standard.Decoder.calcSizeForSlice(clean.items) catch return null;
    if (dec_len == 0 or dec_len > 20 * 1024 * 1024) return null;
    const out = try allocator.alloc(u8, dec_len);
    errdefer allocator.free(out);
    std.base64.standard.Decoder.decode(out, clean.items) catch {
        allocator.free(out);
        return null;
    };
    return out;
}

/// Lazy native Metal VisionEncoder shared across HTTP `serve` requests (0 RAM until first image arrives!).
const ServeVision = struct {
    enc: if (builtin.os.tag == .macos) ?vision.VisionEncoder else ?void = null,
    tried: bool = false,

    fn deinit(self: *ServeVision) void {
        if (builtin.os.tag == .macos) {
            if (self.enc) |*ve| ve.deinit();
            self.enc = null;
        }
    }

    fn encodeAndBind(
        self: *ServeVision,
        allocator: Allocator,
        io: Io,
        session: *Session,
        img_bytes: []const u8,
        prompt_ids_ptr: *[]u32,
    ) if (builtin.os.tag == .macos) ?vision.VisionEmbedding else ?void {
        if (builtin.os.tag != .macos or !session.use_gpu or session.gpu_eng == null) return null;
        if (self.enc == null and !self.tried) {
            self.tried = true;
            if (vision.discoverMmprojPath(allocator, io)) |mpath| {
                defer allocator.free(mpath);
                if (vision.VisionEncoder.init(allocator, io, &session.gpu_eng.?, mpath)) |ve| {
                    self.enc = ve;
                    std.debug.print("[airmind-serve] Native VisionEncoder ready ({s})\n", .{mpath});
                } else |err| {
                    std.debug.print("[airmind-serve] VisionEncoder init failed: {s}\n", .{@errorName(err)});
                }
            } else {
                std.debug.print("[airmind-serve] Image received, but mmproj-F16.gguf not found (run `airmind setup --mmproj`)\n", .{});
            }
        }
        if (self.enc) |*ve| {
            const max_px: u32 = if (session.max_ctx >= 32768) 784_000 else 400_000;
            const emb = ve.encodeImageBytes(img_bytes, max_px) catch |err| {
                std.debug.print("[airmind-serve] Image encode failed: {s}\n", .{@errorName(err)});
                return null;
            };
            const pad_toks = session.tok.encode(allocator, "<|image_pad|>") catch {
                var tmp = emb;
                tmp.deinit(allocator);
                return null;
            };
            defer allocator.free(pad_toks);
            const img_pad_id: u32 = if (pad_toks.len == 1) pad_toks[0] else 248056;
            const cur_ids = prompt_ids_ptr.*;
            if (std.mem.lastIndexOfScalar(u32, cur_ids, img_pad_id)) |img_pos| {
                const extra = emb.n_tokens - 1;
                if (cur_ids.len + extra < session.max_ctx) {
                    const expanded = allocator.alloc(u32, cur_ids.len + extra) catch {
                        var tmp = emb;
                        tmp.deinit(allocator);
                        return null;
                    };
                    @memcpy(expanded[0..img_pos], cur_ids[0..img_pos]);
                    @memset(expanded[img_pos .. img_pos + emb.n_tokens], img_pad_id);
                    @memcpy(expanded[img_pos + emb.n_tokens ..], cur_ids[img_pos + 1 ..]);
                    allocator.free(cur_ids);
                    prompt_ids_ptr.* = expanded;
                    if (session.gpu_eng) |*gpu| {
                        // Never reuse cached KV states covering an old image's `<|image_pad|>` positions
                        if (session.fed_tokens.items.len > img_pos) {
                            session.reset();
                        }
                        gpu.setEmbeddingOverride(img_pos, emb.n_tokens, emb.data);
                    }
                    std.debug.print("[airmind-serve] Encoded HTTP image ({d}x{d} -> {d} vision tokens)\n", .{ emb.grid_w * 32, emb.grid_h * 32, emb.n_tokens });
                    return emb;
                }
            }
            var tmp = emb;
            tmp.deinit(allocator);
        }
        return null;
    }
};

fn extractMessageContentWithImage(allocator: Allocator, val: std.json.Value, latest_img: *?[]u8) ![]u8 {
    switch (val) {
        .string => |s| return allocator.dupe(u8, s),
        .array => |arr| {
            var out: std.ArrayList(u8) = .empty;
            errdefer out.deinit(allocator);
            for (arr.items) |item| {
                if (item != .object) continue;
                const btype = if (item.object.get("type")) |tv| (if (tv == .string) tv.string else "") else "";
                if (std.mem.eql(u8, btype, "image_url") or std.mem.eql(u8, btype, "input_image")) {
                    const url_str: ?[]const u8 = blk_u: {
                        if (item.object.get("image_url")) |iv| {
                            if (iv == .string) break :blk_u iv.string;
                            if (iv == .object) {
                                if (iv.object.get("url")) |uv| if (uv == .string) break :blk_u uv.string;
                            }
                        }
                        break :blk_u null;
                    };
                    if (url_str) |us| {
                        if (try decodeBase64Image(allocator, us)) |raw_bytes| {
                            if (latest_img.*) |old| allocator.free(old);
                            latest_img.* = raw_bytes;
                            try out.appendSlice(allocator, "<|vision_start|><|image_pad|><|vision_end|>");
                        }
                    }
                } else if (std.mem.eql(u8, btype, "image")) {
                    if (item.object.get("source")) |sv| {
                        if (sv == .object) {
                            if (sv.object.get("data")) |dv| {
                                if (dv == .string) {
                                    if (try decodeBase64Image(allocator, dv.string)) |raw_bytes| {
                                        if (latest_img.*) |old| allocator.free(old);
                                        latest_img.* = raw_bytes;
                                        try out.appendSlice(allocator, "<|vision_start|><|image_pad|><|vision_end|>");
                                    }
                                }
                            }
                        }
                    }
                } else if (item.object.get("text")) |tv| {
                    if (tv == .string) {
                        if (out.items.len > 0) try out.append(allocator, '\n');
                        try out.appendSlice(allocator, tv.string);
                    }
                }
            }
            return out.toOwnedSlice(allocator);
        },
        else => return allocator.dupe(u8, ""),
    }
}

fn extractMessageContent(allocator: Allocator, val: std.json.Value) ![]u8 {
    var dummy_img: ?[]u8 = null;
    defer if (dummy_img) |d| allocator.free(d);
    return extractMessageContentWithImage(allocator, val, &dummy_img);
}

fn parseStopSeqs(allocator: Allocator, val: std.json.Value) ![]const []const u8 {
    var list: std.ArrayList([]const u8) = .empty;
    errdefer {
        for (list.items) |s| allocator.free(s);
        list.deinit(allocator);
    }
    switch (val) {
        .string => |s| if (s.len > 0) try list.append(allocator, try allocator.dupe(u8, s)),
        .array => |arr| {
            for (arr.items) |item| {
                if (item == .string and item.string.len > 0) {
                    try list.append(allocator, try allocator.dupe(u8, item.string));
                }
            }
        },
        else => {},
    }
    return list.toOwnedSlice(allocator);
}

fn jsonFloat(obj: std.json.ObjectMap, key: []const u8, default_val: f32) f32 {
    const v = obj.get(key) orelse return default_val;
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => default_val,
    };
}

fn jsonUsize(obj: std.json.ObjectMap, key: []const u8, default_val: usize) usize {
    const v = obj.get(key) orelse return default_val;
    return switch (v) {
        .integer => |i| if (i > 0) @intCast(i) else default_val,
        .float => |f| if (f > 0) @intFromFloat(f) else default_val,
        else => default_val,
    };
}

fn jsonBool(obj: std.json.ObjectMap, key: []const u8, default_val: bool) bool {
    const v = obj.get(key) orelse return default_val;
    return switch (v) {
        .bool => |b| b,
        else => default_val,
    };
}

pub fn runServe(
    allocator: Allocator,
    io: Io,
    session: *Session,
    host: []const u8,
    port: u16,
    base_params: GenParams,
    default_no_think: bool,
    model_name: []const u8,
) !void {
    const addr = try Io.net.IpAddress.parseIp4(host, port);
    var server = try addr.listen(io, .{ .reuse_address = true });
    defer server.deinit(io);

    std.debug.print(
        "[airmind-serve] Listening on http://{s}:{d} (model={s}, backend={s}, ctx={d}, think={s})\n" ++
            "[airmind-serve] Endpoints: GET /health | GET /v1/models | POST /v1/chat/completions | POST /v1/messages (Anthropic/Claude Code)\n",
        .{
            host,
            port,
            model_name,
            if (session.use_gpu) "metal" else "cpu",
            session.max_ctx,
            if (default_no_think) "off" else "on",
        },
    );

    var req_counter: u64 = 0;
    var serve_vis: ServeVision = .{};
    defer serve_vis.deinit();

    while (true) {
        const stream = server.accept(io) catch |err| {
            std.debug.print("[airmind-serve] accept error: {any}\n", .{err});
            continue;
        };
        defer stream.close(io);

        req_counter += 1;
        handleConnection(allocator, io, session, &serve_vis, stream, base_params, default_no_think, model_name, req_counter) catch |err| {
            std.debug.print("[airmind-serve] req #{d} error: {any}\n", .{ req_counter, err });
        };
    }
}

const ToolChoiceMode = union(enum) {
    auto,
    none,
    only_name: []const u8,
};

/// Split a raw Qwen4 reply (when prompt ended with `<think>`) into `(thinking, visible_after_think)`.
/// If `</think>` is missing (e.g. hit max_tokens while still thinking), treats all text as thinking when `expect_think` is true.
fn splitThinkReply(raw: []const u8, expect_think: bool) struct { thinking: []const u8, visible: []const u8 } {
    if (!expect_think) return .{ .thinking = "", .visible = raw };
    if (std.mem.indexOf(u8, raw, "</think>")) |end_idx| {
        const th = std.mem.trim(u8, raw[0..end_idx], " \t\r\n");
        var after = end_idx + "</think>".len;
        while (after < raw.len and (raw[after] == '\r' or raw[after] == '\n')) : (after += 1) {}
        return .{ .thinking = th, .visible = raw[after..] };
    }
    return .{ .thinking = std.mem.trim(u8, raw, " \t\r\n"), .visible = "" };
}

fn parseToolChoice(obj: std.json.ObjectMap) ToolChoiceMode {
    const tcv = obj.get("tool_choice") orelse return .auto;
    switch (tcv) {
        .string => |s| {
            if (std.mem.eql(u8, s, "none")) return .none;
            return .auto;
        },
        .object => |tc_obj| {
            const typ = if (tc_obj.get("type")) |tv| (if (tv == .string) tv.string else "") else "";
            if (std.mem.eql(u8, typ, "none")) return .none;
            // Anthropic: {"type": "tool", "name": "foo"}
            if (std.mem.eql(u8, typ, "tool")) {
                if (tc_obj.get("name")) |nv| {
                    if (nv == .string and nv.string.len > 0) return .{ .only_name = nv.string };
                }
            }
            // OpenAI: {"type": "function", "function": {"name": "foo"}}
            if (tc_obj.get("function")) |fv| {
                if (fv == .object) {
                    if (fv.object.get("name")) |nv| {
                        if (nv == .string and nv.string.len > 0) return .{ .only_name = nv.string };
                    }
                }
            }
            return .auto;
        },
        else => return .auto,
    }
}

fn openaiToolItemName(t_item: std.json.Value) []const u8 {
    if (t_item != .object) return "";
    if (t_item.object.get("function")) |fv| {
        if (fv == .object) {
            if (fv.object.get("name")) |nv| {
                if (nv == .string) return nv.string;
            }
        }
    }
    if (t_item.object.get("name")) |nv| {
        if (nv == .string) return nv.string;
    }
    return "";
}

fn handleConnection(
    allocator: Allocator,
    io: Io,
    session: *Session,
    serve_vis: *ServeVision,
    stream: Io.net.Stream,
    base_params: GenParams,
    default_no_think: bool,
    model_name: []const u8,
    req_id: u64,
) !void {
    var rbuf: [8192]u8 = undefined;
    var wbuf: [8192]u8 = undefined;
    var reader_impl = Io.net.Stream.Reader.init(stream, io, &rbuf);
    var writer_impl = Io.net.Stream.Writer.init(stream, io, &wbuf);
    const r = &reader_impl.interface;
    const w = &writer_impl.interface;

    var req = (try readHttpRequest(allocator, r)) orelse return;
    defer req.deinit(allocator);

    if (std.mem.eql(u8, req.method, "OPTIONS")) {
        try w.writeAll(
            "HTTP/1.1 204 No Content\r\n" ++
                "Access-Control-Allow-Origin: *\r\n" ++
                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n" ++
                "Access-Control-Allow-Headers: Content-Type, Authorization\r\n" ++
                "Content-Length: 0\r\n" ++
                "Connection: close\r\n\r\n",
        );
        try w.flush();
        return;
    }

    if (std.mem.eql(u8, req.method, "GET") and std.mem.eql(u8, req.path, "/health")) {
        const body = try std.fmt.allocPrint(
            allocator,
            "{{\"status\":\"ok\",\"model\":\"{s}\",\"backend\":\"{s}\",\"ctx\":{d},\"cached_tokens\":{d}}}",
            .{ model_name, if (session.use_gpu) "metal" else "cpu", session.max_ctx, session.currentPos() },
        );
        defer allocator.free(body);
        try sendJsonResponse(w, "200 OK", body);
        return;
    }

    if (std.mem.eql(u8, req.method, "GET") and (std.mem.eql(u8, req.path, "/v1/models") or std.mem.eql(u8, req.path, "/models"))) {
        const body = try std.fmt.allocPrint(
            allocator,
            "{{\"object\":\"list\",\"data\":[{{\"id\":\"{s}\",\"object\":\"model\",\"created\":1700000000,\"owned_by\":\"airmind\"}}]}}",
            .{model_name},
        );
        defer allocator.free(body);
        try sendJsonResponse(w, "200 OK", body);
        return;
    }

    const is_anthropic_msg = std.mem.eql(u8, req.path, "/v1/messages") or std.mem.eql(u8, req.path, "/messages");
    const is_anthropic_count = std.mem.eql(u8, req.path, "/v1/messages/count_tokens") or std.mem.eql(u8, req.path, "/messages/count_tokens");
    if (std.mem.eql(u8, req.method, "POST") and (is_anthropic_msg or is_anthropic_count)) {
        try handleAnthropicMessages(allocator, io, session, serve_vis, w, req.body, base_params, default_no_think, model_name, req_id, is_anthropic_count);
        return;
    }

    const is_chat = std.mem.eql(u8, req.path, "/v1/chat/completions") or std.mem.eql(u8, req.path, "/chat/completions");
    const is_comp = std.mem.eql(u8, req.path, "/v1/completions") or std.mem.eql(u8, req.path, "/completions");

    if (std.mem.eql(u8, req.method, "POST") and (is_chat or is_comp)) {
        var parsed = std.json.parseFromSlice(std.json.Value, allocator, req.body, .{}) catch {
            try sendJsonResponse(w, "400 Bad Request", "{\"error\":{\"message\":\"Invalid JSON body\",\"type\":\"invalid_request_error\"}}");
            return;
        };
        defer parsed.deinit();
        if (parsed.value != .object) {
            try sendJsonResponse(w, "400 Bad Request", "{\"error\":{\"message\":\"JSON root must be an object\",\"type\":\"invalid_request_error\"}}");
            return;
        }
        const obj = parsed.value.object;

        var params = base_params;
        params.max_tokens = jsonUsize(obj, "max_completion_tokens", jsonUsize(obj, "max_tokens", base_params.max_tokens));
        params.temperature = jsonFloat(obj, "temperature", base_params.temperature);
        params.top_p = jsonFloat(obj, "top_p", base_params.top_p);
        params.top_k = jsonUsize(obj, "top_k", base_params.top_k);
        const stream_mode = jsonBool(obj, "stream", false);
        var no_think = default_no_think;
        if (obj.get("enable_thinking")) |et| {
            if (et == .bool) no_think = !et.bool;
        }
        if (obj.get("reasoning_effort")) |rev| {
            if (rev == .string) {
                if (std.mem.eql(u8, rev.string, "none") or std.mem.eql(u8, rev.string, "off")) {
                    no_think = true;
                } else if (std.mem.eql(u8, rev.string, "low")) {
                    no_think = false;
                    params.think_budget = 384;
                } else if (std.mem.eql(u8, rev.string, "medium")) {
                    no_think = false;
                    params.think_budget = 1024;
                } else if (std.mem.eql(u8, rev.string, "high")) {
                    no_think = false;
                    params.think_budget = 2048;
                }
            }
        }
        if (no_think) params.think_budget = 0;

        var stop_owned: []const []const u8 = &.{};
        defer {
            for (stop_owned) |sq| allocator.free(sq);
            if (stop_owned.len > 0) allocator.free(stop_owned);
        }
        if (obj.get("stop")) |sv| {
            stop_owned = try parseStopSeqs(allocator, sv);
            params.stop_seqs = stop_owned;
        }

        var has_tools = false;
        var latest_img_bytes: ?[]u8 = null;
        defer if (latest_img_bytes) |ib| allocator.free(ib);
        const prompt_res = if (is_chat) blk: {
            const msgs_val = obj.get("messages") orelse {
                try sendJsonResponse(w, "400 Bad Request", "{\"error\":{\"message\":\"Missing 'messages' field\",\"type\":\"invalid_request_error\"}}");
                return;
            };
            if (msgs_val != .array) {
                try sendJsonResponse(w, "400 Bad Request", "{\"error\":{\"message\":\"'messages' must be an array\",\"type\":\"invalid_request_error\"}}");
                return;
            }
            var tools_list: std.ArrayList([]u8) = .empty;
            defer {
                for (tools_list.items) |tj| allocator.free(tj);
                tools_list.deinit(allocator);
            }
            const tool_choice = parseToolChoice(obj);
            if (tool_choice != .none) {
                if (obj.get("tools")) |tv| {
                    if (tv == .array) {
                        for (tv.array.items) |t_item| {
                            if (tool_choice == .only_name) {
                                const tname = openaiToolItemName(t_item);
                                if (!std.mem.eql(u8, tname, tool_choice.only_name)) continue;
                            }
                            var taw: Io.Writer.Allocating = .init(allocator);
                            defer taw.deinit();
                            try writeJsonValue(&taw.writer, t_item);
                            try tools_list.append(allocator, try allocator.dupe(u8, taw.written()));
                        }
                    }
                }
            }
            has_tools = (tool_choice != .none) and (tools_list.items.len > 0);

            var msgs: std.ArrayList(ChatMessage) = .empty;
            defer {
                for (msgs.items) |m| {
                    allocator.free(m.content);
                    for (m.tool_calls) |tc| {
                        allocator.free(tc.name);
                        allocator.free(tc.arguments_json);
                    }
                    if (m.tool_calls.len > 0) allocator.free(m.tool_calls);
                }
                msgs.deinit(allocator);
            }
            for (msgs_val.array.items) |item| {
                if (item != .object) continue;
                const role = if (item.object.get("role")) |rv| (if (rv == .string) rv.string else "user") else "user";
                const content = if (item.object.get("content")) |cv| try extractMessageContentWithImage(allocator, cv, &latest_img_bytes) else try allocator.dupe(u8, "");
                var tcs: std.ArrayList(ToolCallMsg) = .empty;
                errdefer {
                    for (tcs.items) |tc| {
                        allocator.free(tc.name);
                        allocator.free(tc.arguments_json);
                    }
                    tcs.deinit(allocator);
                }
                if (item.object.get("tool_calls")) |tcv| {
                    if (tcv == .array) {
                        for (tcv.array.items) |tc_item| {
                            if (tc_item != .object) continue;
                            const fn_obj = if (tc_item.object.get("function")) |fv|
                                (if (fv == .object) fv.object else tc_item.object)
                            else
                                tc_item.object;
                            const fn_name = if (fn_obj.get("name")) |nv| (if (nv == .string) nv.string else "") else "";
                            if (fn_name.len == 0) continue;
                            var args_str: []u8 = undefined;
                            if (fn_obj.get("arguments")) |av| {
                                if (av == .string) {
                                    args_str = try allocator.dupe(u8, av.string);
                                } else {
                                    var aaw: Io.Writer.Allocating = .init(allocator);
                                    defer aaw.deinit();
                                    try writeJsonValue(&aaw.writer, av);
                                    args_str = try allocator.dupe(u8, aaw.written());
                                }
                            } else {
                                args_str = try allocator.dupe(u8, "{}");
                            }
                            try tcs.append(allocator, .{
                                .name = try allocator.dupe(u8, fn_name),
                                .arguments_json = args_str,
                            });
                        }
                    }
                }
                try msgs.append(allocator, .{
                    .role = role,
                    .content = content,
                    .tool_calls = try tcs.toOwnedSlice(allocator),
                });
            }
            const fitted = try fitHttpChatPromptToCtx(allocator, session.tok, msgs.items, tools_list.items, no_think, session.max_ctx);
            if (fitted.prompt_ids.len < fitted.orig_tokens) {
                std.debug.print(
                    "[airmind-serve] Auto-trimmed oversized tool/message payload: {d} -> {d}/{d} tok (kept head+tail)\n",
                    .{ fitted.orig_tokens, fitted.prompt_ids.len, session.max_ctx },
                );
            }
            break :blk fitted;
        } else blk: {
            const pv = obj.get("prompt") orelse {
                try sendJsonResponse(w, "400 Bad Request", "{\"error\":{\"message\":\"Missing 'prompt' field\",\"type\":\"invalid_request_error\"}}");
                return;
            };
            if (pv != .string) {
                try sendJsonResponse(w, "400 Bad Request", "{\"error\":{\"message\":\"'prompt' must be a string\",\"type\":\"invalid_request_error\"}}");
                return;
            }
            const ps = try allocator.dupe(u8, pv.string);
            errdefer allocator.free(ps);
            const pids = try session.tok.encode(allocator, ps);
            break :blk FittedHttpPrompt{ .prompt_str = ps, .prompt_ids = pids, .orig_tokens = pids.len };
        };
        const prompt_str = prompt_res.prompt_str;
        var prompt_ids = prompt_res.prompt_ids;
        defer allocator.free(prompt_str);
        defer allocator.free(prompt_ids);

        var active_img_emb: if (builtin.os.tag == .macos) ?vision.VisionEmbedding else ?void = null;
        defer if (builtin.os.tag == .macos) {
            if (session.gpu_eng) |*gpu| gpu.clearEmbeddingOverride();
            if (active_img_emb) |*im| im.deinit(allocator);
        };
        if (latest_img_bytes) |ib| {
            active_img_emb = serve_vis.encodeAndBind(allocator, io, session, ib, &prompt_ids);
        }

        if (prompt_ids.len >= session.max_ctx) {
            try sendJsonResponse(w, "400 Bad Request", "{\"error\":{\"message\":\"Prompt exceeds context window\",\"type\":\"invalid_request_error\"}}");
            return;
        }

        // Auto-restore (or persist once) static system+tools prefix cache so even the VERY FIRST `hello`
        // after restarting `airmind serve` or opening a new `fx` session responds in ~1s!
        if (is_chat) {
            _ = session.ensureServePrefixCached(io, prompt_str, prompt_ids) catch {};
        }

        const created: i64 = 1765000000 + @as(i64, @intCast(req_id));
        const cid = try std.fmt.allocPrint(allocator, "{s}-{d}", .{ if (is_chat) "chatcmpl-airmind" else "cmpl-airmind", req_id });
        defer allocator.free(cid);

        if (stream_mode) {
            try sendSseHeaders(w);

            if (is_chat) {
                try w.print(
                    "data: {{\"id\":\"{s}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\"}},\"finish_reason\":null}}]}}\n\n",
                    .{ cid, created, model_name },
                );
                try w.flush();
            }

            var raw_reply: std.ArrayList(u8) = .empty;
            defer raw_reply.deinit(allocator);
            var streamed_len: usize = 0;
            var think_streamed: usize = 0;
            var in_think: bool = is_chat and !no_think;
            var in_tool_call: bool = false;

            const SseCtx = struct {
                w: *Io.Writer,
                allocator: Allocator,
                cid: []const u8,
                created: i64,
                model_name: []const u8,
                is_chat: bool,
                has_tools: bool,
                raw_reply: *std.ArrayList(u8),
                streamed_len: *usize,
                think_streamed: *usize,
                in_think: *bool,
                in_tool_call: *bool,

                fn emitReasoning(ctx: @This(), text: []const u8) !void {
                    if (text.len == 0) return;
                    try ctx.w.print(
                        "data: {{\"id\":\"{s}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{\"reasoning_content\":",
                        .{ ctx.cid, ctx.created, ctx.model_name },
                    );
                    try writeJsonString(ctx.w, text);
                    try ctx.w.writeAll("},\"finish_reason\":null}]}\n\n");
                    try ctx.w.flush();
                }

                fn emitText(ctx: @This(), text: []const u8) !void {
                    if (text.len == 0) return;
                    if (ctx.is_chat) {
                        try ctx.w.print(
                            "data: {{\"id\":\"{s}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":",
                            .{ ctx.cid, ctx.created, ctx.model_name },
                        );
                        try writeJsonString(ctx.w, text);
                        try ctx.w.writeAll("},\"finish_reason\":null}]}\n\n");
                    } else {
                        try ctx.w.print(
                            "data: {{\"id\":\"{s}\",\"object\":\"text_completion\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"text\":",
                            .{ ctx.cid, ctx.created, ctx.model_name },
                        );
                        try writeJsonString(ctx.w, text);
                        try ctx.w.writeAll(",\"finish_reason\":null}]}\n\n");
                    }
                    try ctx.w.flush();
                }

                fn onChunk(ctx: @This(), chunk: []const u8) !void {
                    if (!ctx.is_chat or (!ctx.has_tools and !ctx.in_think.*)) {
                        try ctx.emitText(chunk);
                        return;
                    }
                    try ctx.raw_reply.appendSlice(ctx.allocator, chunk);
                    if (ctx.in_think.*) {
                        const full_t = ctx.raw_reply.items;
                        if (std.mem.indexOf(u8, full_t, "</think>")) |end_idx| {
                            if (end_idx > ctx.think_streamed.*) {
                                try ctx.emitReasoning(full_t[ctx.think_streamed.*..end_idx]);
                                ctx.think_streamed.* = end_idx;
                            }
                            ctx.in_think.* = false;
                            var after = end_idx + "</think>".len;
                            while (after < full_t.len and (full_t[after] == '\r' or full_t[after] == '\n')) : (after += 1) {}
                            ctx.streamed_len.* = after;
                            if (!ctx.has_tools) {
                                if (after < full_t.len) {
                                    try ctx.emitText(full_t[after..]);
                                    ctx.streamed_len.* = full_t.len;
                                }
                                return;
                            }
                        } else {
                            const hold_t: usize = "</think>".len;
                            if (full_t.len > ctx.think_streamed.* + hold_t) {
                                const safe_t = validUtf8PrefixLen(full_t[ctx.think_streamed.* .. full_t.len - hold_t]);
                                if (safe_t > 0) {
                                    try ctx.emitReasoning(full_t[ctx.think_streamed.* .. ctx.think_streamed.* + safe_t]);
                                    ctx.think_streamed.* += safe_t;
                                }
                            }
                            return;
                        }
                    }
                    if (!ctx.has_tools) {
                        const rem = ctx.raw_reply.items[ctx.streamed_len.*..];
                        if (rem.len > 0) {
                            try ctx.emitText(rem);
                            ctx.streamed_len.* = ctx.raw_reply.items.len;
                        }
                        return;
                    }
                    if (ctx.in_tool_call.*) return;

                    const full = ctx.raw_reply.items;
                    const tail = full[ctx.streamed_len.*..];
                    if (findRealToolCallTag(full, ctx.streamed_len.*)) |tc_abs| {
                        const tc_rel = tc_abs - ctx.streamed_len.*;
                        // Emit any remaining visible text strictly before `<tool_call>` and switch to tool buffering!
                        if (tc_rel > 0) {
                            try ctx.emitText(tail[0..tc_rel]);
                            ctx.streamed_len.* += tc_rel;
                        }
                        ctx.in_tool_call.* = true;
                        return;
                    }
                    // Keep 13-byte holdback ("<tool_call>".len + 2) so a split `<tool_call>` tag never leaks into content!
                    const hold: usize = "<tool_call>".len + 2;
                    if (tail.len > hold) {
                        const safe = validUtf8PrefixLen(tail[0 .. tail.len - hold]);
                        if (safe > 0) {
                            try ctx.emitText(tail[0..safe]);
                            ctx.streamed_len.* += safe;
                        }
                    }
                }
            };

            const sse_ctx = SseCtx{
                .w = w,
                .allocator = allocator,
                .cid = cid,
                .created = created,
                .model_name = model_name,
                .is_chat = is_chat,
                .has_tools = has_tools,
                .raw_reply = &raw_reply,
                .streamed_len = &streamed_len,
                .think_streamed = &think_streamed,
                .in_think = &in_think,
                .in_tool_call = &in_tool_call,
            };

            const st = try session.generate(io, prompt_ids, params, sse_ctx, SseCtx.onChunk);

            var finish_reason = if (std.mem.eql(u8, st.finish_reason, "repeat_loop")) "length" else st.finish_reason;
            var n_tool_calls: usize = 0;

            if (in_think and think_streamed < raw_reply.items.len) {
                try sse_ctx.emitReasoning(raw_reply.items[think_streamed..]);
            } else if (is_chat and has_tools) {
                const split_s = splitThinkReply(raw_reply.items, !no_think);
                var parsed_reply = try parseQwen4ToolCalls(allocator, split_s.visible);
                defer parsed_reply.deinit(allocator);
                if (parsed_reply.tool_calls.len > 0) {
                    n_tool_calls = parsed_reply.tool_calls.len;
                    finish_reason = "tool_calls";
                    for (parsed_reply.tool_calls, 0..) |tc, tci| {
                        try w.print(
                            "data: {{\"id\":\"{s}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{d},\"id\":\"call_airmind_{d}_{d}\",\"type\":\"function\",\"function\":{{\"name\":",
                            .{ cid, created, model_name, tci, req_id, tci },
                        );
                        try writeJsonString(w, tc.name);
                        try w.writeAll(",\"arguments\":");
                        try writeJsonString(w, tc.arguments_json);
                        try w.writeAll("}}]},\"finish_reason\":null}]}\n\n");
                        try w.flush();
                    }
                } else if (!in_tool_call and streamed_len < raw_reply.items.len) {
                    try sse_ctx.emitText(raw_reply.items[streamed_len..]);
                }
            }

            if (is_chat) {
                try w.print(
                    "data: {{\"id\":\"{s}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}\n\n",
                    .{ cid, created, model_name, finish_reason, st.prompt_tokens, st.completion_tokens, st.prompt_tokens + st.completion_tokens },
                );
            } else {
                try w.print(
                    "data: {{\"id\":\"{s}\",\"object\":\"text_completion\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"text\":\"\",\"finish_reason\":\"{s}\"}}]}}\n\n",
                    .{ cid, created, model_name, finish_reason },
                );
            }
            try w.writeAll("data: [DONE]\n\n");
            try w.flush();

            const pre_tps = if (st.prefill_ms > 0) @as(f64, @floatFromInt(st.prefill_tokens)) / (st.prefill_ms / 1000.0) else 0.0;
            const dec_tps = if (st.decode_ms > 0) @as(f64, @floatFromInt(st.completion_tokens)) / (st.decode_ms / 1000.0) else 0.0;
            std.debug.print(
                "[airmind-serve] #{d} POST {s} (stream) | cached={d} prefill={d} tok ({d:.1} tok/s) | decode={d} tok ({d:.1} tok/s) | tool_calls={d}\n",
                .{ req_id, req.path, st.cached_tokens, st.prefill_tokens, pre_tps, st.completion_tokens, dec_tps, n_tool_calls },
            );
            return;
        } else {
            var reply: std.ArrayList(u8) = .empty;
            defer reply.deinit(allocator);

            const CollectCtx = struct {
                reply: *std.ArrayList(u8),
                allocator: Allocator,

                fn onChunk(ctx: @This(), chunk: []const u8) !void {
                    try ctx.reply.appendSlice(ctx.allocator, chunk);
                }
            };

            const st = try session.generate(io, prompt_ids, params, CollectCtx{
                .reply = &reply,
                .allocator = allocator,
            }, CollectCtx.onChunk);

            var aw: Io.Writer.Allocating = .init(allocator);
            defer aw.deinit();
            const jw = &aw.writer;

            const pre_tps = if (st.prefill_ms > 0) @as(f64, @floatFromInt(st.prefill_tokens)) / (st.prefill_ms / 1000.0) else 0.0;
            const dec_tps = if (st.decode_ms > 0) @as(f64, @floatFromInt(st.completion_tokens)) / (st.decode_ms / 1000.0) else 0.0;

            if (is_chat) {
                const split_r = splitThinkReply(reply.items, !no_think);
                var parsed_reply = if (has_tools)
                    try parseQwen4ToolCalls(allocator, split_r.visible)
                else
                    ParsedAssistantReply{
                        .visible_text = try allocator.dupe(u8, split_r.visible),
                        .tool_calls = try allocator.alloc(ParsedToolCall, 0),
                    };
                defer parsed_reply.deinit(allocator);

                const finish_reason = if (parsed_reply.tool_calls.len > 0) "tool_calls" else st.finish_reason;
                try jw.print(
                    "{{\"id\":\"{s}\",\"object\":\"chat.completion\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",",
                    .{ cid, created, model_name },
                );
                if (split_r.thinking.len > 0) {
                    try jw.writeAll("\"reasoning_content\":");
                    try writeJsonString(jw, split_r.thinking);
                    try jw.writeByte(',');
                }
                try jw.writeAll("\"content\":");
                try writeJsonString(jw, std.mem.trimEnd(u8, parsed_reply.visible_text, " \t\r\n"));
                if (parsed_reply.tool_calls.len > 0) {
                    try jw.writeAll(",\"tool_calls\":[");
                    for (parsed_reply.tool_calls, 0..) |tc, tci| {
                        if (tci > 0) try jw.writeByte(',');
                        try jw.print("{{\"id\":\"call_airmind_{d}_{d}\",\"type\":\"function\",\"function\":{{\"name\":", .{ req_id, tci });
                        try writeJsonString(jw, tc.name);
                        try jw.writeAll(",\"arguments\":");
                        try writeJsonString(jw, tc.arguments_json);
                        try jw.writeAll("}}");
                    }
                    try jw.writeByte(']');
                }
                try jw.print(
                    "}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}},\"timings\":{{\"cached_tokens\":{d},\"prefill_ms\":{d:.2},\"prefill_tok_per_sec\":{d:.2},\"decode_ms\":{d:.2},\"decode_tok_per_sec\":{d:.2}}}}}",
                    .{ finish_reason, st.prompt_tokens, st.completion_tokens, st.prompt_tokens + st.completion_tokens, st.cached_tokens, st.prefill_ms, pre_tps, st.decode_ms, dec_tps },
                );
            } else {
                try jw.print(
                    "{{\"id\":\"{s}\",\"object\":\"text_completion\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"text\":",
                    .{ cid, created, model_name },
                );
                try writeJsonString(jw, reply.items);
                try jw.print(
                    ",\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}",
                    .{ st.finish_reason, st.prompt_tokens, st.completion_tokens, st.prompt_tokens + st.completion_tokens },
                );
            }

            try sendJsonResponse(w, "200 OK", aw.written());
            std.debug.print(
                "[airmind-serve] #{d} POST {s} | cached={d} prefill={d} tok ({d:.1} tok/s) | decode={d} tok ({d:.1} tok/s)\n",
                .{ req_id, req.path, st.cached_tokens, st.prefill_tokens, pre_tps, st.completion_tokens, dec_tps },
            );
            return;
        }
    }

    try sendJsonResponse(w, "404 Not Found", "{\"error\":{\"message\":\"Not found\",\"type\":\"invalid_request_error\"}}");
}

/// Native Anthropic Messages API (`POST /v1/messages` and `POST /v1/messages/count_tokens`)
/// so Claude Code (`ANTHROPIC_BASE_URL=http://127.0.0.1:8080`) connects directly with zero proxy!
fn handleAnthropicMessages(
    allocator: Allocator,
    io: Io,
    session: *Session,
    serve_vis: *ServeVision,
    w: *Io.Writer,
    req_body: []const u8,
    base_params: GenParams,
    default_no_think: bool,
    default_model_name: []const u8,
    req_id: usize,
    count_only: bool,
) !void {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, req_body, .{}) catch {
        try sendJsonResponse(w, "400 Bad Request", "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"Invalid JSON body\"}}");
        return;
    };
    defer parsed.deinit();
    if (parsed.value != .object) {
        try sendJsonResponse(w, "400 Bad Request", "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"JSON body must be an object\"}}");
        return;
    }
    const obj = parsed.value.object;

    const resp_model = if (obj.get("model")) |mv| (if (mv == .string and mv.string.len > 0) mv.string else default_model_name) else default_model_name;
    var params = base_params;
    params.max_tokens = jsonUsize(obj, "max_tokens", base_params.max_tokens);
    params.temperature = jsonFloat(obj, "temperature", base_params.temperature);
    params.top_p = jsonFloat(obj, "top_p", base_params.top_p);
    params.top_k = jsonUsize(obj, "top_k", base_params.top_k);
    params.seed = @intCast(jsonUsize(obj, "seed", @intCast(base_params.seed)));
    const stream_mode = jsonBool(obj, "stream", false);

    var no_think = default_no_think;
    if (obj.get("thinking")) |thv| {
        if (thv == .object) {
            if (thv.object.get("type")) |tv| {
                if (tv == .string) {
                    if (std.mem.eql(u8, tv.string, "disabled")) {
                        no_think = true;
                        params.think_budget = 0;
                    } else if (std.mem.eql(u8, tv.string, "enabled") or std.mem.eql(u8, tv.string, "adaptive")) {
                        no_think = false;
                        const req_b = jsonUsize(thv.object, "budget_tokens", 0);
                        if (req_b > 0) {
                            params.think_budget = @min(req_b, 2048);
                        } else if (params.think_budget == 0) {
                            params.think_budget = 384;
                        }
                    }
                }
            }
        }
    }
    if (no_think) params.think_budget = 0;

    var stop_seqs: []const []const u8 = &.{};
    defer {
        for (stop_seqs) |s| allocator.free(s);
        if (stop_seqs.len > 0) allocator.free(stop_seqs);
    }
    if (obj.get("stop_sequences")) |sv| {
        stop_seqs = try parseStopSeqs(allocator, sv);
        params.stop_seqs = stop_seqs;
    }

    // 1. Convert Anthropic `tools` (`{name, description, input_schema}`) -> Qwen4 OpenAI tool JSON specs
    var tools_list: std.ArrayList([]u8) = .empty;
    defer {
        for (tools_list.items) |tj| allocator.free(tj);
        tools_list.deinit(allocator);
    }
    const tool_choice = parseToolChoice(obj);
    if (tool_choice != .none) {
        if (obj.get("tools")) |tv| {
            if (tv == .array) {
                for (tv.array.items) |t_item| {
                    if (t_item != .object) continue;
                    const tname = if (t_item.object.get("name")) |nv| (if (nv == .string) nv.string else "") else "";
                    if (tname.len == 0) continue;
                    if (tool_choice == .only_name and !std.mem.eql(u8, tname, tool_choice.only_name)) continue;
                    var taw: Io.Writer.Allocating = .init(allocator);
                    defer taw.deinit();
                    try taw.writer.writeAll("{\"type\":\"function\",\"function\":{\"name\":");
                    try writeJsonString(&taw.writer, tname);
                    if (t_item.object.get("description")) |dv| {
                        if (dv == .string and dv.string.len > 0) {
                            try taw.writer.writeAll(",\"description\":");
                            // Preserve full descriptions for discovery/web tools (e.g. ToolSearch lists deferred WebSearch/WebFetch);
                            // relax cap for other tools now that 24K/32K/128K ctx + L1/L2 prefix caching are active.
                            const is_key_tool = std.mem.eql(u8, tname, "ToolSearch") or
                                std.mem.eql(u8, tname, "WebSearch") or
                                std.mem.eql(u8, tname, "WebFetch");
                            const max_desc_bytes: usize = if (is_key_tool)
                                4096
                            else if (session.max_ctx >= 32768)
                                1000
                            else
                                600;
                            const d_slice = dv.string[0..validUtf8PrefixLen(dv.string[0..@min(dv.string.len, max_desc_bytes)])];
                            try writeJsonString(&taw.writer, d_slice);
                        }
                    }
                    try taw.writer.writeAll(",\"parameters\":");
                    if (t_item.object.get("input_schema")) |sv| {
                        try writeJsonValue(&taw.writer, sv);
                    } else {
                        try taw.writer.writeAll("{\"type\":\"object\",\"properties\":{}}");
                    }
                    try taw.writer.writeAll("}}");
                    try tools_list.append(allocator, try allocator.dupe(u8, taw.written()));
                }
            }
        }
    }
    const has_tools = (tool_choice != .none) and (tools_list.items.len > 0);

    // 2. Build ChatMessage list from Anthropic `system` + `messages`
    var msgs: std.ArrayList(ChatMessage) = .empty;
    defer {
        for (msgs.items) |m| {
            allocator.free(m.content);
            for (m.tool_calls) |tc| {
                allocator.free(tc.name);
                allocator.free(tc.arguments_json);
            }
            if (m.tool_calls.len > 0) allocator.free(m.tool_calls);
        }
        msgs.deinit(allocator);
    }

    if (obj.get("system")) |sysv| {
        // Strip Anthropic's internal `x-anthropic-billing-header:` blocks (they carry per-session `cch=` hashes
        // that would bust the 8,000+ token prefix cache across Claude Code restarts without adding any instructions!).
        const sys_text = switch (sysv) {
            .string => |s| if (std.mem.startsWith(u8, std.mem.trimStart(u8, s, " \t\r\n"), "x-anthropic-billing-header:"))
                try allocator.dupe(u8, "")
            else
                try allocator.dupe(u8, s),
            .array => |arr| blk_sys: {
                var sb: std.ArrayList(u8) = .empty;
                errdefer sb.deinit(allocator);
                for (arr.items) |blk| {
                    if (blk != .object) continue;
                    const tv = blk.object.get("text") orelse continue;
                    if (tv != .string) continue;
                    const trimmed_s = std.mem.trimStart(u8, tv.string, " \t\r\n");
                    if (std.mem.startsWith(u8, trimmed_s, "x-anthropic-billing-header:")) continue;
                    if (sb.items.len > 0) try sb.appendSlice(allocator, "\n\n");
                    try sb.appendSlice(allocator, tv.string);
                }
                break :blk_sys try sb.toOwnedSlice(allocator);
            },
            else => try allocator.dupe(u8, ""),
        };
        if (sys_text.len > 0) {
            try msgs.append(allocator, .{ .role = "system", .content = sys_text });
        } else {
            allocator.free(sys_text);
        }
    }

    const msgs_val = obj.get("messages") orelse {
        try sendJsonResponse(w, "400 Bad Request", "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"Missing 'messages' field\"}}");
        return;
    };
    if (msgs_val != .array) {
        try sendJsonResponse(w, "400 Bad Request", "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"'messages' must be an array\"}}");
        return;
    }

    var latest_img_bytes: ?[]u8 = null;
    defer if (latest_img_bytes) |ib| allocator.free(ib);

    for (msgs_val.array.items) |item| {
        if (item != .object) continue;
        const role = if (item.object.get("role")) |rv| (if (rv == .string) rv.string else "user") else "user";
        const content_val = item.object.get("content") orelse continue;

        if (content_val == .string) {
            try msgs.append(allocator, .{ .role = role, .content = try allocator.dupe(u8, content_val.string) });
            continue;
        }
        if (content_val != .array) continue;

        if (std.mem.eql(u8, role, "assistant")) {
            var text_buf: std.ArrayList(u8) = .empty;
            errdefer text_buf.deinit(allocator);
            var tcs: std.ArrayList(ToolCallMsg) = .empty;
            errdefer {
                for (tcs.items) |tc| {
                    allocator.free(tc.name);
                    allocator.free(tc.arguments_json);
                }
                tcs.deinit(allocator);
            }
            var think_buf: std.ArrayList(u8) = .empty;
            defer think_buf.deinit(allocator);
            for (content_val.array.items) |blk| {
                if (blk != .object) continue;
                const btype = if (blk.object.get("type")) |tv| (if (tv == .string) tv.string else "") else "";
                if (std.mem.eql(u8, btype, "thinking")) {
                    if (blk.object.get("thinking")) |tx| {
                        if (tx == .string and tx.string.len > 0) try think_buf.appendSlice(allocator, tx.string);
                    }
                } else if (std.mem.eql(u8, btype, "text")) {
                    if (blk.object.get("text")) |tx| {
                        if (tx == .string) try text_buf.appendSlice(allocator, tx.string);
                    }
                } else if (std.mem.eql(u8, btype, "tool_use")) {
                    const tname = if (blk.object.get("name")) |nv| (if (nv == .string) nv.string else "") else "";
                    if (tname.len == 0) continue;
                    var aaw: Io.Writer.Allocating = .init(allocator);
                    defer aaw.deinit();
                    if (blk.object.get("input")) |iv| {
                        try writeJsonValue(&aaw.writer, iv);
                    } else {
                        try aaw.writer.writeAll("{}");
                    }
                    try tcs.append(allocator, .{
                        .name = try allocator.dupe(u8, tname),
                        .arguments_json = try allocator.dupe(u8, aaw.written()),
                    });
                }
            }
            const final_content = if (think_buf.items.len > 0) blk_c: {
                const cstr = if (text_buf.items.len > 0)
                    try std.fmt.allocPrint(allocator, "<think>{s}</think>\n\n{s}", .{ think_buf.items, text_buf.items })
                else
                    try std.fmt.allocPrint(allocator, "<think>{s}</think>", .{think_buf.items});
                text_buf.deinit(allocator);
                break :blk_c cstr;
            } else try text_buf.toOwnedSlice(allocator);
            try msgs.append(allocator, .{
                .role = "assistant",
                .content = final_content,
                .tool_calls = try tcs.toOwnedSlice(allocator),
            });
        } else {
            // User turn may contain `tool_result`, `image`, and/or `text` blocks
            var text_buf: std.ArrayList(u8) = .empty;
            defer text_buf.deinit(allocator);
            for (content_val.array.items) |blk| {
                if (blk != .object) continue;
                const btype = if (blk.object.get("type")) |tv| (if (tv == .string) tv.string else "") else "";
                if (std.mem.eql(u8, btype, "tool_result")) {
                    const tr_text = if (blk.object.get("content")) |cv| try extractMessageContentWithImage(allocator, cv, &latest_img_bytes) else try allocator.dupe(u8, "");
                    try msgs.append(allocator, .{ .role = "tool", .content = tr_text });
                } else if (std.mem.eql(u8, btype, "image")) {
                    if (blk.object.get("source")) |sv| {
                        if (sv == .object) {
                            if (sv.object.get("data")) |dv| {
                                if (dv == .string) {
                                    if (try decodeBase64Image(allocator, dv.string)) |raw_bytes| {
                                        if (latest_img_bytes) |old| allocator.free(old);
                                        latest_img_bytes = raw_bytes;
                                        try text_buf.appendSlice(allocator, "<|vision_start|><|image_pad|><|vision_end|>");
                                    }
                                }
                            }
                        }
                    }
                } else if (std.mem.eql(u8, btype, "text")) {
                    if (blk.object.get("text")) |tx| {
                        if (tx == .string) {
                            if (text_buf.items.len > 0) try text_buf.append(allocator, '\n');
                            try text_buf.appendSlice(allocator, tx.string);
                        }
                    }
                }
            }
            if (text_buf.items.len > 0) {
                try msgs.append(allocator, .{ .role = role, .content = try allocator.dupe(u8, text_buf.items) });
            }
        }
    }

    // Claude Code v2.1+ places a ~9.6 KB static `role: "system"` (`# Environment`) block AFTER the first `user` message.
    // Hoist that leading static `system` message directly before the first `user` message (consistent across Turn 1, 2, 3+
    // and across restarts!) so BOTH tools+system AND `# Environment` (~8,400+ tok) get disk-cached for instant cold starts!
    if (msgs.items.len >= 3 and
        std.mem.eql(u8, msgs.items[0].role, "system") and
        std.mem.eql(u8, msgs.items[1].role, "user") and
        std.mem.eql(u8, msgs.items[2].role, "system"))
    {
        std.mem.swap(ChatMessage, &msgs.items[1], &msgs.items[2]);
    } else if (msgs.items.len >= 2 and
        std.mem.eql(u8, msgs.items[0].role, "user") and
        std.mem.eql(u8, msgs.items[1].role, "system"))
    {
        std.mem.swap(ChatMessage, &msgs.items[0], &msgs.items[1]);
    }

    if (count_only) {
        const ps = try formatChatPromptWithTools(allocator, msgs.items, tools_list.items, no_think);
        defer allocator.free(ps);
        const pids = try session.tok.encode(allocator, ps);
        defer allocator.free(pids);
        const body = try std.fmt.allocPrint(allocator, "{{\"input_tokens\":{d}}}", .{pids.len});
        defer allocator.free(body);
        try sendJsonResponse(w, "200 OK", body);
        return;
    }

    const fitted = try fitHttpChatPromptToCtx(allocator, session.tok, msgs.items, tools_list.items, no_think, session.max_ctx);
    const prompt_str = fitted.prompt_str;
    var prompt_ids = fitted.prompt_ids;
    defer allocator.free(prompt_str);
    defer allocator.free(prompt_ids);

    var active_img_emb: if (builtin.os.tag == .macos) ?vision.VisionEmbedding else ?void = null;
    defer if (builtin.os.tag == .macos) {
        if (session.gpu_eng) |*gpu| gpu.clearEmbeddingOverride();
        if (active_img_emb) |*im| im.deinit(allocator);
    };
    if (latest_img_bytes) |ib| {
        active_img_emb = serve_vis.encodeAndBind(allocator, io, session, ib, &prompt_ids);
    }
    if (prompt_ids.len < fitted.orig_tokens) {
        std.debug.print(
            "[airmind-serve] Auto-trimmed oversized Anthropic payload: {d} -> {d}/{d} tok (kept head+tail)\n",
            .{ fitted.orig_tokens, prompt_ids.len, session.max_ctx },
        );
    }
    if (prompt_ids.len >= session.max_ctx) {
        try sendJsonResponse(w, "400 Bad Request", "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"Prompt exceeds context window\"}}");
        return;
    }

    _ = session.ensureServePrefixCached(io, prompt_str, prompt_ids) catch {};

    const msg_id = try std.fmt.allocPrint(allocator, "msg_airmind_{d}", .{req_id});
    defer allocator.free(msg_id);

    if (stream_mode) {
        try sendSseHeaders(w);

        try w.print(
            "event: message_start\ndata: {{\"type\":\"message_start\",\"message\":{{\"id\":\"{s}\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":",
            .{msg_id},
        );
        try writeJsonString(w, resp_model);
        try w.print(
            ",\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{{\"input_tokens\":{d},\"output_tokens\":0}}}}}}\n\n",
            .{prompt_ids.len},
        );
        try w.flush();

        var raw_reply: std.ArrayList(u8) = .empty;
        defer raw_reply.deinit(allocator);
        var streamed_len: usize = 0;
        var think_streamed: usize = 0;
        var in_think: bool = !no_think;
        var think_block_open: bool = false;
        var in_tool_call: bool = false;
        var text_block_open: bool = false;
        var next_block_idx: usize = 0;

        const AnthSseCtx = struct {
            w: *Io.Writer,
            allocator: Allocator,
            has_tools: bool,
            raw_reply: *std.ArrayList(u8),
            streamed_len: *usize,
            think_streamed: *usize,
            in_think: *bool,
            think_block_open: *bool,
            in_tool_call: *bool,
            text_block_open: *bool,
            next_block_idx: *usize,

            fn emitThinking(ctx: @This(), text: []const u8) !void {
                if (text.len == 0) return;
                if (!ctx.think_block_open.*) {
                    try ctx.w.print(
                        "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{d},\"content_block\":{{\"type\":\"thinking\",\"thinking\":\"\"}}}}\n\n",
                        .{ctx.next_block_idx.*},
                    );
                    ctx.think_block_open.* = true;
                }
                try ctx.w.print(
                    "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{d},\"delta\":{{\"type\":\"thinking_delta\",\"thinking\":",
                    .{ctx.next_block_idx.*},
                );
                try writeJsonString(ctx.w, text);
                try ctx.w.writeAll("}}\n\n");
                try ctx.w.flush();
            }

            fn closeThinkingBlock(ctx: @This()) !void {
                if (!ctx.think_block_open.*) return;
                try ctx.w.print(
                    "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{d},\"delta\":{{\"type\":\"signature_delta\",\"signature\":\"airmind\"}}}}\n\n" ++
                        "event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{d}}}\n\n",
                    .{ ctx.next_block_idx.*, ctx.next_block_idx.* },
                );
                try ctx.w.flush();
                ctx.think_block_open.* = false;
                ctx.next_block_idx.* += 1;
            }

            fn emitText(ctx: @This(), text: []const u8) !void {
                if (text.len == 0) return;
                if (!ctx.text_block_open.*) {
                    try ctx.w.print(
                        "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{d},\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}\n\n",
                        .{ctx.next_block_idx.*},
                    );
                    ctx.text_block_open.* = true;
                }
                try ctx.w.print(
                    "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{d},\"delta\":{{\"type\":\"text_delta\",\"text\":",
                    .{ctx.next_block_idx.*},
                );
                try writeJsonString(ctx.w, text);
                try ctx.w.writeAll("}}\n\n");
                try ctx.w.flush();
            }

            fn onChunk(ctx: @This(), chunk: []const u8) !void {
                if (!ctx.has_tools and !ctx.in_think.*) {
                    try ctx.emitText(chunk);
                    return;
                }
                try ctx.raw_reply.appendSlice(ctx.allocator, chunk);
                if (ctx.in_think.*) {
                    const full_t = ctx.raw_reply.items;
                    if (std.mem.indexOf(u8, full_t, "</think>")) |end_idx| {
                        if (end_idx > ctx.think_streamed.*) {
                            try ctx.emitThinking(full_t[ctx.think_streamed.*..end_idx]);
                            ctx.think_streamed.* = end_idx;
                        }
                        try ctx.closeThinkingBlock();
                        ctx.in_think.* = false;
                        var after = end_idx + "</think>".len;
                        while (after < full_t.len and (full_t[after] == '\r' or full_t[after] == '\n')) : (after += 1) {}
                        ctx.streamed_len.* = after;
                        if (!ctx.has_tools) {
                            if (after < full_t.len) {
                                try ctx.emitText(full_t[after..]);
                                ctx.streamed_len.* = full_t.len;
                            }
                            return;
                        }
                    } else {
                        const hold_t: usize = "</think>".len;
                        if (full_t.len > ctx.think_streamed.* + hold_t) {
                            const safe_t = validUtf8PrefixLen(full_t[ctx.think_streamed.* .. full_t.len - hold_t]);
                            if (safe_t > 0) {
                                try ctx.emitThinking(full_t[ctx.think_streamed.* .. ctx.think_streamed.* + safe_t]);
                                ctx.think_streamed.* += safe_t;
                            }
                        }
                        return;
                    }
                }
                if (!ctx.has_tools) {
                    const rem = ctx.raw_reply.items[ctx.streamed_len.*..];
                    if (rem.len > 0) {
                        try ctx.emitText(rem);
                        ctx.streamed_len.* = ctx.raw_reply.items.len;
                    }
                    return;
                }
                if (ctx.in_tool_call.*) return;

                const full = ctx.raw_reply.items;
                const tail = full[ctx.streamed_len.*..];
                if (findRealToolCallTag(full, ctx.streamed_len.*)) |tc_abs| {
                    const tc_rel = tc_abs - ctx.streamed_len.*;
                    if (tc_rel > 0) {
                        try ctx.emitText(tail[0..tc_rel]);
                        ctx.streamed_len.* += tc_rel;
                    }
                    ctx.in_tool_call.* = true;
                    return;
                }
                const hold: usize = "<tool_call>".len + 2;
                if (tail.len > hold) {
                    const safe = validUtf8PrefixLen(tail[0 .. tail.len - hold]);
                    if (safe > 0) {
                        try ctx.emitText(tail[0..safe]);
                        ctx.streamed_len.* += safe;
                    }
                }
            }
        };

        const actx = AnthSseCtx{
            .w = w,
            .allocator = allocator,
            .has_tools = has_tools,
            .raw_reply = &raw_reply,
            .streamed_len = &streamed_len,
            .think_streamed = &think_streamed,
            .in_think = &in_think,
            .think_block_open = &think_block_open,
            .in_tool_call = &in_tool_call,
            .text_block_open = &text_block_open,
            .next_block_idx = &next_block_idx,
        };

        const st = try session.generate(io, prompt_ids, params, actx, AnthSseCtx.onChunk);

        var stop_reason: []const u8 = if (std.mem.eql(u8, st.finish_reason, "length") or std.mem.eql(u8, st.finish_reason, "repeat_loop"))
            "max_tokens"
        else
            "end_turn";
        var n_tool_calls: usize = 0;

        if (in_think) {
            if (think_streamed < raw_reply.items.len) {
                try actx.emitThinking(raw_reply.items[think_streamed..]);
            }
            try actx.closeThinkingBlock();
        } else if (has_tools) {
            const split_a = splitThinkReply(raw_reply.items, !no_think);
            var parsed_reply = try parseQwen4ToolCalls(allocator, split_a.visible);
            defer parsed_reply.deinit(allocator);
            if (!in_tool_call and streamed_len < raw_reply.items.len) {
                try actx.emitText(raw_reply.items[streamed_len..]);
            }
            if (text_block_open) {
                try w.print("event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{d}}}\n\n", .{next_block_idx});
                text_block_open = false;
                next_block_idx += 1;
            }
            if (parsed_reply.tool_calls.len > 0) {
                n_tool_calls = parsed_reply.tool_calls.len;
                stop_reason = "tool_use";
                for (parsed_reply.tool_calls, 0..) |tc, tci| {
                    const bidx = next_block_idx;
                    next_block_idx += 1;
                    try w.print(
                        "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{d},\"content_block\":{{\"type\":\"tool_use\",\"id\":\"toolu_airmind_{d}_{d}\",\"name\":",
                        .{ bidx, req_id, tci },
                    );
                    try writeJsonString(w, tc.name);
                    try w.writeAll(",\"input\":{}}}\n\n");
                    try w.print(
                        "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{d},\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":",
                        .{bidx},
                    );
                    try writeJsonString(w, tc.arguments_json);
                    try w.writeAll("}}\n\n");
                    try w.print("event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{d}}}\n\n", .{bidx});
                    try w.flush();
                }
            }
        } else if (text_block_open) {
            try w.print("event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{d}}}\n\n", .{next_block_idx});
        }

        try w.print(
            "event: message_delta\ndata: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"{s}\",\"stop_sequence\":null}},\"usage\":{{\"output_tokens\":{d}}}}}\n\n" ++
                "event: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n",
            .{ stop_reason, st.completion_tokens },
        );
        try w.flush();

        const pre_tps = if (st.prefill_ms > 0) @as(f64, @floatFromInt(st.prefill_tokens)) / (st.prefill_ms / 1000.0) else 0.0;
        const dec_tps = if (st.decode_ms > 0) @as(f64, @floatFromInt(st.completion_tokens)) / (st.decode_ms / 1000.0) else 0.0;
        std.debug.print(
            "[airmind-serve] #{d} POST /v1/messages (stream) | cached={d} prefill={d} tok ({d:.1} tok/s) | decode={d} tok ({d:.1} tok/s) | tool_calls={d}\n",
            .{ req_id, st.cached_tokens, st.prefill_tokens, pre_tps, st.completion_tokens, dec_tps, n_tool_calls },
        );
    } else {
        var full_text: std.ArrayList(u8) = .empty;
        defer full_text.deinit(allocator);
        const CapCtx = struct {
            allocator: Allocator,
            buf: *std.ArrayList(u8),
            fn onChunk(ctx: @This(), chunk: []const u8) !void {
                try ctx.buf.appendSlice(ctx.allocator, chunk);
            }
        };
        const st = try session.generate(io, prompt_ids, params, CapCtx{ .allocator = allocator, .buf = &full_text }, CapCtx.onChunk);

        const split_ns = splitThinkReply(full_text.items, !no_think);
        var stop_reason: []const u8 = if (std.mem.eql(u8, st.finish_reason, "length") or std.mem.eql(u8, st.finish_reason, "repeat_loop"))
            "max_tokens"
        else
            "end_turn";
        var parsed_opt: ?ParsedAssistantReply = null;
        defer if (parsed_opt) |*p| p.deinit(allocator);
        if (has_tools) {
            parsed_opt = try parseQwen4ToolCalls(allocator, split_ns.visible);
            if (parsed_opt.?.tool_calls.len > 0) stop_reason = "tool_use";
        }
        const vis_text = if (parsed_opt) |p| p.visible_text else split_ns.visible;

        var aw: Io.Writer.Allocating = .init(allocator);
        defer aw.deinit();
        const jw = &aw.writer;
        try jw.print("{{\"id\":\"{s}\",\"type\":\"message\",\"role\":\"assistant\",\"model\":", .{msg_id});
        try writeJsonString(jw, resp_model);
        try jw.writeAll(",\"content\":[");
        var wrote_block = false;
        if (split_ns.thinking.len > 0) {
            try jw.writeAll("{\"type\":\"thinking\",\"thinking\":");
            try writeJsonString(jw, split_ns.thinking);
            try jw.writeAll(",\"signature\":\"airmind\"}");
            wrote_block = true;
        }
        if (vis_text.len > 0 or (!wrote_block and (parsed_opt == null or parsed_opt.?.tool_calls.len == 0))) {
            if (wrote_block) try jw.writeAll(",");
            try jw.writeAll("{\"type\":\"text\",\"text\":");
            try writeJsonString(jw, vis_text);
            try jw.writeAll("}");
            wrote_block = true;
        }
        if (parsed_opt) |p| {
            for (p.tool_calls, 0..) |tc, tci| {
                if (wrote_block) try jw.writeAll(",");
                try jw.print("{{\"type\":\"tool_use\",\"id\":\"toolu_airmind_{d}_{d}\",\"name\":", .{ req_id, tci });
                try writeJsonString(jw, tc.name);
                try jw.writeAll(",\"input\":");
                if (std.json.parseFromSlice(std.json.Value, allocator, tc.arguments_json, .{})) |pv| {
                    defer pv.deinit();
                    try writeJsonValue(jw, pv.value);
                } else |_| {
                    try jw.writeAll("{}");
                }
                try jw.writeAll("}");
                wrote_block = true;
            }
        }
        try jw.print(
            "],\"stop_reason\":\"{s}\",\"stop_sequence\":null,\"usage\":{{\"input_tokens\":{d},\"output_tokens\":{d}}}}}",
            .{ stop_reason, st.prompt_tokens, st.completion_tokens },
        );
        try sendJsonResponse(w, "200 OK", aw.written());

        const pre_tps = if (st.prefill_ms > 0) @as(f64, @floatFromInt(st.prefill_tokens)) / (st.prefill_ms / 1000.0) else 0.0;
        const dec_tps = if (st.decode_ms > 0) @as(f64, @floatFromInt(st.completion_tokens)) / (st.decode_ms / 1000.0) else 0.0;
        std.debug.print(
            "[airmind-serve] #{d} POST /v1/messages | cached={d} prefill={d} tok ({d:.1} tok/s) | decode={d} tok ({d:.1} tok/s)\n",
            .{ req_id, st.cached_tokens, st.prefill_tokens, pre_tps, st.completion_tokens, dec_tps },
        );
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

test "validUtf8PrefixLen holds back partial multi-byte UTF-8 sequences" {
    // "你好" = E4 BD A0 E5 A5 BD
    const full = "你好";
    try std.testing.expectEqual(@as(usize, 6), validUtf8PrefixLen(full));
    try std.testing.expectEqual(@as(usize, 3), validUtf8PrefixLen(full[0..4]));
    try std.testing.expectEqual(@as(usize, 3), validUtf8PrefixLen(full[0..5]));
    try std.testing.expectEqual(@as(usize, 0), validUtf8PrefixLen(full[0..2]));
    try std.testing.expectEqual(@as(usize, 5), validUtf8PrefixLen("hello"));
}

test "writeJsonString escapes quotes, backslashes, and control characters" {
    var aw: Io.Writer.Allocating = .init(std.testing.allocator);
    defer aw.deinit();
    try writeJsonString(&aw.writer, "hi \"zig\"\n\\ok\t");
    try std.testing.expectEqualStrings("\"hi \\\"zig\\\"\\n\\\\ok\\t\"", aw.written());
}

test "formatChatPrompt renders Qwen4 ChatML with and without thinking" {
    const msgs = [_]ChatMessage{
        .{ .role = "user", .content = "1+1=?" },
    };
    const p1 = try formatChatPrompt(std.testing.allocator, &msgs, true);
    defer std.testing.allocator.free(p1);
    try std.testing.expectEqualStrings(
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n1+1=?<|im_end|>\n<|im_start|>assistant\n<think></think>\n",
        p1,
    );
    const p2 = try formatChatPrompt(std.testing.allocator, &msgs, false);
    defer std.testing.allocator.free(p2);
    try std.testing.expectEqualStrings(
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\n1+1=?<|im_end|>\n<|im_start|>assistant\n<think>",
        p2,
    );
}

test "parseQwen4ToolCalls parses XML function calls and typed parameters" {
    const raw =
        "Let me inspect the workspace.\n" ++
        "<tool_call>\n<function=glob_files>\n<parameter=pattern>\n**/*.zig\n</parameter>\n" ++
        "<parameter=limit>\n20\n</parameter>\n<parameter=recursive>\ntrue\n</parameter>\n</function>\n</tool_call>";
    var res = try parseQwen4ToolCalls(std.testing.allocator, raw);
    defer res.deinit(std.testing.allocator);

    try std.testing.expectEqualStrings("Let me inspect the workspace.\n", res.visible_text);
    try std.testing.expectEqual(@as(usize, 1), res.tool_calls.len);
    try std.testing.expectEqualStrings("glob_files", res.tool_calls[0].name);
    try std.testing.expectEqualStrings("{\"pattern\":\"**/*.zig\",\"limit\":20,\"recursive\":true}", res.tool_calls[0].arguments_json);
    try std.testing.expect(!res.truncated_tool_call);

    // Truncated write_file missing </tool_call> must NOT execute a partial call missing content!
    const trunc = "<tool_call>\n<function=write_file>\n<parameter=path>\na.html\n</parameter>\n<parameter=content>\n<html>...";
    var tres = try parseQwen4ToolCalls(std.testing.allocator, trunc);
    defer tres.deinit(std.testing.allocator);
    try std.testing.expect(tres.truncated_tool_call);
    try std.testing.expectEqual(@as(usize, 0), tres.tool_calls.len);

    // Inline-code prose mention of `<tool_call>` must NOT be misclassified as a tool call!
    const prose = "It parses `<tool_call>` tags cleanly in streaming mode.";
    var pres = try parseQwen4ToolCalls(std.testing.allocator, prose);
    defer pres.deinit(std.testing.allocator);
    try std.testing.expect(!pres.truncated_tool_call);
    try std.testing.expectEqual(@as(usize, 0), pres.tool_calls.len);
    try std.testing.expectEqualStrings(prose, pres.visible_text);

    // Static system+tools prefix extraction covers multi-block system+tools and stops before `<fx-turn-context>`
    const fx_prompt = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>system\nStatic instructions...\n<fx-turn-context>\ncwd: /tmp\n</fx-turn-context><|im_end|>\n<|im_start|>user\nhello<|im_end|>\n";
    const cut = Session.findStaticSystemPrefixEnd(fx_prompt).?;
    try std.testing.expectEqualStrings("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>system\nStatic instructions...\n", fx_prompt[0..cut]);

    // L2 extended prefix extraction covers `<env>` and leading `<system-reminder>` blocks before user text
    const cc_prompt = "<|im_start|>system\nStatic tools...\n<env>cwd=/repo</env><|im_end|>\n<|im_start|>user\n<system-reminder>CLAUDE.md here</system-reminder>\n<system-reminder>git status</system-reminder>\nhello<|im_end|>\n";
    const cut_l1 = Session.findStaticSystemPrefixEnd(cc_prompt).?;
    try std.testing.expectEqualStrings("<|im_start|>system\nStatic tools...\n", cc_prompt[0..cut_l1]);
    const cut_l2 = Session.findExtendedSystemPrefixEnd(cc_prompt).?;
    try std.testing.expectEqualStrings("<|im_start|>system\nStatic tools...\n<env>cwd=/repo</env><|im_end|>\n<|im_start|>user\n<system-reminder>CLAUDE.md here</system-reminder>\n<system-reminder>git status</system-reminder>", cc_prompt[0..cut_l2]);

    // Head+tail truncation preserves start schema AND most recent tail entries!
    const mid_pad: [2000]u8 = @splat('x');
    const huge = "HEADER_JSON:" ++ &mid_pad ++ ":LATEST_10MIN_46259";
    const trimmed = try headTailTruncateUtf8(std.testing.allocator, huge, 400);
    defer std.testing.allocator.free(trimmed);
    try std.testing.expect(std.mem.startsWith(u8, trimmed, "HEADER_JSON:"));
    try std.testing.expect(std.mem.endsWith(u8, trimmed, ":LATEST_10MIN_46259"));
    try std.testing.expect(std.mem.indexOf(u8, trimmed, "truncated") != null);

    // Degenerate repeat loop detection (4x consecutive 5-token pattern)
    const loop_toks = [_]u32{ 1, 2, 3, 10, 20, 30, 40, 50, 10, 20, 30, 40, 50, 10, 20, 30, 40, 50, 10, 20, 30, 40, 50 };
    try std.testing.expect(hasDegenerateRepeatLoop(&loop_toks));
    const clean_toks = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20 };
    try std.testing.expect(!hasDegenerateRepeatLoop(&clean_toks));
}

test "utf8PopLastCodepoint, utf8DisplayWidth, and cursor boundaries handle CJK + ASCII" {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(std.testing.allocator);
    try buf.appendSlice(std.testing.allocator, "你a好");
    try std.testing.expectEqual(@as(usize, 5), utf8DisplayWidth(buf.items)); // 2 + 1 + 2
    try std.testing.expectEqual(@as(usize, 7), utf8DisplayWidth("\x1b[1;38;5;183mAgent> \x1b[0m"));
    const p1 = utf8PrevBoundary(buf.items, buf.items.len);
    try std.testing.expectEqualStrings("你a", buf.items[0..p1]);
    const p2 = utf8PrevBoundary(buf.items, p1);
    try std.testing.expectEqualStrings("你", buf.items[0..p2]);
    try std.testing.expectEqual(p1, utf8NextBoundary(buf.items, p2));

    try std.testing.expect(utf8PopLastCodepoint(&buf));
    try std.testing.expectEqualStrings("你a", buf.items);
    try std.testing.expect(utf8PopLastCodepoint(&buf));
    try std.testing.expectEqualStrings("你", buf.items);
    try std.testing.expect(utf8PopLastCodepoint(&buf));
    try std.testing.expectEqualStrings("", buf.items);
    try std.testing.expect(!utf8PopLastCodepoint(&buf));
}

test "compactHistoryStage shrinks old tool outputs and drops oldest turns" {
    const allocator = std.testing.allocator;
    var hist: std.ArrayList(ChatMessage) = .empty;
    defer {
        freeChatHistory(allocator, &hist);
        hist.deinit(allocator);
    }
    try hist.append(allocator, .{ .role = "system", .content = try allocator.dupe(u8, "sys") });
    try hist.append(allocator, .{ .role = "user", .content = try allocator.dupe(u8, "turn1") });
    const big = try allocator.alloc(u8, 600);
    @memset(big, 'x');
    try hist.append(allocator, .{ .role = "tool", .content = big });
    try hist.append(allocator, .{ .role = "tool", .content = try allocator.dupe(u8, "recent1") });
    try hist.append(allocator, .{ .role = "tool", .content = try allocator.dupe(u8, "recent2") });
    try hist.append(allocator, .{ .role = "user", .content = try allocator.dupe(u8, "turn2") });
    try hist.append(allocator, .{ .role = "assistant", .content = try allocator.dupe(u8, "ans2") });

    const freed1 = try compactHistoryStage(allocator, &hist, false);
    try std.testing.expect(freed1 > 300);
    try std.testing.expect(std.mem.startsWith(u8, hist.items[2].content, "[compacted earlier tool output"));
    try std.testing.expectEqualStrings("recent2", hist.items[4].content);

    const before_len = hist.items.len;
    _ = try compactHistoryStage(allocator, &hist, true);
    try std.testing.expect(hist.items.len < before_len);
    try std.testing.expectEqualStrings("sys", hist.items[0].content);
}

test "calcVisualPos tracks explicit newlines, CJK widths, and deferred wrap accurately" {
    // Prompt "Agent> " (width 7) + 3 explicit lines on 80-col terminal
    const p1 = calcVisualPos(7, "line1\n你好\nend", 80);
    try std.testing.expectEqual(@as(usize, 2), p1.row);
    try std.testing.expectEqual(@as(usize, 3), p1.col);
    try std.testing.expect(!p1.deferred_wrap);

    // Exact fill of 10-col row sets deferred_wrap on row 0, and following '\n' moves only 1 row to row 1 col 0
    const p2 = calcVisualPos(2, "12345678", 10);
    try std.testing.expectEqual(@as(usize, 0), p2.row);
    try std.testing.expectEqual(@as(usize, 10), p2.col);
    try std.testing.expect(p2.deferred_wrap);

    const p3 = calcVisualPos(2, "12345678\nab", 10);
    try std.testing.expectEqual(@as(usize, 1), p3.row);
    try std.testing.expectEqual(@as(usize, 2), p3.col);
    try std.testing.expect(!p3.deferred_wrap);

    const s1 = splitThinkReply("step 1\n</think>\n\nFinal answer", true);
    try std.testing.expectEqualStrings("step 1", s1.thinking);
    try std.testing.expectEqualStrings("Final answer", s1.visible);
    const s2 = splitThinkReply("Direct answer", false);
    try std.testing.expectEqualStrings("", s2.thinking);
    try std.testing.expectEqualStrings("Direct answer", s2.visible);
}

test "parseToolChoice handles OpenAI and Anthropic tool_choice modes" {
    const allocator = std.testing.allocator;

    const cases = [_]struct { json: []const u8, expect: []const u8 }{
        .{ .json = "{}", .expect = "auto" },
        .{ .json = "{\"tool_choice\":\"none\"}", .expect = "none" },
        .{ .json = "{\"tool_choice\":\"auto\"}", .expect = "auto" },
        .{ .json = "{\"tool_choice\":\"required\"}", .expect = "auto" },
        .{ .json = "{\"tool_choice\":{\"type\":\"none\"}}", .expect = "none" },
        .{ .json = "{\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"}}}", .expect = "only:get_weather" },
        .{ .json = "{\"tool_choice\":{\"type\":\"tool\",\"name\":\"web_fetch\"}}", .expect = "only:web_fetch" },
    };
    for (cases) |tc| {
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, tc.json, .{});
        defer parsed.deinit();
        const mode = parseToolChoice(parsed.value.object);
        if (std.mem.eql(u8, tc.expect, "auto")) {
            try std.testing.expect(mode == .auto);
        } else if (std.mem.eql(u8, tc.expect, "none")) {
            try std.testing.expect(mode == .none);
        } else if (std.mem.startsWith(u8, tc.expect, "only:")) {
            try std.testing.expect(mode == .only_name);
            try std.testing.expectEqualStrings(tc.expect[5..], mode.only_name);
        }
    }
}

test "decodeBase64Image handles raw base64 and data URIs with embedded whitespace" {
    const allocator = std.testing.allocator;
    const raw_b64 = (try decodeBase64Image(allocator, "data:image/png;base64,aGVs\nbG8=")).?;
    defer allocator.free(raw_b64);
    try std.testing.expectEqualStrings("hello", raw_b64);
    const plain = (try decodeBase64Image(allocator, "aGVsbG8=")).?;
    defer allocator.free(plain);
    try std.testing.expectEqualStrings("hello", plain);
}
