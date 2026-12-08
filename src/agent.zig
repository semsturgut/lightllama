const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const Io = std.Io;

/// Tokyo Night / Catppuccin-inspired 256-color ANSI palette (works on macOS Terminal.app, iTerm2,
/// Ghostty, Warp, WezTerm, VS Code). Automatically degrades to empty strings when piped or `NO_COLOR` is set.
pub const Theme = struct {
    reset: []const u8 = "",
    dim: []const u8 = "",
    cyan: []const u8 = "",
    cyan_b: []const u8 = "",
    purple_b: []const u8 = "",
    gold_b: []const u8 = "",
    green_b: []const u8 = "",
    red_b: []const u8 = "",
    teal: []const u8 = "",
    blue: []const u8 = "",

    pub fn detect(fd: c_int) Theme {
        if (builtin.os.tag == .windows) return .{};
        if (std.c.isatty(fd) == 0) return .{};
        if (std.c.getenv("NO_COLOR") != null) return .{};
        return .{
            .reset = "\x1b[0m",
            .dim = "\x1b[38;5;244m",
            .cyan = "\x1b[38;5;81m",
            .cyan_b = "\x1b[1;38;5;81m",
            .purple_b = "\x1b[1;38;5;183m",
            .gold_b = "\x1b[1;38;5;222m",
            .green_b = "\x1b[1;38;5;114m",
            .red_b = "\x1b[1;38;5;210m",
            .teal = "\x1b[38;5;79m",
            .blue = "\x1b[38;5;111m",
        };
    }
};

extern "c" fn getcwd(buf: [*]u8, size: usize) ?[*:0]u8;
extern "c" fn popen(command: [*:0]const u8, mode: [*:0]const u8) ?*anyopaque;
extern "c" fn pclose(stream: *anyopaque) c_int;
extern "c" fn fread(ptr: [*]u8, size: usize, nmemb: usize, stream: *anyopaque) usize;
extern "c" fn time(tloc: ?*i64) i64;

fn formatEpochDate(buf: *[16]u8, epoch_sec: i64, include_year: bool) []const u8 {
    // Howard Hinnant civil_from_days algorithm (exact UTC calendar date, zero libc struct_tm ABI!)
    const z = @divFloor(epoch_sec, 86400) + 719468;
    const era = @divFloor(if (z >= 0) z else z - 146096, 146097);
    const doe: u64 = @intCast(z - era * 146097);
    const yoe: u64 = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    const y0: i64 = @as(i64, @intCast(yoe)) + era * 400;
    const doy: u64 = doe - (365 * yoe + yoe / 4 - yoe / 100);
    const mp: u64 = (5 * doy + 2) / 153;
    const d: u64 = doy - (153 * mp + 2) / 5 + 1;
    const m: u64 = if (mp < 10) mp + 3 else mp - 9;
    const y: i64 = y0 + @as(i64, if (m <= 2) 1 else 0);
    if (include_year) {
        return std.fmt.bufPrint(buf, "{d:0>4}-{d:0>2}-{d:0>2}", .{ @as(u64, @intCast(y)), m, d }) catch "1970-01-01";
    }
    return std.fmt.bufPrint(buf, "{d:0>2}-{d:0>2}", .{ m, d }) catch "01-01";
}

/// Compact Qwen4-native OpenAI function schemas for the built-in local coding + web agent.
pub const AGENT_TOOLS_JSON = [_][]const u8{
    "{\"type\":\"function\",\"function\":{\"name\":\"list_files\",\"description\":\"List files (with file sizes) and directories under a path (skips .git, .zig-cache, node_modules).\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"description\":\"Directory path (default '.')\"},\"max_depth\":{\"type\":\"integer\",\"description\":\"Max recursion depth 1..5 (default 3)\"}}}}}",
    "{\"type\":\"function\",\"function\":{\"name\":\"read_outline\",\"description\":\"Fast structural outline (header comments, classes, structs, functions, headings + line numbers) for a single file OR an entire directory. Use this FIRST to understand a codebase with 10x fewer tokens before calling read_file.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"description\":\"File or directory path (default '.')\"},\"max_files\":{\"type\":\"integer\",\"description\":\"Max files when path is a directory, 1..40 (default 20)\"}}}}}",
    "{\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"description\":\"Read compact line-numbered text from a specific file range.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"description\":\"File path\"},\"start_line\":{\"type\":\"integer\",\"description\":\"1-based start line (default 1)\"},\"line_count\":{\"type\":\"integer\",\"description\":\"Lines to read, max 200 (default 60)\"}},\"required\":[\"path\"]}}}",
    "{\"type\":\"function\",\"function\":{\"name\":\"grep_files\",\"description\":\"Search files recursively for literal text (not regex). Supports optional filename glob filter and context lines.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"pattern\":{\"type\":\"string\",\"description\":\"Exact literal substring to find\"},\"path\":{\"type\":\"string\",\"description\":\"File or directory to search (default '.')\"},\"include\":{\"type\":\"string\",\"description\":\"Optional filename glob filter, e.g. '*.zig' or '*.py'\"},\"context_lines\":{\"type\":\"integer\",\"description\":\"Optional context lines before/after each match, 0..3 (default 0)\"}},\"required\":[\"pattern\"]}}}",
    "{\"type\":\"function\",\"function\":{\"name\":\"web_search\",\"description\":\"Search the web for live information, prices, news, or documentation (no API key required).\",\"parameters\":{\"type\":\"object\",\"properties\":{\"query\":{\"type\":\"string\",\"description\":\"Search query\"}},\"required\":[\"query\"]}}}",
    "{\"type\":\"function\",\"function\":{\"name\":\"web_fetch\",\"description\":\"Fetch a public http(s) URL or JSON API and return clean readable text.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"url\":{\"type\":\"string\",\"description\":\"Public http:// or https:// URL\"}},\"required\":[\"url\"]}}}",
    "{\"type\":\"function\",\"function\":{\"name\":\"plot_chart\",\"description\":\"Render a clean Unicode/ASCII trend bar chart and sparkline in the terminal from numeric data points (labels may be strings or Unix ms timestamps).\",\"parameters\":{\"type\":\"object\",\"properties\":{\"title\":{\"type\":\"string\",\"description\":\"Chart title\"},\"labels\":{\"type\":\"array\",\"items\":{\"type\":\"string\"},\"description\":\"X-axis labels (e.g. dates or Unix ms timestamps)\"},\"values\":{\"type\":\"array\",\"items\":{\"type\":\"number\"},\"description\":\"Numeric values matching labels\"},\"unit\":{\"type\":\"string\",\"description\":\"Optional unit prefix/suffix (e.g. USD)\"}},\"required\":[\"title\",\"labels\",\"values\"]}}}",
    "{\"type\":\"function\",\"function\":{\"name\":\"write_file\",\"description\":\"Create or overwrite a file with the given full content (automatically creates missing parent directories).\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"description\":\"File path\"},\"content\":{\"type\":\"string\",\"description\":\"Complete file content\"}},\"required\":[\"path\",\"content\"]}}}",
    "{\"type\":\"function\",\"function\":{\"name\":\"edit_file\",\"description\":\"Replace old_string with new_string in an existing file. old_string must match exactly once.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"description\":\"File path\"},\"old_string\":{\"type\":\"string\",\"description\":\"Exact existing text to replace\"},\"new_string\":{\"type\":\"string\",\"description\":\"Replacement text\"}},\"required\":[\"path\",\"old_string\",\"new_string\"]}}}",
    "{\"type\":\"function\",\"function\":{\"name\":\"run_shell\",\"description\":\"Run a shell command in the current workspace and return combined stdout/stderr and exit code.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\",\"description\":\"Shell command to execute\"}},\"required\":[\"command\"]}}}",
};

pub fn isMutatingTool(name: []const u8) bool {
    return std.mem.eql(u8, name, "write_file") or
        std.mem.eql(u8, name, "edit_file") or
        std.mem.eql(u8, name, "run_shell");
}

pub fn getCwdBuf(buf: []u8) []const u8 {
    const res = getcwd(buf.ptr, buf.len) orelse return ".";
    return std.mem.sliceTo(res, 0);
}

pub fn buildAgentSystemPrompt(allocator: Allocator, user_system: ?[]const u8) ![]u8 {
    var cwd_buf: [1024]u8 = undefined;
    const cwd = getCwdBuf(&cwd_buf);
    var date_buf: [16]u8 = undefined;
    const today_utc = formatEpochDate(&date_buf, time(null), true);
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(allocator);
    if (user_system) |sp| {
        try buf.appendSlice(allocator, sp);
        try buf.appendSlice(allocator, "\n\n");
    }
    try buf.appendSlice(allocator,
        "You are AirMind, a fast local coding agent running directly on the user's machine.\n" ++
            "Today (UTC): ",
    );
    try buf.appendSlice(allocator, today_utc);
    try buf.appendSlice(allocator, "\nWorkspace: ");
    try buf.appendSlice(allocator, cwd);
    try buf.appendSlice(allocator,
        "\nRules:\n" ++
            "- Reply directly, concisely, and in the user's language.\n" ++
            "- Use tools only when needed: answer general questions, creative writing, translations, and short code snippets directly in text. Only call write_file/edit_file when the user asks to create, edit, or save a file/project/demo (write_file auto-creates parent directories).\n" ++
            "- For codebase exploration, use list_files/read_outline/grep_files before read_file; prefer file tools over run_shell for reading.\n" ++
            "- For live facts, prices, news, or weather, use web_search/web_fetch (for crypto trends, Binance klines + plot_chart); never fabricate values not seen in tool output.",
    );
    return buf.toOwnedSlice(allocator);
}

pub const ToolExecResult = struct {
    output: []u8,
    display: ?[]u8 = null, // optional rich terminal output (e.g. Unicode chart) shown directly to user
    ok: bool,
    summary: []u8,

    pub fn deinit(self: *ToolExecResult, allocator: Allocator) void {
        allocator.free(self.output);
        if (self.display) |d| allocator.free(d);
        allocator.free(self.summary);
    }
};

fn getStrArg(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = obj.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

fn getIntArg(obj: std.json.ObjectMap, key: []const u8, default_val: i64) i64 {
    const v = obj.get(key) orelse return default_val;
    return switch (v) {
        .integer => |i| i,
        .float => |f| @intFromFloat(f),
        .string => |s| std.fmt.parseInt(i64, s, 10) catch default_val,
        else => default_val,
    };
}

/// Produce a short one-line human-readable preview for approval prompts.
pub fn formatToolPreview(allocator: Allocator, name: []const u8, args_json: []const u8) ![]u8 {
    if (std.json.parseFromSlice(std.json.Value, allocator, args_json, .{ .duplicate_field_behavior = .use_last })) |parsed| {
        defer parsed.deinit();
        if (parsed.value == .object) {
            const obj = parsed.value.object;
            if (std.mem.eql(u8, name, "plot_chart")) {
                const title = getStrArg(obj, "title") orelse "Trend Chart";
                const n_pts: usize = if (obj.get("values")) |vv| (if (vv == .array) vv.array.items.len else 0) else 0;
                return std.fmt.allocPrint(allocator, "plot_chart: \"{s}\" ({d} pts)", .{ title, n_pts });
            }
            if (std.mem.eql(u8, name, "run_shell")) {
                const cmd = getStrArg(obj, "command") orelse "";
                return std.fmt.allocPrint(allocator, "run_shell: {s}", .{cmd});
            }
            if (std.mem.eql(u8, name, "write_file")) {
                const p = getStrArg(obj, "path") orelse "";
                const content = getStrArg(obj, "content") orelse "";
                return std.fmt.allocPrint(allocator, "write_file: {s} ({d} bytes)", .{ p, content.len });
            }
            if (std.mem.eql(u8, name, "edit_file")) {
                const p = getStrArg(obj, "path") orelse "";
                const old_s = getStrArg(obj, "old_string") orelse "";
                const new_s = getStrArg(obj, "new_string") orelse "";
                return std.fmt.allocPrint(allocator, "edit_file: {s} (-{d}/+{d} bytes)", .{ p, old_s.len, new_s.len });
            }
        }
    } else |_| {}
    const trunc = @min(args_json.len, 120);
    return std.fmt.allocPrint(allocator, "{s}({s})", .{ name, args_json[0..trunc] });
}

/// Execute one built-in agent tool call.
pub fn executeTool(allocator: Allocator, io: Io, name: []const u8, args_json: []const u8) !ToolExecResult {
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, args_json, .{ .duplicate_field_behavior = .use_last }) catch |err| {
        return .{
            .output = try std.fmt.allocPrint(allocator, "Error: invalid JSON arguments ({s}): {s}", .{ @errorName(err), args_json }),
            .ok = false,
            .summary = try std.fmt.allocPrint(allocator, "invalid JSON arguments ({s})", .{@errorName(err)}),
        };
    };
    defer parsed.deinit();
    if (parsed.value != .object) {
        return .{
            .output = try allocator.dupe(u8, "Error: tool arguments must be a JSON object"),
            .ok = false,
            .summary = try allocator.dupe(u8, "arguments not object"),
        };
    }
    const obj = parsed.value.object;

    if (std.mem.eql(u8, name, "list_files")) return toolListFiles(allocator, io, obj);
    if (std.mem.eql(u8, name, "read_outline")) return toolReadOutline(allocator, io, obj);
    if (std.mem.eql(u8, name, "read_file")) return toolReadFile(allocator, io, obj);
    if (std.mem.eql(u8, name, "grep_files")) return toolGrepFiles(allocator, io, obj);
    if (std.mem.eql(u8, name, "web_search")) return toolWebSearch(allocator, obj);
    if (std.mem.eql(u8, name, "web_fetch")) return toolWebFetch(allocator, obj);
    if (std.mem.eql(u8, name, "plot_chart")) return toolPlotChart(allocator, obj);
    if (std.mem.eql(u8, name, "write_file")) return toolWriteFile(allocator, io, obj);
    if (std.mem.eql(u8, name, "edit_file")) return toolEditFile(allocator, io, obj);
    if (std.mem.eql(u8, name, "run_shell")) return toolRunShell(allocator, obj);

    return .{
        .output = try std.fmt.allocPrint(allocator, "Error: unknown tool '{s}'", .{name}),
        .ok = false,
        .summary = try std.fmt.allocPrint(allocator, "unknown tool '{s}'", .{name}),
    };
}

fn shouldSkipDir(name: []const u8) bool {
    return std.mem.eql(u8, name, ".git") or
        std.mem.eql(u8, name, ".zig-cache") or
        std.mem.eql(u8, name, "node_modules") or
        std.mem.eql(u8, name, "__pycache__") or
        std.mem.eql(u8, name, ".DS_Store");
}

const DirItem = struct {
    name: []u8,
    is_dir: bool,
};

fn listDirRec(
    allocator: Allocator,
    io: Io,
    dir: Io.Dir,
    rel_prefix: []const u8,
    depth: usize,
    max_depth: usize,
    out: *std.ArrayList(u8),
    count: *usize,
    max_entries: usize,
) !void {
    if (depth > max_depth or count.* >= max_entries) return;

    var items: std.ArrayList(DirItem) = .empty;
    defer {
        for (items.items) |it| allocator.free(it.name);
        items.deinit(allocator);
    }

    var it = dir.iterate();
    while (try it.next(io)) |ent| {
        if (shouldSkipDir(ent.name)) continue;
        try items.append(allocator, .{
            .name = try allocator.dupe(u8, ent.name),
            .is_dir = (ent.kind == .directory),
        });
    }

    std.mem.sort(DirItem, items.items, {}, struct {
        fn lt(_: void, a: DirItem, b: DirItem) bool {
            return std.mem.order(u8, a.name, b.name) == .lt;
        }
    }.lt);

    for (items.items) |item| {
        if (count.* >= max_entries) break;
        const disp = if (rel_prefix.len == 0)
            try allocator.dupe(u8, item.name)
        else
            try std.fmt.allocPrint(allocator, "{s}/{s}", .{ rel_prefix, item.name });
        defer allocator.free(disp);

        try out.appendSlice(allocator, disp);
        if (item.is_dir) {
            try out.append(allocator, '/');
        } else if (dir.statFile(io, item.name, .{})) |st| {
            var sbuf: [32]u8 = undefined;
            const sz = st.size;
            const sz_str = if (sz >= 1024 * 1024 * 1024)
                std.fmt.bufPrint(&sbuf, " ({d:.1} GB)", .{@as(f64, @floatFromInt(sz)) / (1024.0 * 1024.0 * 1024.0)}) catch ""
            else if (sz >= 1024 * 1024)
                std.fmt.bufPrint(&sbuf, " ({d:.1} MB)", .{@as(f64, @floatFromInt(sz)) / (1024.0 * 1024.0)}) catch ""
            else if (sz >= 1024)
                std.fmt.bufPrint(&sbuf, " ({d} KB)", .{sz / 1024}) catch ""
            else
                std.fmt.bufPrint(&sbuf, " ({d} B)", .{sz}) catch "";
            try out.appendSlice(allocator, sz_str);
        } else |_| {}
        try out.append(allocator, '\n');
        count.* += 1;

        if (item.is_dir and depth < max_depth and !std.mem.eql(u8, item.name, "zig-out")) {
            var sub = dir.openDir(io, item.name, .{ .iterate = true }) catch continue;
            defer sub.close(io);
            try listDirRec(allocator, io, sub, disp, depth + 1, max_depth, out, count, max_entries);
        }
    }
}

fn toolListFiles(allocator: Allocator, io: Io, obj: std.json.ObjectMap) !ToolExecResult {
    const raw_path = getStrArg(obj, "path") orelse ".";
    const path = if (raw_path.len == 0) "." else std.mem.trimEnd(u8, raw_path, "/");
    const eff_path = if (path.len == 0) "/" else path;
    const max_depth_i = getIntArg(obj, "max_depth", 3);
    const max_depth: usize = @intCast(@max(@as(i64, 1), @min(@as(i64, 5), max_depth_i)));

    var dir = Io.Dir.cwd().openDir(io, eff_path, .{ .iterate = true }) catch |err| {
        return .{
            .output = try std.fmt.allocPrint(allocator, "Error: cannot open directory '{s}': {s}", .{ eff_path, @errorName(err) }),
            .ok = false,
            .summary = try std.fmt.allocPrint(allocator, "cannot open '{s}'", .{eff_path}),
        };
    };
    defer dir.close(io);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var count: usize = 0;
    const max_entries: usize = 200;

    try listDirRec(allocator, io, dir, "", 1, max_depth, &out, &count, max_entries);
    if (count >= max_entries) {
        try out.appendSlice(allocator, "... (truncated at 200 entries)\n");
    }
    if (out.items.len == 0) {
        try out.appendSlice(allocator, "(empty directory)\n");
    }
    return .{
        .output = try out.toOwnedSlice(allocator),
        .ok = true,
        .summary = try std.fmt.allocPrint(allocator, "{d} entries", .{count}),
    };
}

fn readWholeFile(allocator: Allocator, io: Io, path: []const u8, max_bytes: usize) ![]u8 {
    var file = try Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const stat = try file.stat(io);
    const sz: usize = @intCast(@min(stat.size, @as(u64, max_bytes)));
    const buf = try allocator.alloc(u8, sz);
    errdefer allocator.free(buf);
    var off: usize = 0;
    while (off < sz) {
        const n = try file.readPositionalAll(io, buf[off..], @intCast(off));
        if (n == 0) break;
        off += n;
    }
    if (off == sz) return buf;
    return try allocator.realloc(buf, off);
}

fn startsWithAny(s: []const u8, prefixes: []const []const u8) bool {
    for (prefixes) |p| {
        if (std.mem.startsWith(u8, s, p)) return true;
    }
    return false;
}

fn isOutlineSymbolLine(raw_line: []const u8) bool {
    const trimmed = std.mem.trim(u8, raw_line, " \t\r");
    if (trimmed.len < 3) return false;
    const indent = raw_line.len - std.mem.trimStart(u8, raw_line, " \t").len;

    // Markdown headings
    if (std.mem.startsWith(u8, trimmed, "# ") or
        std.mem.startsWith(u8, trimmed, "## ") or
        std.mem.startsWith(u8, trimmed, "### ")) return true;

    // Ignore comments
    if (std.mem.startsWith(u8, trimmed, "//") or
        std.mem.startsWith(u8, trimmed, "/*") or
        std.mem.startsWith(u8, trimmed, "*")) return false;

    // Skip trivial imports
    if (std.mem.indexOf(u8, trimmed, "@import(") != null) return false;

    // Multi-language declaration prefixes (Zig, Rust, Go, Python, JS/TS, C/C++/Metal/ObjC, Java/C#/Kotlin/Swift, Ruby/Elixir/Shell)
    if (indent <= 4) {
        if (startsWithAny(trimmed, &.{
            "pub fn ",        "fn ",              "pub async fn ",  "async fn ",
            "pub struct ",    "struct ",          "pub enum ",      "enum ",
            "pub trait ",     "trait ",           "impl ",          "pub mod ",
            "func ",          "type ",            "def ",           "async def ",
            "class ",         "module ",          "defmodule ",     "export ",
            "function ",      "async function ",  "interface ",     "kernel void ",
            "namespace ",     "@interface ",      "@implementation ", "@protocol ",
            "protocol ",      "extension ",       "fun ",           "pub const ",
            "pub var ",       "test \"",
        })) {
            if ((std.mem.startsWith(u8, trimmed, "pub const ") or std.mem.startsWith(u8, trimmed, "pub var ")) and indent > 0) {
                return std.mem.indexOf(u8, trimmed, "struct") != null or
                    std.mem.indexOf(u8, trimmed, "enum") != null or
                    std.mem.indexOf(u8, trimmed, "union") != null;
            }
            return true;
        }
        if (startsWithAny(trimmed, &.{ "public ", "private ", "protected ", "internal ", "open ", "static ", "inline " })) {
            if (std.mem.indexOf(u8, trimmed, "class ") != null or
                std.mem.indexOf(u8, trimmed, "interface ") != null or
                std.mem.indexOf(u8, trimmed, "struct ") != null or
                std.mem.indexOf(u8, trimmed, "enum ") != null or
                (std.mem.indexOfScalar(u8, trimmed, '(') != null and std.mem.indexOfScalar(u8, trimmed, ';') == null))
            {
                return true;
            }
        }
        if (indent == 0) {
            if (trimmed[0] == '[' and trimmed[trimmed.len - 1] == ']') return true;
            if (std.mem.indexOf(u8, trimmed, "() {") != null) return true;
            if (std.mem.indexOfScalar(u8, trimmed, '(') != null and
                std.mem.indexOfScalar(u8, trimmed, ';') == null and
                (trimmed[trimmed.len - 1] == '{' or trimmed[trimmed.len - 1] == ')') and
                !startsWithAny(trimmed, &.{ "if ", "if(", "for ", "for(", "while ", "while(", "switch ", "switch(", "return " }))
            {
                return true;
            }
        }
    }
    return false;
}

fn appendFileOutline(
    allocator: Allocator,
    io: Io,
    out: *std.ArrayList(u8),
    path: []const u8,
    max_symbols: usize,
    max_total_bytes: usize,
) !bool {
    if (out.items.len >= max_total_bytes) return false;
    const data = readWholeFile(allocator, io, path, 2 * 1024 * 1024) catch return false;
    defer allocator.free(data);

    const chk = @min(data.len, 1024);
    if (std.mem.indexOfScalar(u8, data[0..chk], 0) != null) return false;

    var total_lines: usize = 0;
    var header_comments: std.ArrayList([]const u8) = .empty;
    defer header_comments.deinit(allocator);
    const SymLine = struct { line: usize, text: []const u8 };
    var pub_syms: std.ArrayList(SymLine) = .empty;
    defer pub_syms.deinit(allocator);
    var syms: std.ArrayList(SymLine) = .empty;
    defer syms.deinit(allocator);
    var fallback: std.ArrayList(SymLine) = .empty;
    defer fallback.deinit(allocator);

    var it = std.mem.splitScalar(u8, data, '\n');
    while (it.next()) |raw| {
        total_lines += 1;
        const trimmed = std.mem.trim(u8, raw, " \t\r");
        if (trimmed.len == 0) continue;

        if (total_lines <= 12 and header_comments.items.len < 2 and
            (std.mem.startsWith(u8, trimmed, "///") or
                std.mem.startsWith(u8, trimmed, "//") or
                std.mem.startsWith(u8, trimmed, "# ")))
        {
            const clean = std.mem.trimStart(u8, trimmed, "/# ");
            if (clean.len >= 6 and !std.mem.startsWith(u8, clean, "===") and !std.mem.startsWith(u8, clean, "---")) {
                try header_comments.append(allocator, clean[0..@min(clean.len, 96)]);
            }
        }

        if (isOutlineSymbolLine(raw)) {
            const is_public = startsWithAny(trimmed, &.{ "pub ", "export ", "public ", "kernel ", "class ", "struct ", "interface ", "@interface ", "# ", "## " });
            if (is_public and pub_syms.items.len < max_symbols) {
                try pub_syms.append(allocator, .{ .line = total_lines, .text = trimmed[0..@min(trimmed.len, 96)] });
            }
            if (syms.items.len < max_symbols) {
                try syms.append(allocator, .{ .line = total_lines, .text = trimmed[0..@min(trimmed.len, 96)] });
            }
        } else if (fallback.items.len < 8 and raw.len > 0 and raw[0] != ' ' and raw[0] != '\t' and raw[0] != '}' and raw[0] != ')') {
            try fallback.append(allocator, .{ .line = total_lines, .text = trimmed[0..@min(trimmed.len, 96)] });
        }
    }

    var hbuf: [256]u8 = undefined;
    const hdr = try std.fmt.bufPrint(&hbuf, "== {s} ({d} lines) ==\n", .{ path, total_lines });
    try out.appendSlice(allocator, hdr);
    for (header_comments.items) |hc| {
        try out.appendSlice(allocator, "  # ");
        try out.appendSlice(allocator, hc);
        try out.append(allocator, '\n');
    }

    const chosen = if (pub_syms.items.len >= 3) pub_syms.items else if (syms.items.len > 0) syms.items else fallback.items;
    for (chosen) |s| {
        if (out.items.len >= max_total_bytes) break;
        var lbuf: [32]u8 = undefined;
        const lp = try std.fmt.bufPrint(&lbuf, "  L{d}: ", .{s.line});
        try out.appendSlice(allocator, lp);
        try out.appendSlice(allocator, s.text);
        try out.append(allocator, '\n');
    }
    return true;
}

fn collectFilesForOutline(
    allocator: Allocator,
    io: Io,
    rel_dir: []const u8,
    depth: usize,
    max_depth: usize,
    files: *std.ArrayList([]u8),
    max_files: usize,
) !void {
    if (files.items.len >= max_files) return;
    var dir = Io.Dir.cwd().openDir(io, rel_dir, .{ .iterate = true }) catch return;
    defer dir.close(io);

    var names: std.ArrayList([]u8) = .empty;
    defer {
        for (names.items) |n| allocator.free(n);
        names.deinit(allocator);
    }
    var kinds: std.ArrayList(Io.File.Kind) = .empty;
    defer kinds.deinit(allocator);

    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind == .directory and shouldSkipDir(entry.name)) continue;
        if (entry.kind == .file and entry.name.len > 0 and entry.name[0] == '.') continue;
        try names.append(allocator, try allocator.dupe(u8, entry.name));
        try kinds.append(allocator, entry.kind);
    }

    var i: usize = 0;
    while (i < names.items.len) : (i += 1) {
        var j: usize = i + 1;
        while (j < names.items.len) : (j += 1) {
            if (std.mem.order(u8, names.items[j], names.items[i]) == .lt) {
                std.mem.swap([]u8, &names.items[i], &names.items[j]);
                std.mem.swap(Io.File.Kind, &kinds.items[i], &kinds.items[j]);
            }
        }
    }

    for (names.items, kinds.items) |name, kind| {
        if (files.items.len >= max_files) break;
        const full = if (std.mem.eql(u8, rel_dir, "."))
            try allocator.dupe(u8, name)
        else
            try std.fmt.allocPrint(allocator, "{s}/{s}", .{ rel_dir, name });
        if (kind == .directory) {
            defer allocator.free(full);
            if (depth + 1 < max_depth) {
                try collectFilesForOutline(allocator, io, full, depth + 1, max_depth, files, max_files);
            }
        } else if (kind == .file) {
            if (std.mem.endsWith(u8, name, ".gif") or
                std.mem.endsWith(u8, name, ".png") or
                std.mem.endsWith(u8, name, ".jpg") or
                std.mem.endsWith(u8, name, ".gguf") or
                std.mem.endsWith(u8, name, ".zqs") or
                std.mem.endsWith(u8, name, ".safetensors") or
                std.mem.endsWith(u8, name, ".bin"))
            {
                allocator.free(full);
                continue;
            }
            try files.append(allocator, full);
        } else {
            allocator.free(full);
        }
    }
}

fn toolReadOutline(allocator: Allocator, io: Io, obj: std.json.ObjectMap) !ToolExecResult {
    const path = getStrArg(obj, "path") orelse ".";
    const max_files_i = getIntArg(obj, "max_files", 20);
    const max_files: usize = @intCast(@max(@as(i64, 1), @min(@as(i64, 40), max_files_i)));

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    const max_total_bytes: usize = 5 * 1024;

    if (Io.Dir.cwd().openDir(io, path, .{})) |d_ok| {
        var d = d_ok;
        d.close(io);
        var files: std.ArrayList([]u8) = .empty;
        defer {
            for (files.items) |f| allocator.free(f);
            files.deinit(allocator);
        }
        try collectFilesForOutline(allocator, io, path, 0, 3, &files, max_files);
        var outlined: usize = 0;
        for (files.items) |f| {
            if (out.items.len >= max_total_bytes) {
                try out.appendSlice(allocator, "... (outline truncated; call read_outline on a specific file)\n");
                break;
            }
            if (try appendFileOutline(allocator, io, &out, f, 10, max_total_bytes)) {
                outlined += 1;
            }
        }
        if (outlined == 0) try out.appendSlice(allocator, "(no text files found)\n");
        const bytes = out.items.len;
        return .{
            .output = try out.toOwnedSlice(allocator),
            .ok = true,
            .summary = try std.fmt.allocPrint(allocator, "{d} files outlined ({d} bytes)", .{ outlined, bytes }),
        };
    } else |_| {
        const ok = try appendFileOutline(allocator, io, &out, path, 40, max_total_bytes);
        if (!ok) {
            return .{
                .output = try std.fmt.allocPrint(allocator, "Error: could not read text file '{s}'", .{path}),
                .ok = false,
                .summary = try allocator.dupe(u8, "outline failed"),
            };
        }
        const bytes = out.items.len;
        return .{
            .output = try out.toOwnedSlice(allocator),
            .ok = true,
            .summary = try std.fmt.allocPrint(allocator, "outlined {s} ({d} bytes)", .{ path, bytes }),
        };
    }
}

fn toolReadFile(allocator: Allocator, io: Io, obj: std.json.ObjectMap) !ToolExecResult {
    const path = getStrArg(obj, "path") orelse {
        return .{
            .output = try allocator.dupe(u8, "Error: missing required 'path'"),
            .ok = false,
            .summary = try allocator.dupe(u8, "missing path"),
        };
    };
    const start_i = getIntArg(obj, "start_line", 1);
    const count_i = getIntArg(obj, "line_count", 60);
    const start_line: usize = @intCast(@max(@as(i64, 1), start_i));
    const line_count: usize = @intCast(@max(@as(i64, 1), @min(@as(i64, 200), count_i)));

    const data = readWholeFile(allocator, io, path, 2 * 1024 * 1024) catch |err| {
        return .{
            .output = try std.fmt.allocPrint(allocator, "Error reading '{s}': {s}", .{ path, @errorName(err) }),
            .ok = false,
            .summary = try std.fmt.allocPrint(allocator, "read failed: {s}", .{@errorName(err)}),
        };
    };
    defer allocator.free(data);

    const chk = @min(data.len, 1024);
    if (std.mem.indexOfScalar(u8, data[0..chk], 0) != null) {
        return .{
            .output = try std.fmt.allocPrint(allocator, "Error: '{s}' appears to be a binary file ({d} bytes)", .{ path, data.len }),
            .ok = false,
            .summary = try allocator.dupe(u8, "binary file"),
        };
    }

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var total_lines: usize = 0;
    var shown: usize = 0;
    const max_out_bytes: usize = 4 * 1024;
    var it = std.mem.splitScalar(u8, data, '\n');
    while (it.next()) |line| {
        total_lines += 1;
        if (total_lines < start_line) continue;
        if (shown >= line_count or out.items.len >= max_out_bytes) continue;
        var lbuf: [24]u8 = undefined;
        // Compact `{line}:` prefix saves ~25% Prefill tokens vs `{line} | ` while keeping exact line numbers!
        const prefix = try std.fmt.bufPrint(&lbuf, "{d}:", .{total_lines});
        try out.appendSlice(allocator, prefix);
        try out.appendSlice(allocator, line);
        try out.append(allocator, '\n');
        shown += 1;
    }

    if (shown > 0 and start_line + shown - 1 < total_lines) {
        var fbuf: [96]u8 = undefined;
        const foot = try std.fmt.bufPrint(&fbuf, "... (showing lines {d}..{d} of {d})\n", .{ start_line, start_line + shown - 1, total_lines });
        try out.appendSlice(allocator, foot);
    }

    return .{
        .output = try out.toOwnedSlice(allocator),
        .ok = true,
        .summary = try std.fmt.allocPrint(allocator, "{d}/{d} lines", .{ shown, total_lines }),
    };
}

/// Simple wildcard glob matcher supporting `*` and `?` (e.g. `*.zig`, `test_*.py`, `src/*.zig`).
pub fn matchSimpleGlob(pattern: []const u8, text: []const u8) bool {
    var pi: usize = 0;
    var ti: usize = 0;
    var star_pi: ?usize = null;
    var star_ti: usize = 0;
    while (ti < text.len) {
        if (pi < pattern.len and (pattern[pi] == '?' or pattern[pi] == text[ti])) {
            pi += 1;
            ti += 1;
        } else if (pi < pattern.len and pattern[pi] == '*') {
            star_pi = pi;
            star_ti = ti;
            pi += 1;
        } else if (star_pi) |sp| {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while (pi < pattern.len and pattern[pi] == '*') : (pi += 1) {}
    return pi == pattern.len;
}

fn matchesIncludeFilter(include_glob: ?[]const u8, file_path: []const u8) bool {
    const g = include_glob orelse return true;
    if (g.len == 0) return true;
    if (std.mem.indexOfScalar(u8, g, '/') != null) {
        return matchSimpleGlob(g, file_path);
    }
    return matchSimpleGlob(g, std.fs.path.basename(file_path));
}

fn grepInFile(
    allocator: Allocator,
    io: Io,
    file_path: []const u8,
    pattern: []const u8,
    context_lines: usize,
    out: *std.ArrayList(u8),
    matches: *usize,
    max_matches: usize,
) !void {
    if (matches.* >= max_matches) return;
    const data = readWholeFile(allocator, io, file_path, 512 * 1024) catch return;
    defer allocator.free(data);
    const chk = @min(data.len, 1024);
    if (std.mem.indexOfScalar(u8, data[0..chk], 0) != null) return;

    if (context_lines == 0) {
        var line_no: usize = 0;
        var it = std.mem.splitScalar(u8, data, '\n');
        while (it.next()) |line| {
            line_no += 1;
            if (std.mem.indexOf(u8, line, pattern) != null) {
                const clip = @min(line.len, 160);
                var hbuf: [32]u8 = undefined;
                const ln = try std.fmt.bufPrint(&hbuf, ":{d}: ", .{line_no});
                try out.appendSlice(allocator, file_path);
                try out.appendSlice(allocator, ln);
                try out.appendSlice(allocator, line[0..clip]);
                try out.append(allocator, '\n');
                matches.* += 1;
                if (matches.* >= max_matches) return;
            }
        }
        return;
    }

    // With context lines: collect line slices once, emit merged non-overlapping ranges
    var lines_list: std.ArrayList([]const u8) = .empty;
    defer lines_list.deinit(allocator);
    var it = std.mem.splitScalar(u8, data, '\n');
    while (it.next()) |line| try lines_list.append(allocator, line);

    var last_emitted: usize = 0; // 1-based line number of last emitted line
    for (lines_list.items, 0..) |line, idx| {
        if (std.mem.indexOf(u8, line, pattern) == null) continue;
        const line_no = idx + 1;
        const start_no = if (line_no > context_lines) line_no - context_lines else 1;
        const end_no = @min(lines_list.items.len, line_no + context_lines);
        if (last_emitted > 0 and start_no > last_emitted + 1) {
            try out.appendSlice(allocator, "--\n");
        }
        const emit_from = @max(start_no, last_emitted + 1);
        var cur = emit_from;
        while (cur <= end_no) : (cur += 1) {
            const ltxt = lines_list.items[cur - 1];
            const clip = @min(ltxt.len, 160);
            const sep: u8 = if (cur == line_no) ':' else '-';
            var hbuf: [32]u8 = undefined;
            const ln = try std.fmt.bufPrint(&hbuf, "{c}{d}{c} ", .{ sep, cur, sep });
            try out.appendSlice(allocator, file_path);
            try out.appendSlice(allocator, ln);
            try out.appendSlice(allocator, ltxt[0..clip]);
            try out.append(allocator, '\n');
            last_emitted = cur;
        }
        matches.* += 1;
        if (matches.* >= max_matches) return;
    }
}

fn grepDirRec(
    allocator: Allocator,
    io: Io,
    dir: Io.Dir,
    dir_path: []const u8,
    pattern: []const u8,
    include_glob: ?[]const u8,
    context_lines: usize,
    depth: usize,
    out: *std.ArrayList(u8),
    matches: *usize,
    max_matches: usize,
) !void {
    if (depth > 6 or matches.* >= max_matches) return;
    var it = dir.iterate();
    while (try it.next(io)) |ent| {
        if (matches.* >= max_matches) break;
        if (shouldSkipDir(ent.name) or std.mem.eql(u8, ent.name, "models") or std.mem.eql(u8, ent.name, "zig-out")) continue;

        const full = if (std.mem.eql(u8, dir_path, "."))
            try allocator.dupe(u8, ent.name)
        else
            try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dir_path, ent.name });
        defer allocator.free(full);

        if (ent.kind == .directory) {
            var sub = dir.openDir(io, ent.name, .{ .iterate = true }) catch continue;
            defer sub.close(io);
            try grepDirRec(allocator, io, sub, full, pattern, include_glob, context_lines, depth + 1, out, matches, max_matches);
        } else if (ent.kind == .file) {
            if (!matchesIncludeFilter(include_glob, full)) continue;
            try grepInFile(allocator, io, full, pattern, context_lines, out, matches, max_matches);
        }
    }
}

fn toolGrepFiles(allocator: Allocator, io: Io, obj: std.json.ObjectMap) !ToolExecResult {
    const pattern = getStrArg(obj, "pattern") orelse {
        return .{
            .output = try allocator.dupe(u8, "Error: missing required 'pattern'"),
            .ok = false,
            .summary = try allocator.dupe(u8, "missing pattern"),
        };
    };
    if (pattern.len == 0) {
        return .{
            .output = try allocator.dupe(u8, "Error: pattern must be non-empty"),
            .ok = false,
            .summary = try allocator.dupe(u8, "empty pattern"),
        };
    }
    const raw_path = getStrArg(obj, "path") orelse ".";
    const eff_path = if (raw_path.len == 0) "." else raw_path;
    const include_glob = getStrArg(obj, "include");
    const ctx_raw = getIntArg(obj, "context_lines", 0);
    const context_lines: usize = @intCast(@max(@as(i64, 0), @min(ctx_raw, 3)));

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var matches: usize = 0;
    const max_matches: usize = 40;

    if (Io.Dir.cwd().openDir(io, eff_path, .{ .iterate = true })) |d_val| {
        var dir = d_val;
        defer dir.close(io);
        try grepDirRec(allocator, io, dir, eff_path, pattern, include_glob, context_lines, 0, &out, &matches, max_matches);
    } else |_| {
        if (matchesIncludeFilter(include_glob, eff_path)) {
            try grepInFile(allocator, io, eff_path, pattern, context_lines, &out, &matches, max_matches);
        }
    }
    if (matches == 0) {
        try out.appendSlice(allocator, "(no matches)\n");
    } else if (matches >= max_matches) {
        try out.appendSlice(allocator, "... (truncated at 40 matches)\n");
    }
    return .{
        .output = try out.toOwnedSlice(allocator),
        .ok = true,
        .summary = try std.fmt.allocPrint(allocator, "{d} matches", .{matches}),
    };
}

fn writeWholeFile(io: Io, path: []const u8, content: []const u8) !void {
    if (std.fs.path.dirname(path)) |dir| {
        if (dir.len > 0) {
            Io.Dir.cwd().createDirPath(io, dir) catch {};
        }
    }
    var file = try Io.Dir.cwd().createFile(io, path, .{ .truncate = true });
    defer file.close(io);
    try file.writeStreamingAll(io, content);
}

fn toolWriteFile(allocator: Allocator, io: Io, obj: std.json.ObjectMap) !ToolExecResult {
    const path = getStrArg(obj, "path") orelse {
        return .{
            .output = try allocator.dupe(u8, "Error: missing required 'path'"),
            .ok = false,
            .summary = try allocator.dupe(u8, "missing path"),
        };
    };
    const content = getStrArg(obj, "content") orelse {
        return .{
            .output = try allocator.dupe(u8, "Error: missing required 'content'"),
            .ok = false,
            .summary = try allocator.dupe(u8, "missing content"),
        };
    };

    writeWholeFile(io, path, content) catch |err| {
        return .{
            .output = try std.fmt.allocPrint(allocator, "Error writing '{s}': {s}", .{ path, @errorName(err) }),
            .ok = false,
            .summary = try std.fmt.allocPrint(allocator, "write failed: {s}", .{@errorName(err)}),
        };
    };

    return .{
        .output = try std.fmt.allocPrint(allocator, "Wrote {d} bytes to {s}", .{ content.len, path }),
        .ok = true,
        .summary = try std.fmt.allocPrint(allocator, "wrote {d} bytes", .{content.len}),
    };
}

fn toolEditFile(allocator: Allocator, io: Io, obj: std.json.ObjectMap) !ToolExecResult {
    const path = getStrArg(obj, "path") orelse {
        return .{
            .output = try allocator.dupe(u8, "Error: missing required 'path'"),
            .ok = false,
            .summary = try allocator.dupe(u8, "missing path"),
        };
    };
    const old_s = getStrArg(obj, "old_string") orelse {
        return .{
            .output = try allocator.dupe(u8, "Error: missing required 'old_string'"),
            .ok = false,
            .summary = try allocator.dupe(u8, "missing old_string"),
        };
    };
    const new_s = getStrArg(obj, "new_string") orelse {
        return .{
            .output = try allocator.dupe(u8, "Error: missing required 'new_string'"),
            .ok = false,
            .summary = try allocator.dupe(u8, "missing new_string"),
        };
    };
    if (old_s.len == 0) {
        return .{
            .output = try allocator.dupe(u8, "Error: old_string must be non-empty"),
            .ok = false,
            .summary = try allocator.dupe(u8, "empty old_string"),
        };
    }

    const orig = readWholeFile(allocator, io, path, 4 * 1024 * 1024) catch |err| {
        return .{
            .output = try std.fmt.allocPrint(allocator, "Error reading '{s}': {s}", .{ path, @errorName(err) }),
            .ok = false,
            .summary = try std.fmt.allocPrint(allocator, "read failed: {s}", .{@errorName(err)}),
        };
    };
    defer allocator.free(orig);

    const first = std.mem.indexOf(u8, orig, old_s) orelse {
        return .{
            .output = try std.fmt.allocPrint(allocator, "Error: old_string not found in '{s}'. Read the file again and match whitespace exactly.", .{path}),
            .ok = false,
            .summary = try allocator.dupe(u8, "old_string not found"),
        };
    };
    if (std.mem.indexOf(u8, orig[first + old_s.len ..], old_s) != null) {
        return .{
            .output = try std.fmt.allocPrint(allocator, "Error: old_string matches multiple locations in '{s}'. Include more surrounding context.", .{path}),
            .ok = false,
            .summary = try allocator.dupe(u8, "ambiguous match"),
        };
    }

    var updated: std.ArrayList(u8) = .empty;
    defer updated.deinit(allocator);
    try updated.ensureTotalCapacity(allocator, orig.len - old_s.len + new_s.len);
    try updated.appendSlice(allocator, orig[0..first]);
    try updated.appendSlice(allocator, new_s);
    try updated.appendSlice(allocator, orig[first + old_s.len ..]);

    writeWholeFile(io, path, updated.items) catch |err| {
        return .{
            .output = try std.fmt.allocPrint(allocator, "Error writing '{s}': {s}", .{ path, @errorName(err) }),
            .ok = false,
            .summary = try std.fmt.allocPrint(allocator, "write failed: {s}", .{@errorName(err)}),
        };
    };

    return .{
        .output = try std.fmt.allocPrint(allocator, "Edited {s} (replaced {d} bytes with {d} bytes, new size {d} bytes)", .{ path, old_s.len, new_s.len, updated.items.len }),
        .ok = true,
        .summary = try std.fmt.allocPrint(allocator, "edited {s}", .{path}),
    };
}

fn appendShellSingleQuoted(allocator: Allocator, dst: *std.ArrayList(u8), s: []const u8) !void {
    try dst.append(allocator, '\'');
    for (s) |ch| {
        if (ch == '\'') {
            try dst.appendSlice(allocator, "'\\''");
        } else {
            try dst.append(allocator, ch);
        }
    }
    try dst.append(allocator, '\'');
}

fn runCapturedPipe(allocator: Allocator, shell_cmd_z: [*:0]const u8, max_head: usize, max_tail: usize) !struct {
    output: []u8,
    exit_code: i32,
} {
    const pipe = popen(shell_cmd_z, "r") orelse {
        return .{
            .output = try allocator.dupe(u8, "Error: popen() failed"),
            .exit_code = -1,
        };
    };

    var head: std.ArrayList(u8) = .empty;
    defer head.deinit(allocator);
    var tail: std.ArrayList(u8) = .empty;
    defer tail.deinit(allocator);
    var total_seen: usize = 0;
    var chunk: [2048]u8 = undefined;

    while (true) {
        const n = fread(&chunk, 1, chunk.len, pipe);
        if (n == 0) break;
        const slice = chunk[0..n];
        total_seen += n;

        if (head.items.len < max_head) {
            const take_h = @min(n, max_head - head.items.len);
            try head.appendSlice(allocator, slice[0..take_h]);
            if (take_h < n) {
                try tail.appendSlice(allocator, slice[take_h..]);
            }
        } else {
            try tail.appendSlice(allocator, slice);
            if (tail.items.len > max_tail * 2) {
                const keep_from = tail.items.len - max_tail;
                std.mem.copyForwards(u8, tail.items[0..max_tail], tail.items[keep_from..]);
                tail.shrinkRetainingCapacity(max_tail);
            }
        }
    }
    const raw_status = pclose(pipe);
    const exit_code: i32 = if (raw_status >= 0) @divTrunc(raw_status, 256) else -1;

    var final_buf: std.ArrayList(u8) = .empty;
    errdefer final_buf.deinit(allocator);
    try final_buf.appendSlice(allocator, head.items);
    if (tail.items.len > max_tail) {
        const skipped = total_seen - head.items.len - max_tail;
        var mbuf: [96]u8 = undefined;
        const msg = try std.fmt.bufPrint(&mbuf, "\n... ({d} middle bytes omitted) ...\n", .{skipped});
        try final_buf.appendSlice(allocator, msg);
        try final_buf.appendSlice(allocator, tail.items[tail.items.len - max_tail ..]);
    } else if (tail.items.len > 0) {
        try final_buf.appendSlice(allocator, tail.items);
    }

    return .{
        .output = try final_buf.toOwnedSlice(allocator),
        .exit_code = exit_code,
    };
}

fn toolWebSearch(allocator: Allocator, obj: std.json.ObjectMap) !ToolExecResult {
    const query = getStrArg(obj, "query") orelse {
        return .{
            .output = try allocator.dupe(u8, "Error: missing required 'query'"),
            .ok = false,
            .summary = try allocator.dupe(u8, "missing query"),
        };
    };

    var cmd_buf: std.ArrayList(u8) = .empty;
    defer cmd_buf.deinit(allocator);
    try cmd_buf.appendSlice(allocator,
        "python3 -c \"" ++
            "import sys, urllib.request, urllib.parse, re, html\n" ++
            "q = sys.argv[1]\n" ++
            "req = urllib.request.Request('https://lite.duckduckgo.com/lite/', data=urllib.parse.urlencode({'q': q}).encode(), headers={'User-Agent':'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)'})\n" ++
            "data = urllib.request.urlopen(req, timeout=12).read().decode('utf-8', 'ignore')\n" ++
            "links = re.findall(r\\\"href=['\\\\\\\"]?([^'\\\\\\\"> ]+)['\\\\\\\"]?[^>]*class=['\\\\\\\"]result-link['\\\\\\\"]>(.*?)</a>\\\", data, re.S)\n" ++
            "if not links:\n" ++
            "    links = re.findall(r\\\"class=['\\\\\\\"]result-link['\\\\\\\"][^>]*href=['\\\\\\\"]?([^'\\\\\\\"> ]+)['\\\\\\\"]?[^>]*>(.*?)</a>\\\", data, re.S)\n" ++
            "snips = re.findall(r\\\"class=['\\\\\\\"]result-snippet['\\\\\\\"][^>]*>(.*?)</td>\\\", data, re.S)\n" ++
            "clean = lambda s: re.sub(r'\\s+', ' ', html.unescape(re.sub(r'<[^>]+>', '', s))).strip()\n" ++
            "out = []\n" ++
            "for i, (u, t) in enumerate(links[:6]):\n" ++
            "    m = re.search(r'uddg=([^&]+)', u)\n" ++
            "    url = urllib.parse.unquote(m.group(1)) if m else u\n" ++
            "    sn = clean(snips[i]) if i < len(snips) else ''\n" ++
            "    out.append(f'{i+1}. {clean(t)}\\n   URL: {url}\\n   {sn}')\n" ++
            "print('\\n'.join(out) if out else 'No search results found.')\n" ++
            "\" ",
    );
    try appendShellSingleQuoted(allocator, &cmd_buf, query);
    try cmd_buf.appendSlice(allocator, " 2>&1\x00");

    const res = try runCapturedPipe(allocator, @ptrCast(cmd_buf.items.ptr), 6144, 2048);
    const out_len = res.output.len;
    return .{
        .output = res.output,
        .ok = (res.exit_code == 0),
        .summary = try std.fmt.allocPrint(allocator, "{d} bytes (exit={d})", .{ out_len, res.exit_code }),
    };
}

fn toolWebFetch(allocator: Allocator, obj: std.json.ObjectMap) !ToolExecResult {
    const url = getStrArg(obj, "url") orelse {
        return .{
            .output = try allocator.dupe(u8, "Error: missing required 'url'"),
            .ok = false,
            .summary = try allocator.dupe(u8, "missing url"),
        };
    };
    if (!std.mem.startsWith(u8, url, "http://") and !std.mem.startsWith(u8, url, "https://")) {
        return .{
            .output = try allocator.dupe(u8, "Error: url must start with http:// or https://"),
            .ok = false,
            .summary = try allocator.dupe(u8, "invalid url"),
        };
    }

    var cmd_buf: std.ArrayList(u8) = .empty;
    defer cmd_buf.deinit(allocator);
    try cmd_buf.appendSlice(allocator,
        "python3 -c \"" ++
            "import sys, urllib.request, re, html, json\n" ++
            "u = sys.argv[1]\n" ++
            "ua = {'User-Agent':'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)'}\n" ++
            "m = re.match(r'^https?://(?:www\\.|mobile\\.)?(?:x|twitter)\\.com/([^/]+/status/\\d+)', u)\n" ++
            "if m:\n" ++
            "    try:\n" ++
            "        raw = urllib.request.urlopen(urllib.request.Request('https://api.fxtwitter.com/' + m.group(1), headers=ua), timeout=8).read().decode('utf-8', 'ignore')\n" ++
            "        tw = json.loads(raw).get('tweet') or {}\n" ++
            "        if tw:\n" ++
            "            au = tw.get('author') or {}\n" ++
            "            out = []\n" ++
            "            if au.get('name') or au.get('screen_name'):\n" ++
            "                out.append(f\\\"Author: {au.get('name','')} (@{au.get('screen_name','')})\\\")\n" ++
            "            if tw.get('created_at'):\n" ++
            "                out.append('Date: ' + tw['created_at'])\n" ++
            "            if tw.get('text'):\n" ++
            "                out.append(tw['text'].strip())\n" ++
            "            art = tw.get('article') or {}\n" ++
            "            if art.get('title'):\n" ++
            "                out.append('Article: ' + art['title'])\n" ++
            "            if art.get('preview_text'):\n" ++
            "                out.append(art['preview_text'].strip())\n" ++
            "            qt = tw.get('quote') or {}\n" ++
            "            if qt.get('text'):\n" ++
            "                qau = qt.get('author') or {}\n" ++
            "                out.append(f\\\"[Quoted @{qau.get('screen_name','')}] {qt['text'].strip()}\\\")\n" ++
            "            if len(out) >= 2:\n" ++
            "                print('\\n'.join(out)[:6000])\n" ++
            "                sys.exit(0)\n" ++
            "    except Exception:\n" ++
            "        pass\n" ++
            "req = urllib.request.Request(u, headers=ua)\n" ++
            "raw = urllib.request.urlopen(req, timeout=12).read().decode('utf-8', 'ignore')\n" ++
            "s = raw.strip()\n" ++
            "if s.startswith('{') or s.startswith('['):\n" ++
            "    try:\n" ++
            "        js = json.dumps(json.loads(s), ensure_ascii=False, separators=(',', ':'))\n" ++
            "        if len(js) > 12000:\n" ++
            "            print(js[:12000] + f'\\n[truncated: {len(js)} bytes total]')\n" ++
            "        else:\n" ++
            "            print(js)\n" ++
            "        sys.exit(0)\n" ++
            "    except Exception:\n" ++
            "        pass\n" ++
            "txt = re.sub(r'<(head|script|style|noscript|svg|nav|footer)[^>]*>.*?</\\1>', ' ', raw, flags=re.S|re.I)\n" ++
            "txt = html.unescape(re.sub(r'<[^>]+>', ' ', txt))\n" ++
            "txt = re.sub(r'[ \\t]+', ' ', txt)\n" ++
            "txt = re.sub(r'\\n\\s*\\n+', '\\n', txt).strip()\n" ++
            "if len(txt) > 8000:\n" ++
            "    print(txt[:8000] + f'\\n[truncated: {len(txt)} bytes total]')\n" ++
            "else:\n" ++
            "    print(txt)\n" ++
            "\" ",
    );
    try appendShellSingleQuoted(allocator, &cmd_buf, url);
    try cmd_buf.appendSlice(allocator, " 2>&1\x00");

    const res = try runCapturedPipe(allocator, @ptrCast(cmd_buf.items.ptr), 12288, 2048);
    const out_len = res.output.len;
    return .{
        .output = res.output,
        .ok = (res.exit_code == 0),
        .summary = try std.fmt.allocPrint(allocator, "{d} bytes (exit={d})", .{ out_len, res.exit_code }),
    };
}

fn parseJsonNumber(v: std.json.Value) ?f64 {
    return switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        .number_string => |s| std.fmt.parseFloat(f64, s) catch null,
        .string => |s| std.fmt.parseFloat(f64, std.mem.trim(u8, s, " \t$,")) catch null,
        else => null,
    };
}

/// Strip trailing commas before `]` or `}` inside a JSON snippet (common LLM slip on long arrays).
fn stripTrailingCommas(allocator: Allocator, raw: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var in_str = false;
    var esc = false;
    var i: usize = 0;
    while (i < raw.len) : (i += 1) {
        const ch = raw[i];
        if (in_str) {
            try out.append(allocator, ch);
            if (esc) {
                esc = false;
            } else if (ch == '\\') {
                esc = true;
            } else if (ch == '"') {
                in_str = false;
            }
            continue;
        }
        if (ch == '"') {
            in_str = true;
            try out.append(allocator, ch);
            continue;
        }
        if (ch == ',') {
            var j = i + 1;
            while (j < raw.len and (raw[j] == ' ' or raw[j] == '\t' or raw[j] == '\r' or raw[j] == '\n')) : (j += 1) {}
            if (j < raw.len and (raw[j] == ']' or raw[j] == '}')) continue;
        }
        try out.append(allocator, ch);
    }
    return out.toOwnedSlice(allocator);
}

fn toolPlotChart(allocator: Allocator, obj: std.json.ObjectMap) !ToolExecResult {
    const title = getStrArg(obj, "title") orelse "Trend Chart";
    const unit = getStrArg(obj, "unit") orelse "";
    const labels_v = obj.get("labels") orelse {
        return .{ .output = try allocator.dupe(u8, "Error: missing 'labels' array"), .ok = false, .summary = try allocator.dupe(u8, "missing labels") };
    };
    const values_v = obj.get("values") orelse {
        return .{ .output = try allocator.dupe(u8, "Error: missing 'values' array"), .ok = false, .summary = try allocator.dupe(u8, "missing values") };
    };
    // Tolerate stringified JSON arrays (e.g. if LLM slipped a trailing comma and XML parser wrapped it as a string)
    var parsed_labels: ?std.json.Parsed(std.json.Value) = null;
    defer if (parsed_labels) |*p| p.deinit();
    var parsed_values: ?std.json.Parsed(std.json.Value) = null;
    defer if (parsed_values) |*p| p.deinit();

    const eff_labels: std.json.Value = blk_l: {
        if (labels_v == .array) break :blk_l labels_v;
        if (labels_v == .string) {
            const clean = try stripTrailingCommas(allocator, std.mem.trim(u8, labels_v.string, " \t\r\n"));
            defer allocator.free(clean);
            if (std.json.parseFromSlice(std.json.Value, allocator, clean, .{})) |pl| {
                if (pl.value == .array) {
                    parsed_labels = pl;
                    break :blk_l parsed_labels.?.value;
                }
                pl.deinit();
            } else |_| {}
        }
        break :blk_l labels_v;
    };
    const eff_values: std.json.Value = blk_v: {
        if (values_v == .array) break :blk_v values_v;
        if (values_v == .string) {
            const clean = try stripTrailingCommas(allocator, std.mem.trim(u8, values_v.string, " \t\r\n"));
            defer allocator.free(clean);
            if (std.json.parseFromSlice(std.json.Value, allocator, clean, .{})) |pv| {
                if (pv.value == .array) {
                    parsed_values = pv;
                    break :blk_v parsed_values.?.value;
                }
                pv.deinit();
            } else |_| {}
        }
        break :blk_v values_v;
    };
    if (eff_labels != .array or eff_values != .array) {
        return .{ .output = try allocator.dupe(u8, "Error: 'labels' and 'values' must be JSON arrays"), .ok = false, .summary = try allocator.dupe(u8, "invalid arrays") };
    }
    const n = @min(eff_labels.array.items.len, eff_values.array.items.len);
    if (n == 0) {
        return .{ .output = try allocator.dupe(u8, "Error: empty data series"), .ok = false, .summary = try allocator.dupe(u8, "empty series") };
    }

    var vals = try allocator.alloc(f64, n);
    defer allocator.free(vals);
    var fmt_labels = try allocator.alloc([]u8, n);
    defer {
        for (fmt_labels) |fl| allocator.free(fl);
        allocator.free(fmt_labels);
    }
    var min_v: f64 = std.math.inf(f64);
    var max_v: f64 = -std.math.inf(f64);
    var sum_v: f64 = 0.0;
    var max_lbl: usize = 0;

    for (0..n) |i| {
        const v = parseJsonNumber(eff_values.array.items[i]) orelse 0.0;
        vals[i] = v;
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
        sum_v += v;

        // Auto-convert Unix sec (10-digit) or ms (13-digit) timestamps to exact UTC MM-DD!
        var dbuf: [16]u8 = undefined;
        const lv = eff_labels.array.items[i];
        var lbl_str: []u8 = undefined;
        if (lv == .integer and lv.integer >= 1_000_000_000) {
            const sec = if (lv.integer >= 1_000_000_000_000) @divFloor(lv.integer, 1000) else lv.integer;
            lbl_str = try allocator.dupe(u8, formatEpochDate(&dbuf, sec, false));
        } else if (lv == .string) {
            const s = std.mem.trim(u8, lv.string, " \t");
            if (s.len >= 10 and s.len <= 13) {
                if (std.fmt.parseInt(i64, s, 10)) |ts| {
                    const sec = if (ts >= 1_000_000_000_000) @divFloor(ts, 1000) else ts;
                    lbl_str = try allocator.dupe(u8, formatEpochDate(&dbuf, sec, false));
                } else |_| {
                    lbl_str = try allocator.dupe(u8, s);
                }
            } else {
                lbl_str = try allocator.dupe(u8, s);
            }
        } else {
            lbl_str = try std.fmt.allocPrint(allocator, "#{d}", .{i + 1});
        }
        fmt_labels[i] = lbl_str;
        if (lbl_str.len > max_lbl) max_lbl = lbl_str.len;
    }
    const lbl_w = @min(@max(max_lbl, 4), 16);
    const span = if (max_v > min_v) (max_v - min_v) else 1.0;
    const avg_v = sum_v / @as(f64, @floatFromInt(n));
    const first_v = vals[0];
    const last_v = vals[n - 1];
    const pct_chg = if (first_v != 0.0) ((last_v - first_v) / first_v) * 100.0 else 0.0;

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var buf: [256]u8 = undefined;
    const th = Theme.detect(1);

    // Header + Sparkline
    try out.appendSlice(allocator, th.cyan_b);
    try out.appendSlice(allocator, title);
    if (unit.len > 0) {
        try out.appendSlice(allocator, " (");
        try out.appendSlice(allocator, unit);
        try out.append(allocator, ')');
    }
    try out.appendSlice(allocator, th.reset);
    try out.appendSlice(allocator, "\n");
    try out.appendSlice(allocator, th.dim);
    try out.appendSlice(allocator, "Sparkline: ");
    try out.appendSlice(allocator, th.gold_b);
    const sparks = [_][]const u8{ "▁", "▂", "▃", "▄", "▅", "▆", "▇", "█" };
    for (vals) |v| {
        const norm = (v - min_v) / span;
        const idx: usize = @min(@as(usize, 7), @as(usize, @intFromFloat(@max(0.0, norm) * 7.0 + 0.5)));
        try out.appendSlice(allocator, sparks[idx]);
    }
    try out.appendSlice(allocator, th.reset);
    try out.append(allocator, '\n');

    // Horizontal Unicode bar chart with value-graded Tokyo Night colors
    const bar_max: usize = 32;
    for (0..n) |i| {
        const lbl = fmt_labels[i][0..@min(fmt_labels[i].len, lbl_w)];
        try out.appendSlice(allocator, th.dim);
        try out.appendSlice(allocator, lbl);
        for (lbl.len..lbl_w) |_| try out.append(allocator, ' ');
        try out.appendSlice(allocator, " | ");

        const norm = @max(0.0, (vals[i] - min_v) / span);
        const bar_col = if (norm >= 0.72) th.teal else if (norm >= 0.45) th.blue else if (norm >= 0.22) th.gold_b else th.red_b;
        try out.appendSlice(allocator, bar_col);
        const bar_len: usize = 2 + @as(usize, @intFromFloat(norm * @as(f64, @floatFromInt(bar_max - 2)) + 0.5));
        for (0..bar_len) |_| try out.appendSlice(allocator, "█");
        try out.appendSlice(allocator, th.reset);
        for (bar_len..bar_max) |_| try out.append(allocator, ' ');

        const num_s = try std.fmt.bufPrint(&buf, " {d:.2}\n", .{vals[i]});
        try out.appendSlice(allocator, num_s);
    }

    const sign = if (pct_chg >= 0.0) "+" else "";
    const chg_col = if (pct_chg >= 0.0) th.green_b else th.red_b;
    const stat_plain = try std.fmt.bufPrint(
        &buf,
        "Stats: min={d:.2} | max={d:.2} | avg={d:.2} | change={s}{d:.2}% ({d} points)\n",
        .{ min_v, max_v, avg_v, sign, pct_chg, n },
    );
    var cbuf: [320]u8 = undefined;
    const stat_colored = try std.fmt.bufPrint(
        &cbuf,
        "{s}Stats: min={d:.2} | max={d:.2} | avg={d:.2} | {s}change={s}{d:.2}%{s} ({d} points){s}\n",
        .{ th.dim, min_v, max_v, avg_v, chg_col, sign, pct_chg, th.dim, n, th.reset },
    );
    try out.appendSlice(allocator, stat_colored);

    const chart_display = try out.toOwnedSlice(allocator);
    // Give the model concise plain stats so it writes crisp commentary without repeating all ASCII bars!
    const model_msg = try std.fmt.allocPrint(
        allocator,
        "Chart '{s}' ({s}..{s}) has already been rendered directly to the user's terminal.\n{s}Do NOT redraw the chart; provide a concise 2-3 bullet summary.",
        .{ title, fmt_labels[0], fmt_labels[n - 1], stat_plain },
    );

    return .{
        .output = model_msg,
        .display = chart_display,
        .ok = true,
        .summary = try std.fmt.allocPrint(allocator, "{d} points plotted ({s}{d:.2}%)", .{ n, sign, pct_chg }),
    };
}

fn toolRunShell(allocator: Allocator, obj: std.json.ObjectMap) !ToolExecResult {
    const cmd = getStrArg(obj, "command") orelse {
        return .{
            .output = try allocator.dupe(u8, "Error: missing required 'command'"),
            .ok = false,
            .summary = try allocator.dupe(u8, "missing command"),
        };
    };
    const wrapped = try std.fmt.allocPrint(allocator, "{{ {s}; }} 2>&1\x00", .{cmd});
    defer allocator.free(wrapped);
    const wrapped_z: [*:0]const u8 = @ptrCast(wrapped.ptr);

    // Preserve HEAD (2 KiB) + TAIL (10 KiB) so verbose install logs never hide the final command output!
    const res = try runCapturedPipe(allocator, wrapped_z, 2048, 10240);
    defer allocator.free(res.output);

    const final_out = try std.fmt.allocPrint(allocator, "{s}\n[exit_code={d}]", .{ res.output, res.exit_code });
    const out_len = final_out.len;
    return .{
        .output = final_out,
        .ok = (res.exit_code == 0),
        .summary = try std.fmt.allocPrint(allocator, "exit={d}, {d} bytes", .{ res.exit_code, out_len }),
    };
}

test "agent tools: list_files, write_file, read_file, edit_file, grep_files, run_shell" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var lres = try executeTool(allocator, io, "list_files", "{\"path\":\"src\",\"max_depth\":1}");
    defer lres.deinit(allocator);
    try std.testing.expect(lres.ok);
    try std.testing.expect(std.mem.indexOf(u8, lres.output, "agent.zig") != null);

    var ores = try executeTool(allocator, io, "read_outline", "{\"path\":\"src\",\"max_files\":20}");
    defer ores.deinit(allocator);
    try std.testing.expect(ores.ok);
    try std.testing.expect(std.mem.indexOf(u8, ores.output, "== src/agent.zig") != null);
    try std.testing.expect(std.mem.indexOf(u8, ores.output, "executeTool") != null);

    var wres = try executeTool(allocator, io, "write_file", "{\"path\":\"/tmp/airmind_agent_test_file.txt\",\"content\":\"alpha\\nbeta\\ngamma\\n\"}");
    defer wres.deinit(allocator);
    try std.testing.expect(wres.ok);

    var rres = try executeTool(allocator, io, "read_file", "{\"path\":\"/tmp/airmind_agent_test_file.txt\",\"start_line\":1,\"line_count\":10}");
    defer rres.deinit(allocator);
    try std.testing.expect(rres.ok);
    try std.testing.expect(std.mem.indexOf(u8, rres.output, "2:beta") != null);

    var eres = try executeTool(allocator, io, "edit_file", "{\"path\":\"/tmp/airmind_agent_test_file.txt\",\"old_string\":\"beta\",\"new_string\":\"BETA_42\"}");
    defer eres.deinit(allocator);
    try std.testing.expect(eres.ok);

    var gres = try executeTool(allocator, io, "grep_files", "{\"path\":\"/tmp/airmind_agent_test_file.txt\",\"pattern\":\"BETA_42\",\"include\":\"*.txt\",\"context_lines\":1}");
    defer gres.deinit(allocator);
    try std.testing.expect(gres.ok);
    try std.testing.expect(std.mem.indexOf(u8, gres.output, "-1- alpha") != null);
    try std.testing.expect(std.mem.indexOf(u8, gres.output, ":2: BETA_42") != null);
    try std.testing.expect(std.mem.indexOf(u8, gres.output, "-3- gamma") != null);

    var gres_miss = try executeTool(allocator, io, "grep_files", "{\"path\":\"/tmp/airmind_agent_test_file.txt\",\"pattern\":\"BETA_42\",\"include\":\"*.zig\"}");
    defer gres_miss.deinit(allocator);
    try std.testing.expect(gres_miss.ok);
    try std.testing.expect(std.mem.indexOf(u8, gres_miss.output, "(no matches)") != null);
    try std.testing.expect(matchSimpleGlob("*.zig", "agent.zig"));
    try std.testing.expect(!matchSimpleGlob("*.zig", "agent.py"));

    var sres = try executeTool(allocator, io, "run_shell", "{\"command\":\"echo airmind_ok && rm -f /tmp/airmind_agent_test_file.txt\"}");
    defer sres.deinit(allocator);
    try std.testing.expect(sres.ok);
    try std.testing.expect(std.mem.indexOf(u8, sres.output, "airmind_ok") != null);

    var pres = try executeTool(allocator, io, "plot_chart", "{\"title\":\"BTC\",\"labels\":[1795392000000,\"D2\",\"D3\"],\"values\":[100,120,110],\"unit\":\"USD\"}");
    defer pres.deinit(allocator);
    try std.testing.expect(pres.ok);
    try std.testing.expect(pres.display != null);
    try std.testing.expect(std.mem.indexOf(u8, pres.display.?, "11-23 |") != null);
    try std.testing.expect(std.mem.indexOf(u8, pres.display.?, "Sparkline:") != null);

    // Lenient plot_chart: tolerates duplicate keys and stringified arrays with trailing commas!
    var pres2 = try executeTool(allocator, io, "plot_chart", "{\"title\":\"BTC\",\"title\":\"BTC2\",\"labels\":\"[\\\"1795392000000\\\", \\\"D2\\\",]\",\"values\":\"[100, 120,]\",\"unit\":\"USD\"}");
    defer pres2.deinit(allocator);
    try std.testing.expect(pres2.ok);
    try std.testing.expect(pres2.display != null);
    try std.testing.expect(std.mem.indexOf(u8, pres.output, "+10.00%") != null);
}
