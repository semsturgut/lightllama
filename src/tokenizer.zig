const std = @import("std");
const Allocator = std.mem.Allocator;
const gguf = @import("gguf.zig");

/// GPT-2 byte-level BPE reversible byte <-> unicode codepoint table.
const ByteUnicodeTables = struct {
    byte_to_cp: [256]u21,
    /// Maps codepoint (0..324) back to original byte, or 0xFFFF if invalid.
    cp_to_byte: [324]u16,

    fn init() ByteUnicodeTables {
        var self: ByteUnicodeTables = .{
            .byte_to_cp = @splat(0),
            .cp_to_byte = @splat(0xFFFF),
        };
        var n: u21 = 0;
        for (0..256) |b_usize| {
            const b: u8 = @intCast(b_usize);
            const is_direct = (b >= '!' and b <= '~') or
                (b >= 0xA1 and b <= 0xAC) or
                (b >= 0xAE and b <= 0xFF);
            const cp: u21 = if (is_direct) b else blk: {
                const v = 256 + n;
                n += 1;
                break :blk v;
            };
            self.byte_to_cp[b] = cp;
            self.cp_to_byte[cp] = b;
        }
        return self;
    }
};

const BYTE_TABLES = ByteUnicodeTables.init();

pub const SpecialToken = struct {
    text: []const u8,
    id: u32,
};

pub const Tokenizer = struct {
    allocator: Allocator,
    /// Borrowed slices pointing into GGUF mmap memory.
    vocab: [][]const u8,
    /// Token types (1=normal, 2=unknown, 3=control, 4=user_defined, 6=byte).
    token_types: []i32,
    /// token_str -> id
    vocab_map: std.StringHashMapUnmanaged(u32),
    /// "pieceA pieceB" -> merge rank (lower = merge earlier)
    merges: std.StringHashMapUnmanaged(u32),
    /// Special/control tokens sorted longest-first for greedy matching.
    specials: []SpecialToken,
    eos_id: u32,
    pad_id: u32,
    im_start_id: ?u32,
    im_end_id: ?u32,

    pub fn fromGguf(allocator: Allocator, model: *const gguf.GgufModel) !Tokenizer {
        const tokens_meta = model.getMeta("tokenizer.ggml.tokens") orelse return error.MissingTokenizerVocab;
        const tokens_arr = switch (tokens_meta) {
            .array => |a| a,
            else => return error.InvalidTokenizerVocab,
        };
        const n_vocab: usize = @intCast(tokens_arr.len);

        const vocab = try allocator.alloc([]const u8, n_vocab);
        errdefer allocator.free(vocab);

        var vocab_map: std.StringHashMapUnmanaged(u32) = .empty;
        errdefer vocab_map.deinit(allocator);
        try vocab_map.ensureTotalCapacity(allocator, @intCast(n_vocab));

        var iter = gguf.GgufModel.iterStringArray(tokens_arr);
        for (0..n_vocab) |i| {
            const s = (try iter.next()) orelse return error.UnexpectedEof;
            vocab[i] = s;
            vocab_map.putAssumeCapacity(s, @intCast(i));
        }

        const token_types = try allocator.alloc(i32, n_vocab);
        errdefer allocator.free(token_types);
        if (model.getMeta("tokenizer.ggml.token_type")) |tt_meta| {
            const tt_arr = tt_meta.array;
            const raw = tt_arr.raw;
            for (0..n_vocab) |i| {
                token_types[i] = std.mem.readInt(i32, raw[i * 4 ..][0..4], .little);
            }
        } else {
            @memset(token_types, 1);
        }

        // Load BPE merges
        var merges: std.StringHashMapUnmanaged(u32) = .empty;
        errdefer merges.deinit(allocator);
        if (model.getMeta("tokenizer.ggml.merges")) |m_meta| {
            const m_arr = m_meta.array;
            const n_merges: usize = @intCast(m_arr.len);
            try merges.ensureTotalCapacity(allocator, @intCast(n_merges));
            var miter = gguf.GgufModel.iterStringArray(m_arr);
            for (0..n_merges) |rank| {
                const pair = (try miter.next()) orelse return error.UnexpectedEof;
                merges.putAssumeCapacity(pair, @intCast(rank));
            }
        }

        // Collect control / user_defined special tokens (like <|im_start|>, <|im_end|>, <think>, etc.)
        var specials_list: std.ArrayList(SpecialToken) = .empty;
        errdefer specials_list.deinit(allocator);
        for (0..n_vocab) |i| {
            if ((token_types[i] == 3 or token_types[i] == 4) and vocab[i].len > 0) {
                try specials_list.append(allocator, .{
                    .text = vocab[i],
                    .id = @intCast(i),
                });
            }
        }
        std.mem.sort(SpecialToken, specials_list.items, {}, struct {
            fn lessThan(_: void, a: SpecialToken, b: SpecialToken) bool {
                return a.text.len > b.text.len;
            }
        }.lessThan);
        const specials = try specials_list.toOwnedSlice(allocator);
        errdefer allocator.free(specials);

        const eos_id: u32 = if (model.getMeta("tokenizer.ggml.eos_token_id")) |v| @intCast(v.asU64() orelse 248046) else 248046;
        const pad_id: u32 = if (model.getMeta("tokenizer.ggml.padding_token_id")) |v| @intCast(v.asU64() orelse 248044) else 248044;

        return .{
            .allocator = allocator,
            .vocab = vocab,
            .token_types = token_types,
            .vocab_map = vocab_map,
            .merges = merges,
            .specials = specials,
            .eos_id = eos_id,
            .pad_id = pad_id,
            .im_start_id = vocab_map.get("<|im_start|>"),
            .im_end_id = vocab_map.get("<|im_end|>"),
        };
    }

    pub fn deinit(self: *Tokenizer) void {
        self.allocator.free(self.vocab);
        self.allocator.free(self.token_types);
        self.vocab_map.deinit(self.allocator);
        self.merges.deinit(self.allocator);
        self.allocator.free(self.specials);
    }

    pub fn isSpecial(self: *const Tokenizer, id: u32) bool {
        if (id >= self.token_types.len) return false;
        return self.token_types[id] == 3 or self.token_types[id] == 4;
    }

    /// Decodes a single token ID into raw UTF-8 bytes appended to `out`.
    pub fn decodeToken(self: *const Tokenizer, id: u32, out: *std.ArrayList(u8), allocator: Allocator) !void {
        if (id >= self.vocab.len) return;
        const piece = self.vocab[id];
        if (self.isSpecial(id)) {
            try out.appendSlice(allocator, piece);
            return;
        }
        var view = std.unicode.Utf8View.initUnchecked(piece);
        var it = view.iterator();
        while (it.nextCodepoint()) |cp| {
            if (cp < BYTE_TABLES.cp_to_byte.len and BYTE_TABLES.cp_to_byte[cp] != 0xFFFF) {
                try out.append(allocator, @intCast(BYTE_TABLES.cp_to_byte[cp]));
            } else {
                var tmp: [4]u8 = undefined;
                const n = std.unicode.utf8Encode(cp, &tmp) catch 0;
                try out.appendSlice(allocator, tmp[0..n]);
            }
        }
    }

    pub fn decode(self: *const Tokenizer, allocator: Allocator, ids: []const u32) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);
        for (ids) |id| {
            try self.decodeToken(id, &out, allocator);
        }
        return try out.toOwnedSlice(allocator);
    }

    /// Encodes `text` (recognizing special tokens like `<|im_start|>`) into token IDs.
    pub fn encode(self: *const Tokenizer, allocator: Allocator, text: []const u8) ![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(allocator);

        var pos: usize = 0;
        var seg_start: usize = 0;
        while (pos < text.len) {
            var matched: ?SpecialToken = null;
            // Fast path: special tokens in Qwen start with '<'
            if (text[pos] == '<') {
                for (self.specials) |sp| {
                    if (std.mem.startsWith(u8, text[pos..], sp.text)) {
                        matched = sp;
                        break;
                    }
                }
            }
            if (matched) |sp| {
                if (pos > seg_start) {
                    try self.encodeNormalSegment(allocator, text[seg_start..pos], &out);
                }
                try out.append(allocator, sp.id);
                pos += sp.text.len;
                seg_start = pos;
            } else {
                pos += 1;
            }
        }
        if (pos > seg_start) {
            try self.encodeNormalSegment(allocator, text[seg_start..pos], &out);
        }
        return try out.toOwnedSlice(allocator);
    }

    /// Pre-tokenizes a normal UTF-8 segment (Qwen2/4 regex approximation) and applies byte-level BPE.
    fn encodeNormalSegment(self: *const Tokenizer, allocator: Allocator, seg: []const u8, out: *std.ArrayList(u32)) !void {
        var i: usize = 0;
        while (i < seg.len) {
            const end = nextPreTokenEnd(seg, i);
            try self.bpeEncodePiece(allocator, seg[i..end], out);
            i = end;
        }
    }

    fn bpeEncodePiece(self: *const Tokenizer, allocator: Allocator, piece: []const u8, out: *std.ArrayList(u32)) !void {
        if (piece.len == 0) return;

        // Convert raw bytes into GPT-2 unicode string + symbol spans
        var mapped: std.ArrayList(u8) = .empty;
        defer mapped.deinit(allocator);

        const Symbol = struct {
            start: usize,
            len: usize,
            prev: i32,
            next: i32,
        };
        var syms: std.ArrayList(Symbol) = .empty;
        defer syms.deinit(allocator);
        try syms.ensureTotalCapacity(allocator, piece.len);

        for (piece, 0..) |b, idx| {
            const cp = BYTE_TABLES.byte_to_cp[b];
            var ubuf: [4]u8 = undefined;
            const n = std.unicode.utf8Encode(cp, &ubuf) catch unreachable;
            const start = mapped.items.len;
            try mapped.appendSlice(allocator, ubuf[0..n]);
            try syms.append(allocator, .{
                .start = start,
                .len = n,
                .prev = if (idx == 0) -1 else @as(i32, @intCast(idx)) - 1,
                .next = if (idx + 1 == piece.len) -1 else @as(i32, @intCast(idx)) + 1,
            });
        }

        // Fast path: whole piece already in vocab
        if (self.vocab_map.get(mapped.items)) |id| {
            try out.append(allocator, id);
            return;
        }

        // Iterative lowest-rank BPE merge
        var key_buf: std.ArrayList(u8) = .empty;
        defer key_buf.deinit(allocator);

        while (true) {
            var best_rank: u32 = std.math.maxInt(u32);
            var best_left: i32 = -1;

            var cur: i32 = 0;
            // Find first alive symbol
            while (cur >= 0 and cur < @as(i32, @intCast(syms.items.len)) and syms.items[@intCast(cur)].len == 0) {
                cur += 1;
            }
            if (cur >= @as(i32, @intCast(syms.items.len))) break;

            var idx = cur;
            while (idx >= 0) {
                const s = syms.items[@intCast(idx)];
                if (s.next < 0) break;
                const nxt = syms.items[@intCast(s.next)];

                key_buf.clearRetainingCapacity();
                try key_buf.appendSlice(allocator, mapped.items[s.start .. s.start + s.len]);
                try key_buf.append(allocator, ' ');
                try key_buf.appendSlice(allocator, mapped.items[nxt.start .. nxt.start + nxt.len]);

                if (self.merges.get(key_buf.items)) |rank| {
                    if (rank < best_rank) {
                        best_rank = rank;
                        best_left = idx;
                    }
                }
                idx = s.next;
            }

            if (best_left < 0) break;

            // Merge best_left with its next symbol (adjacent in `mapped`!)
            const li: usize = @intCast(best_left);
            const ri: usize = @intCast(syms.items[li].next);
            syms.items[li].len += syms.items[ri].len;
            syms.items[li].next = syms.items[ri].next;
            if (syms.items[ri].next >= 0) {
                syms.items[@intCast(syms.items[ri].next)].prev = best_left;
            }
            syms.items[ri].len = 0;
        }

        // Emit merged token IDs
        var idx: i32 = 0;
        while (idx >= 0 and idx < @as(i32, @intCast(syms.items.len))) {
            const s = syms.items[@intCast(idx)];
            if (s.len > 0) {
                const tok_str = mapped.items[s.start .. s.start + s.len];
                if (self.vocab_map.get(tok_str)) |id| {
                    try out.append(allocator, id);
                } else {
                    // Fallback: single-byte tokens
                    var vi = std.unicode.Utf8View.initUnchecked(tok_str).iterator();
                    while (vi.nextCodepointSlice()) |cp_slice| {
                        if (self.vocab_map.get(cp_slice)) |bid| {
                            try out.append(allocator, bid);
                        }
                    }
                }
            }
            idx = s.next;
        }
    }
};

// ---------- Qwen2/Qwen4 pre-tokenizer (UTF-8 aware) ----------
// Matches:
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+

fn decodeCp(s: []const u8, pos: usize) struct { cp: u21, len: usize } {
    const n = std.unicode.utf8ByteSequenceLength(s[pos]) catch return .{ .cp = s[pos], .len = 1 };
    if (pos + n > s.len) return .{ .cp = s[pos], .len = 1 };
    const cp = std.unicode.utf8Decode(s[pos .. pos + n]) catch return .{ .cp = s[pos], .len = 1 };
    return .{ .cp = cp, .len = n };
}

fn isLetter(cp: u21) bool {
    if ((cp >= 'A' and cp <= 'Z') or (cp >= 'a' and cp <= 'z')) return true;
    // Latin-1 supplement letters, Latin Extended, Greek, Cyrillic, CJK, Kana, Hangul
    if (cp >= 0x00C0 and cp <= 0x024F and cp != 0x00D7 and cp != 0x00F7) return true;
    if (cp >= 0x0370 and cp <= 0x052F) return true;
    if (cp >= 0x3040 and cp <= 0x30FF) return true; // Hiragana / Katakana
    if (cp >= 0x3400 and cp <= 0x9FFF) return true; // CJK Unified Ideographs + Ext A
    if (cp >= 0xAC00 and cp <= 0xD7AF) return true; // Hangul
    if (cp >= 0xF900 and cp <= 0xFAFF) return true; // CJK Compat
    if (cp >= 0x20000 and cp <= 0x2FA1F) return true; // CJK Ext B+
    return false;
}

fn isDigit(cp: u21) bool {
    return cp >= '0' and cp <= '9';
}

fn isSpace(cp: u21) bool {
    return cp == ' ' or cp == '\t' or cp == '\n' or cp == '\r' or cp == 0x0B or cp == 0x0C or cp == 0x00A0 or cp == 0x3000;
}

fn isNewline(cp: u21) bool {
    return cp == '\r' or cp == '\n';
}

fn matchContraction(s: []const u8, pos: usize) usize {
    if (pos >= s.len or s[pos] != '\'') return 0;
    const rem = s[pos + 1 ..];
    if (rem.len >= 2) {
        const c0 = std.ascii.toLower(rem[0]);
        const c1 = std.ascii.toLower(rem[1]);
        if ((c0 == 'r' and c1 == 'e') or (c0 == 'v' and c1 == 'e') or (c0 == 'l' and c1 == 'l')) {
            return 3;
        }
    }
    if (rem.len >= 1) {
        const c0 = std.ascii.toLower(rem[0]);
        if (c0 == 's' or c0 == 't' or c0 == 'm' or c0 == 'd') {
            return 2;
        }
    }
    return 0;
}

fn nextPreTokenEnd(s: []const u8, start: usize) usize {
    // 1. Contractions: 's, 't, 're, 've, 'm, 'll, 'd
    const clen = matchContraction(s, start);
    if (clen > 0) return start + clen;

    const first = decodeCp(s, start);

    // 2. Single digit: \p{N} (Qwen splits digits one by one)
    if (isDigit(first.cp)) return start + first.len;

    // 3. [^\r\n\p{L}\p{N}]?\p{L}+
    if (isLetter(first.cp)) {
        var p = start + first.len;
        while (p < s.len) {
            const d = decodeCp(s, p);
            if (!isLetter(d.cp)) break;
            p += d.len;
        }
        return p;
    }
    if (!isNewline(first.cp) and start + first.len < s.len) {
        const second = decodeCp(s, start + first.len);
        if (isLetter(second.cp)) {
            var p = start + first.len + second.len;
            while (p < s.len) {
                const d = decodeCp(s, p);
                if (!isLetter(d.cp)) break;
                p += d.len;
            }
            return p;
        }
    }

    // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
    if (!isSpace(first.cp) and !isLetter(first.cp) and !isDigit(first.cp)) {
        var p = start + first.len;
        while (p < s.len) {
            const d = decodeCp(s, p);
            if (isSpace(d.cp) or isLetter(d.cp) or isDigit(d.cp)) break;
            p += d.len;
        }
        while (p < s.len and isNewline(s[p])) p += 1;
        return p;
    }
    if (first.cp == ' ' and start + 1 < s.len) {
        const second = decodeCp(s, start + 1);
        if (!isSpace(second.cp) and !isLetter(second.cp) and !isDigit(second.cp)) {
            var p = start + 1 + second.len;
            while (p < s.len) {
                const d = decodeCp(s, p);
                if (isSpace(d.cp) or isLetter(d.cp) or isDigit(d.cp)) break;
                p += d.len;
            }
            while (p < s.len and isNewline(s[p])) p += 1;
            return p;
        }
    }

    // 5. \s*[\r\n]+  or  \s+(?!\S)  or  \s+
    if (isSpace(first.cp)) {
        var p = start;
        var last_nl_end: usize = 0;
        while (p < s.len) {
            const d = decodeCp(s, p);
            if (!isSpace(d.cp)) break;
            p += d.len;
            if (isNewline(d.cp)) last_nl_end = p;
        }
        if (last_nl_end > start) return last_nl_end;
        // \s+(?!\S): if followed by non-space and run length > 1, leave last space for next token
        if (p < s.len and p > start + first.len) {
            // step back one ASCII space if the last char in run is ' '
            if (s[p - 1] == ' ') return p - 1;
        }
        return p;
    }

    return start + first.len;
}

test "byte-unicode table roundtrip" {
    for (0..256) |b| {
        const cp = BYTE_TABLES.byte_to_cp[b];
        try std.testing.expectEqual(@as(u16, @intCast(b)), BYTE_TABLES.cp_to_byte[cp]);
    }
}
