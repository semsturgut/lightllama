const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;

pub const GGUF_MAGIC = "GGUF".*;
pub const DEFAULT_ALIGNMENT: u64 = 32;

pub const ValueType = enum(u32) {
    uint8 = 0,
    int8 = 1,
    uint16 = 2,
    int16 = 3,
    uint32 = 4,
    int32 = 5,
    float32 = 6,
    bool = 7,
    string = 8,
    array = 9,
    uint64 = 10,
    int64 = 11,
    float64 = 12,
};

/// GGML tensor data types (matching ggml.h).
pub const GgmlType = enum(u32) {
    f32 = 0,
    f16 = 1,
    q4_0 = 2,
    q4_1 = 3,
    // 4, 5 deprecated
    q5_0 = 6,
    q5_1 = 7,
    q8_0 = 8,
    q8_1 = 9,
    q2_k = 10,
    q3_k = 11,
    q4_k = 12,
    q5_k = 13,
    q6_k = 14,
    q8_k = 15,
    iq2_xxs = 16,
    iq2_xs = 17,
    iq3_xxs = 18,
    iq1_s = 19,
    iq4_nl = 20,
    iq3_s = 21,
    iq2_s = 22,
    iq4_xs = 23,
    i8 = 24,
    i16 = 25,
    i32 = 26,
    i64 = 27,
    f64 = 28,
    iq1_m = 29,
    bf16 = 30,
    // 31, 32, 33 deprecated
    tq1_0 = 34,
    tq2_0 = 35,
    // 36, 37, 38 deprecated
    mxfp4 = 39,
    _,

    pub fn blockSize(self: GgmlType) u64 {
        return switch (self) {
            .f32, .f16, .bf16, .i8, .i16, .i32, .i64, .f64 => 1,
            .q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .q8_1, .iq4_nl, .mxfp4 => 32,
            .q2_k, .q3_k, .q4_k, .q5_k, .q6_k, .q8_k,
            .iq2_xxs, .iq2_xs, .iq3_xxs, .iq1_s, .iq3_s, .iq2_s, .iq4_xs, .iq1_m,
            .tq1_0, .tq2_0,
            => 256,
            _ => 1,
        };
    }

    pub fn typeSize(self: GgmlType) u64 {
        return switch (self) {
            .f32 => 4,
            .f16 => 2,
            .bf16 => 2,
            .q4_0 => 18,
            .q4_1 => 20,
            .q5_0 => 22,
            .q5_1 => 24,
            .q8_0 => 34,
            .q8_1 => 36,
            .q2_k => 84,
            .q3_k => 110,
            .q4_k => 144,
            .q5_k => 176,
            .q6_k => 210,
            .q8_k => 292,
            .iq2_xxs => 66,
            .iq2_xs => 74,
            .iq3_xxs => 98,
            .iq1_s => 50,
            .iq4_nl => 18,
            .iq3_s => 110,
            .iq2_s => 82,
            .iq4_xs => 136,
            .i8 => 1,
            .i16 => 2,
            .i32 => 4,
            .i64 => 8,
            .f64 => 8,
            .iq1_m => 56,
            .tq1_0 => 54,
            .tq2_0 => 66,
            .mxfp4 => 17,
            _ => 0,
        };
    }

    pub fn byteSize(self: GgmlType, n_elements: u64) u64 {
        const bs = self.blockSize();
        const ts = self.typeSize();
        if (bs == 0 or ts == 0) return 0;
        return (n_elements / bs) * ts;
    }

    pub fn name(self: GgmlType) []const u8 {
        return std.enums.tagName(GgmlType, self) orelse "unknown";
    }
};

pub const ArrayRef = struct {
    elem_type: ValueType,
    len: u64,
    /// Raw slice inside the backing GGUF byte buffer containing all array elements.
    raw: []const u8,
};

pub const MetaValue = union(ValueType) {
    uint8: u8,
    int8: i8,
    uint16: u16,
    int16: i16,
    uint32: u32,
    int32: i32,
    float32: f32,
    bool: bool,
    string: []const u8,
    array: ArrayRef,
    uint64: u64,
    int64: i64,
    float64: f64,

    pub fn asU64(self: MetaValue) ?u64 {
        return switch (self) {
            .uint8 => |v| v,
            .uint16 => |v| v,
            .uint32 => |v| v,
            .uint64 => |v| v,
            .int32 => |v| if (v >= 0) @intCast(v) else null,
            .int64 => |v| if (v >= 0) @intCast(v) else null,
            else => null,
        };
    }

    pub fn asF32(self: MetaValue) ?f32 {
        return switch (self) {
            .float32 => |v| v,
            .float64 => |v| @floatCast(v),
            else => null,
        };
    }
};

pub const TensorInfo = struct {
    name: []const u8,
    n_dims: u32,
    dims: [4]u64,
    ggml_type: GgmlType,
    /// Byte offset relative to the shard's `data_offset`.
    rel_offset: u64,
    /// Index of the shard owning this tensor.
    shard_index: usize,

    pub fn numElements(self: TensorInfo) u64 {
        var n: u64 = 1;
        for (0..self.n_dims) |i| {
            n *= self.dims[i];
        }
        return n;
    }

    pub fn byteSize(self: TensorInfo) u64 {
        return self.ggml_type.byteSize(self.numElements());
    }
};

pub const Shard = struct {
    file: ?Io.File,
    mmap: ?Io.File.MemoryMap,
    bytes: []const u8,
    version: u32,
    alignment: u64,
    data_offset: u64,
    tensor_count: u64,
    kv_count: u64,
    path: ?[]u8 = null,

    pub fn deinit(self: *Shard, allocator: Allocator, io: Io) void {
        if (self.path) |p| {
            allocator.free(p);
            self.path = null;
        }
        if (self.mmap) |*m| {
            m.destroy(io);
            self.mmap = null;
        }
        if (self.file) |f| {
            f.close(io);
            self.file = null;
        }
    }
};

pub const ParseError = error{
    UnexpectedEof,
    InvalidMagic,
    UnsupportedVersion,
    InvalidValueType,
    InvalidDimensionCount,
    NestedArrayUnsupported,
    OutOfMemory,
};

const Reader = struct {
    buf: []const u8,
    pos: usize = 0,

    fn readBytes(self: *Reader, n: usize) ParseError![]const u8 {
        if (n > self.buf.len - self.pos) return error.UnexpectedEof;
        const out = self.buf[self.pos .. self.pos + n];
        self.pos += n;
        return out;
    }

    fn readInt(self: *Reader, comptime T: type) ParseError!T {
        const bytes = try self.readBytes(@sizeOf(T));
        return std.mem.readInt(T, bytes[0..@sizeOf(T)], .little);
    }

    fn readFloat(self: *Reader, comptime T: type) ParseError!T {
        const IntT = if (T == f32) u32 else u64;
        const bits = try self.readInt(IntT);
        return @bitCast(bits);
    }

    fn readString(self: *Reader) ParseError![]const u8 {
        const len_u64 = try self.readInt(u64);
        const len = std.math.cast(usize, len_u64) orelse return error.UnexpectedEof;
        return try self.readBytes(len);
    }

    fn skipValueOfType(self: *Reader, vt: ValueType) ParseError!void {
        switch (vt) {
            .uint8, .int8, .bool => _ = try self.readBytes(1),
            .uint16, .int16 => _ = try self.readBytes(2),
            .uint32, .int32, .float32 => _ = try self.readBytes(4),
            .uint64, .int64, .float64 => _ = try self.readBytes(8),
            .string => _ = try self.readString(),
            .array => {
                const elem_raw = try self.readInt(u32);
                const elem_vt = std.enums.fromInt(ValueType, elem_raw) orelse return error.InvalidValueType;
                const count = try self.readInt(u64);
                var i: u64 = 0;
                while (i < count) : (i += 1) {
                    try self.skipValueOfType(elem_vt);
                }
            },
        }
    }

    fn readValue(self: *Reader) ParseError!MetaValue {
        const raw_vt = try self.readInt(u32);
        const vt = std.enums.fromInt(ValueType, raw_vt) orelse return error.InvalidValueType;
        return switch (vt) {
            .uint8 => .{ .uint8 = try self.readInt(u8) },
            .int8 => .{ .int8 = try self.readInt(i8) },
            .uint16 => .{ .uint16 = try self.readInt(u16) },
            .int16 => .{ .int16 = try self.readInt(i16) },
            .uint32 => .{ .uint32 = try self.readInt(u32) },
            .int32 => .{ .int32 = try self.readInt(i32) },
            .float32 => .{ .float32 = try self.readFloat(f32) },
            .bool => .{ .bool = (try self.readInt(u8)) != 0 },
            .string => .{ .string = try self.readString() },
            .uint64 => .{ .uint64 = try self.readInt(u64) },
            .int64 => .{ .int64 = try self.readInt(i64) },
            .float64 => .{ .float64 = try self.readFloat(f64) },
            .array => blk: {
                const elem_raw = try self.readInt(u32);
                const elem_vt = std.enums.fromInt(ValueType, elem_raw) orelse return error.InvalidValueType;
                const len = try self.readInt(u64);
                const start = self.pos;
                const fixed_size: ?usize = switch (elem_vt) {
                    .uint8, .int8, .bool => 1,
                    .uint16, .int16 => 2,
                    .uint32, .int32, .float32 => 4,
                    .uint64, .int64, .float64 => 8,
                    .string, .array => null,
                };
                if (fixed_size) |sz| {
                    const total = std.math.mul(u64, len, sz) catch return error.UnexpectedEof;
                    const total_usize = std.math.cast(usize, total) orelse return error.UnexpectedEof;
                    _ = try self.readBytes(total_usize);
                } else {
                    var i: u64 = 0;
                    while (i < len) : (i += 1) {
                        try self.skipValueOfType(elem_vt);
                    }
                }
                break :blk .{ .array = .{
                    .elem_type = elem_vt,
                    .len = len,
                    .raw = self.buf[start..self.pos],
                } };
            },
        };
    }
};

pub fn alignUp(offset: u64, alignment: u64) u64 {
    if (alignment <= 1) return offset;
    const rem = offset % alignment;
    return if (rem == 0) offset else offset + (alignment - rem);
}

pub const GgufModel = struct {
    allocator: Allocator,
    shards: std.ArrayList(Shard),
    metadata: std.StringArrayHashMapUnmanaged(MetaValue),
    tensors: std.StringArrayHashMapUnmanaged(TensorInfo),

    pub fn init(allocator: Allocator) GgufModel {
        return .{
            .allocator = allocator,
            .shards = .empty,
            .metadata = .empty,
            .tensors = .empty,
        };
    }

    pub fn deinit(self: *GgufModel, io: Io) void {
        self.metadata.deinit(self.allocator);
        self.tensors.deinit(self.allocator);
        for (self.shards.items) |*s| {
            s.deinit(self.allocator, io);
        }
        self.shards.deinit(self.allocator);
    }

    pub fn addFile(self: *GgufModel, io: Io, path: []const u8) !void {
        const file = try Io.Dir.cwd().openFile(io, path, .{});
        errdefer file.close(io);

        const stat = try file.stat(io);
        const len = std.math.cast(usize, stat.size) orelse return error.FileTooBig;
        var mmap = try file.createMemoryMap(io, .{
            .len = len,
            .protection = .{ .read = true, .write = false },
        });
        errdefer mmap.destroy(io);

        const path_dup = try self.allocator.dupe(u8, path);
        errdefer self.allocator.free(path_dup);
        try self.addSliceInternal(file, mmap, mmap.memory, path_dup);
    }

    pub fn addMemorySlice(self: *GgufModel, bytes: []const u8) ParseError!void {
        try self.addSliceInternal(null, null, bytes, null);
    }

    fn addSliceInternal(self: *GgufModel, file: ?Io.File, mmap: ?Io.File.MemoryMap, bytes: []const u8, path: ?[]u8) ParseError!void {
        var r = Reader{ .buf = bytes };

        const magic = try r.readBytes(4);
        if (!std.mem.eql(u8, magic, &GGUF_MAGIC)) return error.InvalidMagic;

        const version = try r.readInt(u32);
        if (version < 2 or version > 3) return error.UnsupportedVersion;

        const tensor_count = try r.readInt(u64);
        const kv_count = try r.readInt(u64);

        var alignment: u64 = DEFAULT_ALIGNMENT;

        var kv_i: u64 = 0;
        while (kv_i < kv_count) : (kv_i += 1) {
            const key = try r.readString();
            const val = try r.readValue();
            if (std.mem.eql(u8, key, "general.alignment")) {
                if (val.asU64()) |a| {
                    if (a > 0) alignment = a;
                }
            }
            // Keep first shard's metadata if duplicated across shards (e.g. split.* differs,
            // general.* / arch.* lives on shard 0).
            if (!self.metadata.contains(key)) {
                try self.metadata.put(self.allocator, key, val);
            }
        }

        const shard_index = self.shards.items.len;
        const tensor_count_usize = std.math.cast(usize, tensor_count) orelse return error.UnexpectedEof;
        try self.tensors.ensureUnusedCapacity(self.allocator, tensor_count_usize);

        var t_i: u64 = 0;
        while (t_i < tensor_count) : (t_i += 1) {
            const name = try r.readString();
            const n_dims = try r.readInt(u32);
            if (n_dims == 0 or n_dims > 4) return error.InvalidDimensionCount;
            var dims: [4]u64 = .{ 1, 1, 1, 1 };
            for (0..n_dims) |d| {
                dims[d] = try r.readInt(u64);
            }
            const raw_type = try r.readInt(u32);
            const ggml_type: GgmlType = @enumFromInt(raw_type);
            const rel_offset = try r.readInt(u64);

            try self.tensors.put(self.allocator, name, .{
                .name = name,
                .n_dims = n_dims,
                .dims = dims,
                .ggml_type = ggml_type,
                .rel_offset = rel_offset,
                .shard_index = shard_index,
            });
        }

        const data_offset = alignUp(@intCast(r.pos), alignment);
        try self.shards.append(self.allocator, .{
            .file = file,
            .mmap = mmap,
            .bytes = bytes,
            .version = version,
            .alignment = alignment,
            .data_offset = data_offset,
            .tensor_count = tensor_count,
            .kv_count = kv_count,
            .path = path,
        });
    }

    pub fn getMeta(self: *const GgufModel, key: []const u8) ?MetaValue {
        return self.metadata.get(key);
    }

    pub fn getTensor(self: *const GgufModel, name: []const u8) ?TensorInfo {
        return self.tensors.get(name);
    }

    /// Returns the raw zero-copy byte slice for a tensor (fails if file is truncated / still downloading).
    pub fn tensorBytes(self: *const GgufModel, info: TensorInfo) error{OutOfBounds}![]const u8 {
        const shard = self.shards.items[info.shard_index];
        const start_u64 = shard.data_offset + info.rel_offset;
        const size_u64 = info.byteSize();
        const end_u64 = start_u64 + size_u64;
        if (end_u64 > shard.bytes.len) return error.OutOfBounds;
        const start: usize = @intCast(start_u64);
        const end: usize = @intCast(end_u64);
        return shard.bytes[start..end];
    }

    pub fn iterStringArray(arr: ArrayRef) StringArrayIter {
        return .{ .raw = arr.raw, .remaining = arr.len };
    }
};

pub const StringArrayIter = struct {
    raw: []const u8,
    pos: usize = 0,
    remaining: u64,

    pub fn next(self: *StringArrayIter) ParseError!?[]const u8 {
        if (self.remaining == 0) return null;
        if (8 > self.raw.len - self.pos) return error.UnexpectedEof;
        const len_u64 = std.mem.readInt(u64, self.raw[self.pos..][0..8], .little);
        self.pos += 8;
        const len = std.math.cast(usize, len_u64) orelse return error.UnexpectedEof;
        if (len > self.raw.len - self.pos) return error.UnexpectedEof;
        const s = self.raw[self.pos .. self.pos + len];
        self.pos += len;
        self.remaining -= 1;
        return s;
    }
};

pub fn printSummary(model: *const GgufModel, w: *Io.Writer) !void {
    try w.print("=== GGUF Summary ===\n", .{});
    try w.print("Shards: {d}, Metadata keys: {d}, Tensors: {d}\n", .{
        model.shards.items.len,
        model.metadata.count(),
        model.tensors.count(),
    });
    for (model.shards.items, 0..) |s, idx| {
        try w.print("  Shard {d}: v{d}, file_bytes={d}, data_offset={d}, alignment={d}, tensors={d}, kvs={d}\n", .{
            idx, s.version, s.bytes.len, s.data_offset, s.alignment, s.tensor_count, s.kv_count,
        });
    }

    try w.print("\n--- Key Metadata ---\n", .{});
    var it = model.metadata.iterator();
    while (it.next()) |entry| {
        const k = entry.key_ptr.*;
        const v = entry.value_ptr.*;
        switch (v) {
            .string => |s| {
                if (s.len <= 120) {
                    try w.print("  {s} = \"{s}\"\n", .{ k, s });
                } else {
                    try w.print("  {s} = <string len={d}>\n", .{ k, s.len });
                }
            },
            .array => |a| {
                try w.print("  {s} = array<{s}>[{d}] ({d} bytes)\n", .{
                    k, @tagName(a.elem_type), a.len, a.raw.len,
                });
            },
            .uint8 => |x| try w.print("  {s} = {d}\n", .{ k, x }),
            .int8 => |x| try w.print("  {s} = {d}\n", .{ k, x }),
            .uint16 => |x| try w.print("  {s} = {d}\n", .{ k, x }),
            .int16 => |x| try w.print("  {s} = {d}\n", .{ k, x }),
            .uint32 => |x| try w.print("  {s} = {d}\n", .{ k, x }),
            .int32 => |x| try w.print("  {s} = {d}\n", .{ k, x }),
            .uint64 => |x| try w.print("  {s} = {d}\n", .{ k, x }),
            .int64 => |x| try w.print("  {s} = {d}\n", .{ k, x }),
            .float32 => |x| try w.print("  {s} = {d}\n", .{ k, x }),
            .float64 => |x| try w.print("  {s} = {d}\n", .{ k, x }),
            .bool => |x| try w.print("  {s} = {}\n", .{ k, x }),
        }
    }

    // Aggregate tensor counts and bytes by GgmlType
    var type_counts: [64]u64 = @splat(0);
    var type_bytes: [64]u64 = @splat(0);
    var total_tensor_bytes: u64 = 0;

    var tit = model.tensors.iterator();
    while (tit.next()) |entry| {
        const t = entry.value_ptr.*;
        const raw: u32 = @intFromEnum(t.ggml_type);
        const b = t.byteSize();
        total_tensor_bytes += b;
        if (raw < 64) {
            type_counts[raw] += 1;
            type_bytes[raw] += b;
        }
    }

    try w.print("\n--- Tensor Quantization Breakdown (total {d:.2} GiB) ---\n", .{
        @as(f64, @floatFromInt(total_tensor_bytes)) / (1024.0 * 1024.0 * 1024.0),
    });
    for (0..64) |i| {
        if (type_counts[i] > 0) {
            const gt: GgmlType = @enumFromInt(@as(u32, @intCast(i)));
            const mib = @as(f64, @floatFromInt(type_bytes[i])) / (1024.0 * 1024.0);
            try w.print("  {s:<10} (id={d:>2}): {d:>4} tensors, {d:>9.2} MiB\n", .{
                gt.name(), i, type_counts[i], mib,
            });
        }
    }

    try w.print("\n--- Sample Tensors (non-block + blk.0 + blk.2 + blk.3 + blk.40) ---\n", .{});
    var tit2 = model.tensors.iterator();
    while (tit2.next()) |entry| {
        const t = entry.value_ptr.*;
        const show = !std.mem.startsWith(u8, t.name, "blk.") or
            std.mem.startsWith(u8, t.name, "blk.0.") or
            std.mem.startsWith(u8, t.name, "blk.2.") or
            std.mem.startsWith(u8, t.name, "blk.3.") or
            std.mem.startsWith(u8, t.name, "blk.40.");
        if (show) {
            try w.print("  {s:<42} type={s:<8} dims=[", .{ t.name, t.ggml_type.name() });
            for (0..t.n_dims) |d| {
                if (d > 0) try w.print(",", .{});
                try w.print("{d}", .{t.dims[d]});
            }
            try w.print("] bytes={d}\n", .{t.byteSize()});
        }
    }
}

test "parse synthetic GGUF v3 buffer" {
    const gpa = std.testing.allocator;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(gpa);

    // Header: GGUF v3, 1 tensor, 2 KVs
    try buf.appendSlice(gpa, &GGUF_MAGIC);
    try buf.appendSlice(gpa, &std.mem.toBytes(std.mem.nativeToLittle(u32, 3)));
    try buf.appendSlice(gpa, &std.mem.toBytes(std.mem.nativeToLittle(u64, 1)));
    try buf.appendSlice(gpa, &std.mem.toBytes(std.mem.nativeToLittle(u64, 2)));

    // KV 0: "general.architecture" = "qwen4exp"
    const k0 = "general.architecture";
    const v0 = "qwen4exp";
    try buf.appendSlice(gpa, &std.mem.toBytes(std.mem.nativeToLittle(u64, k0.len)));
    try buf.appendSlice(gpa, k0);
    try buf.appendSlice(gpa, &std.mem.toBytes(std.mem.nativeToLittle(u32, @intFromEnum(ValueType.string))));
    try buf.appendSlice(gpa, &std.mem.toBytes(std.mem.nativeToLittle(u64, v0.len)));
    try buf.appendSlice(gpa, v0);

    // KV 1: "general.alignment" = 32
    const k1 = "general.alignment";
    try buf.appendSlice(gpa, &std.mem.toBytes(std.mem.nativeToLittle(u64, k1.len)));
    try buf.appendSlice(gpa, k1);
    try buf.appendSlice(gpa, &std.mem.toBytes(std.mem.nativeToLittle(u32, @intFromEnum(ValueType.uint32))));
    try buf.appendSlice(gpa, &std.mem.toBytes(std.mem.nativeToLittle(u32, 32)));

    // Tensor 0: "blk.0.test" f32 [4] offset 0
    const tn = "blk.0.test";
    try buf.appendSlice(gpa, &std.mem.toBytes(std.mem.nativeToLittle(u64, tn.len)));
    try buf.appendSlice(gpa, tn);
    try buf.appendSlice(gpa, &std.mem.toBytes(std.mem.nativeToLittle(u32, 1)));
    try buf.appendSlice(gpa, &std.mem.toBytes(std.mem.nativeToLittle(u64, 4)));
    try buf.appendSlice(gpa, &std.mem.toBytes(std.mem.nativeToLittle(u32, @intFromEnum(GgmlType.f32))));
    try buf.appendSlice(gpa, &std.mem.toBytes(std.mem.nativeToLittle(u64, 0)));

    // Pad to 32-byte alignment and append 4 f32 values
    const pad_to: usize = @intCast(alignUp(@intCast(buf.items.len), 32));
    while (buf.items.len < pad_to) try buf.append(gpa, 0);
    const floats = [_]f32{ 1.0, 2.5, -3.0, 4.25 };
    try buf.appendSlice(gpa, std.mem.sliceAsBytes(&floats));

    var model = GgufModel.init(gpa);
    defer {
        model.metadata.deinit(gpa);
        model.tensors.deinit(gpa);
        model.shards.deinit(gpa);
    }

    try model.addMemorySlice(buf.items);
    try std.testing.expectEqualStrings("qwen4exp", model.getMeta("general.architecture").?.string);
    const t = model.getTensor("blk.0.test").?;
    try std.testing.expectEqual(@as(u64, 16), t.byteSize());
    const raw = try model.tensorBytes(t);
    const got: []align(1) const f32 = std.mem.bytesAsSlice(f32, raw);
    try std.testing.expectApproxEqAbs(@as(f32, 2.5), got[1], 1e-6);
}
