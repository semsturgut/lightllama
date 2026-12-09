const std = @import("std");
const gguf = @import("gguf.zig");
const tables = @import("quant_tables.zig");
const GgmlType = gguf.GgmlType;

const Vec4 = @Vector(4, f32);
const Vec8 = @Vector(8, f32);

inline fn readU16LE(bytes: []const u8, off: usize) u16 {
    return std.mem.readInt(u16, bytes[off..][0..2], .little);
}

inline fn readU32LE(bytes: []const u8, off: usize) u32 {
    return std.mem.readInt(u32, bytes[off..][0..4], .little);
}

inline fn readF16(bytes: []const u8, off: usize) f32 {
    const bits = readU16LE(bytes, off);
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

inline fn readBF16(bytes: []const u8, off: usize) f32 {
    const bits: u32 = @as(u32, readU16LE(bytes, off)) << 16;
    return @bitCast(bits);
}

inline fn getScaleMinK4(j: usize, q: *const [12]u8) struct { sc: u8, m: u8 } {
    if (j < 4) {
        return .{ .sc = q[j] & 63, .m = q[j + 4] & 63 };
    } else {
        return .{
            .sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            .m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        };
    }
}

pub fn dequantizeRow(ggml_type: GgmlType, src: []const u8, dst: []f32) void {
    switch (ggml_type) {
        .f32 => dequantF32(src, dst),
        .f16 => dequantF16(src, dst),
        .bf16 => dequantBF16(src, dst),
        .q4_0 => dequantQ4_0(src, dst),
        .q4_1 => dequantQ4_1(src, dst),
        .q8_0 => dequantQ8_0(src, dst),
        .iq4_nl => dequantIQ4_NL(src, dst),
        .q4_k => dequantQ4_K(src, dst),
        .q5_k => dequantQ5_K(src, dst),
        .q6_k => dequantQ6_K(src, dst),
        .iq2_xxs => dequantIQ2_XXS(src, dst),
        .iq2_xs => dequantIQ2_XS(src, dst),
        .iq2_s => dequantIQ2_S(src, dst),
        .iq3_xxs => dequantIQ3_XXS(src, dst),
        .iq1_s => dequantMixedIQ(.iq1_s, src, dst),
        .iq1_m => dequantMixedIQ(.iq1_m, src, dst),
        .iq3_s => dequantMixedIQ(.iq3_s, src, dst),
        .iq4_xs => dequantIQ4_XS(src, dst),
        else => @panic("unsupported ggml_type in dequantizeRow"),
    }
}

pub fn vecDotF32(ggml_type: GgmlType, weight_row: []const u8, x: []const f32) f32 {
    return switch (ggml_type) {
        .f32 => dotF32(weight_row, x),
        .f16 => dotF16(weight_row, x),
        .bf16 => dotBF16(weight_row, x),
        .q4_0 => dotQ4_0(weight_row, x),
        .q4_1 => dotQ4_1(weight_row, x),
        .q8_0 => dotQ8_0(weight_row, x),
        .iq4_nl => dotIQ4_NL(weight_row, x),
        .q4_k => dotQ4_K(weight_row, x),
        .q5_k => dotQ5_K(weight_row, x),
        .q6_k => dotQ6_K(weight_row, x),
        .iq2_xxs => dotIQ2_XXS(weight_row, x),
        .iq2_xs => dotIQ2_XS(weight_row, x),
        .iq2_s => dotIQ2_S(weight_row, x),
        .iq3_xxs => dotIQ3_XXS(weight_row, x),
        .iq1_s => dotMixedIQ(.iq1_s, weight_row, x),
        .iq1_m => dotMixedIQ(.iq1_m, weight_row, x),
        .iq3_s => dotMixedIQ(.iq3_s, weight_row, x),
        .iq4_xs => dotIQ4_XS(weight_row, x),
        else => @panic("unsupported ggml_type in vecDotF32"),
    };
}

// GGML IQ1_S, IQ1_M and IQ3_S block layouts (ggml-quants.c, MIT).
inline fn decodeMixedGroup(comptime gt: GgmlType, b: []const u8, sub: usize, group: usize) Vec8 {
    var out: [8]f32 = undefined;
    if (gt == .iq3_s) {
        const high: usize = b[66 + sub];
        const i = 2 + sub * 8 + group * 2;
        const low = tables.iq3s_grid[@as(usize, b[i]) | (((high >> @intCast(group * 2)) & 1) << 8)];
        const upper = tables.iq3s_grid[@as(usize, b[i + 1]) | (((high >> @intCast(group * 2 + 1)) & 1) << 8)];
        const scale = (b[106 + sub / 2] >> @as(u3, @intCast(4 * (sub & 1)))) & 15;
        const d = readF16(b, 0) * @as(f32, @floatFromInt(1 + 2 * @as(u16, scale)));
        const signs = b[74 + sub * 4 + group];
        inline for (0..4) |j| {
            out[j] = d * @as(f32, @floatFromInt(@as(u8, @truncate(low >> (8 * j))))) *
                @as(f32, if (signs & (1 << j) == 0) 1 else -1);
            out[4 + j] = d * @as(f32, @floatFromInt(@as(u8, @truncate(upper >> (8 * j))))) *
                @as(f32, if (signs & (16 << j) == 0) 1 else -1);
        }
        return out;
    }

    const idx: usize, const d: f32, const negative: bool = if (gt == .iq1_s) blk: {
        const high = readU16LE(b, 34 + 2 * sub);
        break :blk .{
            @as(usize, b[2 + 4 * sub + group]) | ((@as(usize, high >> @intCast(3 * group)) & 7) << 8),
            readF16(b, 0) * @as(f32, @floatFromInt(1 + 2 * ((high >> 12) & 7))),
            high & 0x8000 != 0,
        };
    } else blk: {
        const base = (readU16LE(b, 48) >> 12) | ((readU16LE(b, 50) >> 8) & 0xf0) |
            ((readU16LE(b, 52) >> 4) & 0xf00) | (readU16LE(b, 54) & 0xf000);
        const scale_word = readU16LE(b, 48 + 2 * (sub / 2));
        const scale = (scale_word >> @as(u4, @intCast(6 * (sub & 1) + 3 * (group / 2)))) & 7;
        const high = b[32 + 2 * sub + group / 2] >> @as(u3, @intCast(4 * (group & 1)));
        break :blk .{
            @as(usize, b[4 * sub + group]) | (@as(usize, high & 7) << 8),
            @as(f32, @floatCast(@as(f16, @bitCast(base)))) * @as(f32, @floatFromInt(1 + 2 * scale)),
            high & 8 != 0,
        };
    };
    const raw: [8]i8 = @bitCast(std.mem.nativeToLittle(u64, tables.iq1s_grid[idx]));
    const delta: f32 = if (negative) -0.125 else 0.125;
    inline for (0..8) |j| out[j] = d * (@as(f32, @floatFromInt(raw[j])) + delta);
    return out;
}

fn dequantMixedIQ(comptime gt: GgmlType, src: []const u8, dst: []f32) void {
    const stride: usize = @intCast(gt.typeSize());
    for (0..dst.len / 256) |block| {
        const b = src[block * stride ..][0..stride];
        for (0..8) |sub| for (0..4) |group| {
            const out: [8]f32 = decodeMixedGroup(gt, b, sub, group);
            dst[block * 256 + sub * 32 + group * 8 ..][0..8].* = out;
        };
    }
}

fn dotMixedIQ(comptime gt: GgmlType, src: []const u8, x: []const f32) f32 {
    const stride: usize = @intCast(gt.typeSize());
    var sum: Vec8 = @splat(0);
    for (0..x.len / 256) |block| {
        const b = src[block * stride ..][0..stride];
        for (0..8) |sub| for (0..4) |group| {
            const v: Vec8 = x[block * 256 + sub * 32 + group * 8 ..][0..8].*;
            sum += decodeMixedGroup(gt, b, sub, group) * v;
        };
    }
    return @reduce(.Add, sum);
}

// ---------- F32 / F16 / BF16 ----------

fn dequantF32(src: []const u8, dst: []f32) void {
    const src_f32: []align(1) const f32 = std.mem.bytesAsSlice(f32, src);
    @memcpy(dst, src_f32[0..dst.len]);
}

fn dotF32(src: []const u8, x: []const f32) f32 {
    const w: []align(1) const f32 = std.mem.bytesAsSlice(f32, src);
    var acc: Vec8 = @splat(0.0);
    var i: usize = 0;
    while (i + 8 <= x.len) : (i += 8) {
        const wv: Vec8 = w[i..][0..8].*;
        const xv: Vec8 = x[i..][0..8].*;
        acc = @mulAdd(Vec8, wv, xv, acc);
    }
    var sum: f32 = @reduce(.Add, acc);
    while (i < x.len) : (i += 1) {
        sum += w[i] * x[i];
    }
    return sum;
}

fn dequantF16(src: []const u8, dst: []f32) void {
    for (dst, 0..) |*y, i| {
        y.* = readF16(src, i * 2);
    }
}

fn dotF16(src: []const u8, x: []const f32) f32 {
    var acc: Vec8 = @splat(0.0);
    var i: usize = 0;
    while (i + 8 <= x.len) : (i += 8) {
        var wv: [8]f32 = undefined;
        inline for (0..8) |k| wv[k] = readF16(src, (i + k) * 2);
        acc = @mulAdd(Vec8, @as(Vec8, wv), x[i..][0..8].*, acc);
    }
    var sum: f32 = @reduce(.Add, acc);
    while (i < x.len) : (i += 1) {
        sum += readF16(src, i * 2) * x[i];
    }
    return sum;
}

fn dequantBF16(src: []const u8, dst: []f32) void {
    for (dst, 0..) |*y, i| {
        y.* = readBF16(src, i * 2);
    }
}

fn dotBF16(src: []const u8, x: []const f32) f32 {
    var acc: Vec8 = @splat(0.0);
    var i: usize = 0;
    while (i + 8 <= x.len) : (i += 8) {
        var wv: [8]f32 = undefined;
        inline for (0..8) |k| wv[k] = readBF16(src, (i + k) * 2);
        acc = @mulAdd(Vec8, @as(Vec8, wv), x[i..][0..8].*, acc);
    }
    var sum: f32 = @reduce(.Add, acc);
    while (i < x.len) : (i += 1) {
        sum += readBF16(src, i * 2) * x[i];
    }
    return sum;
}

// ---------- Q4_0 (block=32, 18 bytes) & Q4_1 (block=32, 20 bytes) ----------

fn dequantQ4_0(src: []const u8, dst: []f32) void {
    const nb = dst.len / 32;
    for (0..nb) |b| {
        const blk = src[b * 18 ..][0..18];
        const d = readF16(blk, 0);
        const qs = blk[2..18];
        const y = dst[b * 32 ..][0..32];
        for (0..16) |j| {
            const x0: i32 = @as(i32, qs[j] & 0x0F) - 8;
            const x1: i32 = @as(i32, qs[j] >> 4) - 8;
            y[j] = d * @as(f32, @floatFromInt(x0));
            y[j + 16] = d * @as(f32, @floatFromInt(x1));
        }
    }
}

fn dotQ4_0(src: []const u8, x: []const f32) f32 {
    const nb = x.len / 32;
    var sum: f32 = 0.0;
    for (0..nb) |b| {
        const blk = src[b * 18 ..][0..18];
        const d = readF16(blk, 0);
        const qs = blk[2..18];
        const xb = x[b * 32 ..][0..32];
        var acc: Vec8 = @splat(0.0);
        inline for (0..2) |g| {
            var lo: [8]f32 = undefined;
            var hi: [8]f32 = undefined;
            inline for (0..8) |k| {
                const byte = qs[g * 8 + k];
                lo[k] = @floatFromInt(@as(i32, byte & 0x0F) - 8);
                hi[k] = @floatFromInt(@as(i32, byte >> 4) - 8);
            }
            acc = @mulAdd(Vec8, @as(Vec8, lo), xb[g * 8 ..][0..8].*, acc);
            acc = @mulAdd(Vec8, @as(Vec8, hi), xb[16 + g * 8 ..][0..8].*, acc);
        }
        sum += d * @reduce(.Add, acc);
    }
    return sum;
}

fn dequantQ4_1(src: []const u8, dst: []f32) void {
    const nb = dst.len / 32;
    for (0..nb) |b| {
        const blk = src[b * 20 ..][0..20];
        const d = readF16(blk, 0);
        const m = readF16(blk, 2);
        const qs = blk[4..20];
        const y = dst[b * 32 ..][0..32];
        for (0..16) |j| {
            y[j] = d * @as(f32, @floatFromInt(qs[j] & 0x0F)) + m;
            y[j + 16] = d * @as(f32, @floatFromInt(qs[j] >> 4)) + m;
        }
    }
}

fn dotQ4_1(src: []const u8, x: []const f32) f32 {
    const nb = x.len / 32;
    var sum: f32 = 0.0;
    for (0..nb) |b| {
        const blk = src[b * 20 ..][0..20];
        const d = readF16(blk, 0);
        const m = readF16(blk, 2);
        const qs = blk[4..20];
        const xb = x[b * 32 ..][0..32];
        var acc: Vec8 = @splat(0.0);
        var xsum: Vec8 = @splat(0.0);
        inline for (0..2) |g| {
            var lo: [8]f32 = undefined;
            var hi: [8]f32 = undefined;
            inline for (0..8) |k| {
                const byte = qs[g * 8 + k];
                lo[k] = @floatFromInt(byte & 0x0F);
                hi[k] = @floatFromInt(byte >> 4);
            }
            const x_lo: Vec8 = xb[g * 8 ..][0..8].*;
            const x_hi: Vec8 = xb[16 + g * 8 ..][0..8].*;
            acc = @mulAdd(Vec8, @as(Vec8, lo), x_lo, acc);
            acc = @mulAdd(Vec8, @as(Vec8, hi), x_hi, acc);
            xsum += x_lo + x_hi;
        }
        sum += d * @reduce(.Add, acc) + m * @reduce(.Add, xsum);
    }
    return sum;
}

// ---------- Q8_0 (block=32, 34 bytes) ----------

fn dequantQ8_0(src: []const u8, dst: []f32) void {
    const nb = dst.len / 32;
    for (0..nb) |b| {
        const blk = src[b * 34 ..][0..34];
        const d = readF16(blk, 0);
        const y = dst[b * 32 ..][0..32];
        for (0..32) |j| {
            const q: i8 = @bitCast(blk[2 + j]);
            y[j] = d * @as(f32, @floatFromInt(q));
        }
    }
}

fn dotQ8_0(src: []const u8, x: []const f32) f32 {
    const nb = x.len / 32;
    var sum: f32 = 0.0;
    for (0..nb) |b| {
        const blk = src[b * 34 ..][0..34];
        const d = readF16(blk, 0);
        const xb = x[b * 32 ..][0..32];
        var acc: Vec8 = @splat(0.0);
        inline for (0..4) |g| {
            var qv: [8]f32 = undefined;
            inline for (0..8) |k| {
                const q: i8 = @bitCast(blk[2 + g * 8 + k]);
                qv[k] = @floatFromInt(q);
            }
            acc = @mulAdd(Vec8, @as(Vec8, qv), xb[g * 8 ..][0..8].*, acc);
        }
        sum += d * @reduce(.Add, acc);
    }
    return sum;
}

// ---------- IQ4_NL (block=32, 18 bytes) ----------

fn dequantIQ4_NL(src: []const u8, dst: []f32) void {
    const nb = dst.len / 32;
    for (0..nb) |b| {
        const blk = src[b * 18 ..][0..18];
        const d = readF16(blk, 0);
        const qs = blk[2..18];
        const y = dst[b * 32 ..][0..32];
        for (0..16) |j| {
            y[j] = d * @as(f32, @floatFromInt(tables.kvalues_iq4nl[qs[j] & 0x0F]));
            y[j + 16] = d * @as(f32, @floatFromInt(tables.kvalues_iq4nl[qs[j] >> 4]));
        }
    }
}

fn dotIQ4_NL(src: []const u8, x: []const f32) f32 {
    const nb = x.len / 32;
    var sum: f32 = 0.0;
    for (0..nb) |b| {
        const blk = src[b * 18 ..][0..18];
        const d = readF16(blk, 0);
        const qs = blk[2..18];
        const xb = x[b * 32 ..][0..32];
        var acc: Vec8 = @splat(0.0);
        inline for (0..2) |g| {
            var lo: [8]f32 = undefined;
            var hi: [8]f32 = undefined;
            inline for (0..8) |k| {
                const byte = qs[g * 8 + k];
                lo[k] = @floatFromInt(tables.kvalues_iq4nl[byte & 0x0F]);
                hi[k] = @floatFromInt(tables.kvalues_iq4nl[byte >> 4]);
            }
            acc = @mulAdd(Vec8, @as(Vec8, lo), xb[g * 8 ..][0..8].*, acc);
            acc = @mulAdd(Vec8, @as(Vec8, hi), xb[16 + g * 8 ..][0..8].*, acc);
        }
        sum += d * @reduce(.Add, acc);
    }
    return sum;
}

// ---------- IQ4_XS (block=256, 136 bytes) ----------

fn dequantIQ4_XS(src: []const u8, dst: []f32) void {
    const nb = dst.len / 256;
    for (0..nb) |b| {
        const blk = src[b * 136 ..][0..136];
        const d = readF16(blk, 0);
        const scales_h = std.mem.readInt(u16, blk[2..4], .little);
        const scales_l = blk[4..8];
        const qs_all = blk[8..136];
        for (0..8) |ib| {
            const sl_byte = scales_l[ib >> 1];
            const lo4: u32 = if ((ib & 1) == 0) (sl_byte & 0x0F) else (sl_byte >> 4);
            const hi2: u32 = (scales_h >> @intCast(2 * ib)) & 3;
            const ls: i32 = @as(i32, @intCast(lo4 | (hi2 << 4))) - 32;
            const dl: f32 = d * @as(f32, @floatFromInt(ls));
            const qs = qs_all[ib * 16 ..][0..16];
            const y = dst[b * 256 + ib * 32 ..][0..32];
            for (0..16) |j| {
                y[j] = dl * @as(f32, @floatFromInt(tables.kvalues_iq4nl[qs[j] & 0x0F]));
                y[j + 16] = dl * @as(f32, @floatFromInt(tables.kvalues_iq4nl[qs[j] >> 4]));
            }
        }
    }
}

fn dotIQ4_XS(src: []const u8, x: []const f32) f32 {
    const nb = x.len / 256;
    var sum: f32 = 0.0;
    for (0..nb) |b| {
        const blk = src[b * 136 ..][0..136];
        const d = readF16(blk, 0);
        const scales_h = std.mem.readInt(u16, blk[2..4], .little);
        const scales_l = blk[4..8];
        const qs_all = blk[8..136];
        for (0..8) |ib| {
            const sl_byte = scales_l[ib >> 1];
            const lo4: u32 = if ((ib & 1) == 0) (sl_byte & 0x0F) else (sl_byte >> 4);
            const hi2: u32 = (scales_h >> @intCast(2 * ib)) & 3;
            const ls: i32 = @as(i32, @intCast(lo4 | (hi2 << 4))) - 32;
            const dl: f32 = d * @as(f32, @floatFromInt(ls));
            const qs = qs_all[ib * 16 ..][0..16];
            const xb = x[b * 256 + ib * 32 ..][0..32];
            var acc: Vec8 = @splat(0.0);
            inline for (0..2) |g| {
                var lo: [8]f32 = undefined;
                var hi: [8]f32 = undefined;
                inline for (0..8) |k| {
                    const byte = qs[g * 8 + k];
                    lo[k] = @floatFromInt(tables.kvalues_iq4nl[byte & 0x0F]);
                    hi[k] = @floatFromInt(tables.kvalues_iq4nl[byte >> 4]);
                }
                acc = @mulAdd(Vec8, @as(Vec8, lo), xb[g * 8 ..][0..8].*, acc);
                acc = @mulAdd(Vec8, @as(Vec8, hi), xb[16 + g * 8 ..][0..8].*, acc);
            }
            sum += dl * @reduce(.Add, acc);
        }
    }
    return sum;
}

// ---------- Q4_K (block=256, 144 bytes) ----------

fn dequantQ4_K(src: []const u8, dst: []f32) void {
    const nb = dst.len / 256;
    for (0..nb) |b| {
        const blk = src[b * 144 ..][0..144];
        const d = readF16(blk, 0);
        const dmin = readF16(blk, 2);
        const scales: *const [12]u8 = blk[4..16];
        var q_off: usize = 16;
        var y_off: usize = b * 256;

        var is: usize = 0;
        var j: usize = 0;
        while (j < 256) : (j += 64) {
            const sm0 = getScaleMinK4(is, scales);
            const d1 = d * @as(f32, @floatFromInt(sm0.sc));
            const m1 = dmin * @as(f32, @floatFromInt(sm0.m));
            const sm1 = getScaleMinK4(is + 1, scales);
            const d2 = d * @as(f32, @floatFromInt(sm1.sc));
            const m2 = dmin * @as(f32, @floatFromInt(sm1.m));
            const q = blk[q_off..][0..32];
            for (0..32) |l| {
                dst[y_off + l] = d1 * @as(f32, @floatFromInt(q[l] & 0x0F)) - m1;
            }
            for (0..32) |l| {
                dst[y_off + 32 + l] = d2 * @as(f32, @floatFromInt(q[l] >> 4)) - m2;
            }
            q_off += 32;
            y_off += 64;
            is += 2;
        }
    }
}

fn dotQ4_K(src: []const u8, x: []const f32) f32 {
    const nb = x.len / 256;
    var total: f32 = 0.0;
    for (0..nb) |b| {
        const blk = src[b * 144 ..][0..144];
        const d = readF16(blk, 0);
        const dmin = readF16(blk, 2);
        const scales: *const [12]u8 = blk[4..16];
        var q_off: usize = 16;
        var x_off: usize = b * 256;

        var is: usize = 0;
        var j: usize = 0;
        while (j < 256) : (j += 64) {
            const sm0 = getScaleMinK4(is, scales);
            const d1 = d * @as(f32, @floatFromInt(sm0.sc));
            const m1 = dmin * @as(f32, @floatFromInt(sm0.m));
            const sm1 = getScaleMinK4(is + 1, scales);
            const d2 = d * @as(f32, @floatFromInt(sm1.sc));
            const m2 = dmin * @as(f32, @floatFromInt(sm1.m));
            const q = blk[q_off..][0..32];
            const x1 = x[x_off..][0..32];
            const x2 = x[x_off + 32 ..][0..32];

            var qx1: Vec8 = @splat(0.0);
            var sx1: Vec8 = @splat(0.0);
            var qx2: Vec8 = @splat(0.0);
            var sx2: Vec8 = @splat(0.0);
            inline for (0..4) |g| {
                var lo: [8]f32 = undefined;
                var hi: [8]f32 = undefined;
                inline for (0..8) |k| {
                    const byte = q[g * 8 + k];
                    lo[k] = @floatFromInt(byte & 0x0F);
                    hi[k] = @floatFromInt(byte >> 4);
                }
                const xv1: Vec8 = x1[g * 8 ..][0..8].*;
                const xv2: Vec8 = x2[g * 8 ..][0..8].*;
                qx1 = @mulAdd(Vec8, @as(Vec8, lo), xv1, qx1);
                sx1 += xv1;
                qx2 = @mulAdd(Vec8, @as(Vec8, hi), xv2, qx2);
                sx2 += xv2;
            }
            total += d1 * @reduce(.Add, qx1) - m1 * @reduce(.Add, sx1);
            total += d2 * @reduce(.Add, qx2) - m2 * @reduce(.Add, sx2);

            q_off += 32;
            x_off += 64;
            is += 2;
        }
    }
    return total;
}

// ---------- Q5_K (block=256, 176 bytes) ----------

fn dequantQ5_K(src: []const u8, dst: []f32) void {
    const nb = dst.len / 256;
    for (0..nb) |b| {
        const blk = src[b * 176 ..][0..176];
        const d = readF16(blk, 0);
        const dmin = readF16(blk, 2);
        const scales: *const [12]u8 = blk[4..16];
        const qh = blk[16..48];
        var ql_off: usize = 48;
        var y_off: usize = b * 256;

        var is: usize = 0;
        var bit1: u8 = 1;
        var bit2: u8 = 2;
        var j: usize = 0;
        while (j < 256) : (j += 64) {
            const sm0 = getScaleMinK4(is, scales);
            const d1 = d * @as(f32, @floatFromInt(sm0.sc));
            const m1 = dmin * @as(f32, @floatFromInt(sm0.m));
            const sm1 = getScaleMinK4(is + 1, scales);
            const d2 = d * @as(f32, @floatFromInt(sm1.sc));
            const m2 = dmin * @as(f32, @floatFromInt(sm1.m));
            const ql = blk[ql_off..][0..32];
            for (0..32) |l| {
                const hi1: u8 = if ((qh[l] & bit1) != 0) 16 else 0;
                dst[y_off + l] = d1 * @as(f32, @floatFromInt((ql[l] & 0x0F) + hi1)) - m1;
            }
            for (0..32) |l| {
                const hi2: u8 = if ((qh[l] & bit2) != 0) 16 else 0;
                dst[y_off + 32 + l] = d2 * @as(f32, @floatFromInt((ql[l] >> 4) + hi2)) - m2;
            }
            ql_off += 32;
            y_off += 64;
            is += 2;
            bit1 <<= 2;
            bit2 <<= 2;
        }
    }
}

fn dotQ5_K(src: []const u8, x: []const f32) f32 {
    const nb = x.len / 256;
    var total: f32 = 0.0;
    for (0..nb) |b| {
        const blk = src[b * 176 ..][0..176];
        const d = readF16(blk, 0);
        const dmin = readF16(blk, 2);
        const scales: *const [12]u8 = blk[4..16];
        const qh = blk[16..48];
        var ql_off: usize = 48;
        var x_off: usize = b * 256;

        var is: usize = 0;
        var bit1: u8 = 1;
        var bit2: u8 = 2;
        var j: usize = 0;
        while (j < 256) : (j += 64) {
            const sm0 = getScaleMinK4(is, scales);
            const d1 = d * @as(f32, @floatFromInt(sm0.sc));
            const m1 = dmin * @as(f32, @floatFromInt(sm0.m));
            const sm1 = getScaleMinK4(is + 1, scales);
            const d2 = d * @as(f32, @floatFromInt(sm1.sc));
            const m2 = dmin * @as(f32, @floatFromInt(sm1.m));
            const ql = blk[ql_off..][0..32];
            const x1 = x[x_off..][0..32];
            const x2 = x[x_off + 32 ..][0..32];

            var qx1: Vec8 = @splat(0.0);
            var sx1: Vec8 = @splat(0.0);
            var qx2: Vec8 = @splat(0.0);
            var sx2: Vec8 = @splat(0.0);
            inline for (0..4) |g| {
                var lo: [8]f32 = undefined;
                var hi: [8]f32 = undefined;
                inline for (0..8) |k| {
                    const idx = g * 8 + k;
                    const byte = ql[idx];
                    const hbyte = qh[idx];
                    const h1: u8 = if ((hbyte & bit1) != 0) 16 else 0;
                    const h2: u8 = if ((hbyte & bit2) != 0) 16 else 0;
                    lo[k] = @floatFromInt((byte & 0x0F) + h1);
                    hi[k] = @floatFromInt((byte >> 4) + h2);
                }
                const xv1: Vec8 = x1[g * 8 ..][0..8].*;
                const xv2: Vec8 = x2[g * 8 ..][0..8].*;
                qx1 = @mulAdd(Vec8, @as(Vec8, lo), xv1, qx1);
                sx1 += xv1;
                qx2 = @mulAdd(Vec8, @as(Vec8, hi), xv2, qx2);
                sx2 += xv2;
            }
            total += d1 * @reduce(.Add, qx1) - m1 * @reduce(.Add, sx1);
            total += d2 * @reduce(.Add, qx2) - m2 * @reduce(.Add, sx2);

            ql_off += 32;
            x_off += 64;
            is += 2;
            bit1 <<= 2;
            bit2 <<= 2;
        }
    }
    return total;
}

// ---------- Q6_K (block=256, 210 bytes) ----------

fn dequantQ6_K(src: []const u8, dst: []f32) void {
    const nb = dst.len / 256;
    for (0..nb) |b| {
        const blk = src[b * 210 ..][0..210];
        const d = readF16(blk, 208);
        var ql_off: usize = 0;
        var qh_off: usize = 128;
        var sc_off: usize = 192;
        var y_off: usize = b * 256;

        for (0..2) |_| {
            const ql = blk[ql_off..][0..64];
            const qh = blk[qh_off..][0..32];
            const sc = blk[sc_off..][0..8];
            for (0..32) |l| {
                const is = l / 16;
                const q1: i32 = @as(i32, (ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const q2: i32 = @as(i32, (ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const q3: i32 = @as(i32, (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const q4: i32 = @as(i32, (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                const s0: i8 = @bitCast(sc[is + 0]);
                const s2: i8 = @bitCast(sc[is + 2]);
                const s4: i8 = @bitCast(sc[is + 4]);
                const s6: i8 = @bitCast(sc[is + 6]);
                dst[y_off + l + 0] = d * @as(f32, @floatFromInt(s0)) * @as(f32, @floatFromInt(q1));
                dst[y_off + l + 32] = d * @as(f32, @floatFromInt(s2)) * @as(f32, @floatFromInt(q2));
                dst[y_off + l + 64] = d * @as(f32, @floatFromInt(s4)) * @as(f32, @floatFromInt(q3));
                dst[y_off + l + 96] = d * @as(f32, @floatFromInt(s6)) * @as(f32, @floatFromInt(q4));
            }
            y_off += 128;
            ql_off += 64;
            qh_off += 32;
            sc_off += 8;
        }
    }
}

fn dotQ6_K(src: []const u8, x: []const f32) f32 {
    const nb = x.len / 256;
    var total: f32 = 0.0;
    for (0..nb) |b| {
        const blk = src[b * 210 ..][0..210];
        const d = readF16(blk, 208);
        var ql_off: usize = 0;
        var qh_off: usize = 128;
        var sc_off: usize = 192;
        var x_off: usize = b * 256;
        var bsum: f32 = 0.0;

        for (0..2) |_| {
            const ql = blk[ql_off..][0..64];
            const qh = blk[qh_off..][0..32];
            const sc = blk[sc_off..][0..8];
            const xb = x[x_off..][0..128];

            inline for (0..2) |is| {
                const s0: f32 = @floatFromInt(@as(i8, @bitCast(sc[is + 0])));
                const s2: f32 = @floatFromInt(@as(i8, @bitCast(sc[is + 2])));
                const s4: f32 = @floatFromInt(@as(i8, @bitCast(sc[is + 4])));
                const s6: f32 = @floatFromInt(@as(i8, @bitCast(sc[is + 6])));

                var a0: Vec8 = @splat(0.0);
                var a2: Vec8 = @splat(0.0);
                var a4: Vec8 = @splat(0.0);
                var a6: Vec8 = @splat(0.0);

                inline for (0..2) |g| {
                    const base = is * 16 + g * 8;
                    var v1: [8]f32 = undefined;
                    var v2: [8]f32 = undefined;
                    var v3: [8]f32 = undefined;
                    var v4: [8]f32 = undefined;
                    inline for (0..8) |k| {
                        const l = base + k;
                        const q1: i32 = @as(i32, (ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const q2: i32 = @as(i32, (ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const q3: i32 = @as(i32, (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const q4: i32 = @as(i32, (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        v1[k] = @floatFromInt(q1);
                        v2[k] = @floatFromInt(q2);
                        v3[k] = @floatFromInt(q3);
                        v4[k] = @floatFromInt(q4);
                    }
                    a0 = @mulAdd(Vec8, @as(Vec8, v1), xb[base..][0..8].*, a0);
                    a2 = @mulAdd(Vec8, @as(Vec8, v2), xb[base + 32 ..][0..8].*, a2);
                    a4 = @mulAdd(Vec8, @as(Vec8, v3), xb[base + 64 ..][0..8].*, a4);
                    a6 = @mulAdd(Vec8, @as(Vec8, v4), xb[base + 96 ..][0..8].*, a6);
                }

                bsum += s0 * @reduce(.Add, a0) + s2 * @reduce(.Add, a2) +
                    s4 * @reduce(.Add, a4) + s6 * @reduce(.Add, a6);
            }

            x_off += 128;
            ql_off += 64;
            qh_off += 32;
            sc_off += 8;
        }
        total += d * bsum;
    }
    return total;
}

// ---------- IQ2_XXS (block=256, 66 bytes) ----------

inline fn unpackGrid8Signed(grid_val: u64, signs: u8) Vec8 {
    const bytes: [8]u8 = @bitCast(std.mem.nativeToLittle(u64, grid_val));
    var out: [8]f32 = undefined;
    inline for (0..8) |j| {
        const g: f32 = @floatFromInt(bytes[j]);
        out[j] = if ((signs & tables.kmask_iq2xs[j]) != 0) -g else g;
    }
    return out;
}

fn dequantIQ2_XXS(src: []const u8, dst: []f32) void {
    const nb = dst.len / 256;
    for (0..nb) |b| {
        const blk = src[b * 66 ..][0..66];
        const d = readF16(blk, 0);
        const qs = blk[2..66];
        var y_off = b * 256;

        for (0..8) |ib32| {
            const aux0 = qs[ib32 * 8 ..][0..4];
            const aux1 = readU32LE(qs, ib32 * 8 + 4);
            const db = d * (0.5 + @as(f32, @floatFromInt(aux1 >> 28))) * 0.25;
            for (0..4) |l| {
                const grid_bytes: [8]u8 = @bitCast(std.mem.nativeToLittle(u64, tables.iq2xxs_grid[aux0[l]]));
                const signs = tables.ksigns_iq2xs[(aux1 >> @intCast(7 * l)) & 127];
                for (0..8) |j| {
                    const sign: f32 = if ((signs & tables.kmask_iq2xs[j]) != 0) -1.0 else 1.0;
                    dst[y_off + j] = db * @as(f32, @floatFromInt(grid_bytes[j])) * sign;
                }
                y_off += 8;
            }
        }
    }
}

fn dotIQ2_XXS(src: []const u8, x: []const f32) f32 {
    const nb = x.len / 256;
    var total: f32 = 0.0;
    for (0..nb) |b| {
        const blk = src[b * 66 ..][0..66];
        const d = readF16(blk, 0);
        const qs = blk[2..66];
        var x_off = b * 256;
        var bsum: f32 = 0.0;

        for (0..8) |ib32| {
            const aux0 = qs[ib32 * 8 ..][0..4];
            const aux1 = readU32LE(qs, ib32 * 8 + 4);
            const scale = (0.5 + @as(f32, @floatFromInt(aux1 >> 28))) * 0.25;
            var acc: Vec8 = @splat(0.0);
            inline for (0..4) |l| {
                const signs = tables.ksigns_iq2xs[(aux1 >> @intCast(7 * l)) & 127];
                const gv = unpackGrid8Signed(tables.iq2xxs_grid[aux0[l]], signs);
                acc = @mulAdd(Vec8, gv, x[x_off..][0..8].*, acc);
                x_off += 8;
            }
            bsum += scale * @reduce(.Add, acc);
        }
        total += d * bsum;
    }
    return total;
}

// ---------- IQ2_XS (block=256, 74 bytes) ----------

fn dequantIQ2_XS(src: []const u8, dst: []f32) void {
    const nb = dst.len / 256;
    for (0..nb) |b| {
        const blk = src[b * 74 ..][0..74];
        const d = readF16(blk, 0);
        const qs_bytes = blk[2..66];
        const scales = blk[66..74];
        var y_off = b * 256;

        for (0..8) |ib32| {
            const db = [2]f32{
                d * (0.5 + @as(f32, @floatFromInt(scales[ib32] & 0x0F))) * 0.25,
                d * (0.5 + @as(f32, @floatFromInt(scales[ib32] >> 4))) * 0.25,
            };
            for (0..4) |l| {
                const q16 = readU16LE(qs_bytes, (4 * ib32 + l) * 2);
                const grid_bytes: [8]u8 = @bitCast(std.mem.nativeToLittle(u64, tables.iq2xs_grid[q16 & 511]));
                const signs = tables.ksigns_iq2xs[q16 >> 9];
                const dl = db[l / 2];
                for (0..8) |j| {
                    const sign: f32 = if ((signs & tables.kmask_iq2xs[j]) != 0) -1.0 else 1.0;
                    dst[y_off + j] = dl * @as(f32, @floatFromInt(grid_bytes[j])) * sign;
                }
                y_off += 8;
            }
        }
    }
}

fn dotIQ2_XS(src: []const u8, x: []const f32) f32 {
    const nb = x.len / 256;
    var total: f32 = 0.0;
    for (0..nb) |b| {
        const blk = src[b * 74 ..][0..74];
        const d = readF16(blk, 0);
        const qs_bytes = blk[2..66];
        const scales = blk[66..74];
        var x_off = b * 256;
        var bsum: f32 = 0.0;

        for (0..8) |ib32| {
            const s0 = (0.5 + @as(f32, @floatFromInt(scales[ib32] & 0x0F))) * 0.25;
            const s1 = (0.5 + @as(f32, @floatFromInt(scales[ib32] >> 4))) * 0.25;

            var acc0: Vec8 = @splat(0.0);
            inline for (0..2) |l| {
                const q16 = readU16LE(qs_bytes, (4 * ib32 + l) * 2);
                const gv = unpackGrid8Signed(tables.iq2xs_grid[q16 & 511], tables.ksigns_iq2xs[q16 >> 9]);
                acc0 = @mulAdd(Vec8, gv, x[x_off..][0..8].*, acc0);
                x_off += 8;
            }
            var acc1: Vec8 = @splat(0.0);
            inline for (2..4) |l| {
                const q16 = readU16LE(qs_bytes, (4 * ib32 + l) * 2);
                const gv = unpackGrid8Signed(tables.iq2xs_grid[q16 & 511], tables.ksigns_iq2xs[q16 >> 9]);
                acc1 = @mulAdd(Vec8, gv, x[x_off..][0..8].*, acc1);
                x_off += 8;
            }
            bsum += s0 * @reduce(.Add, acc0) + s1 * @reduce(.Add, acc1);
        }
        total += d * bsum;
    }
    return total;
}

// ---------- IQ2_S (block=256, 82 bytes) ----------

fn dequantIQ2_S(src: []const u8, dst: []f32) void {
    const nb = dst.len / 256;
    for (0..nb) |b| {
        const blk = src[b * 82 ..][0..82];
        const d = readF16(blk, 0);
        const qs_all = blk[2..66];
        const qh = blk[66..74];
        const scales = blk[74..82];
        var y_off = b * 256;

        for (0..8) |ib32| {
            const db = [2]f32{
                d * (0.5 + @as(f32, @floatFromInt(scales[ib32] & 0x0F))) * 0.25,
                d * (0.5 + @as(f32, @floatFromInt(scales[ib32] >> 4))) * 0.25,
            };
            const qs = qs_all[ib32 * 4 ..][0..4];
            const signs = qs_all[32 + ib32 * 4 ..][0..4];
            const qh_b: u32 = qh[ib32];
            for (0..4) |l| {
                const dl = db[l / 2];
                const idx: usize = qs[l] | ((qh_b << @intCast(8 - 2 * l)) & 0x300);
                const grid_bytes: [8]u8 = @bitCast(std.mem.nativeToLittle(u64, tables.iq2s_grid[idx]));
                for (0..8) |j| {
                    const sign: f32 = if ((signs[l] & tables.kmask_iq2xs[j]) != 0) -1.0 else 1.0;
                    dst[y_off + j] = dl * @as(f32, @floatFromInt(grid_bytes[j])) * sign;
                }
                y_off += 8;
            }
        }
    }
}

fn dotIQ2_S(src: []const u8, x: []const f32) f32 {
    const nb = x.len / 256;
    var total: f32 = 0.0;
    for (0..nb) |b| {
        const blk = src[b * 82 ..][0..82];
        const d = readF16(blk, 0);
        const qs_all = blk[2..66];
        const qh = blk[66..74];
        const scales = blk[74..82];
        var x_off = b * 256;
        var bsum: f32 = 0.0;

        for (0..8) |ib32| {
            const s0 = (0.5 + @as(f32, @floatFromInt(scales[ib32] & 0x0F))) * 0.25;
            const s1 = (0.5 + @as(f32, @floatFromInt(scales[ib32] >> 4))) * 0.25;
            const qs = qs_all[ib32 * 4 ..][0..4];
            const signs = qs_all[32 + ib32 * 4 ..][0..4];
            const qh_b: u32 = qh[ib32];

            var acc0: Vec8 = @splat(0.0);
            inline for (0..2) |l| {
                const idx: usize = qs[l] | ((qh_b << @intCast(8 - 2 * l)) & 0x300);
                const gv = unpackGrid8Signed(tables.iq2s_grid[idx], signs[l]);
                acc0 = @mulAdd(Vec8, gv, x[x_off..][0..8].*, acc0);
                x_off += 8;
            }
            var acc1: Vec8 = @splat(0.0);
            inline for (2..4) |l| {
                const idx: usize = qs[l] | ((qh_b << @intCast(8 - 2 * l)) & 0x300);
                const gv = unpackGrid8Signed(tables.iq2s_grid[idx], signs[l]);
                acc1 = @mulAdd(Vec8, gv, x[x_off..][0..8].*, acc1);
                x_off += 8;
            }
            bsum += s0 * @reduce(.Add, acc0) + s1 * @reduce(.Add, acc1);
        }
        total += d * bsum;
    }
    return total;
}

// ---------- IQ3_XXS (block=256, 98 bytes) ----------

fn dequantIQ3_XXS(src: []const u8, dst: []f32) void {
    const nb = dst.len / 256;
    for (0..nb) |b| {
        const blk = src[b * 98 ..][0..98];
        const d = readF16(blk, 0);
        const qs_all = blk[2..66];
        const sas = blk[66..98];
        var y_off = b * 256;

        for (0..8) |ib32| {
            const aux32 = readU32LE(sas, 4 * ib32);
            const db = d * (0.5 + @as(f32, @floatFromInt(aux32 >> 28))) * 0.5;
            const qs = qs_all[ib32 * 8 ..][0..8];
            for (0..4) |l| {
                const signs = tables.ksigns_iq2xs[(aux32 >> @intCast(7 * l)) & 127];
                const g1: [4]u8 = @bitCast(std.mem.nativeToLittle(u32, tables.iq3xxs_grid[qs[2 * l]]));
                const g2: [4]u8 = @bitCast(std.mem.nativeToLittle(u32, tables.iq3xxs_grid[qs[2 * l + 1]]));
                for (0..4) |j| {
                    const s1: f32 = if ((signs & tables.kmask_iq2xs[j]) != 0) -1.0 else 1.0;
                    const s2: f32 = if ((signs & tables.kmask_iq2xs[j + 4]) != 0) -1.0 else 1.0;
                    dst[y_off + j] = db * @as(f32, @floatFromInt(g1[j])) * s1;
                    dst[y_off + j + 4] = db * @as(f32, @floatFromInt(g2[j])) * s2;
                }
                y_off += 8;
            }
        }
    }
}

fn dotIQ3_XXS(src: []const u8, x: []const f32) f32 {
    const nb = x.len / 256;
    var total: f32 = 0.0;
    for (0..nb) |b| {
        const blk = src[b * 98 ..][0..98];
        const d = readF16(blk, 0);
        const qs_all = blk[2..66];
        const sas = blk[66..98];
        var x_off = b * 256;
        var bsum: f32 = 0.0;

        for (0..8) |ib32| {
            const aux32 = readU32LE(sas, 4 * ib32);
            const scale = (0.5 + @as(f32, @floatFromInt(aux32 >> 28))) * 0.5;
            const qs = qs_all[ib32 * 8 ..][0..8];
            var acc: Vec8 = @splat(0.0);
            inline for (0..4) |l| {
                const signs = tables.ksigns_iq2xs[(aux32 >> @intCast(7 * l)) & 127];
                const g1: [4]u8 = @bitCast(std.mem.nativeToLittle(u32, tables.iq3xxs_grid[qs[2 * l]]));
                const g2: [4]u8 = @bitCast(std.mem.nativeToLittle(u32, tables.iq3xxs_grid[qs[2 * l + 1]]));
                var gv: [8]f32 = undefined;
                inline for (0..4) |j| {
                    const v1: f32 = @floatFromInt(g1[j]);
                    const v2: f32 = @floatFromInt(g2[j]);
                    gv[j] = if ((signs & tables.kmask_iq2xs[j]) != 0) -v1 else v1;
                    gv[j + 4] = if ((signs & tables.kmask_iq2xs[j + 4]) != 0) -v2 else v2;
                }
                acc = @mulAdd(Vec8, @as(Vec8, gv), x[x_off..][0..8].*, acc);
                x_off += 8;
            }
            bsum += scale * @reduce(.Add, acc);
        }
        total += d * bsum;
    }
    return total;
}

// ---------- Matrix-Vector Multiply (single & parallel) ----------

/// Lightweight persistent thread pool for parallel row-wise matrix-vector multiplies.
pub const ThreadPool = struct {
    allocator: std.mem.Allocator,
    workers: []std.Thread,
    n_threads: usize,

    // Shared job state guarded by generation counter
    gen: std.atomic.Value(u32) = .init(0),
    done_count: std.atomic.Value(u32) = .init(0),
    stop: std.atomic.Value(bool) = .init(false),

    // Current matvec job parameters
    job_w_bytes: []const u8 = &.{},
    job_w_type: GgmlType = .f32,
    job_row_bytes: usize = 0,
    job_cols: usize = 0,
    job_rows: usize = 0,
    job_x: []const f32 = &.{},
    job_y: []f32 = &.{},

    pub fn init(allocator: std.mem.Allocator, n_threads: usize) !*ThreadPool {
        const nt = @max(1, @min(n_threads, 16));
        const pool = try allocator.create(ThreadPool);
        errdefer allocator.destroy(pool);

        const n_workers = if (nt > 1) nt - 1 else 0;
        const workers = try allocator.alloc(std.Thread, n_workers);
        errdefer allocator.free(workers);

        pool.* = .{
            .allocator = allocator,
            .workers = workers,
            .n_threads = nt,
        };

        var spawned: usize = 0;
        errdefer {
            pool.stop.store(true, .release);
            _ = pool.gen.fetchAdd(1, .acq_rel);
            for (workers[0..spawned]) |w| w.join();
        }
        for (0..n_workers) |idx| {
            workers[idx] = try std.Thread.spawn(.{}, workerLoop, .{ pool, idx + 1 });
            spawned += 1;
        }
        return pool;
    }

    pub fn deinit(self: *ThreadPool) void {
        self.stop.store(true, .release);
        _ = self.gen.fetchAdd(1, .acq_rel);
        for (self.workers) |w| w.join();
        self.allocator.free(self.workers);
        self.allocator.destroy(self);
    }

    fn runRange(self: *ThreadPool, tid: usize) void {
        const rows = self.job_rows;
        const nt = self.n_threads;
        const r_start = (rows * tid) / nt;
        const r_end = (rows * (tid + 1)) / nt;
        if (r_start >= r_end) return;

        const wb = self.job_w_bytes;
        const wt = self.job_w_type;
        const rb = self.job_row_bytes;
        const x = self.job_x[0..self.job_cols];
        const y = self.job_y;

        var r = r_start;
        while (r < r_end) : (r += 1) {
            y[r] = vecDotF32(wt, wb[r * rb ..][0..rb], x);
        }
    }

    fn workerLoop(self: *ThreadPool, tid: usize) void {
        var seen_gen: u32 = 0;
        while (true) {
            var spin: usize = 0;
            var cur_gen = self.gen.load(.acquire);
            while (cur_gen == seen_gen) {
                if (spin < 2000) {
                    std.atomic.spinLoopHint();
                    spin += 1;
                } else {
                    std.Thread.yield() catch {};
                }
                cur_gen = self.gen.load(.acquire);
            }
            if (self.stop.load(.acquire)) return;
            seen_gen = cur_gen;
            self.runRange(tid);
            _ = self.done_count.fetchAdd(1, .acq_rel);
        }
    }

    pub fn matVec(
        self: *ThreadPool,
        w_bytes: []const u8,
        w_type: GgmlType,
        cols: usize,
        rows: usize,
        x: []const f32,
        y: []f32,
    ) void {
        if (self.n_threads <= 1 or rows < 64) {
            matVecSingle(w_bytes, w_type, cols, rows, x, y);
            return;
        }
        self.job_w_bytes = w_bytes;
        self.job_w_type = w_type;
        self.job_row_bytes = @intCast(w_type.byteSize(cols));
        self.job_cols = cols;
        self.job_rows = rows;
        self.job_x = x;
        self.job_y = y;
        self.done_count.store(0, .release);

        _ = self.gen.fetchAdd(1, .acq_rel);

        // Main thread runs chunk 0
        self.runRange(0);

        const target: u32 = @intCast(self.workers.len);
        var spin: usize = 0;
        while (self.done_count.load(.acquire) < target) {
            if (spin < 4000) {
                std.atomic.spinLoopHint();
                spin += 1;
            } else {
                std.Thread.yield() catch {};
            }
        }
    }
};

fn matVecSingle(
    w_bytes: []const u8,
    w_type: GgmlType,
    cols: usize,
    rows: usize,
    x: []const f32,
    y: []f32,
) void {
    const row_bytes: usize = @intCast(w_type.byteSize(cols));
    for (0..rows) |r| {
        const row_slice = w_bytes[r * row_bytes ..][0..row_bytes];
        y[r] = vecDotF32(w_type, row_slice, x[0..cols]);
    }
}

/// Computes y[row] = dot(W[row, 0..cols], x[0..cols]) for row in 0..rows.
/// Weight matrix W is stored in GGML row-major order [cols, rows] (ne[0]=cols, ne[1]=rows).
pub fn matVec(
    w_bytes: []const u8,
    w_type: GgmlType,
    cols: usize,
    rows: usize,
    x: []const f32,
    y: []f32,
) void {
    matVecSingle(w_bytes, w_type, cols, rows, x, y);
}

test "all 15 quant types: vecDotF32 matches dequantizeRow + naive dot" {
    const types = [_]GgmlType{
        .f32,     .f16,    .bf16,   .q4_0,
        .q4_1,    .q8_0,   .iq4_nl, .q4_k,
        .q5_k,    .q6_k,   .iq2_xxs, .iq2_xs,
        .iq2_s,   .iq3_xxs, .iq4_xs,
    };

    var prng = std.Random.DefaultPrng.init(0x51a7_c0de);
    const rng = prng.random();

    const n = 512; // multiple of 256 and 32
    var x: [n]f32 = undefined;
    for (&x) |*v| v.* = (rng.float(f32) - 0.5) * 2.0;

    var raw_buf: [n * 4]u8 = undefined;
    var deq_buf: [n]f32 = undefined;

    for (types) |gt| {
        const nbytes: usize = @intCast(gt.byteSize(n));
        // Fill with deterministic non-NaN/non-Inf pattern
        if (gt == .f32) {
            const fslice: []align(1) f32 = std.mem.bytesAsSlice(f32, raw_buf[0..nbytes]);
            for (fslice) |*v| v.* = (rng.float(f32) - 0.5) * 2.0;
        } else {
            rng.bytes(raw_buf[0..nbytes]);
            // Patch f16/bf16 scales so they are finite small numbers (not NaN/Inf)
            const bs: usize = @intCast(gt.blockSize());
            const ts: usize = @intCast(gt.typeSize());
            const one_f16: u16 = @bitCast(@as(f16, 0.25));
            const half_f16: u16 = @bitCast(@as(f16, 0.125));
            switch (gt) {
                .f16 => {
                    for (0..n) |i| {
                        const h: f16 = @floatCast((rng.float(f32) - 0.5) * 2.0);
                        std.mem.writeInt(u16, raw_buf[i * 2 ..][0..2], @bitCast(h), .little);
                    }
                },
                .bf16 => {
                    for (0..n) |i| {
                        const f: f32 = (rng.float(f32) - 0.5) * 2.0;
                        const bits: u32 = @bitCast(f);
                        std.mem.writeInt(u16, raw_buf[i * 2 ..][0..2], @intCast(bits >> 16), .little);
                    }
                },
                .q4_0, .q8_0, .iq4_nl, .iq2_xxs, .iq2_xs, .iq2_s, .iq3_xxs, .iq4_xs => {
                    for (0..n / bs) |b| {
                        std.mem.writeInt(u16, raw_buf[b * ts ..][0..2], one_f16, .little);
                    }
                },
                .q4_1, .q4_k, .q5_k => {
                    for (0..n / bs) |b| {
                        std.mem.writeInt(u16, raw_buf[b * ts ..][0..2], one_f16, .little);
                        std.mem.writeInt(u16, raw_buf[b * ts + 2 ..][0..2], half_f16, .little);
                    }
                },
                .q6_k => {
                    for (0..n / bs) |b| {
                        std.mem.writeInt(u16, raw_buf[b * ts + 208 ..][0..2], one_f16, .little);
                    }
                },
                else => unreachable,
            }
        }

        dequantizeRow(gt, raw_buf[0..nbytes], &deq_buf);
        var ref_dot: f32 = 0.0;
        for (0..n) |i| ref_dot += deq_buf[i] * x[i];
        const fast_dot = vecDotF32(gt, raw_buf[0..nbytes], &x);

        try std.testing.expectApproxEqRel(ref_dot, fast_dot, 1e-4);
    }
}

test "ThreadPool.matVec matches single-threaded matVec" {
    const gpa = std.testing.allocator;
    const cols = 256;
    const rows = 128;
    const w_f32 = try gpa.alloc(f32, cols * rows);
    defer gpa.free(w_f32);
    const x = try gpa.alloc(f32, cols);
    defer gpa.free(x);
    const y_ref = try gpa.alloc(f32, rows);
    defer gpa.free(y_ref);
    const y_par = try gpa.alloc(f32, rows);
    defer gpa.free(y_par);

    var prng = std.Random.DefaultPrng.init(0xbeef);
    const rng = prng.random();
    for (w_f32) |*v| v.* = (rng.float(f32) - 0.5) * 2.0;
    for (x) |*v| v.* = (rng.float(f32) - 0.5) * 2.0;

    const w_bytes = std.mem.sliceAsBytes(w_f32);
    matVec(w_bytes, .f32, cols, rows, x, y_ref);

    const pool = try ThreadPool.init(gpa, 4);
    defer pool.deinit();
    pool.matVec(w_bytes, .f32, cols, rows, x, y_par);

    for (0..rows) |r| {
        try std.testing.expectApproxEqAbs(y_ref[r], y_par[r], 1e-5);
    }
}
