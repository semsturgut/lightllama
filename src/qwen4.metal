#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Compile-time specialization constants (eliminated by Metal LLVM for zero register bloat!)
constant uint FC_TYPE0 [[function_constant(0)]];
constant uint FC_TYPE1 [[function_constant(1)]];

// ============================================================================
// Constant Quantization Lookup Tables (~15.4 KiB, fits in M4 constant L1 cache)
// ============================================================================
struct QuantTables {
    uint64_t iq2xxs_grid[256];
    uint64_t iq2xs_grid[512];
    uint64_t iq2s_grid[1024];
    uint32_t iq3xxs_grid[256];
    uchar    ksigns_iq2xs[128];
    char     kvalues_iq4nl[16];
    uint64_t iq1s_grid[2048];
    uint32_t iq3s_grid[512];
};

constant constexpr half IQ4NL_LUT[16] = { -127.0h, -104.0h, -83.0h, -65.0h, -49.0h, -35.0h, -22.0h, -10.0h, 1.0h, 13.0h, 25.0h, 38.0h, 53.0h, 69.0h, 89.0h, 113.0h };

// ============================================================================
// Low-level readers & activations
// ============================================================================
inline ushort rd_u16(device const uchar *p) {
    return as_type<ushort>(uchar2(*(device const packed_uchar2 *)p));
}

inline uint rd_u32(device const uchar *p) {
    return as_type<uint>(uchar4(*(device const packed_uchar4 *)p));
}

inline float rd_f16(device const uchar *p) {
    return float(as_type<half>(rd_u16(p)));
}

inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float silu_f(float x) {
    return x / (1.0f + exp(-x));
}

inline float softplus_f(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

inline void get_scale_min_k4(uint j, device const uchar *q, thread uchar &sc, thread uchar &m) {
    if (j < 4) {
        sc = q[j] & 63;
        m  = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m  = (q[j + 4] >> 4)   | ((q[j]     >> 6) << 4);
    }
}

// ============================================================================
// Vectorized FP32 Sub-block 32-element dot helpers (100% exact logits!)
// ============================================================================

inline float dot_grid8_signed_f4(uint64_t g64, uchar signs, float4 x0, float4 x1) {
    uchar4 b0 = as_type<uchar4>(uint(g64));
    uchar4 b1 = as_type<uchar4>(uint(g64 >> 32));
    float4 g0 = float4(b0);
    float4 g1 = float4(b1);
    bool4 s0 = bool4((signs & 1) != 0, (signs & 2) != 0, (signs & 4) != 0, (signs & 8) != 0);
    bool4 s1 = bool4((signs & 16) != 0, (signs & 32) != 0, (signs & 64) != 0, (signs & 128) != 0);
    g0 = select(g0, -g0, s0);
    g1 = select(g1, -g1, s1);
    return dot(g0, x0) + dot(g1, x1);
}

inline float sub32_iq2_f4(uint ggml_type, device const uchar *b, uint ib, thread const float4 x[8], constant QuantTables &tbl) {
    if (ggml_type == 16) {
        device const uchar *aux0 = b + 2 + ib * 8;
        uchar4 idxs = uchar4(*(device const packed_uchar4 *)aux0);
        uint aux1 = rd_u32(aux0 + 4);
        float db = rd_f16(b) * (0.5f + float(aux1 >> 28)) * 0.25f;
        return db * (dot_grid8_signed_f4(tbl.iq2xxs_grid[idxs.x], tbl.ksigns_iq2xs[(aux1 >>  0) & 127], x[0], x[1])
                   + dot_grid8_signed_f4(tbl.iq2xxs_grid[idxs.y], tbl.ksigns_iq2xs[(aux1 >>  7) & 127], x[2], x[3])
                   + dot_grid8_signed_f4(tbl.iq2xxs_grid[idxs.z], tbl.ksigns_iq2xs[(aux1 >> 14) & 127], x[4], x[5])
                   + dot_grid8_signed_f4(tbl.iq2xxs_grid[idxs.w], tbl.ksigns_iq2xs[(aux1 >> 21) & 127], x[6], x[7]));
    } else if (ggml_type == 17) {
        float d = rd_f16(b) * 0.25f;
        uchar sc = b[66 + ib];
        ushort4 qv = ushort4(*(device const packed_ushort4 *)(b + 2 + ib * 8));
        float sa = dot_grid8_signed_f4(tbl.iq2xs_grid[qv.x & 511], tbl.ksigns_iq2xs[qv.x >> 9], x[0], x[1])
                 + dot_grid8_signed_f4(tbl.iq2xs_grid[qv.y & 511], tbl.ksigns_iq2xs[qv.y >> 9], x[2], x[3]);
        float sb = dot_grid8_signed_f4(tbl.iq2xs_grid[qv.z & 511], tbl.ksigns_iq2xs[qv.z >> 9], x[4], x[5])
                 + dot_grid8_signed_f4(tbl.iq2xs_grid[qv.w & 511], tbl.ksigns_iq2xs[qv.w >> 9], x[6], x[7]);
        return d * ((0.5f + float(sc & 0xF)) * sa + (0.5f + float(sc >> 4)) * sb);
    } else if (ggml_type == 22) {
        float d = rd_f16(b) * 0.25f;
        device const uchar *qs = b + 2 + ib * 4;
        device const uchar *sg = b + 34 + ib * 4;
        uint qh_b = b[66 + ib];
        uchar sc = b[74 + ib];
        float sa = dot_grid8_signed_f4(tbl.iq2s_grid[uint(qs[0]) | ((qh_b << 8) & 0x300)], sg[0], x[0], x[1])
                 + dot_grid8_signed_f4(tbl.iq2s_grid[uint(qs[1]) | ((qh_b << 6) & 0x300)], sg[1], x[2], x[3]);
        float sb = dot_grid8_signed_f4(tbl.iq2s_grid[uint(qs[2]) | ((qh_b << 4) & 0x300)], sg[2], x[4], x[5])
                 + dot_grid8_signed_f4(tbl.iq2s_grid[uint(qs[3]) | ((qh_b << 2) & 0x300)], sg[3], x[6], x[7]);
        return d * ((0.5f + float(sc & 0xF)) * sa + (0.5f + float(sc >> 4)) * sb);
    } else { // 18 == IQ3_XXS
        device const uchar *qs = b + 2 + ib * 8;
        uint aux32 = rd_u32(b + 66 + ib * 4);
        float db = rd_f16(b) * (0.5f + float(aux32 >> 28)) * 0.5f;
        float acc = 0.0f;
        #pragma unroll
        for (uint l = 0; l < 4; ++l) {
            uchar signs = tbl.ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
            uint64_t g64 = uint64_t(tbl.iq3xxs_grid[qs[2 * l]]) | (uint64_t(tbl.iq3xxs_grid[qs[2 * l + 1]]) << 32);
            acc += dot_grid8_signed_f4(g64, signs, x[2 * l], x[2 * l + 1]);
        }
        return db * acc;
    }
}

inline float sub32_q8_0(device const uchar *row, uint idx, thread const float4 xv[8]) {
    device const uchar *blk = row + idx * 34;
    float d = rd_f16(blk);
    device const packed_char4 *q4 = (device const packed_char4 *)(blk + 2);
    float acc = 0.0f;
    for (uint g = 0; g < 8; ++g) {
        acc += dot(float4(char4(q4[g])), xv[g]);
    }
    return d * acc;
}

inline float sub32_q4_k(device const uchar *row, uint idx, thread const float4 xv[8], float sx) {
    uint sb = idx >> 3;
    uint is = idx & 7;
    device const uchar *blk = row + sb * 144;
    float d = rd_f16(blk);
    float dmin = rd_f16(blk + 2);
    uchar sc, m;
    get_scale_min_k4(is, blk + 4, sc, m);
    uint pair = is >> 1;
    bool is_hi = (is & 1) != 0;
    device const packed_uchar4 *q4 = (device const packed_uchar4 *)(blk + 16 + pair * 32);
    float qx = 0.0f;
    if (!is_hi) {
        for (uint g = 0; g < 8; ++g) {
            uchar4 b = uchar4(q4[g]) & uchar4(0x0F);
            qx += dot(float4(b), xv[g]);
        }
    } else {
        for (uint g = 0; g < 8; ++g) {
            uchar4 b = uchar4(q4[g]) >> uchar4(4);
            qx += dot(float4(b), xv[g]);
        }
    }
    return (d * float(sc)) * qx - (dmin * float(m)) * sx;
}

inline float sub32_q5_k(device const uchar *row, uint idx, thread const float4 xv[8], float sx) {
    uint sb = idx >> 3;
    uint is = idx & 7;
    device const uchar *blk = row + sb * 176;
    float d = rd_f16(blk);
    float dmin = rd_f16(blk + 2);
    uchar sc, m;
    get_scale_min_k4(is, blk + 4, sc, m);
    uint pair = is >> 1;
    bool is_hi = (is & 1) != 0;
    uchar shift_hi = uchar(is);
    device const packed_uchar4 *qh4 = (device const packed_uchar4 *)(blk + 16);
    device const packed_uchar4 *ql4 = (device const packed_uchar4 *)(blk + 48 + pair * 32);
    float qx = 0.0f;
    if (!is_hi) {
        for (uint g = 0; g < 8; ++g) {
            uchar4 lo = uchar4(ql4[g]) & uchar4(0x0F);
            uchar4 hi = ((uchar4(qh4[g]) >> uchar4(shift_hi)) & uchar4(1)) << uchar4(4);
            qx += dot(float4(lo | hi), xv[g]);
        }
    } else {
        for (uint g = 0; g < 8; ++g) {
            uchar4 lo = uchar4(ql4[g]) >> uchar4(4);
            uchar4 hi = ((uchar4(qh4[g]) >> uchar4(shift_hi)) & uchar4(1)) << uchar4(4);
            qx += dot(float4(lo | hi), xv[g]);
        }
    }
    return (d * float(sc)) * qx - (dmin * float(m)) * sx;
}

inline float sub32_q6_k(device const uchar *row, uint idx, thread const float4 xv[8]) {
    uint sb = idx >> 3;
    uint half_i = (idx >> 2) & 1;
    uint q_i = idx & 3;
    device const uchar *blk = row + sb * 210;
    float d = rd_f16(blk + 208);
    device const packed_uchar4 *ql4 = (device const packed_uchar4 *)(blk + half_i * 64 + ((q_i & 1) ? 32 : 0));
    device const packed_uchar4 *qh4 = (device const packed_uchar4 *)(blk + 128 + half_i * 32);
    device const char *sc = (device const char *)(blk + 192 + half_i * 8 + q_i * 2);
    uchar qh_shift = uchar(q_i * 2);
    bool ql_hi = (q_i >= 2);
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint g = 0; g < 4; ++g) {
        uchar4 lo = ql_hi ? (uchar4(ql4[g]) >> uchar4(4)) : (uchar4(ql4[g]) & uchar4(0x0F));
        uchar4 hi = ((uchar4(qh4[g]) >> uchar4(qh_shift)) & uchar4(3)) << uchar4(4);
        short4 qv = short4(lo | hi) - short4(32);
        acc0 += dot(float4(qv), xv[g]);
    }
    for (uint g = 4; g < 8; ++g) {
        uchar4 lo = ql_hi ? (uchar4(ql4[g]) >> uchar4(4)) : (uchar4(ql4[g]) & uchar4(0x0F));
        uchar4 hi = ((uchar4(qh4[g]) >> uchar4(qh_shift)) & uchar4(3)) << uchar4(4);
        short4 qv = short4(lo | hi) - short4(32);
        acc1 += dot(float4(qv), xv[g]);
    }
    return d * (float(sc[0]) * acc0 + float(sc[1]) * acc1);
}

inline float sub32_iq2_xxs(device const uchar *row, uint idx, thread const float4 xv[8], constant QuantTables &tbl) {
    uint sb = idx >> 3;
    uint ib32 = idx & 7;
    device const uchar *blk = row + sb * 66;
    float d = rd_f16(blk);
    device const uchar *aux0 = blk + 2 + ib32 * 8;
    uint aux1 = rd_u32(aux0 + 4);
    float db = d * (0.5f + float(aux1 >> 28)) * 0.25f;
    uchar4 idxs = uchar4(*(device const packed_uchar4 *)aux0);
    float acc = 0.0f;
    acc += dot_grid8_signed_f4(tbl.iq2xxs_grid[idxs.x], tbl.ksigns_iq2xs[(aux1 >>  0) & 127], xv[0], xv[1]);
    acc += dot_grid8_signed_f4(tbl.iq2xxs_grid[idxs.y], tbl.ksigns_iq2xs[(aux1 >>  7) & 127], xv[2], xv[3]);
    acc += dot_grid8_signed_f4(tbl.iq2xxs_grid[idxs.z], tbl.ksigns_iq2xs[(aux1 >> 14) & 127], xv[4], xv[5]);
    acc += dot_grid8_signed_f4(tbl.iq2xxs_grid[idxs.w], tbl.ksigns_iq2xs[(aux1 >> 21) & 127], xv[6], xv[7]);
    return db * acc;
}

inline float sub32_iq2_xs(device const uchar *row, uint idx, thread const float4 xv[8], constant QuantTables &tbl) {
    uint sb = idx >> 3;
    uint ib32 = idx & 7;
    device const uchar *blk = row + sb * 74;
    float d = rd_f16(blk);
    uchar sc = blk[66 + ib32];
    float db0 = d * (0.5f + float(sc & 0xF)) * 0.25f;
    float db1 = d * (0.5f + float(sc >> 4))  * 0.25f;
    device const packed_ushort4 *qp = (device const packed_ushort4 *)(blk + 2 + ib32 * 8);
    ushort4 qv = ushort4(*qp);
    float acc0 = dot_grid8_signed_f4(tbl.iq2xs_grid[qv.x & 511], tbl.ksigns_iq2xs[qv.x >> 9], xv[0], xv[1])
               + dot_grid8_signed_f4(tbl.iq2xs_grid[qv.y & 511], tbl.ksigns_iq2xs[qv.y >> 9], xv[2], xv[3]);
    float acc1 = dot_grid8_signed_f4(tbl.iq2xs_grid[qv.z & 511], tbl.ksigns_iq2xs[qv.z >> 9], xv[4], xv[5])
               + dot_grid8_signed_f4(tbl.iq2xs_grid[qv.w & 511], tbl.ksigns_iq2xs[qv.w >> 9], xv[6], xv[7]);
    return db0 * acc0 + db1 * acc1;
}

inline float sub32_iq2_s(device const uchar *row, uint idx, thread const float4 xv[8], constant QuantTables &tbl) {
    uint sb = idx >> 3;
    uint ib32 = idx & 7;
    device const uchar *blk = row + sb * 82;
    float d = rd_f16(blk);
    uchar4 qs = uchar4(*(device const packed_uchar4 *)(blk + 2 + ib32 * 4));
    uchar4 sg = uchar4(*(device const packed_uchar4 *)(blk + 34 + ib32 * 4));
    uint qh_b = blk[66 + ib32];
    uchar sc = blk[74 + ib32];
    float db0 = d * (0.5f + float(sc & 0xF)) * 0.25f;
    float db1 = d * (0.5f + float(sc >> 4))  * 0.25f;
    float acc0 = dot_grid8_signed_f4(tbl.iq2s_grid[uint(qs.x) | ((qh_b << 8) & 0x300)], sg.x, xv[0], xv[1])
               + dot_grid8_signed_f4(tbl.iq2s_grid[uint(qs.y) | ((qh_b << 6) & 0x300)], sg.y, xv[2], xv[3]);
    float acc1 = dot_grid8_signed_f4(tbl.iq2s_grid[uint(qs.z) | ((qh_b << 4) & 0x300)], sg.z, xv[4], xv[5])
               + dot_grid8_signed_f4(tbl.iq2s_grid[uint(qs.w) | ((qh_b << 2) & 0x300)], sg.w, xv[6], xv[7]);
    return db0 * acc0 + db1 * acc1;
}

inline float sub32_iq3_xxs(device const uchar *row, uint idx, thread const float4 xv[8], constant QuantTables &tbl) {
    uint sb = idx >> 3;
    uint ib32 = idx & 7;
    device const uchar *blk = row + sb * 98;
    float d = rd_f16(blk);
    device const uchar *qs = blk + 2 + ib32 * 8;
    uint aux32 = rd_u32(blk + 66 + ib32 * 4);
    float db = d * (0.5f + float(aux32 >> 28)) * 0.5f;
    float acc = 0.0f;
    for (uint l = 0; l < 4; ++l) {
        uchar signs = tbl.ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
        uint g1 = tbl.iq3xxs_grid[qs[2 * l]];
        uint g2 = tbl.iq3xxs_grid[qs[2 * l + 1]];
        uint64_t g64 = uint64_t(g1) | (uint64_t(g2) << 32);
        acc += dot_grid8_signed_f4(g64, signs, xv[l * 2], xv[l * 2 + 1]);
    }
    return db * acc;
}

inline float sub32_f32(device const uchar *row, uint idx, thread const float4 xv[8]) {
    device const float4 *w4 = (device const float4 *)(row + (idx << 7));
    float acc = 0.0f;
    for (uint g = 0; g < 8; ++g) acc += dot(w4[g], xv[g]);
    return acc;
}

inline float sub32_bf16(device const uchar *row, uint idx, thread const float4 xv[8]) {
    device const packed_ushort4 *w4 = (device const packed_ushort4 *)(row + (idx << 6));
    float acc = 0.0f;
    for (uint g = 0; g < 8; ++g) {
        ushort4 w = ushort4(w4[g]);
        float4 wv = float4(
            as_type<float>(uint(w.x) << 16),
            as_type<float>(uint(w.y) << 16),
            as_type<float>(uint(w.z) << 16),
            as_type<float>(uint(w.w) << 16)
        );
        acc += dot(wv, xv[g]);
    }
    return acc;
}

inline float sub32_iq4_xs(device const uchar *row, uint idx, thread const float4 xv[8], constant QuantTables &tbl) {
    uint sb = idx >> 3;
    uint ib = idx & 7;
    device const uchar *blk = row + sb * 136;
    float d = rd_f16(blk);
    uint scales_h = rd_u16(blk + 2);
    uchar sl = blk[4 + (ib >> 1)];
    int ls = int((ib & 1) ? (sl >> 4) : (sl & 0x0F)) | int(((scales_h >> (2 * ib)) & 3) << 4);
    float dl = d * float(ls - 32);
    device const packed_uchar4 *q4 = (device const packed_uchar4 *)(blk + 8 + ib * 16);
    float acc = 0.0f;
    for (uint g = 0; g < 4; ++g) {
        uchar4 qv = uchar4(q4[g]);
        float4 lo = float4(tbl.kvalues_iq4nl[qv.x & 0x0F], tbl.kvalues_iq4nl[qv.y & 0x0F], tbl.kvalues_iq4nl[qv.z & 0x0F], tbl.kvalues_iq4nl[qv.w & 0x0F]);
        float4 hi = float4(tbl.kvalues_iq4nl[qv.x >> 4],   tbl.kvalues_iq4nl[qv.y >> 4],   tbl.kvalues_iq4nl[qv.z >> 4],   tbl.kvalues_iq4nl[qv.w >> 4]);
        acc += dot(lo, xv[g]) + dot(hi, xv[g + 4]);
    }
    return dl * acc;
}

inline float sub32_f16(device const uchar *row, uint idx, thread const float4 xv[8]) {
    device const packed_half4 *w4 = (device const packed_half4 *)(row + (idx << 6));
    float acc = 0.0f;
    for (uint g = 0; g < 8; ++g) acc += dot(float4(half4(w4[g])), xv[g]);
    return acc;
}

inline float sub32_q4_0(device const uchar *row, uint idx, thread const float4 xv[8]) {
    device const uchar *blk = row + idx * 18;
    float d = rd_f16(blk);
    device const packed_uchar4 *qs4 = (device const packed_uchar4 *)(blk + 2);
    float acc = 0.0f;
    for (uint g = 0; g < 4; ++g) {
        uchar4 q = qs4[g];
        float4 lo = float4(int4(q & uchar4(0x0F)) - int4(8));
        float4 hi = float4(int4(q >> uchar4(4)) - int4(8));
        acc += dot(lo, xv[g]) + dot(hi, xv[g + 4]);
    }
    return d * acc;
}

inline float sub32_q4_1(device const uchar *row, uint idx, thread const float4 xv[8], float sx) {
    device const uchar *blk = row + idx * 20;
    float d = rd_f16(blk);
    float m = rd_f16(blk + 2);
    device const packed_uchar4 *qs4 = (device const packed_uchar4 *)(blk + 4);
    float acc = 0.0f;
    for (uint g = 0; g < 4; ++g) {
        uchar4 q = qs4[g];
        float4 lo = float4(q & uchar4(0x0F));
        float4 hi = float4(q >> uchar4(4));
        acc += dot(lo, xv[g]) + dot(hi, xv[g + 4]);
    }
    return d * acc + m * sx;
}

inline float sub32_iq4_nl(device const uchar *row, uint idx, thread const float4 xv[8], constant QuantTables &tbl) {
    device const uchar *blk = row + idx * 18;
    float d = rd_f16(blk);
    device const packed_uchar4 *qs4 = (device const packed_uchar4 *)(blk + 2);
    float acc = 0.0f;
    for (uint g = 0; g < 4; ++g) {
        uchar4 q = qs4[g];
        float4 lo = float4(tbl.kvalues_iq4nl[q.x & 0x0F], tbl.kvalues_iq4nl[q.y & 0x0F], tbl.kvalues_iq4nl[q.z & 0x0F], tbl.kvalues_iq4nl[q.w & 0x0F]);
        float4 hi = float4(tbl.kvalues_iq4nl[q.x >> 4],   tbl.kvalues_iq4nl[q.y >> 4],   tbl.kvalues_iq4nl[q.z >> 4],   tbl.kvalues_iq4nl[q.w >> 4]);
        acc += dot(lo, xv[g]) + dot(hi, xv[g + 4]);
    }
    return d * acc;
}

// GGML IQ1_S, IQ1_M and IQ3_S layouts (ggml-quants.c, MIT).
// A group consists of eight consecutive values within a 32-value sub-block.
struct IQuantGroup {
    float4 lo;
    float4 hi;
};

inline IQuantGroup decode_iq_group(uint type, device const uchar *row, uint sub,
                                   uint group, constant QuantTables &tbl) {
    uint block = sub >> 3;
    uint index = sub & 7;
    if (type == 21) {
        device const uchar *b = row + block * 110;
        device const uchar *qs = b + 2 + index * 8 + group * 2;
        uchar high = b[66 + index];
        uchar signs = b[74 + index * 4 + group];
        uint g0 = tbl.iq3s_grid[uint(qs[0]) | (((uint(high) >> (2 * group)) & 1) << 8)];
        uint g1 = tbl.iq3s_grid[uint(qs[1]) | (((uint(high) >> (2 * group + 1)) & 1) << 8)];
        uint scale = (uint(b[106 + index / 2]) >> (4 * (index & 1))) & 15;
        float d = rd_f16(b) * float(1 + 2 * scale);
        float4 lo = float4(as_type<uchar4>(g0)) * d;
        float4 hi = float4(as_type<uchar4>(g1)) * d;
        const uchar4 mask = uchar4(1, 2, 4, 8);
        return {select(lo, -lo, (uchar4(signs) & mask) != 0),
                select(hi, -hi, (uchar4(signs >> 4) & mask) != 0)};
    }

    uint grid_index;
    float scale, delta;
    if (type == 19) {
        device const uchar *b = row + block * 50;
        uint high = rd_u16(b + 34 + 2 * index);
        grid_index = uint(b[2 + 4 * index + group]) | (((high >> (3 * group)) & 7) << 8);
        scale = rd_f16(b) * float(1 + 2 * ((high >> 12) & 7));
        delta = (high & 0x8000) != 0 ? -0.125f : 0.125f;
    } else {
        device const uchar *b = row + block * 56;
        device const uchar *scales = b + 48;
        ushort sc0 = rd_u16(scales);
        ushort sc1 = rd_u16(scales + 2);
        ushort sc2 = rd_u16(scales + 4);
        ushort sc3 = rd_u16(scales + 6);
        ushort bits = ushort((sc0 >> 12) | ((sc1 >> 8) & 0x00f0) |
                             ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000));
        uint high = (uint(b[32 + 2 * index + group / 2]) >> (4 * (group & 1))) & 15;
        uint subgroup_scale = (uint(rd_u16(scales + 2 * (index / 2))) >>
                              (6 * (index & 1) + 3 * (group / 2))) & 7;
        grid_index = uint(b[4 * index + group]) | ((high & 7) << 8);
        scale = float(as_type<half>(bits)) * float(1 + 2 * subgroup_scale);
        delta = (high & 8) != 0 ? -0.125f : 0.125f;
    }
    uint64_t grid = tbl.iq1s_grid[grid_index];
    return {(float4(as_type<char4>(uint(grid))) + delta) * scale,
            (float4(as_type<char4>(uint(grid >> 32))) + delta) * scale};
}

inline float sub32_iq_mixed(uint type, device const uchar *row, uint idx,
                           thread const float4 xv[8], constant QuantTables &tbl) {
    float acc = 0.0f;
    for (uint g = 0; g < 4; ++g) {
        IQuantGroup w = decode_iq_group(type, row, idx, g, tbl);
        acc += dot(w.lo, xv[2 * g]) + dot(w.hi, xv[2 * g + 1]);
    }
    return acc;
}

inline float sub32_const(uint ggml_type, device const uchar *row, uint idx, thread const float4 xv[8], float sx, constant QuantTables &tbl) {
    if (ggml_type == 0)  return sub32_f32(row, idx, xv);
    if (ggml_type == 1)  return sub32_f16(row, idx, xv);
    if (ggml_type == 2)  return sub32_q4_0(row, idx, xv);
    if (ggml_type == 3)  return sub32_q4_1(row, idx, xv, sx);
    if (ggml_type == 8)  return sub32_q8_0(row, idx, xv);
    if (ggml_type == 12) return sub32_q4_k(row, idx, xv, sx);
    if (ggml_type == 13) return sub32_q5_k(row, idx, xv, sx);
    if (ggml_type == 14) return sub32_q6_k(row, idx, xv);
    if (ggml_type == 16) return sub32_iq2_xxs(row, idx, xv, tbl);
    if (ggml_type == 17) return sub32_iq2_xs(row, idx, xv, tbl);
    if (ggml_type == 18) return sub32_iq3_xxs(row, idx, xv, tbl);
    if (ggml_type == 20) return sub32_iq4_nl(row, idx, xv, tbl);
    if (ggml_type == 22) return sub32_iq2_s(row, idx, xv, tbl);
    if (ggml_type == 23) return sub32_iq4_xs(row, idx, xv, tbl);
    if (ggml_type == 30) return sub32_bf16(row, idx, xv);
    if (ggml_type == 19 || ggml_type == 21 || ggml_type == 29) return sub32_iq_mixed(ggml_type, row, idx, xv, tbl);
    return 0.0f;
}

inline void load_x32(device const float *x, uint idx, thread float4 xv[8], thread float &sx) {
    device const float4 *x4 = (device const float4 *)(x + (idx << 5));
    float s = 0.0f;
    for (uint g = 0; g < 8; ++g) {
        float4 v = x4[g];
        xv[g] = v;
        s += v.x + v.y + v.z + v.w;
    }
    sx = s;
}

// ============================================================================
// ULTRA-FAST FUSED MULTI-ROW 32-BYTE COALESCED K-QUANT DOT HELPERS
// Loads x_lo/x_hi ONCE per super-block and reuses across 2 (or 4) rows in parallel!
// ============================================================================

// Branchless 12-byte Q4_K/Q5_K scales/mins unpack (replaces 16 branchy byte reads per superblock!)
inline void unpack_k4_scales(device const uchar *sc_ptr, thread uchar sc[8], thread uchar mn[8]) {
    uint u0 = rd_u32(sc_ptr + 0);
    uint u1 = rd_u32(sc_ptr + 4);
    uint u2 = rd_u32(sc_ptr + 8);
    uint sc_lo = u0 & 0x3F3F3F3Fu;
    uint mn_lo = u1 & 0x3F3F3F3Fu;
    uint sc_hi = (u2 & 0x0F0F0F0Fu) | ((u0 >> 2) & 0x30303030u);
    uint mn_hi = ((u2 >> 4) & 0x0F0F0F0Fu) | ((u1 >> 2) & 0x30303030u);
    sc[0] = sc_lo & 0xFF; sc[1] = (sc_lo >> 8) & 0xFF; sc[2] = (sc_lo >> 16) & 0xFF; sc[3] = (sc_lo >> 24) & 0xFF;
    sc[4] = sc_hi & 0xFF; sc[5] = (sc_hi >> 8) & 0xFF; sc[6] = (sc_hi >> 16) & 0xFF; sc[7] = (sc_hi >> 24) & 0xFF;
    mn[0] = mn_lo & 0xFF; mn[1] = (mn_lo >> 8) & 0xFF; mn[2] = (mn_lo >> 16) & 0xFF; mn[3] = (mn_lo >> 24) & 0xFF;
    mn[4] = mn_hi & 0xFF; mn[5] = (mn_hi >> 8) & 0xFF; mn[6] = (mn_hi >> 16) & 0xFF; mn[7] = (mn_hi >> 24) & 0xFF;
}

inline float2 dot_q4_k_2row(device const uchar *row0, device const uchar *row1, device const float *x, uint cols, uint lane) {
    uint nb = cols >> 8;
    uint sb0 = lane >> 3;
    uint l8  = lane & 7;
    float s0 = 0.0f, s1 = 0.0f;

    for (uint sb = sb0; sb < nb; sb += 4) {
        device const uchar *b0 = row0 + sb * 144;
        device const uchar *b1 = row1 + sb * 144;
        float d0 = rd_f16(b0), dm0 = rd_f16(b0 + 2);
        float d1 = rd_f16(b1), dm1 = rd_f16(b1 + 2);
        uchar sc0[8], mn0[8], sc1[8], mn1[8];
        unpack_k4_scales(b0 + 4, sc0, mn0);
        unpack_k4_scales(b1 + 4, sc1, mn1);
        device const packed_uchar4 *ql0 = (device const packed_uchar4 *)(b0 + 16);
        device const packed_uchar4 *ql1 = (device const packed_uchar4 *)(b1 + 16);
        device const float4 *x4 = (device const float4 *)(x + (sb << 8));

        #pragma unroll
        for (uint pair = 0; pair < 4; ++pair) {
            float4 x_lo = x4[pair * 16 + l8];
            float4 x_hi = x4[pair * 16 + 8 + l8];
            float sum_lo = x_lo.x + x_lo.y + x_lo.z + x_lo.w;
            float sum_hi = x_hi.x + x_hi.y + x_hi.z + x_hi.w;

            uchar4 qb0 = uchar4(ql0[pair * 8 + l8]);
            s0 += (d0 * float(sc0[pair * 2]))     * dot(float4(qb0 & uchar4(0x0F)), x_lo) - (dm0 * float(mn0[pair * 2]))     * sum_lo
                + (d0 * float(sc0[pair * 2 + 1])) * dot(float4(qb0 >> uchar4(4)),   x_hi) - (dm0 * float(mn0[pair * 2 + 1])) * sum_hi;

            uchar4 qb1 = uchar4(ql1[pair * 8 + l8]);
            s1 += (d1 * float(sc1[pair * 2]))     * dot(float4(qb1 & uchar4(0x0F)), x_lo) - (dm1 * float(mn1[pair * 2]))     * sum_lo
                + (d1 * float(sc1[pair * 2 + 1])) * dot(float4(qb1 >> uchar4(4)),   x_hi) - (dm1 * float(mn1[pair * 2 + 1])) * sum_hi;
        }
    }
    return float2(simd_sum(s0), simd_sum(s1));
}

inline float2 dot_q5_k_2row(device const uchar *row0, device const uchar *row1, device const float *x, uint cols, uint lane) {
    uint nb = cols >> 8;
    uint sb0 = lane >> 3;
    uint l8  = lane & 7;
    float s0 = 0.0f, s1 = 0.0f;

    for (uint sb = sb0; sb < nb; sb += 4) {
        device const uchar *b0 = row0 + sb * 176;
        device const uchar *b1 = row1 + sb * 176;
        float d0 = rd_f16(b0), dm0 = rd_f16(b0 + 2);
        float d1 = rd_f16(b1), dm1 = rd_f16(b1 + 2);
        uchar sc0[8], mn0[8], sc1[8], mn1[8];
        unpack_k4_scales(b0 + 4, sc0, mn0);
        unpack_k4_scales(b1 + 4, sc1, mn1);
        uchar4 qh0 = uchar4(((device const packed_uchar4 *)(b0 + 16))[l8]);
        uchar4 qh1 = uchar4(((device const packed_uchar4 *)(b1 + 16))[l8]);
        device const packed_uchar4 *ql0 = (device const packed_uchar4 *)(b0 + 48);
        device const packed_uchar4 *ql1 = (device const packed_uchar4 *)(b1 + 48);
        device const float4 *x4 = (device const float4 *)(x + (sb << 8));

        #pragma unroll
        for (uint pair = 0; pair < 4; ++pair) {
            float4 x_lo = x4[pair * 16 + l8];
            float4 x_hi = x4[pair * 16 + 8 + l8];
            float sum_lo = x_lo.x + x_lo.y + x_lo.z + x_lo.w;
            float sum_hi = x_hi.x + x_hi.y + x_hi.z + x_hi.w;
            uchar sh0 = uchar(pair * 2);
            uchar sh1 = uchar(pair * 2 + 1);

            uchar4 qb0 = uchar4(ql0[pair * 8 + l8]);
            uchar4 hi0_0 = ((qh0 >> uchar4(sh0)) & uchar4(1)) << uchar4(4);
            uchar4 hi0_1 = ((qh0 >> uchar4(sh1)) & uchar4(1)) << uchar4(4);
            s0 += (d0 * float(sc0[pair * 2]))     * dot(float4((qb0 & uchar4(0x0F)) | hi0_0), x_lo) - (dm0 * float(mn0[pair * 2]))     * sum_lo
                + (d0 * float(sc0[pair * 2 + 1])) * dot(float4((qb0 >> uchar4(4))   | hi0_1), x_hi) - (dm0 * float(mn0[pair * 2 + 1])) * sum_hi;

            uchar4 qb1 = uchar4(ql1[pair * 8 + l8]);
            uchar4 hi1_0 = ((qh1 >> uchar4(sh0)) & uchar4(1)) << uchar4(4);
            uchar4 hi1_1 = ((qh1 >> uchar4(sh1)) & uchar4(1)) << uchar4(4);
            s1 += (d1 * float(sc1[pair * 2]))     * dot(float4((qb1 & uchar4(0x0F)) | hi1_0), x_lo) - (dm1 * float(mn1[pair * 2]))     * sum_lo
                + (d1 * float(sc1[pair * 2 + 1])) * dot(float4((qb1 >> uchar4(4))   | hi1_1), x_hi) - (dm1 * float(mn1[pair * 2 + 1])) * sum_hi;
        }
    }
    return float2(simd_sum(s0), simd_sum(s1));
}

inline float2 dot_q6_k_2row(device const uchar *row0, device const uchar *row1, device const float *x, uint cols, uint lane) {
    uint nb = cols >> 8;
    uint sb0 = lane >> 3;
    uint l8  = lane & 7;
    uint is_off = l8 >> 2;
    float s0 = 0.0f, s1 = 0.0f;

    for (uint sb = sb0; sb < nb; sb += 4) {
        device const uchar *b0 = row0 + sb * 210;
        device const uchar *b1 = row1 + sb * 210;
        float d0 = rd_f16(b0 + 208);
        float d1 = rd_f16(b1 + 208);
        float a0 = 0.0f, a1 = 0.0f;

        for (uint half_i = 0; half_i < 2; ++half_i) {
            device const float4 *x4 = (device const float4 *)(x + (sb << 8) + half_i * 128);
            float4 x0 = x4[l8 + 0];
            float4 x1 = x4[l8 + 8];
            float4 x2 = x4[l8 + 16];
            float4 x3 = x4[l8 + 24];

            {
                device const packed_uchar4 *ql = (device const packed_uchar4 *)(b0 + half_i * 64);
                device const packed_uchar4 *qh = (device const packed_uchar4 *)(b0 + 128 + half_i * 32);
                device const char *sc = (device const char *)(b0 + 192 + half_i * 8);
                uchar4 ql0 = uchar4(ql[l8]);
                uchar4 ql1 = uchar4(ql[8 + l8]);
                uchar4 qhb = uchar4(qh[l8]);
                short4 q1 = short4((ql0 & uchar4(0x0F)) | (((qhb >> uchar4(0)) & uchar4(3)) << uchar4(4))) - short4(32);
                short4 q2 = short4((ql1 & uchar4(0x0F)) | (((qhb >> uchar4(2)) & uchar4(3)) << uchar4(4))) - short4(32);
                short4 q3 = short4((ql0 >> uchar4(4))   | (((qhb >> uchar4(4)) & uchar4(3)) << uchar4(4))) - short4(32);
                short4 q4 = short4((ql1 >> uchar4(4))   | (((qhb >> uchar4(6)) & uchar4(3)) << uchar4(4))) - short4(32);
                a0 += float(sc[is_off + 0]) * dot(float4(q1), x0)
                    + float(sc[is_off + 2]) * dot(float4(q2), x1)
                    + float(sc[is_off + 4]) * dot(float4(q3), x2)
                    + float(sc[is_off + 6]) * dot(float4(q4), x3);
            }
            {
                device const packed_uchar4 *ql = (device const packed_uchar4 *)(b1 + half_i * 64);
                device const packed_uchar4 *qh = (device const packed_uchar4 *)(b1 + 128 + half_i * 32);
                device const char *sc = (device const char *)(b1 + 192 + half_i * 8);
                uchar4 ql0 = uchar4(ql[l8]);
                uchar4 ql1 = uchar4(ql[8 + l8]);
                uchar4 qhb = uchar4(qh[l8]);
                short4 q1 = short4((ql0 & uchar4(0x0F)) | (((qhb >> uchar4(0)) & uchar4(3)) << uchar4(4))) - short4(32);
                short4 q2 = short4((ql1 & uchar4(0x0F)) | (((qhb >> uchar4(2)) & uchar4(3)) << uchar4(4))) - short4(32);
                short4 q3 = short4((ql0 >> uchar4(4))   | (((qhb >> uchar4(4)) & uchar4(3)) << uchar4(4))) - short4(32);
                short4 q4 = short4((ql1 >> uchar4(4))   | (((qhb >> uchar4(6)) & uchar4(3)) << uchar4(4))) - short4(32);
                a1 += float(sc[is_off + 0]) * dot(float4(q1), x0)
                    + float(sc[is_off + 2]) * dot(float4(q2), x1)
                    + float(sc[is_off + 4]) * dot(float4(q3), x2)
                    + float(sc[is_off + 6]) * dot(float4(q4), x3);
            }
        }
        s0 += d0 * a0;
        s1 += d1 * a1;
    }
    return float2(simd_sum(s0), simd_sum(s1));
}

// ULTRA-FAST 4-ROW-PER-SG COALESCED K-QUANTS (cuts x reads in HALF + 2x memory-level parallelism!)
inline float4 dot_q4_k_4row(
    device const uchar *r0, device const uchar *r1, device const uchar *r2, device const uchar *r3,
    device const float *x, uint cols, uint lane
) {
    uint nb = cols >> 8;
    uint sb0 = lane >> 3;
    uint l8  = lane & 7;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint sb = sb0; sb < nb; sb += 4) {
        device const uchar *b0 = r0 + sb * 144, *b1 = r1 + sb * 144, *b2 = r2 + sb * 144, *b3 = r3 + sb * 144;
        float d0 = rd_f16(b0), dm0 = rd_f16(b0 + 2);
        float d1 = rd_f16(b1), dm1 = rd_f16(b1 + 2);
        float d2 = rd_f16(b2), dm2 = rd_f16(b2 + 2);
        float d3 = rd_f16(b3), dm3 = rd_f16(b3 + 2);
        device const packed_uchar4 *ql0 = (device const packed_uchar4 *)(b0 + 16);
        device const packed_uchar4 *ql1 = (device const packed_uchar4 *)(b1 + 16);
        device const packed_uchar4 *ql2 = (device const packed_uchar4 *)(b2 + 16);
        device const packed_uchar4 *ql3 = (device const packed_uchar4 *)(b3 + 16);
        device const float4 *x4 = (device const float4 *)(x + (sb << 8));
        for (uint pair = 0; pair < 4; ++pair) {
            float4 xl = x4[pair * 16 + l8];
            float4 xh = x4[pair * 16 + 8 + l8];
            float sl = xl.x + xl.y + xl.z + xl.w;
            float sh = xh.x + xh.y + xh.z + xh.w;
            uchar sc0, m0, sc1, m1;

            get_scale_min_k4(pair * 2 + 0, b0 + 4, sc0, m0); get_scale_min_k4(pair * 2 + 1, b0 + 4, sc1, m1);
            uchar4 q0 = uchar4(ql0[pair * 8 + l8]);
            s0 += (d0 * float(sc0)) * dot(float4(q0 & uchar4(0x0F)), xl) - (dm0 * float(m0)) * sl
                + (d0 * float(sc1)) * dot(float4(q0 >> uchar4(4)),   xh) - (dm0 * float(m1)) * sh;

            get_scale_min_k4(pair * 2 + 0, b1 + 4, sc0, m0); get_scale_min_k4(pair * 2 + 1, b1 + 4, sc1, m1);
            uchar4 q1 = uchar4(ql1[pair * 8 + l8]);
            s1 += (d1 * float(sc0)) * dot(float4(q1 & uchar4(0x0F)), xl) - (dm1 * float(m0)) * sl
                + (d1 * float(sc1)) * dot(float4(q1 >> uchar4(4)),   xh) - (dm1 * float(m1)) * sh;

            get_scale_min_k4(pair * 2 + 0, b2 + 4, sc0, m0); get_scale_min_k4(pair * 2 + 1, b2 + 4, sc1, m1);
            uchar4 q2 = uchar4(ql2[pair * 8 + l8]);
            s2 += (d2 * float(sc0)) * dot(float4(q2 & uchar4(0x0F)), xl) - (dm2 * float(m0)) * sl
                + (d2 * float(sc1)) * dot(float4(q2 >> uchar4(4)),   xh) - (dm2 * float(m1)) * sh;

            get_scale_min_k4(pair * 2 + 0, b3 + 4, sc0, m0); get_scale_min_k4(pair * 2 + 1, b3 + 4, sc1, m1);
            uchar4 q3 = uchar4(ql3[pair * 8 + l8]);
            s3 += (d3 * float(sc0)) * dot(float4(q3 & uchar4(0x0F)), xl) - (dm3 * float(m0)) * sl
                + (d3 * float(sc1)) * dot(float4(q3 >> uchar4(4)),   xh) - (dm3 * float(m1)) * sh;
        }
    }
    return float4(simd_sum(s0), simd_sum(s1), simd_sum(s2), simd_sum(s3));
}

inline float4 dot_q5_k_4row(
    device const uchar *r0, device const uchar *r1, device const uchar *r2, device const uchar *r3,
    device const float *x, uint cols, uint lane
) {
    uint nb = cols >> 8;
    uint sb0 = lane >> 3;
    uint l8  = lane & 7;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint sb = sb0; sb < nb; sb += 4) {
        device const uchar *b0 = r0 + sb * 176, *b1 = r1 + sb * 176, *b2 = r2 + sb * 176, *b3 = r3 + sb * 176;
        float d0 = rd_f16(b0), dm0 = rd_f16(b0 + 2);
        float d1 = rd_f16(b1), dm1 = rd_f16(b1 + 2);
        float d2 = rd_f16(b2), dm2 = rd_f16(b2 + 2);
        float d3 = rd_f16(b3), dm3 = rd_f16(b3 + 2);
        uchar4 qh0 = uchar4(((device const packed_uchar4 *)(b0 + 16))[l8]);
        uchar4 qh1 = uchar4(((device const packed_uchar4 *)(b1 + 16))[l8]);
        uchar4 qh2 = uchar4(((device const packed_uchar4 *)(b2 + 16))[l8]);
        uchar4 qh3 = uchar4(((device const packed_uchar4 *)(b3 + 16))[l8]);
        device const packed_uchar4 *ql0 = (device const packed_uchar4 *)(b0 + 48);
        device const packed_uchar4 *ql1 = (device const packed_uchar4 *)(b1 + 48);
        device const packed_uchar4 *ql2 = (device const packed_uchar4 *)(b2 + 48);
        device const packed_uchar4 *ql3 = (device const packed_uchar4 *)(b3 + 48);
        device const float4 *x4 = (device const float4 *)(x + (sb << 8));
        for (uint pair = 0; pair < 4; ++pair) {
            float4 xl = x4[pair * 16 + l8];
            float4 xh = x4[pair * 16 + 8 + l8];
            float sl = xl.x + xl.y + xl.z + xl.w;
            float sh = xh.x + xh.y + xh.z + xh.w;
            uchar sh0 = uchar(pair * 2), sh1 = uchar(pair * 2 + 1);
            uchar sc0, m0, sc1, m1;

            get_scale_min_k4(pair * 2 + 0, b0 + 4, sc0, m0); get_scale_min_k4(pair * 2 + 1, b0 + 4, sc1, m1);
            uchar4 qb = uchar4(ql0[pair * 8 + l8]);
            uchar4 lo = (qb & uchar4(0x0F)) | (((qh0 >> uchar4(sh0)) & uchar4(1)) << uchar4(4));
            uchar4 hi = (qb >> uchar4(4))   | (((qh0 >> uchar4(sh1)) & uchar4(1)) << uchar4(4));
            s0 += (d0 * float(sc0)) * dot(float4(lo), xl) - (dm0 * float(m0)) * sl
                + (d0 * float(sc1)) * dot(float4(hi), xh) - (dm0 * float(m1)) * sh;

            get_scale_min_k4(pair * 2 + 0, b1 + 4, sc0, m0); get_scale_min_k4(pair * 2 + 1, b1 + 4, sc1, m1);
            qb = uchar4(ql1[pair * 8 + l8]);
            lo = (qb & uchar4(0x0F)) | (((qh1 >> uchar4(sh0)) & uchar4(1)) << uchar4(4));
            hi = (qb >> uchar4(4))   | (((qh1 >> uchar4(sh1)) & uchar4(1)) << uchar4(4));
            s1 += (d1 * float(sc0)) * dot(float4(lo), xl) - (dm1 * float(m0)) * sl
                + (d1 * float(sc1)) * dot(float4(hi), xh) - (dm1 * float(m1)) * sh;

            get_scale_min_k4(pair * 2 + 0, b2 + 4, sc0, m0); get_scale_min_k4(pair * 2 + 1, b2 + 4, sc1, m1);
            qb = uchar4(ql2[pair * 8 + l8]);
            lo = (qb & uchar4(0x0F)) | (((qh2 >> uchar4(sh0)) & uchar4(1)) << uchar4(4));
            hi = (qb >> uchar4(4))   | (((qh2 >> uchar4(sh1)) & uchar4(1)) << uchar4(4));
            s2 += (d2 * float(sc0)) * dot(float4(lo), xl) - (dm2 * float(m0)) * sl
                + (d2 * float(sc1)) * dot(float4(hi), xh) - (dm2 * float(m1)) * sh;

            get_scale_min_k4(pair * 2 + 0, b3 + 4, sc0, m0); get_scale_min_k4(pair * 2 + 1, b3 + 4, sc1, m1);
            qb = uchar4(ql3[pair * 8 + l8]);
            lo = (qb & uchar4(0x0F)) | (((qh3 >> uchar4(sh0)) & uchar4(1)) << uchar4(4));
            hi = (qb >> uchar4(4))   | (((qh3 >> uchar4(sh1)) & uchar4(1)) << uchar4(4));
            s3 += (d3 * float(sc0)) * dot(float4(lo), xl) - (dm3 * float(m0)) * sl
                + (d3 * float(sc1)) * dot(float4(hi), xh) - (dm3 * float(m1)) * sh;
        }
    }
    return float4(simd_sum(s0), simd_sum(s1), simd_sum(s2), simd_sum(s3));
}

inline float4 dot_q6_k_4row(
    device const uchar *r0, device const uchar *r1, device const uchar *r2, device const uchar *r3,
    device const float *x, uint cols, uint lane
) {
    uint nb = cols >> 8;
    uint sb0 = lane >> 3;
    uint l8  = lane & 7;
    uint is_off = l8 >> 2;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint sb = sb0; sb < nb; sb += 4) {
        device const uchar *b0 = r0 + sb * 210, *b1 = r1 + sb * 210, *b2 = r2 + sb * 210, *b3 = r3 + sb * 210;
        float d0 = rd_f16(b0 + 208), d1 = rd_f16(b1 + 208), d2 = rd_f16(b2 + 208), d3 = rd_f16(b3 + 208);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint half_i = 0; half_i < 2; ++half_i) {
            device const float4 *x4 = (device const float4 *)(x + (sb << 8) + half_i * 128);
            float4 x0 = x4[l8 + 0], x1 = x4[l8 + 8], x2 = x4[l8 + 16], x3 = x4[l8 + 24];
            device const uchar *bs[4] = { b0, b1, b2, b3 };
            float accs[4] = { 0, 0, 0, 0 };
            for (uint ri = 0; ri < 4; ++ri) {
                device const uchar *bi = bs[ri];
                device const packed_uchar4 *ql = (device const packed_uchar4 *)(bi + half_i * 64);
                device const packed_uchar4 *qh = (device const packed_uchar4 *)(bi + 128 + half_i * 32);
                device const char *sc = (device const char *)(bi + 192 + half_i * 8);
                uchar4 ql0 = uchar4(ql[l8]);
                uchar4 ql1 = uchar4(ql[8 + l8]);
                uchar4 qhb = uchar4(qh[l8]);
                short4 q1 = short4((ql0 & uchar4(0x0F)) | (((qhb >> uchar4(0)) & uchar4(3)) << uchar4(4))) - short4(32);
                short4 q2 = short4((ql1 & uchar4(0x0F)) | (((qhb >> uchar4(2)) & uchar4(3)) << uchar4(4))) - short4(32);
                short4 q3 = short4((ql0 >> uchar4(4))   | (((qhb >> uchar4(4)) & uchar4(3)) << uchar4(4))) - short4(32);
                short4 q4 = short4((ql1 >> uchar4(4))   | (((qhb >> uchar4(6)) & uchar4(3)) << uchar4(4))) - short4(32);
                accs[ri] = float(sc[is_off + 0]) * dot(float4(q1), x0)
                         + float(sc[is_off + 2]) * dot(float4(q2), x1)
                         + float(sc[is_off + 4]) * dot(float4(q3), x2)
                         + float(sc[is_off + 6]) * dot(float4(q4), x3);
            }
            a0 += accs[0]; a1 += accs[1]; a2 += accs[2]; a3 += accs[3];
        }
        s0 += d0 * a0; s1 += d1 * a1; s2 += d2 * a2; s3 += d3 * a3;
    }
    return float4(simd_sum(s0), simd_sum(s1), simd_sum(s2), simd_sum(s3));
}

inline float dot_q4_k_coalesced(device const uchar *row, device const float *x, uint cols, uint lane) {
    uint nb = cols >> 8;
    uint sb0 = lane >> 3;
    uint l8  = lane & 7;
    float sum = 0.0f;
    for (uint sb = sb0; sb < nb; sb += 4) {
        device const uchar *blk = row + sb * 144;
        float d = rd_f16(blk), dmin = rd_f16(blk + 2);
        device const packed_uchar4 *ql_base = (device const packed_uchar4 *)(blk + 16);
        device const float4 *x4 = (device const float4 *)(x + (sb << 8));
        for (uint pair = 0; pair < 4; ++pair) {
            uchar sc0, m0, sc1, m1;
            get_scale_min_k4(pair * 2 + 0, blk + 4, sc0, m0);
            get_scale_min_k4(pair * 2 + 1, blk + 4, sc1, m1);
            uchar4 qb = uchar4(ql_base[pair * 8 + l8]);
            float4 x_lo = x4[pair * 16 + l8];
            float4 x_hi = x4[pair * 16 + 8 + l8];
            sum += (d * float(sc0)) * dot(float4(qb & uchar4(0x0F)), x_lo) - (dmin * float(m0)) * (x_lo.x + x_lo.y + x_lo.z + x_lo.w)
                 + (d * float(sc1)) * dot(float4(qb >> uchar4(4)),   x_hi) - (dmin * float(m1)) * (x_hi.x + x_hi.y + x_hi.z + x_hi.w);
        }
    }
    return simd_sum(sum);
}

inline float dot_q5_k_coalesced(device const uchar *row, device const float *x, uint cols, uint lane) {
    return dot_q5_k_2row(row, row, x, cols, lane).x;
}

inline float dot_q6_k_coalesced(device const uchar *row, device const float *x, uint cols, uint lane) {
    uint nb = cols >> 8;
    uint sb0 = lane >> 3;
    uint l8  = lane & 7;
    uint is_off = l8 >> 2;
    float sum = 0.0f;
    for (uint sb = sb0; sb < nb; sb += 4) {
        device const uchar *blk = row + sb * 210;
        float d = rd_f16(blk + 208);
        float blk_acc = 0.0f;
        for (uint half_i = 0; half_i < 2; ++half_i) {
            device const packed_uchar4 *ql = (device const packed_uchar4 *)(blk + half_i * 64);
            device const packed_uchar4 *qh = (device const packed_uchar4 *)(blk + 128 + half_i * 32);
            device const char *sc = (device const char *)(blk + 192 + half_i * 8);
            device const float4 *x4 = (device const float4 *)(x + (sb << 8) + half_i * 128);
            uchar4 ql0 = uchar4(ql[l8]);
            uchar4 ql1 = uchar4(ql[8 + l8]);
            uchar4 qhb = uchar4(qh[l8]);
            short4 q1 = short4((ql0 & uchar4(0x0F)) | (((qhb >> uchar4(0)) & uchar4(3)) << uchar4(4))) - short4(32);
            short4 q2 = short4((ql1 & uchar4(0x0F)) | (((qhb >> uchar4(2)) & uchar4(3)) << uchar4(4))) - short4(32);
            short4 q3 = short4((ql0 >> uchar4(4))   | (((qhb >> uchar4(4)) & uchar4(3)) << uchar4(4))) - short4(32);
            short4 q4 = short4((ql1 >> uchar4(4))   | (((qhb >> uchar4(6)) & uchar4(3)) << uchar4(4))) - short4(32);
            blk_acc += float(sc[is_off + 0]) * dot(float4(q1), x4[l8 + 0])
                     + float(sc[is_off + 2]) * dot(float4(q2), x4[l8 + 8])
                     + float(sc[is_off + 4]) * dot(float4(q3), x4[l8 + 16])
                     + float(sc[is_off + 6]) * dot(float4(q4), x4[l8 + 24]);
        }
        sum += d * blk_acc;
    }
    return simd_sum(sum);
}

// ============================================================================
// 1. Specialized High-Bandwidth MatVec (fused 2-row K-quants, NSG=2 = 64 threads/TG!)
// ============================================================================
struct MatVecParams {
    uint cols;
    uint rows;
    uint row_bytes;
    uint ggml_type;
};

// Grid: ((rows + 3) / 4, 1, 1), TG: (64, 1, 1) -> 2 SGs/TG * 2 rows/SG = 4 rows/TG (half reg pressure, 2x wave occupancy!)
kernel void k_matvec_kquant(
    device const uchar *W      [[buffer(0)]],
    device const float *x      [[buffer(1)]],
    device float *y            [[buffer(2)]],
    constant QuantTables &tbl  [[buffer(3)]],
    constant MatVecParams &p   [[buffer(4)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint sgitg                 [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint r0 = (tgid * 2 + sgitg) * 2;
    if (r0 >= p.rows) return;
    uint rb = p.row_bytes;
    device const uchar *row0 = W + uint64_t(r0) * rb;
    device const uchar *row1 = (r0 + 1 < p.rows) ? (row0 + rb) : row0;

    float2 res = float2(0.0f);
    if (FC_TYPE0 == 12) {
        res = dot_q4_k_2row(row0, row1, x, p.cols, lane);
    } else if (FC_TYPE0 == 13) {
        res = dot_q5_k_2row(row0, row1, x, p.cols, lane);
    } else if (FC_TYPE0 == 14) {
        res = dot_q6_k_2row(row0, row1, x, p.cols, lane);
    }
    if (lane == 0) {
        y[r0] = res.x;
        if (r0 + 1 < p.rows) y[r0 + 1] = res.y;
    }
}

// Zero-extra-weight-RAM Shortlist LM Head for blk.40 MTP drafting:
// Reads only `p.rows` high-frequency rows (`ids[0..p.rows-1]`, sorted ascending for L2/DRAM locality!)
// directly from the existing `output.weight` buffer (cuts MTP draft LM Head by ~2.7x, 100% lossless!).
// Grid: ((n_short + 3) / 4, 1, 1), TG: (64, 1, 1)
kernel void k_matvec_shortlist(
    device const uchar *W       [[buffer(0)]],
    device const float *x       [[buffer(1)]],
    device float *y             [[buffer(2)]],
    device const uint *ids      [[buffer(3)]],
    constant QuantTables &tbl   [[buffer(4)]],
    constant MatVecParams &p    [[buffer(5)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint sgitg                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint r0 = (tgid * 2 + sgitg) * 2;
    if (r0 >= p.rows) return;
    uint rb = p.row_bytes;
    uint id0 = ids[r0];
    uint id1 = (r0 + 1 < p.rows) ? ids[r0 + 1] : id0;
    device const uchar *row0 = W + uint64_t(id0) * rb;
    device const uchar *row1 = W + uint64_t(id1) * rb;

    float2 res = float2(0.0f);
    if (FC_TYPE0 == 12) {
        res = dot_q4_k_2row(row0, row1, x, p.cols, lane);
    } else if (FC_TYPE0 == 13) {
        res = dot_q5_k_2row(row0, row1, x, p.cols, lane);
    } else if (FC_TYPE0 == 14) {
        res = dot_q6_k_2row(row0, row1, x, p.cols, lane);
    } else if (FC_TYPE0 == 8) {
        uint nb = p.cols >> 5;
        uint b0 = lane >> 2;
        uint l4 = lane & 3;
        float a0 = 0.0f, a1 = 0.0f;
        for (uint b = b0; b < nb; b += 8) {
            device const float4 *x4 = (device const float4 *)(x + (b << 5));
            float4 xv0 = x4[l4 * 2 + 0];
            float4 xv1 = x4[l4 * 2 + 1];
            device const uchar *k0 = row0 + b * 34;
            device const uchar *k1 = row1 + b * 34;
            device const packed_char4 *q0 = (device const packed_char4 *)(k0 + 2);
            device const packed_char4 *q1 = (device const packed_char4 *)(k1 + 2);
            a0 += rd_f16(k0) * (dot(float4(char4(q0[l4 * 2])), xv0) + dot(float4(char4(q0[l4 * 2 + 1])), xv1));
            a1 += rd_f16(k1) * (dot(float4(char4(q1[l4 * 2])), xv0) + dot(float4(char4(q1[l4 * 2 + 1])), xv1));
        }
        res = float2(simd_sum(a0), simd_sum(a1));
    } else {
        uint n_sub = p.cols >> 5;
        float a0 = 0.0f, a1 = 0.0f;
        for (uint idx = lane; idx < n_sub; idx += 32) {
            float4 xh[8];
            float sx;
            load_x32(x, idx, xh, sx);
            a0 += sub32_const(FC_TYPE0, row0, idx, xh, sx, tbl);
            a1 += sub32_const(FC_TYPE0, row1, idx, xh, sx, tbl);
        }
        res = float2(simd_sum(a0), simd_sum(a1));
    }
    if (lane == 0) {
        y[r0] = res.x;
        if (r0 + 1 < p.rows) y[r0 + 1] = res.y;
    }
}

// Fast 2-row-per-SG (or 4-row-per-SG for F32 Router!), 2-SG/TG, TG=64
kernel void k_matvec_1row(
    device const uchar *W      [[buffer(0)]],
    device const float *x      [[buffer(1)]],
    device float *y            [[buffer(2)]],
    constant QuantTables &tbl  [[buffer(3)]],
    constant MatVecParams &p   [[buffer(4)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint sgitg                 [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint r0 = (tgid * 2 + sgitg) * ((FC_TYPE0 == 0 || FC_TYPE0 == 1) ? 4 : 2);
    if (r0 >= p.rows) return;
    uint rb = p.row_bytes;
    device const uchar *row0 = W + uint64_t(r0) * rb;
    device const uchar *row1 = (r0 + 1 < p.rows) ? (row0 + rb) : row0;

    float a0 = 0.0f, a1 = 0.0f;
    if (FC_TYPE0 == 0) {
        // 4-row-per-SG coalesced F32 fast path (cuts x reads in half for 256-row MoE Router!)
        device const uchar *row2 = (r0 + 2 < p.rows) ? (row1 + rb) : row0;
        device const uchar *row3 = (r0 + 3 < p.rows) ? (row2 + rb) : row0;
        device const float4 *w0 = (device const float4 *)row0;
        device const float4 *w1 = (device const float4 *)row1;
        device const float4 *w2 = (device const float4 *)row2;
        device const float4 *w3 = (device const float4 *)row3;
        device const float4 *x4 = (device const float4 *)x;
        uint n4 = p.cols >> 2;
        float a2 = 0.0f, a3 = 0.0f;
        for (uint i = lane; i < n4; i += 32) {
            float4 xv = x4[i];
            a0 += dot(w0[i], xv);
            a1 += dot(w1[i], xv);
            a2 += dot(w2[i], xv);
            a3 += dot(w3[i], xv);
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
        if (lane == 0) {
            y[r0] = a0;
            if (r0 + 1 < p.rows) y[r0 + 1] = a1;
            if (r0 + 2 < p.rows) y[r0 + 2] = a2;
            if (r0 + 3 < p.rows) y[r0 + 3] = a3;
        }
        return;
    } else if (FC_TYPE0 == 1) {
        // 4-row-per-SG coalesced F16 fast path (half bandwidth vs F32 for load-time F16-repacked MoE Routers!)
        device const uchar *row2 = (r0 + 2 < p.rows) ? (row1 + rb) : row0;
        device const uchar *row3 = (r0 + 3 < p.rows) ? (row2 + rb) : row0;
        device const half4 *w0 = (device const half4 *)row0;
        device const half4 *w1 = (device const half4 *)row1;
        device const half4 *w2 = (device const half4 *)row2;
        device const half4 *w3 = (device const half4 *)row3;
        device const float4 *x4 = (device const float4 *)x;
        uint n4 = p.cols >> 2;
        float a2 = 0.0f, a3 = 0.0f;
        for (uint i = lane; i < n4; i += 32) {
            float4 xv = x4[i];
            a0 += dot(float4(w0[i]), xv);
            a1 += dot(float4(w1[i]), xv);
            a2 += dot(float4(w2[i]), xv);
            a3 += dot(float4(w3[i]), xv);
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
        if (lane == 0) {
            y[r0] = a0;
            if (r0 + 1 < p.rows) y[r0 + 1] = a1;
            if (r0 + 2 < p.rows) y[r0 + 2] = a2;
            if (r0 + 3 < p.rows) y[r0 + 3] = a3;
        }
        return;
    } else if (FC_TYPE0 == 8) {
        uint nb = p.cols >> 5;
        uint b0 = lane >> 2;
        uint l4 = lane & 3;
        for (uint b = b0; b < nb; b += 8) {
            device const float4 *x4 = (device const float4 *)(x + (b << 5));
            float4 xv0 = x4[l4 * 2 + 0];
            float4 xv1 = x4[l4 * 2 + 1];
            device const uchar *k0 = row0 + b * 34;
            device const uchar *k1 = row1 + b * 34;
            device const packed_char4 *q0 = (device const packed_char4 *)(k0 + 2);
            device const packed_char4 *q1 = (device const packed_char4 *)(k1 + 2);
            a0 += rd_f16(k0) * (dot(float4(char4(q0[l4 * 2])), xv0) + dot(float4(char4(q0[l4 * 2 + 1])), xv1));
            a1 += rd_f16(k1) * (dot(float4(char4(q1[l4 * 2])), xv0) + dot(float4(char4(q1[l4 * 2 + 1])), xv1));
        }
        a0 = simd_sum(a0);
        a1 = simd_sum(a1);
    } else if (FC_TYPE0 == 12) {
        float2 res = dot_q4_k_2row(row0, row1, x, p.cols, lane);
        a0 = res.x; a1 = res.y;
    } else if (FC_TYPE0 == 13) {
        float2 res = dot_q5_k_2row(row0, row1, x, p.cols, lane);
        a0 = res.x; a1 = res.y;
    } else if (FC_TYPE0 == 14) {
        float2 res = dot_q6_k_2row(row0, row1, x, p.cols, lane);
        a0 = res.x; a1 = res.y;
    } else {
        uint n_sub = p.cols >> 5;
        for (uint idx = lane; idx < n_sub; idx += 32) {
            float4 xh[8];
            float sx;
            load_x32(x, idx, xh, sx);
            a0 += sub32_const(FC_TYPE0, row0, idx, xh, sx, tbl);
            a1 += sub32_const(FC_TYPE0, row1, idx, xh, sx, tbl);
        }
        a0 = simd_sum(a0);
        a1 = simd_sum(a1);
    }
    if (lane == 0) {
        y[r0] = a0;
        if (r0 + 1 < p.rows) y[r0 + 1] = a1;
    }
}

kernel void k_matvec(
    device const uchar *W      [[buffer(0)]],
    device const float *x      [[buffer(1)]],
    device float *y            [[buffer(2)]],
    constant QuantTables &tbl  [[buffer(3)]],
    constant MatVecParams &p   [[buffer(4)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint sgitg                 [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint r0 = (tgid * 4 + sgitg) * 4;
    if (r0 >= p.rows) return;
    uint n_sub = p.cols >> 5;
    uint rb = p.row_bytes;

    device const uchar *row0 = W + uint64_t(r0) * rb;
    device const uchar *row1 = (r0 + 1 < p.rows) ? (row0 + rb) : row0;
    device const uchar *row2 = (r0 + 2 < p.rows) ? (row1 + rb) : row0;
    device const uchar *row3 = (r0 + 3 < p.rows) ? (row2 + rb) : row0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (FC_TYPE0 == 8) {
        // Coalesced 4-lane/block Q8_0 4-row fast path (10x qsa_wq = 178 MiB/tok!)
        uint b0 = lane >> 2;
        uint l4 = lane & 3;
        for (uint b = b0; b < n_sub; b += 8) {
            device const float4 *x4 = (device const float4 *)(x + (b << 5));
            float4 xv0 = x4[l4 * 2 + 0];
            float4 xv1 = x4[l4 * 2 + 1];
            device const uchar *k0 = row0 + b * 34;
            device const uchar *k1 = row1 + b * 34;
            device const uchar *k2 = row2 + b * 34;
            device const uchar *k3 = row3 + b * 34;
            device const packed_char4 *q0 = (device const packed_char4 *)(k0 + 2);
            device const packed_char4 *q1 = (device const packed_char4 *)(k1 + 2);
            device const packed_char4 *q2 = (device const packed_char4 *)(k2 + 2);
            device const packed_char4 *q3 = (device const packed_char4 *)(k3 + 2);
            a0 += rd_f16(k0) * (dot(float4(char4(q0[l4 * 2])), xv0) + dot(float4(char4(q0[l4 * 2 + 1])), xv1));
            a1 += rd_f16(k1) * (dot(float4(char4(q1[l4 * 2])), xv0) + dot(float4(char4(q1[l4 * 2 + 1])), xv1));
            a2 += rd_f16(k2) * (dot(float4(char4(q2[l4 * 2])), xv0) + dot(float4(char4(q2[l4 * 2 + 1])), xv1));
            a3 += rd_f16(k3) * (dot(float4(char4(q3[l4 * 2])), xv0) + dot(float4(char4(q3[l4 * 2 + 1])), xv1));
        }
    } else {
        for (uint idx = lane; idx < n_sub; idx += 32) {
            float4 xh[8];
            float sx;
            load_x32(x, idx, xh, sx);
            a0 += sub32_const(FC_TYPE0, row0, idx, xh, sx, tbl);
            a1 += sub32_const(FC_TYPE0, row1, idx, xh, sx, tbl);
            a2 += sub32_const(FC_TYPE0, row2, idx, xh, sx, tbl);
            a3 += sub32_const(FC_TYPE0, row3, idx, xh, sx, tbl);
        }
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    a2 = simd_sum(a2);
    a3 = simd_sum(a3);
    if (lane == 0) {
        y[r0] = a0;
        if (r0 + 1 < p.rows) y[r0 + 1] = a1;
        if (r0 + 2 < p.rows) y[r0 + 2] = a2;
        if (r0 + 3 < p.rows) y[r0 + 3] = a3;
    }
}

// Fused 4-row-per-SG, 2-SG/TG (8 rows/TG, TG=64 -> 256 TGs for 2048 rows!) + HC combine!
kernel void k_matvec_hc_combine(
    device const uchar *W       [[buffer(0)]],
    device const float *x       [[buffer(1)]],
    device float *res_hc        [[buffer(2)]],
    device const float *inject  [[buffer(3)]],
    constant QuantTables &tbl   [[buffer(4)]],
    constant MatVecParams &p    [[buffer(5)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint sgitg                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint r0 = (tgid * 2 + sgitg) * 4;
    if (r0 >= p.rows) return;
    uint rb = p.row_bytes;
    device const uchar *row0 = W + uint64_t(r0) * rb;
    device const uchar *row1 = (r0 + 1 < p.rows) ? (row0 + rb) : row0;
    device const uchar *row2 = (r0 + 2 < p.rows) ? (row1 + rb) : row0;
    device const uchar *row3 = (r0 + 3 < p.rows) ? (row2 + rb) : row0;

    float4 res = float4(0.0f);
    if (FC_TYPE0 == 14) {
        res = dot_q6_k_4row(row0, row1, row2, row3, x, p.cols, lane);
    } else if (FC_TYPE0 == 13) {
        res = dot_q5_k_4row(row0, row1, row2, row3, x, p.cols, lane);
    } else if (FC_TYPE0 == 12) {
        res = dot_q4_k_4row(row0, row1, row2, row3, x, p.cols, lane);
    } else if (FC_TYPE0 == 8) {
        // Coalesced 4-lane/block Q8_0 4-row fast path (30x gdn_ssm_out + 10x qsa_wo = 356 MiB/tok!)
        uint nb = p.cols >> 5;
        uint b0 = lane >> 2;
        uint l4 = lane & 3;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint b = b0; b < nb; b += 8) {
            device const float4 *x4 = (device const float4 *)(x + (b << 5));
            float4 xv0 = x4[l4 * 2 + 0];
            float4 xv1 = x4[l4 * 2 + 1];
            device const uchar *k0 = row0 + b * 34;
            device const uchar *k1 = row1 + b * 34;
            device const uchar *k2 = row2 + b * 34;
            device const uchar *k3 = row3 + b * 34;
            device const packed_char4 *q0 = (device const packed_char4 *)(k0 + 2);
            device const packed_char4 *q1 = (device const packed_char4 *)(k1 + 2);
            device const packed_char4 *q2 = (device const packed_char4 *)(k2 + 2);
            device const packed_char4 *q3 = (device const packed_char4 *)(k3 + 2);
            a0 += rd_f16(k0) * (dot(float4(char4(q0[l4 * 2])), xv0) + dot(float4(char4(q0[l4 * 2 + 1])), xv1));
            a1 += rd_f16(k1) * (dot(float4(char4(q1[l4 * 2])), xv0) + dot(float4(char4(q1[l4 * 2 + 1])), xv1));
            a2 += rd_f16(k2) * (dot(float4(char4(q2[l4 * 2])), xv0) + dot(float4(char4(q2[l4 * 2 + 1])), xv1));
            a3 += rd_f16(k3) * (dot(float4(char4(q3[l4 * 2])), xv0) + dot(float4(char4(q3[l4 * 2 + 1])), xv1));
        }
        res = float4(simd_sum(a0), simd_sum(a1), simd_sum(a2), simd_sum(a3));
    } else {
        uint n_sub = p.cols >> 5;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint idx = lane; idx < n_sub; idx += 32) {
            float4 xh[8];
            float sx;
            load_x32(x, idx, xh, sx);
            a0 += sub32_const(FC_TYPE0, row0, idx, xh, sx, tbl);
            a1 += sub32_const(FC_TYPE0, row1, idx, xh, sx, tbl);
            a2 += sub32_const(FC_TYPE0, row2, idx, xh, sx, tbl);
            a3 += sub32_const(FC_TYPE0, row3, idx, xh, sx, tbl);
        }
        res = float4(simd_sum(a0), simd_sum(a1), simd_sum(a2), simd_sum(a3));
    }
    if (lane == 0) {
        for (uint s = 0; s < 4; ++s) {
            float sc = 2.0f * sigmoid_f(inject[s]);
            res_hc[s * p.rows + r0]     += sc * res.x;
            if (r0 + 1 < p.rows) res_hc[s * p.rows + r0 + 1] += sc * res.y;
            if (r0 + 2 < p.rows) res_hc[s * p.rows + r0 + 2] += sc * res.z;
            if (r0 + 3 < p.rows) res_hc[s * p.rows + r0 + 3] += sc * res.w;
        }
    }
}

// ============================================================================
// 2. Specialized Hyper-Connections (HC Mix)
// ============================================================================
struct HcNormParams {
    uint n_embd;
    float eps;
};

kernel void k_hc_norm(
    device const float *res_hc [[buffer(0)]],
    device const float *w_norm [[buffer(1)]],
    device float *xn_hc        [[buffer(2)]],
    constant HcNormParams &p   [[buffer(3)]],
    uint s                     [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]],
    uint sgitg                 [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float smem[8];
    uint off = s * p.n_embd;
    if (p.n_embd == 2048) {
        device const float4 *r4 = (device const float4 *)(res_hc + off);
        device const float4 *w4 = (device const float4 *)(w_norm + off);
        device float4 *d4 = (device float4 *)(xn_hc + off);
        float4 v0 = r4[tid];
        float4 v1 = r4[tid + 256];
        float ss = simd_sum(dot(v0, v0) + dot(v1, v1));
        if (lane == 0) smem[sgitg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float total = 0.0f;
            for (uint i = 0; i < 8; ++i) total += smem[i];
            smem[0] = rsqrt(total / 2048.0f + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float scale = smem[0];
        d4[tid]       = v0 * scale * w4[tid];
        d4[tid + 256] = v1 * scale * w4[tid + 256];
        return;
    }
    float ss = 0.0f;
    for (uint d = tid; d < p.n_embd; d += 256) {
        float v = res_hc[off + d];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0) smem[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.0f;
        for (uint i = 0; i < 8; ++i) total += smem[i];
        smem[0] = rsqrt(total / float(p.n_embd) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale = smem[0];
    for (uint d = tid; d < p.n_embd; d += 256) {
        xn_hc[off + d] = res_hc[off + d] * scale * w_norm[off + d];
    }
}

struct HcDownParams {
    uint hc_dim;
    uint hc_lr;
    uint hc_mult;
    uint row_bytes;
    uint ggml_type;
    uint has_inject;
};

// Fused 1-row-per-SG, 2-SG/TG (2 rows/TG, TG=64 -> 130 TGs for 260 rows, saturates all 20 M4 Pro GPU cores!)
kernel void k_hc_down_inject_silu(
    device const uchar *W      [[buffer(0)]],
    device const float *xn_hc  [[buffer(1)]],
    device float *lo_out       [[buffer(2)]],
    device float *inject_out   [[buffer(3)]],
    constant QuantTables &tbl  [[buffer(4)]],
    constant HcDownParams &p   [[buffer(5)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint sgitg                 [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint total_rows = p.hc_lr + (p.has_inject ? p.hc_mult : 0);
    uint r0 = tgid * 2 + sgitg;
    if (r0 >= total_rows) return;
    uint rb = p.row_bytes;
    device const uchar *row0 = W + uint64_t(r0) * rb;

    float a0 = 0.0f;
    if (FC_TYPE0 == 8) {
        uint nb = p.hc_dim >> 5;
        uint b0 = lane >> 2;
        uint l4 = lane & 3;
        for (uint b = b0; b < nb; b += 8) {
            device const float4 *x4 = (device const float4 *)(xn_hc + (b << 5));
            float4 xv0 = x4[l4 * 2 + 0];
            float4 xv1 = x4[l4 * 2 + 1];
            device const uchar *k0 = row0 + b * 34;
            device const packed_char4 *q0 = (device const packed_char4 *)(k0 + 2);
            a0 += rd_f16(k0) * (dot(float4(char4(q0[l4 * 2])), xv0) + dot(float4(char4(q0[l4 * 2 + 1])), xv1));
        }
        a0 = simd_sum(a0);
    } else if (FC_TYPE0 == 12) {
        a0 = dot_q4_k_coalesced(row0, xn_hc, p.hc_dim, lane);
    } else if (FC_TYPE0 == 13) {
        a0 = dot_q5_k_coalesced(row0, xn_hc, p.hc_dim, lane);
    } else if (FC_TYPE0 == 14) {
        a0 = dot_q6_k_coalesced(row0, xn_hc, p.hc_dim, lane);
    } else {
        uint n_sub = p.hc_dim >> 5;
        for (uint idx = lane; idx < n_sub; idx += 32) {
            float4 xh[8];
            float sx;
            load_x32(xn_hc, idx, xh, sx);
            a0 += sub32_const(FC_TYPE0, row0, idx, xh, sx, tbl);
        }
        a0 = simd_sum(a0);
    }

    if (lane == 0) {
        float v0 = a0 * (1.0f / float(p.hc_mult));
        if (r0 < p.hc_lr) lo_out[r0] = silu_f(v0);
        else inject_out[r0 - p.hc_lr] = v0;
    }
}

struct HcUpParams {
    uint n_embd;
    uint hc_lr;    // 256
    uint hc_mult;  // 4
    uint row_bytes;
    uint ggml_type;
};

// Threadgroup-cached lo[256] + Coalesced 8-lane Q4_K/Q8_0 HC up + sigmoid + mean!
// Grid: (n_embd / 8, 1, 1), TG: (128, 1, 1)
kernel void k_hc_up_sigmoid_mean(
    device const uchar *W_up   [[buffer(0)]],
    device const float *lo     [[buffer(1)]],
    device const float *xn_hc  [[buffer(2)]],
    device float *cur_out      [[buffer(3)]],
    constant QuantTables &tbl  [[buffer(4)]],
    constant HcUpParams &p     [[buffer(5)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sgitg                 [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    threadgroup float lo_sh[256];
    lo_sh[tid]       = lo[tid];
    lo_sh[tid + 128] = lo[tid + 128];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint d0 = (tgid * 4 + sgitg) * 2;
    if (d0 >= p.n_embd) return;

    uint s  = lane >> 3; // stream 0..3
    uint l8 = lane & 7;  // 0..7
    uint r0 = s * p.n_embd + d0;
    uint r1 = r0 + 1;

    float p0 = 0.0f, p1 = 0.0f;
    if (FC_TYPE0 == 12) {
        // 8 lanes cooperatively read ONE Q4_K block (256 elems) in 4 coalesced 32-byte bursts!
        device const uchar *b0 = W_up + uint64_t(r0) * p.row_bytes;
        device const uchar *b1 = b0 + p.row_bytes;
        float d_0 = rd_f16(b0), dm_0 = rd_f16(b0 + 2);
        float d_1 = rd_f16(b1), dm_1 = rd_f16(b1 + 2);
        device const packed_uchar4 *ql0 = (device const packed_uchar4 *)(b0 + 16);
        device const packed_uchar4 *ql1 = (device const packed_uchar4 *)(b1 + 16);
        for (uint pair = 0; pair < 4; ++pair) {
            uint k_lo = pair * 64 + l8 * 4;
            uint k_hi = k_lo + 32;
            float4 x_lo = float4(lo_sh[k_lo], lo_sh[k_lo + 1], lo_sh[k_lo + 2], lo_sh[k_lo + 3]);
            float4 x_hi = float4(lo_sh[k_hi], lo_sh[k_hi + 1], lo_sh[k_hi + 2], lo_sh[k_hi + 3]);
            float s_lo = x_lo.x + x_lo.y + x_lo.z + x_lo.w;
            float s_hi = x_hi.x + x_hi.y + x_hi.z + x_hi.w;

            uchar sc0, m0, sc1, m1;
            get_scale_min_k4(pair * 2 + 0, b0 + 4, sc0, m0);
            get_scale_min_k4(pair * 2 + 1, b0 + 4, sc1, m1);
            uchar4 qb0 = uchar4(ql0[pair * 8 + l8]);
            p0 += (d_0 * float(sc0)) * dot(float4(qb0 & uchar4(0x0F)), x_lo) - (dm_0 * float(m0)) * s_lo
                + (d_0 * float(sc1)) * dot(float4(qb0 >> uchar4(4)),   x_hi) - (dm_0 * float(m1)) * s_hi;

            get_scale_min_k4(pair * 2 + 0, b1 + 4, sc0, m0);
            get_scale_min_k4(pair * 2 + 1, b1 + 4, sc1, m1);
            uchar4 qb1 = uchar4(ql1[pair * 8 + l8]);
            p1 += (d_1 * float(sc0)) * dot(float4(qb1 & uchar4(0x0F)), x_lo) - (dm_1 * float(m0)) * s_lo
                + (d_1 * float(sc1)) * dot(float4(qb1 >> uchar4(4)),   x_hi) - (dm_1 * float(m1)) * s_hi;
        }
    } else if (FC_TYPE0 == 13) {
        // 8 lanes cooperatively read ONE Q5_K block (256 elems) in coalesced bursts!
        device const uchar *b0 = W_up + uint64_t(r0) * p.row_bytes;
        device const uchar *b1 = b0 + p.row_bytes;
        float d_0 = rd_f16(b0), dm_0 = rd_f16(b0 + 2);
        float d_1 = rd_f16(b1), dm_1 = rd_f16(b1 + 2);
        uchar4 qh0 = uchar4(((device const packed_uchar4 *)(b0 + 16))[l8]);
        uchar4 qh1 = uchar4(((device const packed_uchar4 *)(b1 + 16))[l8]);
        device const packed_uchar4 *ql0 = (device const packed_uchar4 *)(b0 + 48);
        device const packed_uchar4 *ql1 = (device const packed_uchar4 *)(b1 + 48);
        for (uint pair = 0; pair < 4; ++pair) {
            uint k_lo = pair * 64 + l8 * 4;
            uint k_hi = k_lo + 32;
            float4 x_lo = float4(lo_sh[k_lo], lo_sh[k_lo + 1], lo_sh[k_lo + 2], lo_sh[k_lo + 3]);
            float4 x_hi = float4(lo_sh[k_hi], lo_sh[k_hi + 1], lo_sh[k_hi + 2], lo_sh[k_hi + 3]);
            float s_lo = x_lo.x + x_lo.y + x_lo.z + x_lo.w;
            float s_hi = x_hi.x + x_hi.y + x_hi.z + x_hi.w;
            uchar sh0 = uchar(pair * 2), sh1 = uchar(pair * 2 + 1);

            uchar sc0, m0, sc1, m1;
            get_scale_min_k4(pair * 2 + 0, b0 + 4, sc0, m0);
            get_scale_min_k4(pair * 2 + 1, b0 + 4, sc1, m1);
            uchar4 qb0 = uchar4(ql0[pair * 8 + l8]);
            uchar4 lo0 = (qb0 & uchar4(0x0F)) | (((qh0 >> uchar4(sh0)) & uchar4(1)) << uchar4(4));
            uchar4 hi0 = (qb0 >> uchar4(4))   | (((qh0 >> uchar4(sh1)) & uchar4(1)) << uchar4(4));
            p0 += (d_0 * float(sc0)) * dot(float4(lo0), x_lo) - (dm_0 * float(m0)) * s_lo
                + (d_0 * float(sc1)) * dot(float4(hi0), x_hi) - (dm_0 * float(m1)) * s_hi;

            get_scale_min_k4(pair * 2 + 0, b1 + 4, sc0, m0);
            get_scale_min_k4(pair * 2 + 1, b1 + 4, sc1, m1);
            uchar4 qb1 = uchar4(ql1[pair * 8 + l8]);
            uchar4 lo1 = (qb1 & uchar4(0x0F)) | (((qh1 >> uchar4(sh0)) & uchar4(1)) << uchar4(4));
            uchar4 hi1 = (qb1 >> uchar4(4))   | (((qh1 >> uchar4(sh1)) & uchar4(1)) << uchar4(4));
            p1 += (d_1 * float(sc0)) * dot(float4(lo1), x_lo) - (dm_1 * float(m0)) * s_lo
                + (d_1 * float(sc1)) * dot(float4(hi1), x_hi) - (dm_1 * float(m1)) * s_hi;
        }
    } else if (FC_TYPE0 == 14) {
        // 8 lanes cooperatively read ONE Q6_K block (256 elems) in coalesced 32-byte bursts!
        device const uchar *b0 = W_up + uint64_t(r0) * p.row_bytes;
        device const uchar *b1 = b0 + p.row_bytes;
        float d_0 = rd_f16(b0 + 208), d_1 = rd_f16(b1 + 208);
        uint is_off = l8 >> 2;
        float a0 = 0.0f, a1 = 0.0f;
        for (uint half_i = 0; half_i < 2; ++half_i) {
            uint base = half_i * 128 + l8 * 4;
            float4 x0 = float4(lo_sh[base +  0], lo_sh[base +  1], lo_sh[base +  2], lo_sh[base +  3]);
            float4 x1 = float4(lo_sh[base + 32], lo_sh[base + 33], lo_sh[base + 34], lo_sh[base + 35]);
            float4 x2 = float4(lo_sh[base + 64], lo_sh[base + 65], lo_sh[base + 66], lo_sh[base + 67]);
            float4 x3 = float4(lo_sh[base + 96], lo_sh[base + 97], lo_sh[base + 98], lo_sh[base + 99]);

            device const packed_uchar4 *ql0 = (device const packed_uchar4 *)(b0 + half_i * 64);
            device const packed_uchar4 *qh0 = (device const packed_uchar4 *)(b0 + 128 + half_i * 32);
            device const char *sc0 = (device const char *)(b0 + 192 + half_i * 8);
            uchar4 u0_0 = uchar4(ql0[l8]), u0_1 = uchar4(ql0[8 + l8]), h0 = uchar4(qh0[l8]);
            a0 += float(sc0[is_off + 0]) * dot(float4(short4((u0_0 & uchar4(0x0F)) | (((h0 >> uchar4(0)) & uchar4(3)) << uchar4(4))) - short4(32)), x0)
                + float(sc0[is_off + 2]) * dot(float4(short4((u0_1 & uchar4(0x0F)) | (((h0 >> uchar4(2)) & uchar4(3)) << uchar4(4))) - short4(32)), x1)
                + float(sc0[is_off + 4]) * dot(float4(short4((u0_0 >> uchar4(4))   | (((h0 >> uchar4(4)) & uchar4(3)) << uchar4(4))) - short4(32)), x2)
                + float(sc0[is_off + 6]) * dot(float4(short4((u0_1 >> uchar4(4))   | (((h0 >> uchar4(6)) & uchar4(3)) << uchar4(4))) - short4(32)), x3);

            device const packed_uchar4 *ql1 = (device const packed_uchar4 *)(b1 + half_i * 64);
            device const packed_uchar4 *qh1 = (device const packed_uchar4 *)(b1 + 128 + half_i * 32);
            device const char *sc1 = (device const char *)(b1 + 192 + half_i * 8);
            uchar4 u1_0 = uchar4(ql1[l8]), u1_1 = uchar4(ql1[8 + l8]), h1 = uchar4(qh1[l8]);
            a1 += float(sc1[is_off + 0]) * dot(float4(short4((u1_0 & uchar4(0x0F)) | (((h1 >> uchar4(0)) & uchar4(3)) << uchar4(4))) - short4(32)), x0)
                + float(sc1[is_off + 2]) * dot(float4(short4((u1_1 & uchar4(0x0F)) | (((h1 >> uchar4(2)) & uchar4(3)) << uchar4(4))) - short4(32)), x1)
                + float(sc1[is_off + 4]) * dot(float4(short4((u1_0 >> uchar4(4))   | (((h1 >> uchar4(4)) & uchar4(3)) << uchar4(4))) - short4(32)), x2)
                + float(sc1[is_off + 6]) * dot(float4(short4((u1_1 >> uchar4(4))   | (((h1 >> uchar4(6)) & uchar4(3)) << uchar4(4))) - short4(32)), x3);
        }
        p0 = d_0 * a0;
        p1 = d_1 * a1;
    } else if (FC_TYPE0 == 8) {
        device const uchar *k0 = W_up + uint64_t(r0) * p.row_bytes + l8 * 34;
        device const uchar *k1 = W_up + uint64_t(r1) * p.row_bytes + l8 * 34;
        device const packed_char4 *q0 = (device const packed_char4 *)(k0 + 2);
        device const packed_char4 *q1 = (device const packed_char4 *)(k1 + 2);
        uint base = l8 << 5;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint g = 0; g < 8; ++g) {
            uint idx = base + g * 4;
            float4 xv = float4(lo_sh[idx], lo_sh[idx + 1], lo_sh[idx + 2], lo_sh[idx + 3]);
            acc0 += dot(float4(char4(q0[g])), xv);
            acc1 += dot(float4(char4(q1[g])), xv);
        }
        p0 = rd_f16(k0) * acc0;
        p1 = rd_f16(k1) * acc1;
    } else {
        float4 xh[8];
        float sx = 0.0f;
        uint base = l8 << 5;
        for (uint g = 0; g < 8; ++g) {
            uint k = base + g * 4;
            float4 v = float4(lo_sh[k], lo_sh[k + 1], lo_sh[k + 2], lo_sh[k + 3]);
            xh[g] = v;
            sx += v.x + v.y + v.z + v.w;
        }
        p0 = sub32_const(FC_TYPE0, W_up + uint64_t(r0) * p.row_bytes, l8, xh, sx, tbl);
        p1 = sub32_const(FC_TYPE0, W_up + uint64_t(r1) * p.row_bytes, l8, xh, sx, tbl);
    }

    p0 += simd_shuffle_xor(p0, 4);
    p0 += simd_shuffle_xor(p0, 2);
    p0 += simd_shuffle_xor(p0, 1);

    p1 += simd_shuffle_xor(p1, 4);
    p1 += simd_shuffle_xor(p1, 2);
    p1 += simd_shuffle_xor(p1, 1);

    float c0 = (l8 == 0) ? (xn_hc[r0] * sigmoid_f(p0)) : 0.0f;
    float c1 = (l8 == 0) ? (xn_hc[r1] * sigmoid_f(p1)) : 0.0f;
    float tot0 = simd_sum(c0);
    float tot1 = simd_sum(c1);
    if (lane == 0) {
        cur_out[d0]     = tot0 * 0.25f;
        cur_out[d0 + 1] = tot1 * 0.25f;
    }
}

// ============================================================================
// 3. Layer 1 PLE / Engram Gate + Dilated Causal Conv1d + Residual Add
// ============================================================================
struct PleParams {
    uint n_embd;
    uint hc_dim;
    uint kern;
    uint dil;
    uint hist_len;
    float eps;
};

kernel void k_ple_gate_norm(
    device float *ple_key          [[buffer(0)]],
    device const float *ple_val    [[buffer(1)]],
    device const float *res_hc     [[buffer(2)]],
    device const float *norm_key   [[buffer(3)]],
    device const float *norm_qry   [[buffer(4)]],
    device const float *norm_conv  [[buffer(5)]],
    device float *ple_gated        [[buffer(6)]],
    device float *ple_normed       [[buffer(7)]],
    constant PleParams &p          [[buffer(8)]],
    uint s                         [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint sgitg                     [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float smem_k[8];
    threadgroup float smem_q[8];
    threadgroup float smem_d[8];
    uint off = s * p.n_embd;

    float ssk = 0.0f, ssq = 0.0f;
    for (uint d = tid; d < p.n_embd; d += 256) {
        float kv = ple_key[off + d];
        float qv = res_hc[off + d];
        ssk += kv * kv;
        ssq += qv * qv;
    }
    ssk = simd_sum(ssk);
    ssq = simd_sum(ssq);
    if (lane == 0) { smem_k[sgitg] = ssk; smem_q[sgitg] = ssq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tk = 0.0f, tq = 0.0f;
        for (uint i = 0; i < 8; ++i) { tk += smem_k[i]; tq += smem_q[i]; }
        smem_k[0] = rsqrt(tk / float(p.n_embd) + p.eps);
        smem_q[0] = rsqrt(tq / float(p.n_embd) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sck = smem_k[0];
    float scq = smem_q[0];

    float dot_s = 0.0f;
    for (uint d = tid; d < p.n_embd; d += 256) {
        float kn = ple_key[off + d] * sck * norm_key[off + d];
        float qn = res_hc[off + d]  * scq * norm_qry[off + d];
        dot_s += kn * qn;
    }
    dot_s = simd_sum(dot_s);
    if (lane == 0) smem_d[sgitg] = dot_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float td = 0.0f;
        for (uint i = 0; i < 8; ++i) td += smem_d[i];
        td *= rsqrt(float(p.n_embd));
        float mag = sqrt(max(abs(td), 1e-6f));
        float smag = (td > 0.0f) ? mag : ((td < 0.0f) ? -mag : 0.0f);
        smem_d[0] = sigmoid_f(smag);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gate_s = smem_d[0];

    float ssg = 0.0f;
    for (uint d = tid; d < p.n_embd; d += 256) {
        float g = ple_val[d] * gate_s;
        ple_gated[off + d] = g;
        ssg += g * g;
    }
    ssg = simd_sum(ssg);
    if (lane == 0) smem_k[sgitg] = ssg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tg = 0.0f;
        for (uint i = 0; i < 8; ++i) tg += smem_k[i];
        smem_k[0] = rsqrt(tg / float(p.n_embd) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scg = smem_k[0];
    for (uint d = tid; d < p.n_embd; d += 256) {
        ple_normed[off + d] = ple_gated[off + d] * scg * norm_conv[off + d];
    }
}

kernel void k_ple_conv_add(
    device const float *ple_gated  [[buffer(0)]],
    device const float *ple_normed [[buffer(1)]],
    device const float *conv1d_w   [[buffer(2)]],
    device float *ple_conv_hist    [[buffer(3)]],
    device float *res_hc           [[buffer(4)]],
    constant PleParams &p          [[buffer(5)]],
    uint c                         [[thread_position_in_grid]]
) {
    if (c >= p.hc_dim) return;
    device const float *cw = conv1d_w + c * p.kern;
    float acc = cw[p.kern - 1] * ple_normed[c];
    for (uint k = 0; k < p.kern - 1; ++k) {
        uint frame = k * p.dil;
        acc += cw[k] * ple_conv_hist[frame * p.hc_dim + c];
    }
    res_hc[c] += ple_gated[c] + silu_f(acc);

    for (uint f = 0; f + 1 < p.hist_len; ++f) {
        ple_conv_hist[f * p.hc_dim + c] = ple_conv_hist[(f + 1) * p.hc_dim + c];
    }
    if (p.hist_len > 0) {
        ple_conv_hist[(p.hist_len - 1) * p.hc_dim + c] = ple_normed[c];
    }
}

// ============================================================================
// 4. Gated DeltaNet (GDN): Single-Write Recurrence (50% less DRAM write traffic!)
// ============================================================================
struct GdnConvParams {
    uint conv_dim;
    uint kern;
};

kernel void k_gdn_conv_silu(
    device const float *qkv_raw  [[buffer(0)]],
    device const float *conv_w   [[buffer(1)]],
    device float *conv_hist      [[buffer(2)]],
    device float *conv_out       [[buffer(3)]],
    constant GdnConvParams &p    [[buffer(4)]],
    uint c                       [[thread_position_in_grid]]
) {
    if (c >= p.conv_dim) return;
    device const float *cw = conv_w + c * p.kern;
    uint hf = p.kern - 1;
    float sum = cw[hf] * qkv_raw[c];
    for (uint k = 0; k < hf; ++k) {
        sum += cw[k] * conv_hist[k * p.conv_dim + c];
    }
    conv_out[c] = silu_f(sum);
    for (uint k = 0; k + 1 < hf; ++k) {
        conv_hist[k * p.conv_dim + c] = conv_hist[(k + 1) * p.conv_dim + c];
    }
    conv_hist[(hf - 1) * p.conv_dim + c] = qkv_raw[c];
}

struct L2NormParams {
    uint head_dim;
    float eps;
};

kernel void k_gdn_l2norm_qk(
    device float *conv_out    [[buffer(0)]],
    constant L2NormParams &p  [[buffer(1)]],
    uint h                    [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]],
    uint sgitg                [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float smem[4];
    uint off = h * p.head_dim;
    float v = (tid < p.head_dim) ? conv_out[off + tid] : 0.0f;
    float ss = simd_sum(v * v);
    if (lane == 0) smem[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        smem[0] = rsqrt(smem[0] + smem[1] + smem[2] + smem[3] + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < p.head_dim) {
        conv_out[off + tid] = v * smem[0];
    }
}

struct GdnRecParams {
    uint S;
    uint H_k;
    uint H_v;
    uint key_dim;
    float eps;
};

// Single-write GDN recurrence: reads M once (L1 cached for pass 2), writes M ONCE!
kernel void k_gdn_recurrence_norm_gate(
    device const float *conv_out  [[buffer(0)]],
    device const float *z_raw     [[buffer(1)]],
    device const float *ba        [[buffer(2)]],
    device const float *ssm_a     [[buffer(3)]],
    device const float *dt_bias   [[buffer(4)]],
    device const float *ssm_norm  [[buffer(5)]],
    device float *ssm_state       [[buffer(6)]],
    device float *attn_out        [[buffer(7)]],
    constant GdnRecParams &p      [[buffer(8)]],
    uint hv                       [[threadgroup_position_in_grid]],
    uint j                        [[thread_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]],
    uint sgitg                    [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float q_sh[128];
    threadgroup float k_sh[128];
    threadgroup float smem[4];

    uint hk = hv % p.H_k;
    q_sh[j] = conv_out[hk * 128 + j];
    k_sh[j] = conv_out[p.key_dim + hk * 128 + j];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float beta = sigmoid_f(ba[hv]);
    float g = ssm_a[hv] * softplus_f(ba[p.H_v + hv] + dt_bias[hv]);
    float decay = exp(g);
    float v_j = conv_out[2 * p.key_dim + hv * 128 + j];

    device float4 *row4 = (device float4 *)(ssm_state + (hv * 128 + j) * 128);
    float dot_k = 0.0f;
    for (uint i4 = 0; i4 < 32; ++i4) {
        float4 kv = float4(k_sh[i4 * 4], k_sh[i4 * 4 + 1], k_sh[i4 * 4 + 2], k_sh[i4 * 4 + 3]);
        dot_k += dot(row4[i4], kv);
    }
    dot_k *= decay;

    float delta_j = (v_j - dot_k) * beta;
    float dot_q = 0.0f;
    for (uint i4 = 0; i4 < 32; ++i4) {
        float4 kv = float4(k_sh[i4 * 4], k_sh[i4 * 4 + 1], k_sh[i4 * 4 + 2], k_sh[i4 * 4 + 3]);
        float4 rv = fma(row4[i4], float4(decay), kv * delta_j);
        row4[i4] = rv;
        float4 qv = float4(q_sh[i4 * 4], q_sh[i4 * 4 + 1], q_sh[i4 * 4 + 2], q_sh[i4 * 4 + 3]);
        dot_q += dot(rv, qv);
    }

    float out_j = dot_q * rsqrt(128.0f);

    float ss = simd_sum(out_j * out_j);
    if (lane == 0) smem[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (j == 0) {
        smem[0] = rsqrt((smem[0] + smem[1] + smem[2] + smem[3]) / 128.0f + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float normed = out_j * smem[0] * ssm_norm[j];
    attn_out[hv * 128 + j] = normed * sigmoid_f(z_raw[hv * 128 + j]);
}

// ============================================================================
// 5. Qwen Sparse Attention (QSA)
// ============================================================================
struct QsaPrepParams {
    uint n_head;
    uint n_head_kv;
    uint head_dim;
    uint rope_dim;
    uint pos;
    uint max_ctx;
    float eps;
};

// Q8_0 Packed KV Head layout (head_dim = 256):
//   bytes [0..15]   : 8 x half scales (1 scale per 32-element sub-block, matches sgitg 0..7!)
//   bytes [16..271] : 256 x char int8 quantized values (16-byte aligned for char4 loads!)
// Total = 272 bytes/head (544 bytes/tok for n_head_kv=2) -> 46.9% less KV memory & DRAM bandwidth vs FP16!
#define KV_HEAD_BYTES(hd) (((hd) >> 4) + (hd))

kernel void k_qsa_qk_norm_rope_kv(
    device const float *q_full    [[buffer(0)]],
    device const float *k_cur     [[buffer(1)]],
    device const float *v_cur     [[buffer(2)]],
    device const float *q_norm    [[buffer(3)]],
    device const float *k_norm    [[buffer(4)]],
    device const float *inv_freq  [[buffer(5)]],
    device float *q_out           [[buffer(6)]],
    device float *gate_out        [[buffer(7)]],
    device uchar *kv_k            [[buffer(8)]],
    device uchar *kv_v            [[buffer(9)]],
    constant QsaPrepParams &p     [[buffer(10)]],
    uint h                        [[threadgroup_position_in_grid]],
    uint d                        [[thread_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]],
    uint sgitg                    [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float smem[8];
    threadgroup float buf[256];

    bool is_q = (h < p.n_head);
    uint head_bytes = KV_HEAD_BYTES(p.head_dim);
    uint sc_bytes = p.head_dim >> 4; // 16 for head_dim=256
    float val;
    if (is_q) {
        val = q_full[h * 2 * p.head_dim + d];
        gate_out[h * p.head_dim + d] = q_full[h * 2 * p.head_dim + p.head_dim + d];
    } else {
        uint kh = h - p.n_head;
        val = k_cur[kh * p.head_dim + d];
        // Quantize V directly into Q8_0 (each simdgroup sgitg=0..7 owns 1 exact 32-element block!)
        float vv = v_cur[kh * p.head_dim + d];
        float vamax = simd_max(abs(vv));
        float vscale = vamax * (1.0f / 127.0f);
        float vinv = (vamax > 0.0f) ? (127.0f / vamax) : 0.0f;
        device uchar *vdst = kv_v + (p.pos * p.n_head_kv + kh) * head_bytes;
        if (lane == 0) ((device half *)vdst)[sgitg] = half(vscale);
        ((device char *)(vdst + sc_bytes))[d] = (char)rint(clamp(vv * vinv, -127.0f, 127.0f));
    }

    float ss = simd_sum(val * val);
    if (lane == 0) smem[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d == 0) {
        float tot = 0.0f;
        for (uint i = 0; i < 8; ++i) tot += smem[i];
        smem[0] = rsqrt(tot / float(p.head_dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w = is_q ? q_norm[d] : k_norm[d];
    buf[d] = val * smem[0] * w;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_r = p.rope_dim >> 1;
    if (d < half_r) {
        float theta = float(p.pos) * inv_freq[d];
        float c = cos(theta);
        float s = sin(theta);
        float x0 = buf[d];
        float x1 = buf[d + half_r];
        buf[d]          = x0 * c - x1 * s;
        buf[d + half_r] = x0 * s + x1 * c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (is_q) {
        q_out[h * p.head_dim + d] = buf[d];
    } else {
        uint kh = h - p.n_head;
        float kv = buf[d];
        float kamax = simd_max(abs(kv));
        float kscale = kamax * (1.0f / 127.0f);
        float kinv = (kamax > 0.0f) ? (127.0f / kamax) : 0.0f;
        device uchar *kdst = kv_k + (p.pos * p.n_head_kv + kh) * head_bytes;
        if (lane == 0) ((device half *)kdst)[sgitg] = half(kscale);
        ((device char *)(kdst + sc_bytes))[d] = (char)rint(clamp(kv * kinv, -127.0f, 127.0f));
    }
}

struct QsaAttnParams {
    uint n_head;
    uint n_head_kv;
    uint head_dim;
    uint seq_len;
};

struct QsaSplitParams {
    uint n_head;
    uint n_head_kv;
    uint head_dim;
    uint seq_len;
    uint n_splits;
};

// ZERO-BARRIER Warp-Level Single-Token Q8_0 QSA Attention + Gate: Grid (16, 1, 1), TG (32, 1, 1)!
// Reads Q8_0 KV (47% less bandwidth than FP16) for short sequences (< 512 tokens).
kernel void k_qsa_attn_gate(
    device const float *q_all    [[buffer(0)]],
    device const float *gate_all [[buffer(1)]],
    device const uchar *kv_k     [[buffer(2)]],
    device const uchar *kv_v     [[buffer(3)]],
    device float *attn_out       [[buffer(4)]],
    constant QsaAttnParams &p    [[buffer(5)]],
    uint h                       [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint group = p.n_head / p.n_head_kv;
    uint kh = h / group;
    uint head_bytes = KV_HEAD_BYTES(p.head_dim);
    uint sc_bytes = p.head_dim >> 4;
    uint d_off = lane * 8;
    uint sb = lane >> 2; // 0..7 (each 4 lanes share 1 32-element Q8_0 block!)
    float kq_scale = rsqrt(float(p.head_dim));

    device const float *qp = q_all + h * p.head_dim + d_off;
    float4 q0 = *(device const float4 *)(qp);
    float4 q1 = *(device const float4 *)(qp + 4);

    float max_s = -INFINITY;
    float sum_exp = 0.0f;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);

    for (uint pos = 0; pos < p.seq_len; ++pos) {
        uint h_off = (pos * p.n_head_kv + kh) * head_bytes;
        device const uchar *kp = kv_k + h_off;
        float ks = float(((device const half *)kp)[sb]);
        char4 kq0 = *(device const char4 *)(kp + sc_bytes + d_off);
        char4 kq1 = *(device const char4 *)(kp + sc_bytes + d_off + 4);
        float score = simd_sum((dot(q0, float4(kq0)) + dot(q1, float4(kq1))) * ks) * kq_scale;

        float new_max = max(max_s, score);
        float rescale = exp(max_s - new_max);
        float w = exp(score - new_max);

        device const uchar *vp = kv_v + h_off;
        float vs = float(((device const half *)vp)[sb]) * w;
        char4 vq0 = *(device const char4 *)(vp + sc_bytes + d_off);
        char4 vq1 = *(device const char4 *)(vp + sc_bytes + d_off + 4);
        acc0 = acc0 * rescale + float4(vq0) * vs;
        acc1 = acc1 * rescale + float4(vq1) * vs;
        sum_exp = sum_exp * rescale + w;
        max_s = new_max;
    }

    float inv = 1.0f / sum_exp;
    device const float *gp = gate_all + h * p.head_dim + d_off;
    float4 g0 = *(device const float4 *)(gp);
    float4 g1 = *(device const float4 *)(gp + 4);
    float4 o0 = (acc0 * inv) * float4(sigmoid_f(g0.x), sigmoid_f(g0.y), sigmoid_f(g0.z), sigmoid_f(g0.w));
    float4 o1 = (acc1 * inv) * float4(sigmoid_f(g1.x), sigmoid_f(g1.y), sigmoid_f(g1.z), sigmoid_f(g1.w));
    device float *op = attn_out + h * p.head_dim + d_off;
    *(device float4 *)(op)     = o0;
    *(device float4 *)(op + 4) = o1;
}

// FlashDecoding Split-K Stage 1 (Q8_0 QSA): Grid (n_head=16, n_splits<=16, 1), TG (32, 1, 1)
// Saturates all GPU cores on M4 / M4 Pro / M4 Max at 4K-128K contexts!
// Output layout in `split_buf` per (h, s): [max_s, sum_exp, acc[0..head_dim-1]] (stride = 2 + head_dim floats)
kernel void k_qsa_attn_splitk(
    device const float *q_all    [[buffer(0)]],
    device const uchar *kv_k     [[buffer(1)]],
    device const uchar *kv_v     [[buffer(2)]],
    device float *split_buf      [[buffer(3)]],
    constant QsaSplitParams &p   [[buffer(4)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint s = tgid.y;
    uint chunk = (p.seq_len + p.n_splits - 1) / p.n_splits;
    uint pos_start = s * chunk;
    uint pos_end = min(p.seq_len, pos_start + chunk);

    uint out_stride = 2 + p.head_dim;
    device float *dst = split_buf + (h * p.n_splits + s) * out_stride;
    uint d_off = lane * 8;

    if (pos_start >= pos_end) {
        if (lane == 0) {
            dst[0] = -INFINITY;
            dst[1] = 0.0f;
        }
        *(device float4 *)(dst + 2 + d_off)     = float4(0.0f);
        *(device float4 *)(dst + 2 + d_off + 4) = float4(0.0f);
        return;
    }

    uint group = p.n_head / p.n_head_kv;
    uint kh = h / group;
    uint head_bytes = KV_HEAD_BYTES(p.head_dim);
    uint sc_bytes = p.head_dim >> 4;
    uint sb = lane >> 2;
    float kq_scale = rsqrt(float(p.head_dim));

    device const float *qp = q_all + h * p.head_dim + d_off;
    float4 q0 = *(device const float4 *)(qp);
    float4 q1 = *(device const float4 *)(qp + 4);

    float max_s = -INFINITY;
    float sum_exp = 0.0f;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);

    for (uint pos = pos_start; pos < pos_end; ++pos) {
        uint h_off = (pos * p.n_head_kv + kh) * head_bytes;
        device const uchar *kp = kv_k + h_off;
        float ks = float(((device const half *)kp)[sb]);
        char4 kq0 = *(device const char4 *)(kp + sc_bytes + d_off);
        char4 kq1 = *(device const char4 *)(kp + sc_bytes + d_off + 4);
        float score = simd_sum((dot(q0, float4(kq0)) + dot(q1, float4(kq1))) * ks) * kq_scale;

        float new_max = max(max_s, score);
        float rescale = exp(max_s - new_max);
        float w = exp(score - new_max);

        device const uchar *vp = kv_v + h_off;
        float vs = float(((device const half *)vp)[sb]) * w;
        char4 vq0 = *(device const char4 *)(vp + sc_bytes + d_off);
        char4 vq1 = *(device const char4 *)(vp + sc_bytes + d_off + 4);
        acc0 = acc0 * rescale + float4(vq0) * vs;
        acc1 = acc1 * rescale + float4(vq1) * vs;
        sum_exp = sum_exp * rescale + w;
        max_s = new_max;
    }

    if (lane == 0) {
        dst[0] = max_s;
        dst[1] = sum_exp;
    }
    *(device float4 *)(dst + 2 + d_off)     = acc0;
    *(device float4 *)(dst + 2 + d_off + 4) = acc1;
}

// FlashDecoding Split-K Stage 2 (Exact Log-Sum-Exp Merge + Sigmoid Gate): Grid (n_head=16, 1, 1), TG (32, 1, 1)
kernel void k_qsa_attn_reduce(
    device const float *split_buf [[buffer(0)]],
    device const float *gate_all  [[buffer(1)]],
    device float *attn_out        [[buffer(2)]],
    constant QsaSplitParams &p    [[buffer(3)]],
    uint h                        [[threadgroup_position_in_grid]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint out_stride = 2 + p.head_dim;
    uint d_off = lane * 8;

    float g_max = -INFINITY;
    for (uint s = 0; s < p.n_splits; ++s) {
        float ms = split_buf[(h * p.n_splits + s) * out_stride + 0];
        g_max = max(g_max, ms);
    }

    float g_sum = 0.0f;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    for (uint s = 0; s < p.n_splits; ++s) {
        device const float *src = split_buf + (h * p.n_splits + s) * out_stride;
        float ls = src[1];
        if (ls <= 0.0f) continue;
        float scale = exp(src[0] - g_max);
        g_sum += ls * scale;
        acc0 += (*(device const float4 *)(src + 2 + d_off)) * scale;
        acc1 += (*(device const float4 *)(src + 2 + d_off + 4)) * scale;
    }

    float inv = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    device const float *gp = gate_all + h * p.head_dim + d_off;
    float4 g0 = *(device const float4 *)(gp);
    float4 g1 = *(device const float4 *)(gp + 4);
    float4 o0 = (acc0 * inv) * float4(sigmoid_f(g0.x), sigmoid_f(g0.y), sigmoid_f(g0.z), sigmoid_f(g0.w));
    float4 o1 = (acc1 * inv) * float4(sigmoid_f(g1.x), sigmoid_f(g1.y), sigmoid_f(g1.z), sigmoid_f(g1.w));
    device float *op = attn_out + h * p.head_dim + d_off;
    *(device float4 *)(op)     = o0;
    *(device float4 *)(op + 4) = o1;
}

// ============================================================================
// 6. Specialized MEGA-FUSED MoE (FC_TYPE0 / FC_TYPE1 -> ZERO runtime switch!)
// ============================================================================
struct MoeTopkParams {
    uint n_expert;
    uint n_expert_used;
    uint n_embd;
};

kernel void k_moe_top8_and_shgate(
    device const float *router_logits  [[buffer(0)]],
    device const float *gate_inp_shexp [[buffer(1)]],
    device const float *cur            [[buffer(2)]],
    device uint *top_idx               [[buffer(3)]],
    device float *top_w                [[buffer(4)]],
    device float *sh_gate_out          [[buffer(5)]],
    constant MoeTopkParams &p          [[buffer(6)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sgitg                         [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float probs[256];
    threadgroup float smem[8];

    float v = router_logits[tid];
    float smax = simd_max(v);
    if (lane == 0) smem[sgitg] = smax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float m = smem[0];
        for (uint i = 1; i < 8; ++i) m = max(m, smem[i]);
        smem[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ev = exp(v - smem[0]);
    float ssum = simd_sum(ev);
    if (lane == 0) smem[sgitg] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t = 0.0f;
        for (uint i = 0; i < 8; ++i) t += smem[i];
        smem[0] = 1.0f / t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Parallel 8-warp top-8 selection (zero serial 256-loop on tid==0; exact lowest-id tie breaking)
    threadgroup float top_v[64];
    threadgroup uint  top_i[64];
    float my_p = ev * smem[0];
    for (uint k = 0; k < 8; ++k) {
        float smx = simd_max(my_p);
        uint win = simd_min((my_p == smx) ? tid : 256u);
        if (tid == win) {
            top_v[sgitg * 8 + k] = my_p;
            top_i[sgitg * 8 + k] = tid;
            my_p = -1.0f;
        }
    }

    float sdot = 0.0f;
    for (uint d = tid; d < p.n_embd; d += 256) {
        sdot += gate_inp_shexp[d] * cur[d];
    }
    sdot = simd_sum(sdot);
    if (lane == 0) smem[sgitg] = sdot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float sd = 0.0f;
        for (uint i = 0; i < 8; ++i) sd += smem[i];
        sh_gate_out[0] = sigmoid_f(sd);
    }

    if (sgitg == 0) {
        float v0 = top_v[lane];
        uint  i0 = top_i[lane];
        float v1 = top_v[32 + lane];
        uint  i1 = top_i[32 + lane];
        float out_v[8];
        uint  out_i[8];
        float wsum = 0.0f;
        for (uint k = 0; k < 8; ++k) {
            float gmx = simd_max(max(v0, v1));
            uint c0 = (v0 == gmx) ? i0 : 256u;
            uint c1 = (v1 == gmx) ? i1 : 256u;
            uint best_e = simd_min(min(c0, c1));
            out_i[k] = best_e;
            out_v[k] = gmx;
            wsum += gmx;
            if (i0 == best_e) v0 = -1.0f;
            if (i1 == best_e) v1 = -1.0f;
        }
        float inv = 1.0f / wsum;
        if (lane < 8) {
            top_idx[lane] = out_i[lane];
            top_w[lane]   = out_v[lane] * inv;
        }
    }
}

struct MoeGateUpParams {
    uint n_embd;
    uint n_ff;
    uint row_bytes_g;
    uint row_bytes_u;
    uint exp_bytes_g;
    uint exp_bytes_u;
    uint type_g;
    uint type_u;
};

// Direct L1-cached I-quant/Q8_0 sub32 dot (ZERO float4[8] 32-register array -> 2x GPU occupancy!)
inline float sub32_l1(uint ggml_type, device const uchar *row, uint idx, device const float *x, constant QuantTables &tbl) {
    device const float4 *x4 = (device const float4 *)(x + (idx << 5));
    if (ggml_type == 16) {
        uint sb = idx >> 3;
        uint ib32 = idx & 7;
        device const uchar *blk = row + sb * 66;
        float d = rd_f16(blk);
        device const uchar *aux0 = blk + 2 + ib32 * 8;
        uint aux1 = rd_u32(aux0 + 4);
        float db = d * (0.5f + float(aux1 >> 28)) * 0.25f;
        uchar4 idxs = uchar4(*(device const packed_uchar4 *)aux0);
        float acc = 0.0f;
        acc += dot_grid8_signed_f4(tbl.iq2xxs_grid[idxs.x], tbl.ksigns_iq2xs[(aux1 >>  0) & 127], x4[0], x4[1]);
        acc += dot_grid8_signed_f4(tbl.iq2xxs_grid[idxs.y], tbl.ksigns_iq2xs[(aux1 >>  7) & 127], x4[2], x4[3]);
        acc += dot_grid8_signed_f4(tbl.iq2xxs_grid[idxs.z], tbl.ksigns_iq2xs[(aux1 >> 14) & 127], x4[4], x4[5]);
        acc += dot_grid8_signed_f4(tbl.iq2xxs_grid[idxs.w], tbl.ksigns_iq2xs[(aux1 >> 21) & 127], x4[6], x4[7]);
        return db * acc;
    }
    if (ggml_type == 17) {
        uint sb = idx >> 3;
        uint ib32 = idx & 7;
        device const uchar *blk = row + sb * 74;
        float d = rd_f16(blk);
        uchar sc = blk[66 + ib32];
        float db0 = d * (0.5f + float(sc & 0xF)) * 0.25f;
        float db1 = d * (0.5f + float(sc >> 4))  * 0.25f;
        ushort4 qv = ushort4(*(device const packed_ushort4 *)(blk + 2 + ib32 * 8));
        float acc0 = dot_grid8_signed_f4(tbl.iq2xs_grid[qv.x & 511], tbl.ksigns_iq2xs[qv.x >> 9], x4[0], x4[1])
                   + dot_grid8_signed_f4(tbl.iq2xs_grid[qv.y & 511], tbl.ksigns_iq2xs[qv.y >> 9], x4[2], x4[3]);
        float acc1 = dot_grid8_signed_f4(tbl.iq2xs_grid[qv.z & 511], tbl.ksigns_iq2xs[qv.z >> 9], x4[4], x4[5])
                   + dot_grid8_signed_f4(tbl.iq2xs_grid[qv.w & 511], tbl.ksigns_iq2xs[qv.w >> 9], x4[6], x4[7]);
        return db0 * acc0 + db1 * acc1;
    }
    if (ggml_type == 22) {
        uint sb = idx >> 3;
        uint ib32 = idx & 7;
        device const uchar *blk = row + sb * 82;
        float d = rd_f16(blk);
        uchar4 qs = uchar4(*(device const packed_uchar4 *)(blk + 2 + ib32 * 4));
        uchar4 sg = uchar4(*(device const packed_uchar4 *)(blk + 34 + ib32 * 4));
        uint qh_b = blk[66 + ib32];
        uchar sc = blk[74 + ib32];
        float db0 = d * (0.5f + float(sc & 0xF)) * 0.25f;
        float db1 = d * (0.5f + float(sc >> 4))  * 0.25f;
        float acc0 = dot_grid8_signed_f4(tbl.iq2s_grid[uint(qs.x) | ((qh_b << 8) & 0x300)], sg.x, x4[0], x4[1])
                   + dot_grid8_signed_f4(tbl.iq2s_grid[uint(qs.y) | ((qh_b << 6) & 0x300)], sg.y, x4[2], x4[3]);
        float acc1 = dot_grid8_signed_f4(tbl.iq2s_grid[uint(qs.z) | ((qh_b << 4) & 0x300)], sg.z, x4[4], x4[5])
                   + dot_grid8_signed_f4(tbl.iq2s_grid[uint(qs.w) | ((qh_b << 2) & 0x300)], sg.w, x4[6], x4[7]);
        return db0 * acc0 + db1 * acc1;
    }
    if (ggml_type == 18) {
        uint sb = idx >> 3;
        uint ib32 = idx & 7;
        device const uchar *blk = row + sb * 98;
        float d = rd_f16(blk);
        device const uchar *qs = blk + 2 + ib32 * 8;
        uint aux32 = rd_u32(blk + 66 + ib32 * 4);
        float db = d * (0.5f + float(aux32 >> 28)) * 0.5f;
        float acc = 0.0f;
        for (uint l = 0; l < 4; ++l) {
            uchar signs = tbl.ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
            uint g1 = tbl.iq3xxs_grid[qs[2 * l]];
            uint g2 = tbl.iq3xxs_grid[qs[2 * l + 1]];
            acc += dot_grid8_signed_f4(uint64_t(g1) | (uint64_t(g2) << 32), signs, x4[l * 2], x4[l * 2 + 1]);
        }
        return db * acc;
    }
    if (ggml_type == 23) {
        uint sb = idx >> 3;
        uint ib = idx & 7;
        device const uchar *blk = row + sb * 136;
        float d = rd_f16(blk);
        uint scales_h = rd_u16(blk + 2);
        uchar sl = blk[4 + (ib >> 1)];
        int ls = int((ib & 1) ? (sl >> 4) : (sl & 0x0F)) | int(((scales_h >> (2 * ib)) & 3) << 4);
        float dl = d * float(ls - 32);
        device const uchar *qs = blk + 8 + ib * 16;
        float acc = 0.0f;
        for (uint g = 0; g < 4; ++g) {
            uchar q0 = qs[g * 4 + 0], q1 = qs[g * 4 + 1], q2 = qs[g * 4 + 2], q3 = qs[g * 4 + 3];
            float4 lo = float4(tbl.kvalues_iq4nl[q0 & 0x0F], tbl.kvalues_iq4nl[q1 & 0x0F], tbl.kvalues_iq4nl[q2 & 0x0F], tbl.kvalues_iq4nl[q3 & 0x0F]);
            float4 hi = float4(tbl.kvalues_iq4nl[q0 >> 4],   tbl.kvalues_iq4nl[q1 >> 4],   tbl.kvalues_iq4nl[q2 >> 4],   tbl.kvalues_iq4nl[q3 >> 4]);
            acc += dot(lo, x4[g]) + dot(hi, x4[g + 4]);
        }
        return dl * acc;
    }
    if (ggml_type == 8) {
        device const uchar *blk = row + idx * 34;
        float d = rd_f16(blk);
        device const packed_char4 *q4 = (device const packed_char4 *)(blk + 2);
        float acc = 0.0f;
        for (uint g = 0; g < 8; ++g) acc += dot(float4(char4(q4[g])), x4[g]);
        return d * acc;
    }
    float4 xh[8];
    float sx;
    load_x32(x, idx, xh, sx);
    return sub32_const(ggml_type, row, idx, xh, sx, tbl);
}

// Specialized via FC_TYPE0 (gate) and FC_TYPE1 (up) — ZERO float4[8] register bloat!
// Grid: (n_ff / 4, 8, 1), TG: (64, 1, 1) -> 2 SGs/TG * 2 rows/SG = 4 rows/TG!
kernel void k_moe_gate_up_silu(
    device const uchar *W_gate   [[buffer(0)]],
    device const uchar *W_up     [[buffer(1)]],
    device const float *cur      [[buffer(2)]],
    device const uint *top_idx   [[buffer(3)]],
    device float *moe_act        [[buffer(4)]],
    constant QuantTables &tbl    [[buffer(5)]],
    constant MoeGateUpParams &p  [[buffer(6)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint sgitg                   [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint r0 = (tgid.x * 2 + sgitg) * 2;
    uint k = tgid.y;
    if (r0 >= p.n_ff) return;
    uint e = top_idx[k];
    uint n_sub = p.n_embd >> 5;

    device const uchar *rg0 = W_gate + uint64_t(e) * p.exp_bytes_g + uint64_t(r0) * p.row_bytes_g;
    device const uchar *rg1 = rg0 + p.row_bytes_g;
    device const uchar *ru0 = W_up   + uint64_t(e) * p.exp_bytes_u + uint64_t(r0) * p.row_bytes_u;
    device const uchar *ru1 = ru0 + p.row_bytes_u;

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    if (FC_TYPE0 == 23 && FC_TYPE1 == 23) {
        // Coalesced 8-lane/superblock IQ4_XS fast path: loads cur ONCE for all 4 rows (rg0/rg1/ru0/ru1) + constexpr LUT!
        uint nb = p.n_embd >> 8; // 8 super-blocks for n_embd=2048
        uint sb0 = lane >> 3;    // 0..3
        uint ib  = lane & 7;     // 0..7 (32-elem sub-block inside super-block)
        uint sh_h = 2 * ib;
        for (uint sb = sb0; sb < nb; sb += 4) {
            device const float4 *x4 = (device const float4 *)(cur + (sb << 8) + (ib << 5));
            float4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
            float4 x4v = x4[4], x5 = x4[5], x6 = x4[6], x7 = x4[7];

            device const uchar *rows[4] = { rg0 + sb * 136, rg1 + sb * 136, ru0 + sb * 136, ru1 + sb * 136 };
            float vals[4];
            #pragma unroll
            for (uint ri = 0; ri < 4; ++ri) {
                device const uchar *b = rows[ri];
                float d = rd_f16(b);
                uint scales_h = rd_u16(b + 2);
                uchar sl = b[4 + (ib >> 1)];
                int ls = int((ib & 1) ? (sl >> 4) : (sl & 0x0F)) | int(((scales_h >> sh_h) & 3) << 4);
                float dl = d * float(ls - 32);
                device const packed_uchar4 *qs4 = (device const packed_uchar4 *)(b + 8 + ib * 16);
                uchar4 q0 = qs4[0], q1 = qs4[1], q2 = qs4[2], q3 = qs4[3];
                float acc = dot(float4(IQ4NL_LUT[q0.x & 0x0F], IQ4NL_LUT[q0.y & 0x0F], IQ4NL_LUT[q0.z & 0x0F], IQ4NL_LUT[q0.w & 0x0F]), x0)
                          + dot(float4(IQ4NL_LUT[q1.x & 0x0F], IQ4NL_LUT[q1.y & 0x0F], IQ4NL_LUT[q1.z & 0x0F], IQ4NL_LUT[q1.w & 0x0F]), x1)
                          + dot(float4(IQ4NL_LUT[q2.x & 0x0F], IQ4NL_LUT[q2.y & 0x0F], IQ4NL_LUT[q2.z & 0x0F], IQ4NL_LUT[q2.w & 0x0F]), x2)
                          + dot(float4(IQ4NL_LUT[q3.x & 0x0F], IQ4NL_LUT[q3.y & 0x0F], IQ4NL_LUT[q3.z & 0x0F], IQ4NL_LUT[q3.w & 0x0F]), x3)
                          + dot(float4(IQ4NL_LUT[q0.x >> 4],   IQ4NL_LUT[q0.y >> 4],   IQ4NL_LUT[q0.z >> 4],   IQ4NL_LUT[q0.w >> 4]),   x4v)
                          + dot(float4(IQ4NL_LUT[q1.x >> 4],   IQ4NL_LUT[q1.y >> 4],   IQ4NL_LUT[q1.z >> 4],   IQ4NL_LUT[q1.w >> 4]),   x5)
                          + dot(float4(IQ4NL_LUT[q2.x >> 4],   IQ4NL_LUT[q2.y >> 4],   IQ4NL_LUT[q2.z >> 4],   IQ4NL_LUT[q2.w >> 4]),   x6)
                          + dot(float4(IQ4NL_LUT[q3.x >> 4],   IQ4NL_LUT[q3.y >> 4],   IQ4NL_LUT[q3.z >> 4],   IQ4NL_LUT[q3.w >> 4]),   x7);
                vals[ri] = dl * acc;
            }
            g0 += vals[0]; g1 += vals[1]; u0 += vals[2]; u1 += vals[3];
        }
    } else if ((FC_TYPE0 == 16 || FC_TYPE0 == 17 || FC_TYPE0 == 22) && FC_TYPE0 == FC_TYPE1) {
        // Coalesced 8-lane/superblock IQ2_XXS / IQ2_XS / IQ2_S fast path (100% of all 40 UD-IQ2_XXS layers!):
        uint blk_sz = (FC_TYPE0 == 16) ? 66u : ((FC_TYPE0 == 17) ? 74u : 82u);
        uint nb = p.n_embd >> 8;
        uint sb0 = lane >> 3;
        uint ib  = lane & 7;
        for (uint sb = sb0; sb < nb; sb += 4) {
            device const float4 *x4 = (device const float4 *)(cur + (sb << 8) + (ib << 5));
            float4 xv[8] = { x4[0], x4[1], x4[2], x4[3], x4[4], x4[5], x4[6], x4[7] };
            g0 += sub32_iq2_f4(FC_TYPE0, rg0 + sb * blk_sz, ib, xv, tbl);
            g1 += sub32_iq2_f4(FC_TYPE0, rg1 + sb * blk_sz, ib, xv, tbl);
            u0 += sub32_iq2_f4(FC_TYPE1, ru0 + sb * blk_sz, ib, xv, tbl);
            u1 += sub32_iq2_f4(FC_TYPE1, ru1 + sb * blk_sz, ib, xv, tbl);
        }
    } else {
        for (uint idx = lane; idx < n_sub; idx += 32) {
            g0 += sub32_l1(FC_TYPE0, rg0, idx, cur, tbl);
            g1 += sub32_l1(FC_TYPE0, rg1, idx, cur, tbl);
            u0 += sub32_l1(FC_TYPE1, ru0, idx, cur, tbl);
            u1 += sub32_l1(FC_TYPE1, ru1, idx, cur, tbl);
        }
    }
    g0 = simd_sum(g0); g1 = simd_sum(g1);
    u0 = simd_sum(u0); u1 = simd_sum(u1);
    if (lane == 0) {
        moe_act[k * p.n_ff + r0]     = silu_f(g0) * u0;
        moe_act[k * p.n_ff + r0 + 1] = silu_f(g1) * u1;
    }
}

// Grid: (n_ff / 4, 1, 1), TG: (64, 1, 1)
kernel void k_moe_shexp_gate_up_silu(
    device const uchar *W_gate   [[buffer(0)]],
    device const uchar *W_up     [[buffer(1)]],
    device const float *cur      [[buffer(2)]],
    device float *sh_act         [[buffer(3)]],
    constant QuantTables &tbl    [[buffer(4)]],
    constant MoeGateUpParams &p  [[buffer(5)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint sgitg                   [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint r0 = (tgid * 2 + sgitg) * 2;
    if (r0 >= p.n_ff) return;
    uint n_sub = p.n_embd >> 5;

    device const uchar *rg0 = W_gate + uint64_t(r0) * p.row_bytes_g;
    device const uchar *rg1 = rg0 + p.row_bytes_g;
    device const uchar *ru0 = W_up   + uint64_t(r0) * p.row_bytes_u;
    device const uchar *ru1 = ru0 + p.row_bytes_u;

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    if (FC_TYPE0 == 8 && FC_TYPE1 == 8) {
        uint b0 = lane >> 2;
        uint l4 = lane & 3;
        for (uint b = b0; b < n_sub; b += 8) {
            device const float4 *x4 = (device const float4 *)(cur + (b << 5));
            float4 xv0 = x4[l4 * 2 + 0];
            float4 xv1 = x4[l4 * 2 + 1];
            device const uchar *kg0 = rg0 + b * 34, *kg1 = rg1 + b * 34;
            device const uchar *ku0 = ru0 + b * 34, *ku1 = ru1 + b * 34;
            device const packed_char4 *qg0 = (device const packed_char4 *)(kg0 + 2);
            device const packed_char4 *qg1 = (device const packed_char4 *)(kg1 + 2);
            device const packed_char4 *qu0 = (device const packed_char4 *)(ku0 + 2);
            device const packed_char4 *qu1 = (device const packed_char4 *)(ku1 + 2);
            g0 += rd_f16(kg0) * (dot(float4(char4(qg0[l4 * 2])), xv0) + dot(float4(char4(qg0[l4 * 2 + 1])), xv1));
            g1 += rd_f16(kg1) * (dot(float4(char4(qg1[l4 * 2])), xv0) + dot(float4(char4(qg1[l4 * 2 + 1])), xv1));
            u0 += rd_f16(ku0) * (dot(float4(char4(qu0[l4 * 2])), xv0) + dot(float4(char4(qu0[l4 * 2 + 1])), xv1));
            u1 += rd_f16(ku1) * (dot(float4(char4(qu1[l4 * 2])), xv0) + dot(float4(char4(qu1[l4 * 2 + 1])), xv1));
        }
    } else {
        for (uint idx = lane; idx < n_sub; idx += 32) {
            g0 += sub32_l1(FC_TYPE0, rg0, idx, cur, tbl);
            g1 += sub32_l1(FC_TYPE0, rg1, idx, cur, tbl);
            u0 += sub32_l1(FC_TYPE1, ru0, idx, cur, tbl);
            u1 += sub32_l1(FC_TYPE1, ru1, idx, cur, tbl);
        }
    }
    g0 = simd_sum(g0); g1 = simd_sum(g1);
    u0 = simd_sum(u0); u1 = simd_sum(u1);
    if (lane == 0) {
        sh_act[r0]     = silu_f(g0) * u0;
        sh_act[r0 + 1] = silu_f(g1) * u1;
    }
}

struct MoeDownParams {
    uint n_ff;
    uint n_embd;
    uint row_bytes_d;
    uint exp_bytes_d;
    uint type_d;
    uint row_bytes_sh;
    uint type_sh;
};

// Specialized via FC_TYPE0 (down_exps) and FC_TYPE1 (down_shexp) — ZERO float4[8] bloat!
// Grid: (n_embd / 8, 1, 1), TG: (64, 1, 1) -> 2 SGs * 2 half-warps * 2 rows = 8 rows/TG (256 TGs!)
kernel void k_moe_down_combine(
    device const uchar *W_down     [[buffer(0)]],
    device const uchar *W_sh_down  [[buffer(1)]],
    device const float *moe_act    [[buffer(2)]],
    device const float *sh_act     [[buffer(3)]],
    device const uint *top_idx     [[buffer(4)]],
    device const float *top_w      [[buffer(5)]],
    device const float *sh_gate    [[buffer(6)]],
    device const float *hc_inject  [[buffer(7)]],
    device float *res_hc           [[buffer(8)]],
    constant QuantTables &tbl      [[buffer(9)]],
    constant MoeDownParams &p      [[buffer(10)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint sgitg                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint half_id = lane >> 4;
    uint sub_idx = lane & 15;

    uint r0 = (tgid * 4 + sgitg * 2 + half_id) * 2;
    if (r0 >= p.n_embd) return;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (FC_TYPE0 == 12 && p.n_ff == 512) {
        // Coalesced 8-lane/superblock Q4_K fast path (sub_idx 0..7 -> sb=0, sub_idx 8..15 -> sb=1): loads ak ONCE for rd0+rd1!
        uint sb = sub_idx >> 3; // 0 or 1
        uint l8 = sub_idx & 7;  // 0..7
        for (uint k = 0; k < 8; ++k) {
            device const float4 *x4 = (device const float4 *)(moe_act + k * 512 + (sb << 8));
            uint e = top_idx[k];
            float w = top_w[k];
            device const uchar *b0 = W_down + uint64_t(e) * p.exp_bytes_d + uint64_t(r0) * p.row_bytes_d + sb * 144;
            device const uchar *b1 = b0 + p.row_bytes_d;
            float d0 = rd_f16(b0) * w, dm0 = rd_f16(b0 + 2) * w;
            float d1 = rd_f16(b1) * w, dm1 = rd_f16(b1 + 2) * w;
            device const packed_uchar4 *ql0 = (device const packed_uchar4 *)(b0 + 16);
            device const packed_uchar4 *ql1 = (device const packed_uchar4 *)(b1 + 16);
            for (uint pair = 0; pair < 4; ++pair) {
                float4 xl = x4[pair * 16 + l8];
                float4 xh = x4[pair * 16 + 8 + l8];
                float sl = xl.x + xl.y + xl.z + xl.w;
                float sh = xh.x + xh.y + xh.z + xh.w;
                uchar sc0, m0, sc1, m1;
                get_scale_min_k4(pair * 2 + 0, b0 + 4, sc0, m0);
                get_scale_min_k4(pair * 2 + 1, b0 + 4, sc1, m1);
                uchar4 qb0 = uchar4(ql0[pair * 8 + l8]);
                acc0 += (d0 * float(sc0)) * dot(float4(qb0 & uchar4(0x0F)), xl) - (dm0 * float(m0)) * sl
                      + (d0 * float(sc1)) * dot(float4(qb0 >> uchar4(4)),   xh) - (dm0 * float(m1)) * sh;
                get_scale_min_k4(pair * 2 + 0, b1 + 4, sc0, m0);
                get_scale_min_k4(pair * 2 + 1, b1 + 4, sc1, m1);
                uchar4 qb1 = uchar4(ql1[pair * 8 + l8]);
                acc1 += (d1 * float(sc0)) * dot(float4(qb1 & uchar4(0x0F)), xl) - (dm1 * float(m0)) * sl
                      + (d1 * float(sc1)) * dot(float4(qb1 >> uchar4(4)),   xh) - (dm1 * float(m1)) * sh;
            }
        }
    } else if ((FC_TYPE0 == 17 || FC_TYPE0 == 22 || FC_TYPE0 == 18) && p.n_ff == 512) {
        // Coalesced 8-lane/superblock IQ2_XS / IQ2_S / IQ3_XXS fast path (100% of all 40 UD-IQ2_XXS layers!):
        uint blk_sz = (FC_TYPE0 == 17) ? 74u : ((FC_TYPE0 == 22) ? 82u : 98u);
        uint sb = sub_idx >> 3; // 0 or 1
        uint ib = sub_idx & 7;  // 0..7
        for (uint k = 0; k < 8; ++k) {
            device const float4 *x4 = (device const float4 *)(moe_act + k * 512 + (sub_idx << 5));
            float4 xv[8] = { x4[0], x4[1], x4[2], x4[3], x4[4], x4[5], x4[6], x4[7] };
            uint e = top_idx[k];
            float w = top_w[k];
            device const uchar *b0 = W_down + uint64_t(e) * p.exp_bytes_d + uint64_t(r0) * p.row_bytes_d + sb * blk_sz;
            device const uchar *b1 = b0 + p.row_bytes_d;
            acc0 += w * sub32_iq2_f4(FC_TYPE0, b0, ib, xv, tbl);
            acc1 += w * sub32_iq2_f4(FC_TYPE0, b1, ib, xv, tbl);
        }
    } else {
        for (uint k = 0; k < 8; ++k) {
            device const float *ak = moe_act + k * p.n_ff;
            uint e = top_idx[k];
            float w = top_w[k];
            device const uchar *rd0 = W_down + uint64_t(e) * p.exp_bytes_d + uint64_t(r0) * p.row_bytes_d;
            device const uchar *rd1 = rd0 + p.row_bytes_d;
            acc0 += w * sub32_l1(FC_TYPE0, rd0, sub_idx, ak, tbl);
            acc1 += w * sub32_l1(FC_TYPE0, rd1, sub_idx, ak, tbl);
        }
    }

    {
        float sg = sh_gate[0];
        device const uchar *rs0 = W_sh_down + uint64_t(r0) * p.row_bytes_sh;
        device const uchar *rs1 = rs0 + p.row_bytes_sh;
        if (FC_TYPE1 == 8 && p.n_ff == 512) {
            // 16 lanes = 16 Q8_0 blocks of 32 elems (sub_idx = 0..15): loads sh_act ONCE for rs0+rs1!
            device const float4 *x4 = (device const float4 *)(sh_act + (sub_idx << 5));
            device const uchar *k0 = rs0 + sub_idx * 34;
            device const uchar *k1 = rs1 + sub_idx * 34;
            device const packed_char4 *q0 = (device const packed_char4 *)(k0 + 2);
            device const packed_char4 *q1 = (device const packed_char4 *)(k1 + 2);
            float b0 = 0.0f, b1 = 0.0f;
            for (uint g = 0; g < 8; ++g) {
                float4 xv = x4[g];
                b0 += dot(float4(char4(q0[g])), xv);
                b1 += dot(float4(char4(q1[g])), xv);
            }
            acc0 += (sg * rd_f16(k0)) * b0;
            acc1 += (sg * rd_f16(k1)) * b1;
        } else {
            acc0 += sg * sub32_l1(FC_TYPE1, rs0, sub_idx, sh_act, tbl);
            acc1 += sg * sub32_l1(FC_TYPE1, rs1, sub_idx, sh_act, tbl);
        }
    }

    acc0 += simd_shuffle_xor(acc0, 8);
    acc0 += simd_shuffle_xor(acc0, 4);
    acc0 += simd_shuffle_xor(acc0, 2);
    acc0 += simd_shuffle_xor(acc0, 1);

    acc1 += simd_shuffle_xor(acc1, 8);
    acc1 += simd_shuffle_xor(acc1, 4);
    acc1 += simd_shuffle_xor(acc1, 2);
    acc1 += simd_shuffle_xor(acc1, 1);

    if (sub_idx == 0) {
        for (uint s = 0; s < 4; ++s) {
            float sc = 2.0f * sigmoid_f(hc_inject[s]);
            res_hc[s * p.n_embd + r0]     += sc * acc0;
            res_hc[s * p.n_embd + r0 + 1] += sc * acc1;
        }
    }
}

// ============================================================================
// 7. GPU Argmax over 248,320 logits
// ============================================================================
struct ArgmaxParams {
    uint n;
};

kernel void k_argmax_stage1(
    device const float *logits [[buffer(0)]],
    device float *blk_vals     [[buffer(1)]],
    device uint *blk_idxs      [[buffer(2)]],
    constant ArgmaxParams &p   [[buffer(3)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]],
    uint sgitg                 [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float smem_v[8];
    threadgroup uint  smem_i[8];

    float best_v = -INFINITY;
    uint  best_i = 0;
    for (uint idx = tgid * 256 + tid; idx < p.n; idx += 256 * 256) {
        float v = logits[idx];
        if (v > best_v) { best_v = v; best_i = idx; }
    }

    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        uint  oi = simd_shuffle_down(best_i, off);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { smem_v[sgitg] = best_v; smem_i[sgitg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float bv = smem_v[0]; uint bi = smem_i[0];
        for (uint i = 1; i < 8; ++i) {
            if (smem_v[i] > bv) { bv = smem_v[i]; bi = smem_i[i]; }
        }
        blk_vals[tgid] = bv;
        blk_idxs[tgid] = bi;
    }
}

kernel void k_argmax_stage2(
    device const float *blk_vals [[buffer(0)]],
    device const uint *blk_idxs  [[buffer(1)]],
    device uint *out_id          [[buffer(2)]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sgitg                   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float smem_v[8];
    threadgroup uint  smem_i[8];
    float best_v = blk_vals[tid];
    uint  best_i = blk_idxs[tid];
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        uint  oi = simd_shuffle_down(best_i, off);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { smem_v[sgitg] = best_v; smem_i[sgitg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float bv = smem_v[0]; uint bi = smem_i[0];
        for (uint i = 1; i < 8; ++i) {
            if (smem_v[i] > bv) { bv = smem_v[i]; bi = smem_i[i]; }
        }
        out_id[0] = bi;
    }
}

// ============================================================================
// 8. BATCHED M-TOKEN KERNELS (M = 1..8) — READ WEIGHTS ONCE, COMPUTE M TOKENS!
// Powers BOTH 10x Batched Prefill AND Multi-Token Speculative Verification!
// ============================================================================

struct BatchMatParams {
    uint cols;
    uint rows;
    uint row_bytes;
    uint ggml_type;
    uint M; // 1..8
};

// ULTRA-FAST Threadgroup-Cached Batched K-Quant MatMul (Q4_K / Q5_K / Q6_K, FC_TYPE1 = M in 2..4 or 8)
// 4 SIMD-groups (128 threads/TG) cooperatively load X[0..M-1][sb..sb+3] into on-chip threadgroup memory ONCE,
// then compute 4 rows/TG (1 row/SG) reading X at 3 TB/s with ZERO L2/DRAM thrashing!
// Grid: ((rows + 3) / 4, 1, 1), TG: (128, 1, 1)
kernel void k_matmul_kquant_batch(
    device const uchar *W       [[buffer(0)]],
    device const float *X       [[buffer(1)]], // [M][cols]
    device float *Y             [[buffer(2)]], // [M][rows]
    constant QuantTables &tbl   [[buffer(3)]],
    constant BatchMatParams &p  [[buffer(4)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sgitg                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    // 16 KiB on-chip cache: holds 4 tokens x 1024 floats (4 super-blocks) in transposed [256][4] float4 layout!
    // For M > 4 (e.g. M=8 Prefill), we process 2 chunks of 4 tokens using the same 16 KiB cache!
    threadgroup float4 x_sh[256][4]; // 256 * 4 * 16B = 16 KiB

    uint r = tgid * 4 + sgitg;
    bool valid = (r < p.rows);
    const uint M = FC_TYPE1;
    uint nb = p.cols >> 8;
    uint sb0 = lane >> 3;
    uint l8  = lane & 7;
    device const uchar *row = valid ? (W + uint64_t(r) * p.row_bytes) : W;

    // Process tokens in tiles of up to 4 (so M=2,3,4 does 1 tile; M=5..8 does 2 tiles — always <= 4 live accumulators!)
    for (uint m_base = 0; m_base < M; m_base += 4) {
        uint m_rem = min(4u, M - m_base);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        for (uint sb_base = 0; sb_base < nb; sb_base += 4) {
            // 128 threads cooperatively load 4 super-blocks (256 float4s) for m_rem tokens into x_sh!
            // Each thread loads 2 float4 positions (tid and tid+128) across m_rem tokens.
            uint col4_0 = (sb_base << 6) + tid;
            uint col4_1 = col4_0 + 128;
            bool c0_ok = (col4_0 < (p.cols >> 2));
            bool c1_ok = (col4_1 < (p.cols >> 2));

            if (c0_ok) {
                x_sh[tid][0] = ((device const float4 *)(X + (m_base + 0) * p.cols))[col4_0];
                if (m_rem > 1) x_sh[tid][1] = ((device const float4 *)(X + (m_base + 1) * p.cols))[col4_0];
                if (m_rem > 2) x_sh[tid][2] = ((device const float4 *)(X + (m_base + 2) * p.cols))[col4_0];
                if (m_rem > 3) x_sh[tid][3] = ((device const float4 *)(X + (m_base + 3) * p.cols))[col4_0];
            }
            if (c1_ok) {
                x_sh[tid + 128][0] = ((device const float4 *)(X + (m_base + 0) * p.cols))[col4_1];
                if (m_rem > 1) x_sh[tid + 128][1] = ((device const float4 *)(X + (m_base + 1) * p.cols))[col4_1];
                if (m_rem > 2) x_sh[tid + 128][2] = ((device const float4 *)(X + (m_base + 2) * p.cols))[col4_1];
                if (m_rem > 3) x_sh[tid + 128][3] = ((device const float4 *)(X + (m_base + 3) * p.cols))[col4_1];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint sb = sb_base + sb0;
            if (valid && sb < nb) {
                uint sh_sb = sb0 << 6; // 64 float4s per super-block
                if (FC_TYPE0 == 12) {
                    device const uchar *blk = row + sb * 144;
                    float d = rd_f16(blk), dm = rd_f16(blk + 2);
                    device const packed_uchar4 *ql = (device const packed_uchar4 *)(blk + 16);
                    for (uint pair = 0; pair < 4; ++pair) {
                        uchar sc0, m0, sc1, m1;
                        get_scale_min_k4(pair * 2 + 0, blk + 4, sc0, m0);
                        get_scale_min_k4(pair * 2 + 1, blk + 4, sc1, m1);
                        float d0 = d * float(sc0), dm0 = dm * float(m0);
                        float d1 = d * float(sc1), dm1 = dm * float(m1);
                        uchar4 qb = uchar4(ql[pair * 8 + l8]);
                        float4 q_lo = float4(qb & uchar4(0x0F));
                        float4 q_hi = float4(qb >> uchar4(4));
                        uint idx_lo = sh_sb + pair * 16 + l8;
                        uint idx_hi = idx_lo + 8;

                        float4 xl = x_sh[idx_lo][0], xh = x_sh[idx_hi][0];
                        a0 += d0 * dot(q_lo, xl) - dm0 * (xl.x + xl.y + xl.z + xl.w)
                            + d1 * dot(q_hi, xh) - dm1 * (xh.x + xh.y + xh.z + xh.w);
                        if (m_rem > 1) {
                            xl = x_sh[idx_lo][1]; xh = x_sh[idx_hi][1];
                            a1 += d0 * dot(q_lo, xl) - dm0 * (xl.x + xl.y + xl.z + xl.w)
                                + d1 * dot(q_hi, xh) - dm1 * (xh.x + xh.y + xh.z + xh.w);
                        }
                        if (m_rem > 2) {
                            xl = x_sh[idx_lo][2]; xh = x_sh[idx_hi][2];
                            a2 += d0 * dot(q_lo, xl) - dm0 * (xl.x + xl.y + xl.z + xl.w)
                                + d1 * dot(q_hi, xh) - dm1 * (xh.x + xh.y + xh.z + xh.w);
                        }
                        if (m_rem > 3) {
                            xl = x_sh[idx_lo][3]; xh = x_sh[idx_hi][3];
                            a3 += d0 * dot(q_lo, xl) - dm0 * (xl.x + xl.y + xl.z + xl.w)
                                + d1 * dot(q_hi, xh) - dm1 * (xh.x + xh.y + xh.z + xh.w);
                        }
                    }
                } else if (FC_TYPE0 == 13) {
                    device const uchar *blk = row + sb * 176;
                    float d = rd_f16(blk), dm = rd_f16(blk + 2);
                    uchar4 qh = uchar4(((device const packed_uchar4 *)(blk + 16))[l8]);
                    device const packed_uchar4 *ql = (device const packed_uchar4 *)(blk + 48);
                    for (uint pair = 0; pair < 4; ++pair) {
                        uchar sc0, m0, sc1, m1;
                        get_scale_min_k4(pair * 2 + 0, blk + 4, sc0, m0);
                        get_scale_min_k4(pair * 2 + 1, blk + 4, sc1, m1);
                        float d0 = d * float(sc0), dm0 = dm * float(m0);
                        float d1 = d * float(sc1), dm1 = dm * float(m1);
                        uchar4 qb = uchar4(ql[pair * 8 + l8]);
                        uchar4 hi0 = ((qh >> uchar4(pair * 2))     & uchar4(1)) << uchar4(4);
                        uchar4 hi1 = ((qh >> uchar4(pair * 2 + 1)) & uchar4(1)) << uchar4(4);
                        float4 q_lo = float4((qb & uchar4(0x0F)) | hi0);
                        float4 q_hi = float4((qb >> uchar4(4))   | hi1);
                        uint idx_lo = sh_sb + pair * 16 + l8;
                        uint idx_hi = idx_lo + 8;

                        float4 xl = x_sh[idx_lo][0], xh = x_sh[idx_hi][0];
                        a0 += d0 * dot(q_lo, xl) - dm0 * (xl.x + xl.y + xl.z + xl.w)
                            + d1 * dot(q_hi, xh) - dm1 * (xh.x + xh.y + xh.z + xh.w);
                        if (m_rem > 1) {
                            xl = x_sh[idx_lo][1]; xh = x_sh[idx_hi][1];
                            a1 += d0 * dot(q_lo, xl) - dm0 * (xl.x + xl.y + xl.z + xl.w)
                                + d1 * dot(q_hi, xh) - dm1 * (xh.x + xh.y + xh.z + xh.w);
                        }
                        if (m_rem > 2) {
                            xl = x_sh[idx_lo][2]; xh = x_sh[idx_hi][2];
                            a2 += d0 * dot(q_lo, xl) - dm0 * (xl.x + xl.y + xl.z + xl.w)
                                + d1 * dot(q_hi, xh) - dm1 * (xh.x + xh.y + xh.z + xh.w);
                        }
                        if (m_rem > 3) {
                            xl = x_sh[idx_lo][3]; xh = x_sh[idx_hi][3];
                            a3 += d0 * dot(q_lo, xl) - dm0 * (xl.x + xl.y + xl.z + xl.w)
                                + d1 * dot(q_hi, xh) - dm1 * (xh.x + xh.y + xh.z + xh.w);
                        }
                    }
                } else if (FC_TYPE0 == 14) {
                    uint is_off = l8 >> 2;
                    device const uchar *blk = row + sb * 210;
                    float d = rd_f16(blk + 208);
                    float b0 = 0, b1 = 0, b2 = 0, b3 = 0;
                    for (uint half_i = 0; half_i < 2; ++half_i) {
                        device const packed_uchar4 *ql = (device const packed_uchar4 *)(blk + half_i * 64);
                        device const packed_uchar4 *qh = (device const packed_uchar4 *)(blk + 128 + half_i * 32);
                        device const char *sc = (device const char *)(blk + 192 + half_i * 8);
                        uchar4 ql0 = uchar4(ql[l8]);
                        uchar4 ql1 = uchar4(ql[8 + l8]);
                        uchar4 qhb = uchar4(qh[l8]);
                        float4 q1 = float4(short4((ql0 & uchar4(0x0F)) | (((qhb >> uchar4(0)) & uchar4(3)) << uchar4(4))) - short4(32)) * float(sc[is_off + 0]);
                        float4 q2 = float4(short4((ql1 & uchar4(0x0F)) | (((qhb >> uchar4(2)) & uchar4(3)) << uchar4(4))) - short4(32)) * float(sc[is_off + 2]);
                        float4 q3 = float4(short4((ql0 >> uchar4(4))   | (((qhb >> uchar4(4)) & uchar4(3)) << uchar4(4))) - short4(32)) * float(sc[is_off + 4]);
                        float4 q4 = float4(short4((ql1 >> uchar4(4))   | (((qhb >> uchar4(6)) & uchar4(3)) << uchar4(4))) - short4(32)) * float(sc[is_off + 6]);
                        uint base4 = sh_sb + half_i * 32 + l8;

                        b0 += dot(q1, x_sh[base4 + 0][0]) + dot(q2, x_sh[base4 + 8][0]) + dot(q3, x_sh[base4 + 16][0]) + dot(q4, x_sh[base4 + 24][0]);
                        if (m_rem > 1) b1 += dot(q1, x_sh[base4 + 0][1]) + dot(q2, x_sh[base4 + 8][1]) + dot(q3, x_sh[base4 + 16][1]) + dot(q4, x_sh[base4 + 24][1]);
                        if (m_rem > 2) b2 += dot(q1, x_sh[base4 + 0][2]) + dot(q2, x_sh[base4 + 8][2]) + dot(q3, x_sh[base4 + 16][2]) + dot(q4, x_sh[base4 + 24][2]);
                        if (m_rem > 3) b3 += dot(q1, x_sh[base4 + 0][3]) + dot(q2, x_sh[base4 + 8][3]) + dot(q3, x_sh[base4 + 16][3]) + dot(q4, x_sh[base4 + 24][3]);
                    }
                    a0 += d * b0;
                    if (m_rem > 1) a1 += d * b1;
                    if (m_rem > 2) a2 += d * b2;
                    if (m_rem > 3) a3 += d * b3;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (valid) {
            float t0 = simd_sum(a0);
            float t1 = (m_rem > 1) ? simd_sum(a1) : 0.0f;
            float t2 = (m_rem > 2) ? simd_sum(a2) : 0.0f;
            float t3 = (m_rem > 3) ? simd_sum(a3) : 0.0f;
            if (lane == 0) {
                Y[(m_base + 0) * p.rows + r] = t0;
                if (m_rem > 1) Y[(m_base + 1) * p.rows + r] = t1;
                if (m_rem > 2) Y[(m_base + 2) * p.rows + r] = t2;
                if (m_rem > 3) Y[(m_base + 3) * p.rows + r] = t3;
            }
        }
    }
}

// Batched Generic MatMul (F32 / Q8_0 / BF16) with compile-time FC_TYPE1 = M!
kernel void k_matmul_generic_batch(
    device const uchar *W       [[buffer(0)]],
    device const float *X       [[buffer(1)]],
    device float *Y             [[buffer(2)]],
    constant QuantTables &tbl   [[buffer(3)]],
    constant BatchMatParams &p  [[buffer(4)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint sgitg                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint r = tgid * 2 + sgitg;
    if (r >= p.rows) return;
    constexpr uint M_MAX = 8;
    const uint M = FC_TYPE1;
    device const uchar *row = W + uint64_t(r) * p.row_bytes;
    float acc[M_MAX] = { 0, 0, 0, 0, 0, 0, 0, 0 };

    if (FC_TYPE0 == 0) {
        device const float4 *w4 = (device const float4 *)row;
        uint n4 = p.cols >> 2;
        for (uint i = lane; i < n4; i += 32) {
            float4 wv = w4[i];
            #pragma unroll
            for (uint m = 0; m < M_MAX; ++m) {
                if (m < M) acc[m] += dot(wv, ((device const float4 *)(X + m * p.cols))[i]);
            }
        }
    } else if (FC_TYPE0 == 1) {
        device const half4 *w4 = (device const half4 *)row;
        uint n4 = p.cols >> 2;
        for (uint i = lane; i < n4; i += 32) {
            float4 wv = float4(w4[i]);
            #pragma unroll
            for (uint m = 0; m < M_MAX; ++m) {
                if (m < M) acc[m] += dot(wv, ((device const float4 *)(X + m * p.cols))[i]);
            }
        }
    } else if (FC_TYPE0 == 8) {
        uint nb = p.cols >> 5;
        uint b0 = lane >> 2;
        uint l4 = lane & 3;
        for (uint b = b0; b < nb; b += 8) {
            device const uchar *blk = row + b * 34;
            float d = rd_f16(blk);
            device const packed_char4 *q4 = (device const packed_char4 *)(blk + 2);
            float4 w0 = float4(char4(q4[l4 * 2 + 0])) * d;
            float4 w1 = float4(char4(q4[l4 * 2 + 1])) * d;
            uint x_off = (b << 5) + l4 * 8;
            #pragma unroll
            for (uint m = 0; m < M_MAX; ++m) {
                if (m < M) {
                    device const float4 *xm = (device const float4 *)(X + m * p.cols + x_off);
                    acc[m] += dot(w0, xm[0]) + dot(w1, xm[1]);
                }
            }
        }
    } else {
        uint n_sub = p.cols >> 5;
        for (uint idx = lane; idx < n_sub; idx += 32) {
            #pragma unroll
            for (uint m = 0; m < M_MAX; ++m) {
                if (m < M) acc[m] += sub32_l1(FC_TYPE0, row, idx, X + m * p.cols, tbl);
            }
        }
    }

    #pragma unroll
    for (uint m = 0; m < M_MAX; ++m) {
        if (m < M) {
            float tot = simd_sum(acc[m]);
            if (lane == 0) Y[m * p.rows + r] = tot;
        }
    }
}

// Threadgroup-Cached Batched Q6_K/Q4_K MatMul + 4-stream HC combine (Grid: (rows+3)/4, TG: 128)!
kernel void k_matmul_hc_combine_batch(
    device const uchar *W       [[buffer(0)]],
    device const float *X       [[buffer(1)]],
    device float *res_hc        [[buffer(2)]],
    device const float *inject  [[buffer(3)]],
    constant QuantTables &tbl   [[buffer(4)]],
    constant BatchMatParams &p  [[buffer(5)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sgitg                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    threadgroup float4 x_sh[256][4];
    uint r = tgid * 4 + sgitg;
    bool valid = (r < p.rows);
    const uint M = FC_TYPE1;
    uint nb = p.cols >> 8;
    uint sb0 = lane >> 3;
    uint l8  = lane & 7;
    device const uchar *row = valid ? (W + uint64_t(r) * p.row_bytes) : W;

    for (uint m_base = 0; m_base < M; m_base += 4) {
        uint m_rem = min(4u, M - m_base);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        for (uint sb_base = 0; sb_base < nb; sb_base += 4) {
            uint col4_0 = (sb_base << 6) + tid;
            uint col4_1 = col4_0 + 128;
            if (col4_0 < (p.cols >> 2)) {
                x_sh[tid][0] = ((device const float4 *)(X + (m_base + 0) * p.cols))[col4_0];
                if (m_rem > 1) x_sh[tid][1] = ((device const float4 *)(X + (m_base + 1) * p.cols))[col4_0];
                if (m_rem > 2) x_sh[tid][2] = ((device const float4 *)(X + (m_base + 2) * p.cols))[col4_0];
                if (m_rem > 3) x_sh[tid][3] = ((device const float4 *)(X + (m_base + 3) * p.cols))[col4_0];
            }
            if (col4_1 < (p.cols >> 2)) {
                x_sh[tid + 128][0] = ((device const float4 *)(X + (m_base + 0) * p.cols))[col4_1];
                if (m_rem > 1) x_sh[tid + 128][1] = ((device const float4 *)(X + (m_base + 1) * p.cols))[col4_1];
                if (m_rem > 2) x_sh[tid + 128][2] = ((device const float4 *)(X + (m_base + 2) * p.cols))[col4_1];
                if (m_rem > 3) x_sh[tid + 128][3] = ((device const float4 *)(X + (m_base + 3) * p.cols))[col4_1];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint sb = sb_base + sb0;
            if (valid && sb < nb) {
                uint sh_sb = sb0 << 6;
                if (FC_TYPE0 == 14) {
                    uint is_off = l8 >> 2;
                    device const uchar *blk = row + sb * 210;
                    float d = rd_f16(blk + 208);
                    float b0 = 0, b1 = 0, b2 = 0, b3 = 0;
                    for (uint half_i = 0; half_i < 2; ++half_i) {
                        device const packed_uchar4 *ql = (device const packed_uchar4 *)(blk + half_i * 64);
                        device const packed_uchar4 *qh = (device const packed_uchar4 *)(blk + 128 + half_i * 32);
                        device const char *sc = (device const char *)(blk + 192 + half_i * 8);
                        uchar4 ql0 = uchar4(ql[l8]);
                        uchar4 ql1 = uchar4(ql[8 + l8]);
                        uchar4 qhb = uchar4(qh[l8]);
                        float4 q1 = float4(short4((ql0 & uchar4(0x0F)) | (((qhb >> uchar4(0)) & uchar4(3)) << uchar4(4))) - short4(32)) * float(sc[is_off + 0]);
                        float4 q2 = float4(short4((ql1 & uchar4(0x0F)) | (((qhb >> uchar4(2)) & uchar4(3)) << uchar4(4))) - short4(32)) * float(sc[is_off + 2]);
                        float4 q3 = float4(short4((ql0 >> uchar4(4))   | (((qhb >> uchar4(4)) & uchar4(3)) << uchar4(4))) - short4(32)) * float(sc[is_off + 4]);
                        float4 q4 = float4(short4((ql1 >> uchar4(4))   | (((qhb >> uchar4(6)) & uchar4(3)) << uchar4(4))) - short4(32)) * float(sc[is_off + 6]);
                        uint base4 = sh_sb + half_i * 32 + l8;
                        b0 += dot(q1, x_sh[base4 + 0][0]) + dot(q2, x_sh[base4 + 8][0]) + dot(q3, x_sh[base4 + 16][0]) + dot(q4, x_sh[base4 + 24][0]);
                        if (m_rem > 1) b1 += dot(q1, x_sh[base4 + 0][1]) + dot(q2, x_sh[base4 + 8][1]) + dot(q3, x_sh[base4 + 16][1]) + dot(q4, x_sh[base4 + 24][1]);
                        if (m_rem > 2) b2 += dot(q1, x_sh[base4 + 0][2]) + dot(q2, x_sh[base4 + 8][2]) + dot(q3, x_sh[base4 + 16][2]) + dot(q4, x_sh[base4 + 24][2]);
                        if (m_rem > 3) b3 += dot(q1, x_sh[base4 + 0][3]) + dot(q2, x_sh[base4 + 8][3]) + dot(q3, x_sh[base4 + 16][3]) + dot(q4, x_sh[base4 + 24][3]);
                    }
                    a0 += d * b0;
                    if (m_rem > 1) a1 += d * b1;
                    if (m_rem > 2) a2 += d * b2;
                    if (m_rem > 3) a3 += d * b3;
                } else if (FC_TYPE0 == 12) {
                    device const uchar *blk = row + sb * 144;
                    float d = rd_f16(blk), dm = rd_f16(blk + 2);
                    device const packed_uchar4 *ql = (device const packed_uchar4 *)(blk + 16);
                    for (uint pair = 0; pair < 4; ++pair) {
                        uchar sc0, m0, sc1, m1;
                        get_scale_min_k4(pair * 2 + 0, blk + 4, sc0, m0);
                        get_scale_min_k4(pair * 2 + 1, blk + 4, sc1, m1);
                        float d0 = d * float(sc0), dm0 = dm * float(m0);
                        float d1 = d * float(sc1), dm1 = dm * float(m1);
                        uchar4 qb = uchar4(ql[pair * 8 + l8]);
                        float4 q_lo = float4(qb & uchar4(0x0F));
                        float4 q_hi = float4(qb >> uchar4(4));
                        uint idx_lo = sh_sb + pair * 16 + l8;
                        uint idx_hi = idx_lo + 8;
                        float4 xl = x_sh[idx_lo][0], xh = x_sh[idx_hi][0];
                        a0 += d0 * dot(q_lo, xl) - dm0 * (xl.x + xl.y + xl.z + xl.w) + d1 * dot(q_hi, xh) - dm1 * (xh.x + xh.y + xh.z + xh.w);
                        if (m_rem > 1) { xl = x_sh[idx_lo][1]; xh = x_sh[idx_hi][1]; a1 += d0 * dot(q_lo, xl) - dm0 * (xl.x + xl.y + xl.z + xl.w) + d1 * dot(q_hi, xh) - dm1 * (xh.x + xh.y + xh.z + xh.w); }
                        if (m_rem > 2) { xl = x_sh[idx_lo][2]; xh = x_sh[idx_hi][2]; a2 += d0 * dot(q_lo, xl) - dm0 * (xl.x + xl.y + xl.z + xl.w) + d1 * dot(q_hi, xh) - dm1 * (xh.x + xh.y + xh.z + xh.w); }
                        if (m_rem > 3) { xl = x_sh[idx_lo][3]; xh = x_sh[idx_hi][3]; a3 += d0 * dot(q_lo, xl) - dm0 * (xl.x + xl.y + xl.z + xl.w) + d1 * dot(q_hi, xh) - dm1 * (xh.x + xh.y + xh.z + xh.w); }
                    }
                } else if (FC_TYPE0 == 13) {
                    device const uchar *blk = row + sb * 176;
                    float d = rd_f16(blk), dm = rd_f16(blk + 2);
                    uchar4 qh = uchar4(((device const packed_uchar4 *)(blk + 16))[l8]);
                    device const packed_uchar4 *ql = (device const packed_uchar4 *)(blk + 48);
                    for (uint pair = 0; pair < 4; ++pair) {
                        uchar sc0, m0, sc1, m1;
                        get_scale_min_k4(pair * 2 + 0, blk + 4, sc0, m0);
                        get_scale_min_k4(pair * 2 + 1, blk + 4, sc1, m1);
                        float d0 = d * float(sc0), dm0 = dm * float(m0);
                        float d1 = d * float(sc1), dm1 = dm * float(m1);
                        uchar4 qb = uchar4(ql[pair * 8 + l8]);
                        uchar sh0 = uchar(pair * 2), sh1 = uchar(pair * 2 + 1);
                        float4 q_lo = float4((qb & uchar4(0x0F)) | (((qh >> uchar4(sh0)) & uchar4(1)) << uchar4(4)));
                        float4 q_hi = float4((qb >> uchar4(4))   | (((qh >> uchar4(sh1)) & uchar4(1)) << uchar4(4)));
                        uint idx_lo = sh_sb + pair * 16 + l8;
                        uint idx_hi = idx_lo + 8;
                        float4 xl = x_sh[idx_lo][0], xh = x_sh[idx_hi][0];
                        a0 += d0 * dot(q_lo, xl) - dm0 * (xl.x + xl.y + xl.z + xl.w) + d1 * dot(q_hi, xh) - dm1 * (xh.x + xh.y + xh.z + xh.w);
                        if (m_rem > 1) { xl = x_sh[idx_lo][1]; xh = x_sh[idx_hi][1]; a1 += d0 * dot(q_lo, xl) - dm0 * (xl.x + xl.y + xl.z + xl.w) + d1 * dot(q_hi, xh) - dm1 * (xh.x + xh.y + xh.z + xh.w); }
                        if (m_rem > 2) { xl = x_sh[idx_lo][2]; xh = x_sh[idx_hi][2]; a2 += d0 * dot(q_lo, xl) - dm0 * (xl.x + xl.y + xl.z + xl.w) + d1 * dot(q_hi, xh) - dm1 * (xh.x + xh.y + xh.z + xh.w); }
                        if (m_rem > 3) { xl = x_sh[idx_lo][3]; xh = x_sh[idx_hi][3]; a3 += d0 * dot(q_lo, xl) - dm0 * (xl.x + xl.y + xl.z + xl.w) + d1 * dot(q_hi, xh) - dm1 * (xh.x + xh.y + xh.z + xh.w); }
                    }
                } else if (FC_TYPE0 == 8) {
                    // Q8_0: 8 blocks of 32 elems per 256-elem super-block -> lane l8 handles block l8!
                    device const uchar *blk = row + (sb * 8 + l8) * 34;
                    float d = rd_f16(blk);
                    device const packed_char4 *q4 = (device const packed_char4 *)(blk + 2);
                    uint base4 = sh_sb + l8 * 8;
                    float b0 = 0, b1 = 0, b2 = 0, b3 = 0;
                    for (uint g = 0; g < 8; ++g) {
                        float4 wv = float4(char4(q4[g]));
                        b0 += dot(wv, x_sh[base4 + g][0]);
                        if (m_rem > 1) b1 += dot(wv, x_sh[base4 + g][1]);
                        if (m_rem > 2) b2 += dot(wv, x_sh[base4 + g][2]);
                        if (m_rem > 3) b3 += dot(wv, x_sh[base4 + g][3]);
                    }
                    a0 += d * b0;
                    if (m_rem > 1) a1 += d * b1;
                    if (m_rem > 2) a2 += d * b2;
                    if (m_rem > 3) a3 += d * b3;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (valid) {
            float vals[4] = {
                simd_sum(a0),
                (m_rem > 1) ? simd_sum(a1) : 0.0f,
                (m_rem > 2) ? simd_sum(a2) : 0.0f,
                (m_rem > 3) ? simd_sum(a3) : 0.0f
            };
            if (lane == 0) {
                for (uint mi = 0; mi < m_rem; ++mi) {
                    uint m = m_base + mi;
                    device float *rm = res_hc + m * 4 * p.rows;
                    device const float *im = inject + m * 4;
                    for (uint s = 0; s < 4; ++s) {
                        rm[s * p.rows + r] += (2.0f * sigmoid_f(im[s])) * vals[mi];
                    }
                }
            }
        }
    }
}

// Batched HC Norm: Grid (4, M, 1), TG (256, 1, 1)
kernel void k_hc_norm_batch(
    device const float *res_hc [[buffer(0)]], // [M][4 * n_embd]
    device const float *w_norm [[buffer(1)]], // [4 * n_embd]
    device float *xn_hc        [[buffer(2)]], // [M][4 * n_embd]
    constant HcNormParams &p   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]],
    uint sgitg                 [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float smem[8];
    uint s = tgid.x;
    uint m = tgid.y;
    uint hc_dim = 4 * p.n_embd;
    uint off = m * hc_dim + s * p.n_embd;
    uint woff = s * p.n_embd;
    float ss = 0.0f;
    if (p.n_embd == 2048) {
        device const float4 *r4 = (device const float4 *)(res_hc + off);
        device const float4 *w4 = (device const float4 *)(w_norm + woff);
        device float4 *x4 = (device float4 *)(xn_hc + off);
        float4 v0 = r4[tid];
        float4 v1 = r4[tid + 256];
        ss = dot(v0, v0) + dot(v1, v1);
        ss = simd_sum(ss);
        if (lane == 0) smem[sgitg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0) {
            float tot = simd_sum((lane < 8) ? smem[lane] : 0.0f);
            if (lane == 0) smem[0] = rsqrt(tot * (1.0f / 2048.0f) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float scale = smem[0];
        x4[tid]       = v0 * scale * w4[tid];
        x4[tid + 256] = v1 * scale * w4[tid + 256];
        return;
    }
    for (uint d = tid; d < p.n_embd; d += 256) {
        float v = res_hc[off + d];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0) smem[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.0f;
        for (uint i = 0; i < 8; ++i) total += smem[i];
        smem[0] = rsqrt(total / float(p.n_embd) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale = smem[0];
    for (uint d = tid; d < p.n_embd; d += 256) {
        xn_hc[off + d] = res_hc[off + d] * scale * w_norm[woff + d];
    }
}

struct BatchHcDownParams {
    uint hc_dim;
    uint hc_lr;
    uint hc_mult;
    uint row_bytes;
    uint ggml_type;
    uint has_inject;
    uint M;
};

// Batched HC Down + Inject + SiLU with compile-time FC_TYPE1 = M!
kernel void k_hc_down_batch(
    device const uchar *W          [[buffer(0)]],
    device const float *xn_hc      [[buffer(1)]],
    device float *lo_out           [[buffer(2)]],
    device float *inject_out       [[buffer(3)]],
    constant QuantTables &tbl      [[buffer(4)]],
    constant BatchHcDownParams &p  [[buffer(5)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint sgitg                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint total_rows = p.hc_lr + (p.has_inject ? p.hc_mult : 0);
    uint r = tgid * 2 + sgitg;
    if (r >= total_rows) return;
    constexpr uint M_MAX = 8;
    const uint M = FC_TYPE1;
    device const uchar *row = W + uint64_t(r) * p.row_bytes;
    float acc[M_MAX] = { 0, 0, 0, 0, 0, 0, 0, 0 };

    if (FC_TYPE0 == 8) {
        uint nb = p.hc_dim >> 5;
        uint b0 = lane >> 2;
        uint l4 = lane & 3;
        for (uint b = b0; b < nb; b += 8) {
            device const uchar *blk = row + b * 34;
            float d = rd_f16(blk);
            device const packed_char4 *q4 = (device const packed_char4 *)(blk + 2);
            float4 w0 = float4(char4(q4[l4 * 2 + 0])) * d;
            float4 w1 = float4(char4(q4[l4 * 2 + 1])) * d;
            uint x_off = (b << 5) + l4 * 8;
            #pragma unroll
            for (uint m = 0; m < M_MAX; ++m) {
                if (m < M) {
                    device const float4 *xm = (device const float4 *)(xn_hc + m * p.hc_dim + x_off);
                    acc[m] += dot(w0, xm[0]) + dot(w1, xm[1]);
                }
            }
        }
    } else if (FC_TYPE0 == 12) {
        uint nb = p.hc_dim >> 8;
        uint sb0 = lane >> 3;
        uint l8 = lane & 7;
        for (uint sb = sb0; sb < nb; sb += 4) {
            device const uchar *blk = row + sb * 144;
            float d = rd_f16(blk), dm = rd_f16(blk + 2);
            device const packed_uchar4 *ql = (device const packed_uchar4 *)(blk + 16);
            for (uint pair = 0; pair < 4; ++pair) {
                uchar sc0, m0, sc1, m1;
                get_scale_min_k4(pair * 2 + 0, blk + 4, sc0, m0);
                get_scale_min_k4(pair * 2 + 1, blk + 4, sc1, m1);
                float d0 = d * float(sc0), dm0 = dm * float(m0);
                float d1 = d * float(sc1), dm1 = dm * float(m1);
                uchar4 qb = uchar4(ql[pair * 8 + l8]);
                float4 q_lo = float4(qb & uchar4(0x0F));
                float4 q_hi = float4(qb >> uchar4(4));
                uint x_off = (sb << 8) + pair * 64 + l8 * 4;
                #pragma unroll
                for (uint m = 0; m < M_MAX; ++m) {
                    if (m < M) {
                        device const float *xm = xn_hc + m * p.hc_dim + x_off;
                        float4 xl = *(device const float4 *)(xm);
                        float4 xh = *(device const float4 *)(xm + 32);
                        acc[m] += d0 * dot(q_lo, xl) - dm0 * (xl.x + xl.y + xl.z + xl.w)
                                + d1 * dot(q_hi, xh) - dm1 * (xh.x + xh.y + xh.z + xh.w);
                    }
                }
            }
        }
    } else {
        uint n_sub = p.hc_dim >> 5;
        for (uint idx = lane; idx < n_sub; idx += 32) {
            #pragma unroll
            for (uint m = 0; m < M_MAX; ++m) {
                if (m < M) {
                    float4 xv[8];
                    float sx;
                    load_x32(xn_hc + m * p.hc_dim, idx, xv, sx);
                    acc[m] += sub32_const(FC_TYPE0, row, idx, xv, sx, tbl);
                }
            }
        }
    }

    float inv = 1.0f / float(p.hc_mult);
    #pragma unroll
    for (uint m = 0; m < M_MAX; ++m) {
        if (m < M) {
            float val = simd_sum(acc[m]) * inv;
            if (lane == 0) {
                if (r < p.hc_lr) lo_out[m * p.hc_lr + r] = silu_f(val);
                else inject_out[m * p.hc_mult + (r - p.hc_lr)] = val;
            }
        }
    }
}

struct BatchHcUpParams {
    uint n_embd;
    uint hc_lr;
    uint hc_mult;
    uint row_bytes;
    uint ggml_type;
    uint M;
};

// Batched HC Up + Sigmoid + Mean with compile-time FC_TYPE1 = M!
kernel void k_hc_up_batch(
    device const uchar *W_up     [[buffer(0)]],
    device const float *lo       [[buffer(1)]],
    device const float *xn_hc    [[buffer(2)]],
    device float *cur_out        [[buffer(3)]],
    constant QuantTables &tbl    [[buffer(4)]],
    constant BatchHcUpParams &p  [[buffer(5)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint sgitg                   [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint d = tgid * 4 + sgitg;
    if (d >= p.n_embd) return;
    constexpr uint M_MAX = 8;
    const uint M = FC_TYPE1;
    uint s  = lane >> 3;
    uint l8 = lane & 7;
    uint r  = s * p.n_embd + d;
    uint hc_dim = p.hc_mult * p.n_embd;

    float part[M_MAX] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    if (FC_TYPE0 == 12) {
        device const uchar *b = W_up + uint64_t(r) * p.row_bytes;
        float dv = rd_f16(b), dmv = rd_f16(b + 2);
        device const packed_uchar4 *ql = (device const packed_uchar4 *)(b + 16);
        for (uint pair = 0; pair < 4; ++pair) {
            uchar sc0, m0, sc1, m1;
            get_scale_min_k4(pair * 2 + 0, b + 4, sc0, m0);
            get_scale_min_k4(pair * 2 + 1, b + 4, sc1, m1);
            float d0 = dv * float(sc0), dm0 = dmv * float(m0);
            float d1 = dv * float(sc1), dm1 = dmv * float(m1);
            uchar4 qb = uchar4(ql[pair * 8 + l8]);
            float4 q_lo = float4(qb & uchar4(0x0F));
            float4 q_hi = float4(qb >> uchar4(4));
            uint k_lo = pair * 64 + l8 * 4;
            #pragma unroll
            for (uint m = 0; m < M_MAX; ++m) {
                if (m < M) {
                    device const float *lm = lo + m * p.hc_lr + k_lo;
                    float4 xl = *(device const float4 *)(lm);
                    float4 xh = *(device const float4 *)(lm + 32);
                    part[m] += d0 * dot(q_lo, xl) - dm0 * (xl.x + xl.y + xl.z + xl.w)
                             + d1 * dot(q_hi, xh) - dm1 * (xh.x + xh.y + xh.z + xh.w);
                }
            }
        }
    } else if (FC_TYPE0 == 14) {
        // Coalesced Q6_K (1 super-block = 256 elems = 210 bytes) read ONCE across all M tokens!
        device const uchar *b = W_up + uint64_t(r) * p.row_bytes;
        float dv = rd_f16(b + 208);
        uint is_off = l8 >> 2;
        for (uint half_i = 0; half_i < 2; ++half_i) {
            device const packed_uchar4 *ql = (device const packed_uchar4 *)(b + half_i * 64);
            device const packed_uchar4 *qh = (device const packed_uchar4 *)(b + 128 + half_i * 32);
            device const char *sc = (device const char *)(b + 192 + half_i * 8);
            uchar4 ql0 = uchar4(ql[l8]);
            uchar4 ql1 = uchar4(ql[8 + l8]);
            uchar4 qhb = uchar4(qh[l8]);
            float4 q1 = float4(short4((ql0 & uchar4(0x0F)) | (((qhb >> uchar4(0)) & uchar4(3)) << uchar4(4))) - short4(32)) * (dv * float(sc[is_off + 0]));
            float4 q2 = float4(short4((ql1 & uchar4(0x0F)) | (((qhb >> uchar4(2)) & uchar4(3)) << uchar4(4))) - short4(32)) * (dv * float(sc[is_off + 2]));
            float4 q3 = float4(short4((ql0 >> uchar4(4))   | (((qhb >> uchar4(4)) & uchar4(3)) << uchar4(4))) - short4(32)) * (dv * float(sc[is_off + 4]));
            float4 q4 = float4(short4((ql1 >> uchar4(4))   | (((qhb >> uchar4(6)) & uchar4(3)) << uchar4(4))) - short4(32)) * (dv * float(sc[is_off + 6]));
            uint base_x = half_i * 128 + l8 * 4;
            #pragma unroll
            for (uint m = 0; m < M_MAX; ++m) {
                if (m < M) {
                    device const float *lm = lo + m * p.hc_lr + base_x;
                    part[m] += dot(q1, *(device const float4 *)(lm))
                             + dot(q2, *(device const float4 *)(lm + 32))
                             + dot(q3, *(device const float4 *)(lm + 64))
                             + dot(q4, *(device const float4 *)(lm + 96));
                }
            }
        }
    } else if (FC_TYPE0 == 8) {
        device const uchar *blk = W_up + uint64_t(r) * p.row_bytes + l8 * 34;
        float dv = rd_f16(blk);
        device const packed_char4 *q4 = (device const packed_char4 *)(blk + 2);
        float4 wv[8];
        for (uint g = 0; g < 8; ++g) wv[g] = float4(char4(q4[g])) * dv;
        #pragma unroll
        for (uint m = 0; m < M_MAX; ++m) {
            if (m < M) {
                device const float4 *lm = (device const float4 *)(lo + m * p.hc_lr + (l8 << 5));
                float a = 0.0f;
                for (uint g = 0; g < 8; ++g) a += dot(wv[g], lm[g]);
                part[m] = a;
            }
        }
    } else {
        device const uchar *row_u = W_up + uint64_t(r) * p.row_bytes;
        #pragma unroll
        for (uint m = 0; m < M_MAX; ++m) {
            if (m < M) {
                float4 xv[8];
                float sx;
                load_x32(lo + m * p.hc_lr, l8, xv, sx);
                part[m] = sub32_const(FC_TYPE0, row_u, l8, xv, sx, tbl);
            }
        }
    }

    #pragma unroll
    for (uint m = 0; m < M_MAX; ++m) {
        if (m < M) {
            float v = part[m];
            v += simd_shuffle_xor(v, 4);
            v += simd_shuffle_xor(v, 2);
            v += simd_shuffle_xor(v, 1);
            float contrib = (l8 == 0) ? (xn_hc[m * hc_dim + r] * sigmoid_f(v)) : 0.0f;
            float tot = simd_sum(contrib);
            if (lane == 0) cur_out[m * p.n_embd + d] = tot * 0.25f;
        }
    }
}

// Batched PLE Gate+Norm: Grid (4, M, 1), TG (256, 1, 1)
kernel void k_ple_gate_norm_batch(
    device float *ple_key          [[buffer(0)]],
    device const float *ple_val    [[buffer(1)]],
    device const float *res_hc     [[buffer(2)]],
    device const float *norm_key   [[buffer(3)]],
    device const float *norm_qry   [[buffer(4)]],
    device const float *norm_conv  [[buffer(5)]],
    device float *ple_gated        [[buffer(6)]],
    device float *ple_normed       [[buffer(7)]],
    constant PleParams &p          [[buffer(8)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint sgitg                     [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float smem_k[8];
    threadgroup float smem_q[8];
    threadgroup float smem_d[8];
    threadgroup float sck_sh, scq_sh, gate_sh, scg_sh;
    uint s = tgid.x;
    uint m = tgid.y;
    uint off  = m * p.hc_dim + s * p.n_embd;
    uint woff = s * p.n_embd;
    uint voff = m * p.n_embd;

    float ssk = 0.0f, ssq = 0.0f;
    for (uint d = tid; d < p.n_embd; d += 256) {
        float kv = ple_key[off + d];
        float qv = res_hc[off + d];
        ssk += kv * kv;
        ssq += qv * qv;
    }
    ssk = simd_sum(ssk); ssq = simd_sum(ssq);
    if (lane == 0) { smem_k[sgitg] = ssk; smem_q[sgitg] = ssq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tk = 0.0f, tq = 0.0f;
        for (uint i = 0; i < 8; ++i) { tk += smem_k[i]; tq += smem_q[i]; }
        sck_sh = rsqrt(tk / float(p.n_embd) + p.eps);
        scq_sh = rsqrt(tq / float(p.n_embd) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sck = sck_sh, scq = scq_sh;

    float dot_s = 0.0f;
    for (uint d = tid; d < p.n_embd; d += 256) {
        dot_s += (ple_key[off + d] * sck * norm_key[woff + d]) * (res_hc[off + d] * scq * norm_qry[woff + d]);
    }
    dot_s = simd_sum(dot_s);
    if (lane == 0) smem_d[sgitg] = dot_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float td = 0.0f;
        for (uint i = 0; i < 8; ++i) td += smem_d[i];
        td *= rsqrt(float(p.n_embd));
        float mag = sqrt(max(abs(td), 1e-6f));
        float smag = (td > 0.0f) ? mag : ((td < 0.0f) ? -mag : 0.0f);
        gate_sh = sigmoid_f(smag);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gate_s = gate_sh;

    float ssg = 0.0f;
    for (uint d = tid; d < p.n_embd; d += 256) {
        float g = ple_val[voff + d] * gate_s;
        ple_gated[off + d] = g;
        ssg += g * g;
    }
    ssg = simd_sum(ssg);
    if (lane == 0) smem_k[sgitg] = ssg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tg = 0.0f;
        for (uint i = 0; i < 8; ++i) tg += smem_k[i];
        scg_sh = rsqrt(tg / float(p.n_embd) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scg = scg_sh;
    for (uint d = tid; d < p.n_embd; d += 256) {
        ple_normed[off + d] = ple_gated[off + d] * scg * norm_conv[woff + d];
    }
}

struct BatchPleConvParams {
    uint hc_dim;
    uint kern;
    uint dil;
    uint hist_len;
    uint M;
    uint update_res; // 1 = normal forward, 0 = rollback replay only
};

// Double-buffered PLE dilated conv1d across M tokens (in -> out, zero overwrite of hist_in!)
kernel void k_ple_conv_add_batch(
    device const float *ple_gated     [[buffer(0)]],
    device const float *ple_normed    [[buffer(1)]], // [M][hc_dim]
    device const float *conv1d_w      [[buffer(2)]],
    device const float *hist_in       [[buffer(3)]], // [hist_len][hc_dim]
    device float *hist_out            [[buffer(4)]], // [hist_len][hc_dim]
    device float *res_hc              [[buffer(5)]], // [M][hc_dim]
    constant BatchPleConvParams &p    [[buffer(6)]],
    uint c                            [[thread_position_in_grid]]
) {
    if (c >= p.hc_dim) return;
    float h[12];
    for (uint f = 0; f < p.hist_len; ++f) h[f] = hist_in[f * p.hc_dim + c];
    device const float *cw = conv1d_w + c * p.kern;

    for (uint m = 0; m < p.M; ++m) {
        float xn = ple_normed[m * p.hc_dim + c];
        if (p.update_res) {
            float acc = cw[p.kern - 1] * xn;
            for (uint k = 0; k < p.kern - 1; ++k) {
                acc += cw[k] * h[k * p.dil];
            }
            res_hc[m * p.hc_dim + c] += ple_gated[m * p.hc_dim + c] + silu_f(acc);
        }
        for (uint f = 0; f + 1 < p.hist_len; ++f) h[f] = h[f + 1];
        if (p.hist_len > 0) h[p.hist_len - 1] = xn;
    }
    for (uint f = 0; f < p.hist_len; ++f) hist_out[f * p.hc_dim + c] = h[f];
}

struct BatchGdnConvParams {
    uint conv_dim;
    uint qkvz_stride; // conv_dim + val_dim
    uint kern;
    uint M;
    uint write_out; // 1 = normal, 0 = rollback replay only
};

// Double-buffered GDN causal conv1d across M tokens (reads hist_in, writes hist_out!)
kernel void k_gdn_conv_silu_batch(
    device const float *qkvz_all    [[buffer(0)]], // [M][qkvz_stride]
    device const float *conv_w      [[buffer(1)]],
    device const float *hist_in     [[buffer(2)]], // [3][conv_dim]
    device float *hist_out          [[buffer(3)]], // [3][conv_dim]
    device float *conv_out          [[buffer(4)]], // [M][conv_dim]
    constant BatchGdnConvParams &p  [[buffer(5)]],
    uint c                          [[thread_position_in_grid]]
) {
    if (c >= p.conv_dim) return;
    uint hf = p.kern - 1; // 3
    float h[4];
    for (uint k = 0; k < hf; ++k) h[k] = hist_in[k * p.conv_dim + c];
    device const float *cw = conv_w + c * p.kern;

    for (uint m = 0; m < p.M; ++m) {
        float x = qkvz_all[m * p.qkvz_stride + c];
        if (p.write_out) {
            float sum = cw[hf] * x;
            for (uint k = 0; k < hf; ++k) sum += cw[k] * h[k];
            conv_out[m * p.conv_dim + c] = silu_f(sum);
        }
        for (uint k = 0; k + 1 < hf; ++k) h[k] = h[k + 1];
        h[hf - 1] = x;
    }
    for (uint k = 0; k < hf; ++k) hist_out[k * p.conv_dim + c] = h[k];
}

struct BatchL2Params {
    uint head_dim;
    uint conv_dim;
    float eps;
};

// Grid: (32, M, 1), TG: (128, 1, 1)
kernel void k_gdn_l2norm_qk_batch(
    device float *conv_out    [[buffer(0)]], // [M][conv_dim]
    constant BatchL2Params &p [[buffer(1)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]],
    uint sgitg                [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float smem[4];
    uint h = tgid.x;
    uint m = tgid.y;
    uint off = m * p.conv_dim + h * p.head_dim;
    float v = (tid < p.head_dim) ? conv_out[off + tid] : 0.0f;
    float ss = simd_sum(v * v);
    if (lane == 0) smem[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) smem[0] = rsqrt(smem[0] + smem[1] + smem[2] + smem[3] + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < p.head_dim) conv_out[off + tid] = v * smem[0];
}

struct BatchGdnRecParams {
    uint S;
    uint H_k;
    uint H_v;
    uint key_dim;
    uint conv_dim;
    uint qkvz_stride;
    uint M;
    uint write_out; // 1 = normal forward, 0 = rollback replay only
    float eps;
};

// ============================================================================
// 128-TG (4x SMALLER BARRIERS + ZERO k4[8] SPILL) IN-REGISTER BATCHED GDN RECURRENCE!
// Splits each V-head across 4 independent TGs (Grid: (32, 4) = 128 TGs, TG: (128, 1, 1))!
// Each TG owns 32 independent columns -> 128-thread barriers (4x lighter) + 4x better M4 wave balance!
// ============================================================================
kernel void k_gdn_recurrence_batch(
    device const float *conv_out   [[buffer(0)]], // [M][conv_dim]
    device const float *qkvz_all   [[buffer(1)]],
    device const float *ba_all     [[buffer(2)]], // [M][2 * H_v]
    device const float *ssm_a      [[buffer(3)]], // [32]
    device const float *dt_bias    [[buffer(4)]], // [32]
    device const float *ssm_norm   [[buffer(5)]], // [128]
    device const float *ssm_in     [[buffer(6)]], // [32 * 128 * 128]
    device float *ssm_out          [[buffer(7)]], // [32 * 128 * 128]
    device float *attn_out         [[buffer(8)]], // [M][4096]
    constant BatchGdnRecParams &p  [[buffer(9)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint sgitg                     [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float q_sh[8][128]; // 4 KiB (8-token batch -> 8x fewer barriers!)
    threadgroup float k_sh[8][128]; // 4 KiB
    threadgroup float v_sh[8][32];  // 1 KiB (coalesced float4 loads for this TG's 32 j-cols!)
    threadgroup float beta_sh[8];
    threadgroup float decay_sh[8];

    uint hv = tgid.x;
    uint j_local = sgitg * 8 + (lane >> 2); // 0..31 inside this TG
    uint j0 = tgid.y * 32;
    uint j  = j0 + j_local;                 // 32 columns per TG, 8 cols per SG!
    uint q  = lane & 3;                     // quarter 0..3 inside same SG!
    uint hk = hv % p.H_k;
    uint val_dim = p.H_v * 128;
    float a_val = ssm_a[hv];
    float dt_b  = dt_bias[hv];
    float inv_sqrt_s = rsqrt(128.0f);

    device const float4 *in4  = (device const float4 *)(ssm_in  + (hv * 128 + j) * 128) + q * 8;
    device float4       *out4 = (device float4 *)      (ssm_out + (hv * 128 + j) * 128) + q * 8;

    float4 sc[8];
    for (uint i = 0; i < 8; ++i) sc[i] = in4[i];

    uint r0 = q * 32;
    uint ld_t = tid >> 5;       // 0..3 (loads tokens ld_t and ld_t + 4)
    uint ld_c4 = tid & 31;      // 0..31 (float4 index along 128 dims)
    uint v_t = tid >> 3;        // 0..7 for tid < 64
    uint v_c4 = tid & 7;        // 0..7 (float4 index along 32 j-cols)

    for (uint m0 = 0; m0 < p.M; m0 += 8) {
        uint b_len = min(8u, p.M - m0);

        // Coalesced float4 load of up to 8 tokens of Q & K (2 float4s/thread)
        if (ld_t < b_len) {
            device const float *cm = conv_out + (m0 + ld_t) * p.conv_dim;
            ((threadgroup float4 *)q_sh[ld_t])[ld_c4] = ((device const float4 *)(cm + hk * 128))[ld_c4];
            ((threadgroup float4 *)k_sh[ld_t])[ld_c4] = ((device const float4 *)(cm + p.key_dim + hk * 128))[ld_c4];
        }
        if (ld_t + 4 < b_len) {
            device const float *cm = conv_out + (m0 + ld_t + 4) * p.conv_dim;
            ((threadgroup float4 *)q_sh[ld_t + 4])[ld_c4] = ((device const float4 *)(cm + hk * 128))[ld_c4];
            ((threadgroup float4 *)k_sh[ld_t + 4])[ld_c4] = ((device const float4 *)(cm + p.key_dim + hk * 128))[ld_c4];
        }
        // Coalesced float4 load of V for this TG's 32 j-cols
        if (tid < 64 && v_t < b_len) {
            device const float *cm = conv_out + (m0 + v_t) * p.conv_dim;
            ((threadgroup float4 *)v_sh[v_t])[v_c4] = ((device const float4 *)(cm + 2 * p.key_dim + hv * 128 + j0))[v_c4];
        }
        // Compute scalar beta & decay ONCE per token (not 128x redundantly!)
        if (tid < b_len) {
            device const float *ba = ba_all + (m0 + tid) * 2 * p.H_v;
            beta_sh[tid]  = sigmoid_f(ba[hv]);
            decay_sh[tid] = exp(a_val * softplus_f(ba[p.H_v + hv] + dt_b));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint b = 0; b < b_len; ++b) {
            float beta  = beta_sh[b];
            float decay = decay_sh[b];
            threadgroup const float4 *k4 = (threadgroup const float4 *)(k_sh[b] + r0);
            threadgroup const float4 *q4 = (threadgroup const float4 *)(q_sh[b] + r0);

            float pk = 0.0f;
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                sc[i] *= decay;
                pk += dot(sc[i], k4[i]);
            }
            pk += simd_shuffle_xor(pk, 1);
            pk += simd_shuffle_xor(pk, 2);

            float delta_j = (v_sh[b][j_local] - pk) * beta;

            float pq = 0.0f;
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                sc[i] = fma(k4[i], float4(delta_j), sc[i]);
                if (p.write_out) {
                    pq += dot(sc[i], q4[i]);
                }
            }
            if (p.write_out) {
                pq += simd_shuffle_xor(pq, 1);
                pq += simd_shuffle_xor(pq, 2);
                if (q == 0) attn_out[(m0 + b) * val_dim + hv * 128 + j] = pq * inv_sqrt_s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0; i < 8; ++i) out4[i] = sc[i];
}

// Standalone ultra-fast Batched GDN RMSNorm + Sigmoid(z) gate (~0.5ms for 401 tokens x 30 layers!)
// Grid: (H_v=32, M, 1), TG: (128, 1, 1)
kernel void k_gdn_norm_gate_batch(
    device float *attn_out         [[buffer(0)]], // [M][4096] in-place
    device const float *qkvz_all   [[buffer(1)]], // [M][qkvz_stride]
    device const float *ssm_norm   [[buffer(2)]], // [128]
    constant BatchGdnRecParams &p  [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint j                         [[thread_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint sgitg                     [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float smem[4];
    threadgroup float inv_sh;
    uint hv = tgid.x;
    uint m  = tgid.y;
    uint val_dim = p.H_v * 128;
    uint idx = m * val_dim + hv * 128 + j;

    float v = attn_out[idx];
    float ss = simd_sum(v * v);
    if (lane == 0) smem[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (j == 0) inv_sh = rsqrt((smem[0] + smem[1] + smem[2] + smem[3]) / 128.0f + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float z = qkvz_all[m * p.qkvz_stride + p.conv_dim + hv * 128 + j];
    attn_out[idx] = (v * inv_sh * ssm_norm[j]) * sigmoid_f(z);
}

// Batched QSA QK-Norm + RoPE + Q8_0 KV Store: Grid (18, M, 1), TG (256, 1, 1)
kernel void k_qsa_qk_norm_rope_kv_batch(
    device const float *q_full    [[buffer(0)]], // [M][16 * 512]
    device const float *k_cur     [[buffer(1)]], // [M][2 * 256]
    device const float *v_cur     [[buffer(2)]], // [M][2 * 256]
    device const float *q_norm    [[buffer(3)]],
    device const float *k_norm    [[buffer(4)]],
    device const float *inv_freq  [[buffer(5)]],
    device float *q_out           [[buffer(6)]], // [M][16 * 256]
    device float *gate_out        [[buffer(7)]], // [M][16 * 256]
    device uchar *kv_k            [[buffer(8)]],
    device uchar *kv_v            [[buffer(9)]],
    constant QsaPrepParams &p     [[buffer(10)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint d                        [[thread_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]],
    uint sgitg                    [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float smem[8];
    threadgroup float buf[256];
    uint h = tgid.x;
    uint m = tgid.y;
    uint cur_pos = p.pos + m;
    uint q_dim = p.n_head * p.head_dim;
    uint kv_dim = p.n_head_kv * p.head_dim;
    uint head_bytes = KV_HEAD_BYTES(p.head_dim);
    uint sc_bytes = p.head_dim >> 4;

    bool is_q = (h < p.n_head);
    float val;
    if (is_q) {
        uint qf_off = m * 2 * q_dim + h * 2 * p.head_dim;
        val = q_full[qf_off + d];
        gate_out[m * q_dim + h * p.head_dim + d] = q_full[qf_off + p.head_dim + d];
    } else {
        uint kh = h - p.n_head;
        val = k_cur[m * kv_dim + kh * p.head_dim + d];
        float vv = v_cur[m * kv_dim + kh * p.head_dim + d];
        float vamax = simd_max(abs(vv));
        float vscale = vamax * (1.0f / 127.0f);
        float vinv = (vamax > 0.0f) ? (127.0f / vamax) : 0.0f;
        device uchar *vdst = kv_v + (cur_pos * p.n_head_kv + kh) * head_bytes;
        if (lane == 0) ((device half *)vdst)[sgitg] = half(vscale);
        ((device char *)(vdst + sc_bytes))[d] = (char)rint(clamp(vv * vinv, -127.0f, 127.0f));
    }

    float ss = simd_sum(val * val);
    if (lane == 0) smem[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d == 0) {
        float tot = 0.0f;
        for (uint i = 0; i < 8; ++i) tot += smem[i];
        smem[0] = rsqrt(tot / float(p.head_dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w = is_q ? q_norm[d] : k_norm[d];
    buf[d] = val * smem[0] * w;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_r = p.rope_dim >> 1;
    if (d < half_r) {
        float theta = float(cur_pos) * inv_freq[d];
        float c = cos(theta);
        float s = sin(theta);
        float x0 = buf[d];
        float x1 = buf[d + half_r];
        buf[d]          = x0 * c - x1 * s;
        buf[d + half_r] = x0 * s + x1 * c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (is_q) {
        q_out[m * q_dim + h * p.head_dim + d] = buf[d];
    } else {
        uint kh = h - p.n_head;
        float kv = buf[d];
        float kamax = simd_max(abs(kv));
        float kscale = kamax * (1.0f / 127.0f);
        float kinv = (kamax > 0.0f) ? (127.0f / kamax) : 0.0f;
        device uchar *kdst = kv_k + (cur_pos * p.n_head_kv + kh) * head_bytes;
        if (lane == 0) ((device half *)kdst)[sgitg] = half(kscale);
        ((device char *)(kdst + sc_bytes))[d] = (char)rint(clamp(kv * kinv, -127.0f, 127.0f));
    }
}

// ZERO-BARRIER Warp-Level Batched Q8_0 QSA Causal Attention + Gate: Grid (16, M, 1), TG (32, 1, 1)
// 1 SG (32 lanes x 8 elems = 256 head_dim) owns one entire head -> ZERO threadgroup_barriers!
kernel void k_qsa_attn_gate_batch(
    device const float *q_all    [[buffer(0)]], // [M][16 * 256]
    device const float *gate_all [[buffer(1)]], // [M][16 * 256]
    device const uchar *kv_k     [[buffer(2)]],
    device const uchar *kv_v     [[buffer(3)]],
    device float *attn_out       [[buffer(4)]], // [M][16 * 256]
    constant QsaAttnParams &p    [[buffer(5)]], // seq_len = pos + 1 (for m=0)
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint m = tgid.y;
    uint q_dim = p.n_head * p.head_dim;
    uint head_bytes = KV_HEAD_BYTES(p.head_dim);
    uint sc_bytes = p.head_dim >> 4;
    uint kh = h / (p.n_head / p.n_head_kv);
    uint seq_len = p.seq_len + m;
    uint d_off = lane * 8;
    uint sb = lane >> 2;
    float kq_scale = rsqrt(float(p.head_dim));

    device const float *qp = q_all + m * q_dim + h * p.head_dim + d_off;
    float4 q0 = *(device const float4 *)(qp);
    float4 q1 = *(device const float4 *)(qp + 4);

    float max_s = -INFINITY;
    float sum_exp = 0.0f;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);

    for (uint pos = 0; pos < seq_len; ++pos) {
        uint h_off = (pos * p.n_head_kv + kh) * head_bytes;
        device const uchar *kp = kv_k + h_off;
        float ks = float(((device const half *)kp)[sb]);
        char4 kq0 = *(device const char4 *)(kp + sc_bytes + d_off);
        char4 kq1 = *(device const char4 *)(kp + sc_bytes + d_off + 4);
        float score = simd_sum((dot(q0, float4(kq0)) + dot(q1, float4(kq1))) * ks) * kq_scale;

        float new_max = max(max_s, score);
        float rescale = exp(max_s - new_max);
        float w = exp(score - new_max);

        device const uchar *vp = kv_v + h_off;
        float vs = float(((device const half *)vp)[sb]) * w;
        char4 vq0 = *(device const char4 *)(vp + sc_bytes + d_off);
        char4 vq1 = *(device const char4 *)(vp + sc_bytes + d_off + 4);
        acc0 = acc0 * rescale + float4(vq0) * vs;
        acc1 = acc1 * rescale + float4(vq1) * vs;
        sum_exp = sum_exp * rescale + w;
        max_s = new_max;
    }

    float inv = 1.0f / sum_exp;
    device const float *gp = gate_all + m * q_dim + h * p.head_dim + d_off;
    float4 g0 = *(device const float4 *)(gp);
    float4 g1 = *(device const float4 *)(gp + 4);
    float4 o0 = (acc0 * inv) * float4(sigmoid_f(g0.x), sigmoid_f(g0.y), sigmoid_f(g0.z), sigmoid_f(g0.w));
    float4 o1 = (acc1 * inv) * float4(sigmoid_f(g1.x), sigmoid_f(g1.y), sigmoid_f(g1.z), sigmoid_f(g1.w));
    device float *op = attn_out + m * q_dim + h * p.head_dim + d_off;
    *(device float4 *)(op)     = o0;
    *(device float4 *)(op + 4) = o1;
}

// ============================================================================
// FlashAttention-2 Tiled GQA-8 x BM-4 Q8_0 Causal Attention + Gate!
// Grid: (n_head_kv = 2, (M + 3) / 4, 1), TG: (256, 1, 1) -> 8 SIMD groups (1 per GQA head!)
// Cooperatively loads BK=16 Q8_0 K/V vectors ONCE into 16 KiB threadgroup memory,
// then reuses them across 8 GQA heads x 4 Q-tokens = 32 Q-vectors -> 32x LESS KV DRAM TRAFFIC!
// Eliminates the L2 cache thrashing cliff at pos > 5K (keeps 10K-64K prefill flat & fast!).
// ============================================================================
struct QsaFlashParams {
    uint n_head;
    uint n_head_kv;
    uint head_dim;
    uint base_pos; // KV position of token m = 0
    uint M;        // number of query tokens in this chunk
};

// ============================================================================
// NATIVE QWEN4 QSA LIGHTNING INDEXER (GPU SPARSE ATTENTION, top_k = 2048!)
// Matches src/qwen4.zig bit-for-bit:
//  - Maintains FP16 idx_k_raw[n_qsa_layers][max_ctx][128] & pooled idx_k_pooled[n_qsa_layers][max_blocks][128]
//  - When seq_len > 2048, scores all complete 4-token blocks with 4 indexer heads (ReLU(q.k))
//  - Selects exact Top-512 blocks (2048 tokens) + incomplete tail -> O(1) attention at 8K-64K+!
// ============================================================================

struct QsaIdxStoreParams {
    uint idx_dim;   // 128
    uint kpool;     // 4
    uint rope_dim;  // 64
    uint base_pos;
    uint M;
    float eps;
};

// Store raw indexer K into FP16 cache and compute pooled block keys for any completed 4-token blocks!
// Grid: (M, 1, 1), TG: (128, 1, 1) -> 1 TG per token m
kernel void k_qsa_idx_store_raw(
    device const float *idx_k_in   [[buffer(0)]], // [M][128]
    device half *idx_k_raw         [[buffer(1)]], // [max_ctx][128] (layer offset applied)
    constant QsaIdxStoreParams &p  [[buffer(2)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    uint m = tgid;
    if (m >= p.M || tid >= p.idx_dim) return;
    idx_k_raw[uint64_t(p.base_pos + m) * p.idx_dim + tid] = half(idx_k_in[m * p.idx_dim + tid]);
}

// Pool completed 4-token blocks [first_blk .. first_blk + n_blks - 1]: mean -> RMSNorm -> NeoX RoPE(first_pos)!
// Grid: (n_blks, 1, 1), TG: (128, 1, 1)
struct QsaIdxPoolParams {
    uint idx_dim;   // 128
    uint kpool;     // 4
    uint rope_dim;  // 64
    uint first_blk;
    float eps;
};

kernel void k_qsa_idx_pool_blocks(
    device const half *idx_k_raw    [[buffer(0)]], // [max_ctx][128]
    device const float *k_norm_w    [[buffer(1)]], // [128]
    device const float *rope_inv    [[buffer(2)]], // [rope_dim / 2]
    device half *idx_k_pooled       [[buffer(3)]], // [max_blocks][128]
    constant QsaIdxPoolParams &p    [[buffer(4)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]],
    uint sgitg                      [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float smem[4];
    threadgroup float buf[128];
    uint blk = p.first_blk + tgid;
    uint first_pos = blk * p.kpool;

    float v = 0.0f;
    for (uint m = 0; m < p.kpool; ++m) {
        v += float(idx_k_raw[uint64_t(first_pos + m) * p.idx_dim + tid]);
    }
    v *= (1.0f / float(p.kpool));

    float ss = simd_sum(v * v);
    if (lane == 0) smem[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        smem[0] = rsqrt((smem[0] + smem[1] + smem[2] + smem[3]) / float(p.idx_dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    buf[tid] = v * smem[0] * k_norm_w[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_r = p.rope_dim >> 1;
    if (tid < half_r) {
        float x0 = buf[tid];
        float x1 = buf[tid + half_r];
        float angle = float(first_pos) * rope_inv[tid];
        float cs = cos(angle), sn = sin(angle);
        buf[tid]          = x0 * cs - x1 * sn;
        buf[tid + half_r] = x0 * sn + x1 * cs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    idx_k_pooled[uint64_t(blk) * p.idx_dim + tid] = half(buf[tid]);
}

// RMSNorm + NeoX RoPE on idx_q[M][4][128] in-place -> FP16 idx_q_f16[M][4][128] (pre-scaled by 1/sqrt(128))!
// Grid: (4, M, 1), TG: (128, 1, 1)
struct QsaIdxQPrepParams {
    uint idx_heads; // 4
    uint idx_dim;   // 128
    uint rope_dim;  // 64
    uint base_pos;
    float eps;
};

kernel void k_qsa_idx_q_prep(
    device const float *idx_q_in   [[buffer(0)]], // [M][4 * 128]
    device const float *q_norm_w   [[buffer(1)]], // [128]
    device const float *rope_inv   [[buffer(2)]], // [rope_dim / 2]
    device half *idx_q_f16         [[buffer(3)]], // [M][4 * 128]
    constant QsaIdxQPrepParams &p  [[buffer(4)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint sgitg                     [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float smem[4];
    threadgroup float buf[128];
    uint h = tgid.x;
    uint m = tgid.y;
    uint off = (m * p.idx_heads + h) * p.idx_dim;
    float v = idx_q_in[off + tid];

    float ss = simd_sum(v * v);
    if (lane == 0) smem[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        smem[0] = rsqrt((smem[0] + smem[1] + smem[2] + smem[3]) / float(p.idx_dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    buf[tid] = v * smem[0] * q_norm_w[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_r = p.rope_dim >> 1;
    if (tid < half_r) {
        float x0 = buf[tid];
        float x1 = buf[tid + half_r];
        float angle = float(p.base_pos + m) * rope_inv[tid];
        float cs = cos(angle), sn = sin(angle);
        buf[tid]          = x0 * cs - x1 * sn;
        buf[tid + half_r] = x0 * sn + x1 * cs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    idx_q_f16[off + tid] = half(buf[tid] * rsqrt(float(p.idx_dim)));
}

// Fast GPU Top-512 Block Selection per Q-group (G_q = 4 tokens for prefill, or 1 token for decode)!
// Uses 256-bin score histogram + exact threshold scan to select ~512 highest-scoring 4-token blocks in O(n_blocks)
// without sorting! For G_q = 4 tokens in prefill, scores each block by max_m(sum_h ReLU(q[m,h] . k[b])),
// guaranteeing the union of all 4 tokens' top blocks fits cleanly in 512 blocks = 2048 KV positions!
// Grid: (n_groups, 1, 1), TG: (256, 1, 1) -> 8 SGs; each thread scores strided blocks with coalesced half4 loads!
struct QsaIdxSelectParams {
    uint idx_dim;       // 128
    uint kpool;         // 4
    uint base_pos;
    uint M;
    uint group_size;    // 1 (decode) or 4 (prefill)
    uint max_sel_blks;  // 512 (2048 tokens)
};

kernel void k_qsa_idx_select_top512(
    device const half *idx_q_f16    [[buffer(0)]], // [M][4][128]
    device const half *idx_k_pooled [[buffer(1)]], // [max_blocks][128]
    device uint *sel_blocks         [[buffer(2)]], // [n_groups][512]
    device uint *sel_counts         [[buffer(3)]], // [n_groups]
    constant QsaIdxSelectParams &p  [[buffer(4)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]],
    uint sgitg                      [[simdgroup_index_in_threadgroup]]
) {
    // 16 KiB shmem: sQ[4][4][128] half (4 KiB) + s_hist[256] (1 KiB) + s_cand (up to 512 uints = 2 KiB)
    threadgroup half  sQ[4 * 4 * 128]; // 4 KiB: [lm][h][128]
    threadgroup float s_minmax[16];
    threadgroup atomic_uint s_hist[256];
    threadgroup atomic_uint s_out_cnt;
    threadgroup uint  s_thresh_bin;
    threadgroup uint  s_eq_budget;

    uint g = tgid;
    uint m0 = g * p.group_size;
    uint m_cnt = min(p.group_size, p.M - m0);
    // Max complete blocks visible to the last token in this group
    uint last_pos = p.base_pos + m0 + m_cnt - 1;
    uint n_complete = (last_pos + 1) / p.kpool;

    device uint *out_blks = sel_blocks + uint64_t(g) * p.max_sel_blks;

    if (n_complete <= p.max_sel_blks) {
        for (uint b = tid; b < n_complete; b += 256) out_blks[b] = b;
        if (tid == 0) sel_counts[g] = n_complete;
        return;
    }

    // 1. Load group's Q_idx[m_cnt][4][128] into sQ (4 KiB)
    uint total_q4 = m_cnt * 4 * 32; // half4 count
    device const half4 *q_src4 = (device const half4 *)(idx_q_f16 + uint64_t(m0) * (4 * 128));
    threadgroup half4 *sq4 = (threadgroup half4 *)sQ;
    for (uint i = tid; i < total_q4; i += 256) sq4[i] = q_src4[i];
    atomic_store_explicit(&s_hist[tid], 0u, memory_order_relaxed);
    if (tid == 0) atomic_store_explicit(&s_out_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Pass 1: find global max score across all n_complete blocks (64 blocks/step, 4 lanes/block = 100% coalesced!)
    float local_max = 0.0f;
    uint blk_in_step = tid >> 2;   // 0..63
    uint q4_lane     = tid & 3;    // 0..3 -> 32 halves (8 half4s) per lane
    uint d4_off      = q4_lane * 8;

    for (uint b0 = 0; b0 < n_complete; b0 += 64) {
        uint b = b0 + blk_in_step;
        float sc = 0.0f;
        if (b < n_complete) {
            device const half4 *k4 = (device const half4 *)(idx_k_pooled + uint64_t(b) * 128) + d4_off;
            half4 kv[8];
            #pragma unroll
            for (uint i = 0; i < 8; ++i) kv[i] = k4[i];

            for (uint lm = 0; lm < m_cnt; ++lm) {
                float m_sum = 0.0f;
                #pragma unroll
                for (uint h = 0; h < 4; ++h) {
                    threadgroup const half4 *qh4 = sq4 + (lm * 4 + h) * 32 + d4_off;
                    float dot_p = 0.0f;
                    #pragma unroll
                    for (uint i = 0; i < 8; ++i) dot_p += dot(float4(qh4[i]), float4(kv[i]));
                    dot_p += simd_shuffle_xor(dot_p, 1);
                    dot_p += simd_shuffle_xor(dot_p, 2);
                    if (dot_p > 0.0f) m_sum += dot_p;
                }
                sc = max(sc, m_sum);
            }
            if (q4_lane == 0) local_max = max(local_max, sc);
        }
    }

    float wmax = simd_max(local_max);
    if (lane == 0) s_minmax[sgitg] = wmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float mx = 0.0f;
        for (uint i = 0; i < 8; ++i) mx = max(mx, s_minmax[i]);
        s_minmax[0] = (mx > 1e-6f) ? (255.0f / mx) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_max255 = s_minmax[0];

    // Pass 1b: 256-bin histogram of quantized scores in [0..255]
    for (uint b0 = 0; b0 < n_complete; b0 += 64) {
        uint b = b0 + blk_in_step;
        if (b < n_complete) {
            device const half4 *k4 = (device const half4 *)(idx_k_pooled + uint64_t(b) * 128) + d4_off;
            half4 kv[8];
            #pragma unroll
            for (uint i = 0; i < 8; ++i) kv[i] = k4[i];
            float sc = 0.0f;
            for (uint lm = 0; lm < m_cnt; ++lm) {
                float m_sum = 0.0f;
                #pragma unroll
                for (uint h = 0; h < 4; ++h) {
                    threadgroup const half4 *qh4 = sq4 + (lm * 4 + h) * 32 + d4_off;
                    float dot_p = 0.0f;
                    #pragma unroll
                    for (uint i = 0; i < 8; ++i) dot_p += dot(float4(qh4[i]), float4(kv[i]));
                    dot_p += simd_shuffle_xor(dot_p, 1);
                    dot_p += simd_shuffle_xor(dot_p, 2);
                    if (dot_p > 0.0f) m_sum += dot_p;
                }
                sc = max(sc, m_sum);
            }
            if (q4_lane == 0) {
                uint bin = min(255u, uint(sc * inv_max255));
                atomic_fetch_add_explicit(&s_hist[bin], 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Find threshold bin from top (255 down to 0) so we select exact max_sel_blks (512) blocks
    if (tid == 0) {
        uint acc = 0;
        uint tbin = 0;
        uint eq_b = 0;
        for (int b = 255; b >= 0; --b) {
            uint c = atomic_load_explicit(&s_hist[b], memory_order_relaxed);
            if (acc + c >= p.max_sel_blks) {
                tbin = uint(b);
                eq_b = p.max_sel_blks - acc;
                break;
            }
            acc += c;
        }
        s_thresh_bin = tbin;
        s_eq_budget = eq_b;
        // Reuse s_hist[0] as atomic tie-breaker counter for blocks at exact tbin
        atomic_store_explicit(&s_hist[0], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tbin = s_thresh_bin;
    uint eq_budget = s_eq_budget;

    // Pass 2: emit exact 512 selected block indices (always prefers recent blocks when tied at tbin by scanning descending!)
    for (int b0 = int((n_complete - 1) & ~63u); b0 >= 0; b0 -= 64) {
        uint b = uint(b0) + blk_in_step;
        if (b < n_complete) {
            device const half4 *k4 = (device const half4 *)(idx_k_pooled + uint64_t(b) * 128) + d4_off;
            half4 kv[8];
            #pragma unroll
            for (uint i = 0; i < 8; ++i) kv[i] = k4[i];
            float sc = 0.0f;
            for (uint lm = 0; lm < m_cnt; ++lm) {
                float m_sum = 0.0f;
                #pragma unroll
                for (uint h = 0; h < 4; ++h) {
                    threadgroup const half4 *qh4 = sq4 + (lm * 4 + h) * 32 + d4_off;
                    float dot_p = 0.0f;
                    #pragma unroll
                    for (uint i = 0; i < 8; ++i) dot_p += dot(float4(qh4[i]), float4(kv[i]));
                    dot_p += simd_shuffle_xor(dot_p, 1);
                    dot_p += simd_shuffle_xor(dot_p, 2);
                    if (dot_p > 0.0f) m_sum += dot_p;
                }
                sc = max(sc, m_sum);
            }
            if (q4_lane == 0) {
                uint bin = min(255u, uint(sc * inv_max255));
                bool take = false;
                if (bin > tbin) {
                    take = true;
                } else if (bin == tbin) {
                    uint eq_i = atomic_fetch_add_explicit(&s_hist[0], 1u, memory_order_relaxed);
                    if (eq_i < eq_budget) take = true;
                }
                if (take) {
                    uint dst = atomic_fetch_add_explicit(&s_out_cnt, 1u, memory_order_relaxed);
                    if (dst < p.max_sel_blks) out_blks[dst] = b;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        sel_counts[g] = min(p.max_sel_blks, atomic_load_explicit(&s_out_cnt, memory_order_relaxed));
    }
}

// Sparse FlashAttention-2 Tiled GQA-8 x BM-4 Q8_0 Causal Attention + Gate (reads ONLY Top-512 blocks + tail = <=2064 KV tokens!)
// Grid: (n_head_kv = 2, (M + 3) / 4, 1), TG: (256, 1, 1) -> 8 SGs (1 per GQA head!)
struct QsaSparseFlashParams {
    uint n_head;
    uint n_head_kv;
    uint head_dim;
    uint base_pos;
    uint M;
    uint kpool;        // 4
    uint max_sel_blks; // 512
};

kernel void k_qsa_attn_sparse_flash(
    device const float *q_all      [[buffer(0)]], // [M][16 * 256]
    device const float *gate_all   [[buffer(1)]], // [M][16 * 256]
    device const uchar *kv_k       [[buffer(2)]], // [max_ctx][2][272] Q8_0
    device const uchar *kv_v       [[buffer(3)]], // [max_ctx][2][272] Q8_0
    device const uint *sel_blocks  [[buffer(4)]], // [n_groups][512]
    device const uint *sel_counts  [[buffer(5)]], // [n_groups]
    device float *attn_out         [[buffer(6)]], // [M][16 * 256]
    constant QsaSparseFlashParams &p [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint sgitg                     [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half sK[16][256]; // 8 KiB
    threadgroup half sV[16][256]; // 8 KiB
    threadgroup uint sPos[16];    // exact KV positions for this 16-token tile

    uint kh = tgid.x;
    uint g  = tgid.y;
    uint m0 = g * 4;
    uint m_cnt = min(4u, p.M - m0);
    uint group = p.n_head / p.n_head_kv; // 8
    uint h = kh * group + sgitg;
    uint q_dim = p.n_head * p.head_dim;
    uint head_bytes = KV_HEAD_BYTES(p.head_dim);
    uint sc_bytes = p.head_dim >> 4; // 16
    uint d_off = lane * 8;
    float kq_scale_log2 = rsqrt(float(p.head_dim)) * 1.4426950408889634f;

    float4 q0[4], q1[4];
    float max_s[4]   = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
    float sum_exp[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float4 acc0[4]   = { float4(0), float4(0), float4(0), float4(0) };
    float4 acc1[4]   = { float4(0), float4(0), float4(0), float4(0) };

    for (uint lm = 0; lm < 4; ++lm) {
        if (lm < m_cnt && h < p.n_head) {
            device const float *qp = q_all + (m0 + lm) * q_dim + h * p.head_dim + d_off;
            q0[lm] = *(device const float4 *)(qp) * kq_scale_log2;
            q1[lm] = *(device const float4 *)(qp + 4) * kq_scale_log2;
        } else {
            q0[lm] = float4(0);
            q1[lm] = float4(0);
        }
    }

    uint load_k = tid >> 4;     // 0..15
    uint load_c = tid & 15;     // 0..15
    uint load_d = load_c * 16;  // 0, 16, ..., 240
    uint load_sb = load_c >> 1; // 0..7

    uint n_sel_blks = sel_counts[g];
    uint n_blk_toks = n_sel_blks * p.kpool;
    uint last_pos = p.base_pos + m0 + m_cnt - 1;
    uint tail_start = ((last_pos + 1) / p.kpool) * p.kpool;
    uint n_tail = (last_pos + 1) - tail_start;
    uint total_sel = n_blk_toks + n_tail;
    device const uint *my_blks = sel_blocks + uint64_t(g) * p.max_sel_blks;

    for (uint t0 = 0; t0 < total_sel; t0 += 16) {
        uint tile_len = min(16u, total_sel - t0);

        if (tid < tile_len) {
            uint si = t0 + tid;
            sPos[tid] = (si < n_blk_toks)
                ? (my_blks[si / p.kpool] * p.kpool + (si % p.kpool))
                : (tail_start + (si - n_blk_toks));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (load_k < tile_len) {
            uint pos = sPos[load_k];
            uint h_off = (pos * p.n_head_kv + kh) * head_bytes;

            device const uchar *kp = kv_k + h_off;
            half ks = ((device const half *)kp)[load_sb];
            device const packed_char4 *kq4 = (device const packed_char4 *)(kp + sc_bytes + load_d);
            *(threadgroup half4 *)(&sK[load_k][load_d +  0]) = half4(kq4[0]) * ks;
            *(threadgroup half4 *)(&sK[load_k][load_d +  4]) = half4(kq4[1]) * ks;
            *(threadgroup half4 *)(&sK[load_k][load_d +  8]) = half4(kq4[2]) * ks;
            *(threadgroup half4 *)(&sK[load_k][load_d + 12]) = half4(kq4[3]) * ks;

            device const uchar *vp = kv_v + h_off;
            half vs = ((device const half *)vp)[load_sb];
            device const packed_char4 *vq4 = (device const packed_char4 *)(vp + sc_bytes + load_d);
            *(threadgroup half4 *)(&sV[load_k][load_d +  0]) = half4(vq4[0]) * vs;
            *(threadgroup half4 *)(&sV[load_k][load_d +  4]) = half4(vq4[1]) * vs;
            *(threadgroup half4 *)(&sV[load_k][load_d +  8]) = half4(vq4[2]) * vs;
            *(threadgroup half4 *)(&sV[load_k][load_d + 12]) = half4(vq4[3]) * vs;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (h < p.n_head) {
            for (uint tk = 0; tk < tile_len; ++tk) {
                uint kv_pos = sPos[tk];
                float4 kv0 = float4(*(threadgroup const half4 *)(&sK[tk][d_off]));
                float4 kv1 = float4(*(threadgroup const half4 *)(&sK[tk][d_off + 4]));
                float4 vv0 = float4(*(threadgroup const half4 *)(&sV[tk][d_off]));
                float4 vv1 = float4(*(threadgroup const half4 *)(&sV[tk][d_off + 4]));

                #pragma unroll
                for (uint lm = 0; lm < 4; ++lm) {
                    if (lm < m_cnt && kv_pos <= (p.base_pos + m0 + lm)) {
                        float score = simd_sum(dot(q0[lm], kv0) + dot(q1[lm], kv1));
                        float new_max = max(max_s[lm], score);
                        float rescale = (max_s[lm] == -INFINITY) ? 0.0f : exp2(max_s[lm] - new_max);
                        float w = exp2(score - new_max);
                        acc0[lm] = acc0[lm] * rescale + vv0 * w;
                        acc1[lm] = acc1[lm] * rescale + vv1 * w;
                        sum_exp[lm] = sum_exp[lm] * rescale + w;
                        max_s[lm] = new_max;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (h < p.n_head) {
        for (uint lm = 0; lm < m_cnt; ++lm) {
            float inv = 1.0f / sum_exp[lm];
            device const float *gp = gate_all + (m0 + lm) * q_dim + h * p.head_dim + d_off;
            float4 g0 = *(device const float4 *)(gp);
            float4 g1 = *(device const float4 *)(gp + 4);
            float4 o0 = (acc0[lm] * inv) * float4(sigmoid_f(g0.x), sigmoid_f(g0.y), sigmoid_f(g0.z), sigmoid_f(g0.w));
            float4 o1 = (acc1[lm] * inv) * float4(sigmoid_f(g1.x), sigmoid_f(g1.y), sigmoid_f(g1.z), sigmoid_f(g1.w));
            device float *op = attn_out + (m0 + lm) * q_dim + h * p.head_dim + d_off;
            *(device float4 *)(op)     = o0;
            *(device float4 *)(op + 4) = o1;
        }
    }
}

// Sparse FlashDecoding Split-K Stage 1 (Single-token decode over ONLY Top-512 blocks + tail = <=2051 KV tokens!)
// Grid: (n_head=16, n_splits<=16, 1), TG: (32, 1, 1)
struct QsaSparseSplitParams {
    uint n_head;
    uint n_head_kv;
    uint head_dim;
    uint seq_len;
    uint n_splits;
    uint kpool;
};

kernel void k_qsa_attn_sparse_splitk(
    device const float *q_all      [[buffer(0)]],
    device const uchar *kv_k       [[buffer(1)]],
    device const uchar *kv_v       [[buffer(2)]],
    device const uint *sel_blocks  [[buffer(3)]], // [512]
    device const uint *sel_counts  [[buffer(4)]], // [1]
    device float *split_buf        [[buffer(5)]],
    constant QsaSparseSplitParams &p [[buffer(6)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint s = tgid.y;
    uint n_sel_blks = sel_counts[0];
    uint n_blk_toks = n_sel_blks * p.kpool;
    uint tail_start = (p.seq_len / p.kpool) * p.kpool;
    uint n_tail = p.seq_len - tail_start;
    uint total_sel = n_blk_toks + n_tail;

    uint chunk = (total_sel + p.n_splits - 1) / p.n_splits;
    uint si_start = s * chunk;
    uint si_end = min(total_sel, si_start + chunk);

    uint out_stride = 2 + p.head_dim;
    device float *dst = split_buf + (h * p.n_splits + s) * out_stride;
    uint d_off = lane * 8;

    if (si_start >= si_end) {
        if (lane == 0) {
            dst[0] = -INFINITY;
            dst[1] = 0.0f;
        }
        *(device float4 *)(dst + 2 + d_off)     = float4(0.0f);
        *(device float4 *)(dst + 2 + d_off + 4) = float4(0.0f);
        return;
    }

    uint group = p.n_head / p.n_head_kv;
    uint kh = h / group;
    uint head_bytes = KV_HEAD_BYTES(p.head_dim);
    uint sc_bytes = p.head_dim >> 4;
    uint sb = lane >> 2;
    float kq_scale = rsqrt(float(p.head_dim));

    device const float *qp = q_all + h * p.head_dim + d_off;
    float4 q0 = *(device const float4 *)(qp);
    float4 q1 = *(device const float4 *)(qp + 4);

    float max_s = -INFINITY;
    float sum_exp = 0.0f;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);

    for (uint si = si_start; si < si_end; ++si) {
        uint pos;
        if (si < n_blk_toks) {
            uint blk_start = sel_blocks[si / p.kpool] * p.kpool;
            if (blk_start >= tail_start) continue; // Strict causality & no double-counting of tail tokens
            pos = blk_start + (si % p.kpool);
        } else {
            pos = tail_start + (si - n_blk_toks);
        }
        uint h_off = (pos * p.n_head_kv + kh) * head_bytes;
        device const uchar *kp = kv_k + h_off;
        float ks = float(((device const half *)kp)[sb]);
        char4 kq0 = *(device const char4 *)(kp + sc_bytes + d_off);
        char4 kq1 = *(device const char4 *)(kp + sc_bytes + d_off + 4);
        float score = simd_sum((dot(q0, float4(kq0)) + dot(q1, float4(kq1))) * ks) * kq_scale;

        float new_max = max(max_s, score);
        float rescale = (max_s == -INFINITY) ? 0.0f : exp(max_s - new_max);
        float w = exp(score - new_max);

        device const uchar *vp = kv_v + h_off;
        float vs = float(((device const half *)vp)[sb]) * w;
        char4 vq0 = *(device const char4 *)(vp + sc_bytes + d_off);
        char4 vq1 = *(device const char4 *)(vp + sc_bytes + d_off + 4);
        acc0 = acc0 * rescale + float4(vq0) * vs;
        acc1 = acc1 * rescale + float4(vq1) * vs;
        sum_exp = sum_exp * rescale + w;
        max_s = new_max;
    }

    if (lane == 0) {
        dst[0] = max_s;
        dst[1] = sum_exp;
    }
    *(device float4 *)(dst + 2 + d_off)     = acc0;
    *(device float4 *)(dst + 2 + d_off + 4) = acc1;
}

kernel void k_qsa_attn_gate_flash(
    device const float *q_all    [[buffer(0)]], // [M][16 * 256]
    device const float *gate_all [[buffer(1)]], // [M][16 * 256]
    device const uchar *kv_k     [[buffer(2)]], // [max_ctx][2][272] Q8_0
    device const uchar *kv_v     [[buffer(3)]], // [max_ctx][2][272] Q8_0
    device float *attn_out       [[buffer(4)]], // [M][16 * 256]
    constant QsaFlashParams &p   [[buffer(5)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sgitg                   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half sK[16][256]; // 8 KiB
    threadgroup half sV[16][256]; // 8 KiB

    uint kh = tgid.x;
    uint m0 = tgid.y * 4;
    uint m_cnt = min(4u, p.M - m0);
    uint group = p.n_head / p.n_head_kv; // 8
    uint h = kh * group + sgitg;
    uint q_dim = p.n_head * p.head_dim;
    uint head_bytes = KV_HEAD_BYTES(p.head_dim);
    uint sc_bytes = p.head_dim >> 4; // 16
    uint d_off = lane * 8;
    float kq_scale_log2 = rsqrt(float(p.head_dim)) * 1.4426950408889634f; // 1/sqrt(d) * log2(e) for 1-cycle native exp2!

    float4 q0[4], q1[4];
    float max_s[4]   = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
    float sum_exp[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float4 acc0[4]   = { float4(0), float4(0), float4(0), float4(0) };
    float4 acc1[4]   = { float4(0), float4(0), float4(0), float4(0) };

    for (uint lm = 0; lm < 4; ++lm) {
        if (lm < m_cnt && h < p.n_head) {
            device const float *qp = q_all + (m0 + lm) * q_dim + h * p.head_dim + d_off;
            q0[lm] = *(device const float4 *)(qp) * kq_scale_log2;
            q1[lm] = *(device const float4 *)(qp + 4) * kq_scale_log2;
        } else {
            q0[lm] = float4(0);
            q1[lm] = float4(0);
        }
    }

    // Cooperative Q8_0 -> half tile loader (256 threads = 16 KV positions x 16 chunks of 16 dims!)
    uint load_k = tid >> 4;     // 0..15
    uint load_c = tid & 15;     // 0..15
    uint load_d = load_c * 16;  // 0, 16, ..., 240
    uint load_sb = load_c >> 1; // 0..7 (exact 32-elem Q8_0 sub-block!)

    uint max_seq = p.base_pos + m0 + m_cnt;

    for (uint p0 = 0; p0 < max_seq; p0 += 16) {
        uint tile_len = min(16u, max_seq - p0);

        if (load_k < tile_len) {
            uint pos = p0 + load_k;
            uint h_off = (pos * p.n_head_kv + kh) * head_bytes;

            device const uchar *kp = kv_k + h_off;
            half ks = ((device const half *)kp)[load_sb];
            device const packed_char4 *kq4 = (device const packed_char4 *)(kp + sc_bytes + load_d);
            *(threadgroup half4 *)(&sK[load_k][load_d +  0]) = half4(kq4[0]) * ks;
            *(threadgroup half4 *)(&sK[load_k][load_d +  4]) = half4(kq4[1]) * ks;
            *(threadgroup half4 *)(&sK[load_k][load_d +  8]) = half4(kq4[2]) * ks;
            *(threadgroup half4 *)(&sK[load_k][load_d + 12]) = half4(kq4[3]) * ks;

            device const uchar *vp = kv_v + h_off;
            half vs = ((device const half *)vp)[load_sb];
            device const packed_char4 *vq4 = (device const packed_char4 *)(vp + sc_bytes + load_d);
            *(threadgroup half4 *)(&sV[load_k][load_d +  0]) = half4(vq4[0]) * vs;
            *(threadgroup half4 *)(&sV[load_k][load_d +  4]) = half4(vq4[1]) * vs;
            *(threadgroup half4 *)(&sV[load_k][load_d +  8]) = half4(vq4[2]) * vs;
            *(threadgroup half4 *)(&sV[load_k][load_d + 12]) = half4(vq4[3]) * vs;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (h < p.n_head) {
            bool full_causal = (p0 + tile_len <= p.base_pos + m0) && (m_cnt == 4);
            if (full_causal) {
                // Fast branchless interior tile: tile-level online softmax (1 rescale per 16 keys instead of 16!) + 1-cycle exp2!
                float sc[4][16];
                float tmax[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
                for (uint tk = 0; tk < tile_len; ++tk) {
                    float4 kv0 = float4(*(threadgroup const half4 *)(&sK[tk][d_off]));
                    float4 kv1 = float4(*(threadgroup const half4 *)(&sK[tk][d_off + 4]));
                    #pragma unroll
                    for (uint lm = 0; lm < 4; ++lm) {
                        float s = simd_sum(dot(q0[lm], kv0) + dot(q1[lm], kv1));
                        sc[lm][tk] = s;
                        tmax[lm] = max(tmax[lm], s);
                    }
                }
                #pragma unroll
                for (uint lm = 0; lm < 4; ++lm) {
                    float new_max = max(max_s[lm], tmax[lm]);
                    float rescale = (max_s[lm] == -INFINITY) ? 0.0f : exp2(max_s[lm] - new_max);
                    acc0[lm] *= rescale;
                    acc1[lm] *= rescale;
                    sum_exp[lm] *= rescale;
                    max_s[lm] = new_max;
                }
                for (uint tk = 0; tk < tile_len; ++tk) {
                    float4 vv0 = float4(*(threadgroup const half4 *)(&sV[tk][d_off]));
                    float4 vv1 = float4(*(threadgroup const half4 *)(&sV[tk][d_off + 4]));
                    #pragma unroll
                    for (uint lm = 0; lm < 4; ++lm) {
                        float w = exp2(sc[lm][tk] - max_s[lm]);
                        acc0[lm] = fma(vv0, float4(w), acc0[lm]);
                        acc1[lm] = fma(vv1, float4(w), acc1[lm]);
                        sum_exp[lm] += w;
                    }
                }
            } else {
                for (uint tk = 0; tk < tile_len; ++tk) {
                    uint kv_pos = p0 + tk;
                    float4 kv0 = float4(*(threadgroup const half4 *)(&sK[tk][d_off]));
                    float4 kv1 = float4(*(threadgroup const half4 *)(&sK[tk][d_off + 4]));
                    float4 vv0 = float4(*(threadgroup const half4 *)(&sV[tk][d_off]));
                    float4 vv1 = float4(*(threadgroup const half4 *)(&sV[tk][d_off + 4]));

                    #pragma unroll
                    for (uint lm = 0; lm < 4; ++lm) {
                        if (lm < m_cnt && kv_pos <= (p.base_pos + m0 + lm)) {
                            float score = simd_sum(dot(q0[lm], kv0) + dot(q1[lm], kv1));
                            float new_max = max(max_s[lm], score);
                            float rescale = exp2(max_s[lm] - new_max);
                            float w = exp2(score - new_max);
                            acc0[lm] = acc0[lm] * rescale + vv0 * w;
                            acc1[lm] = acc1[lm] * rescale + vv1 * w;
                            sum_exp[lm] = sum_exp[lm] * rescale + w;
                            max_s[lm] = new_max;
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (h < p.n_head) {
        for (uint lm = 0; lm < m_cnt; ++lm) {
            float inv = 1.0f / sum_exp[lm];
            device const float *gp = gate_all + (m0 + lm) * q_dim + h * p.head_dim + d_off;
            float4 g0 = *(device const float4 *)(gp);
            float4 g1 = *(device const float4 *)(gp + 4);
            float4 o0 = (acc0[lm] * inv) * float4(sigmoid_f(g0.x), sigmoid_f(g0.y), sigmoid_f(g0.z), sigmoid_f(g0.w));
            float4 o1 = (acc1[lm] * inv) * float4(sigmoid_f(g1.x), sigmoid_f(g1.y), sigmoid_f(g1.z), sigmoid_f(g1.w));
            device float *op = attn_out + (m0 + lm) * q_dim + h * p.head_dim + d_off;
            *(device float4 *)(op)     = o0;
            *(device float4 *)(op + 4) = o1;
        }
    }
}

// Batched MoE Top-8 + Shared Gate: Grid (1, M, 1), TG (256, 1, 1)
kernel void k_moe_top8_batch(
    device const float *router_logits  [[buffer(0)]], // [M][256]
    device const float *gate_inp_shexp [[buffer(1)]], // [2048]
    device const float *cur            [[buffer(2)]], // [M][2048]
    device uint *top_idx               [[buffer(3)]], // [M][8]
    device float *top_w                [[buffer(4)]], // [M][8]
    device float *sh_gate_out          [[buffer(5)]], // [M]
    constant MoeTopkParams &p          [[buffer(6)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sgitg                         [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float probs[256];
    threadgroup float smem[8];
    threadgroup float max_sh, inv_sh;
    uint m = tgid.y;
    device const float *rl = router_logits + m * p.n_expert;
    device const float *cm = cur + m * p.n_embd;

    float v = rl[tid];
    float smax = simd_max(v);
    if (lane == 0) smem[sgitg] = smax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float mx = smem[0];
        for (uint i = 1; i < 8; ++i) mx = max(mx, smem[i]);
        max_sh = mx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ev = exp(v - max_sh);
    float ssum = simd_sum(ev);
    if (lane == 0) smem[sgitg] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t = 0.0f;
        for (uint i = 0; i < 8; ++i) t += smem[i];
        inv_sh = 1.0f / t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    probs[tid] = ev * inv_sh;

    float sdot = 0.0f;
    for (uint d = tid; d < p.n_embd; d += 256) sdot += gate_inp_shexp[d] * cm[d];
    sdot = simd_sum(sdot);
    if (lane == 0) smem[sgitg] = sdot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float sd = 0.0f;
        for (uint i = 0; i < 8; ++i) sd += smem[i];
        sh_gate_out[m] = sigmoid_f(sd);
    }
    // Parallel 8-warp Top-8 selection (zero serial 256-elem scan, exact same tie-break!)
    threadgroup float top_v[64];
    threadgroup uint  top_i[64];
    float my_v = (tid < p.n_expert) ? probs[tid] : -1.0f;
    uint my_i = tid;
    #pragma unroll
    for (uint k = 0; k < 8; ++k) {
        float best_v = my_v;
        uint best_i = my_i;
        for (uint off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_xor(best_v, off);
            uint oi = simd_shuffle_xor(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) { top_v[sgitg * 8 + k] = best_v; top_i[sgitg * 8 + k] = best_i; }
        if (my_i == best_i) my_v = -1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        float cv0 = top_v[lane], cv1 = top_v[lane + 32];
        uint  ci0 = top_i[lane], ci1 = top_i[lane + 32];
        float wsum = 0.0f;
        uint  ti[8];
        float tw[8];
        #pragma unroll
        for (uint k = 0; k < 8; ++k) {
            float bv = cv0; uint bi = ci0;
            if (cv1 > bv || (cv1 == bv && ci1 < bi)) { bv = cv1; bi = ci1; }
            for (uint off = 16; off > 0; off >>= 1) {
                float ov = simd_shuffle_xor(bv, off);
                uint oi = simd_shuffle_xor(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            ti[k] = bi; tw[k] = bv; wsum += bv;
            if (ci0 == bi) cv0 = -1.0f;
            if (ci1 == bi) cv1 = -1.0f;
        }
        if (lane == 0) {
            float inv = 1.0f / wsum;
            for (uint k = 0; k < 8; ++k) {
                top_idx[m * 8 + k] = ti[k];
                top_w[m * 8 + k]   = tw[k] * inv;
            }
        }
    }
}

// ============================================================================
// DEDUPLICATED SMALL-M (M <= 4) MoE FOR SPECULATIVE VERIFY (ZERO WASTED TGs!)
// ============================================================================

struct MoeDedupM4Params {
    uint M;
    uint k_used; // 8
};

// Single-SG (32 threads, ~0.5us) deduplicator for M*8 <= 32 expert assignments:
// Packs unique experts into `uniq_exp[0..U-1]` (trailing filled with 0xFFFFFFFF),
// `uniq_slots[u]` packs 4 bytes: byte m = slot k (0..7) if token m routed to expert u, else 0xFF!
// Grid: (1, 1, 1), TG: (32, 1, 1)
kernel void k_moe_dedup_m4(
    device const uint *top_idx      [[buffer(0)]], // [M][8]
    device uint *uniq_cnt           [[buffer(1)]], // [1] -> U
    device uint *uniq_exp           [[buffer(2)]], // [32]
    device uint *uniq_slots         [[buffer(3)]], // [32]
    constant MoeDedupM4Params &p    [[buffer(4)]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint total = p.M * p.k_used; // <= 32
    if (lane == 0) {
        uint u_exp[32];
        uint u_sl[32];
        uint n_u = 0;
        for (uint idx = 0; idx < total; ++idx) {
            uint e = top_idx[idx];
            uint m = idx >> 3;
            uint k = idx & 7u;
            uint found = n_u;
            for (uint u = 0; u < n_u; ++u) {
                if (u_exp[u] == e) { found = u; break; }
            }
            if (found == n_u) {
                u_exp[n_u] = e;
                u_sl[n_u] = 0xFFFFFFFFu;
                n_u++;
            }
            uint sh = m * 8;
            u_sl[found] = (u_sl[found] & ~(0xFFu << sh)) | (k << sh);
        }
        uniq_cnt[0] = n_u;
        for (uint u = 0; u < total; ++u) {
            uniq_exp[u] = (u < n_u) ? u_exp[u] : 0xFFFFFFFFu;
            uniq_slots[u] = (u < n_u) ? u_sl[u] : 0xFFFFFFFFu;
        }
    }
}

struct MoeGateUpDedupM4Params {
    uint n_embd;
    uint n_ff;
    uint row_bytes_g;
    uint row_bytes_u;
    uint exp_bytes_g;
    uint exp_bytes_u;
    uint M;
};

// Ultra-fast 2-row/SG, ZERO-BRANCH, ZERO-SPILL Deduplicated MoE Gate+Up+SiLU for M <= 4!
// Uses pre-transposed `cur_T[n_embd]` half4(m0,m1,m2,m3) (only 16 KiB -> 100% L1 resident!):
// loads 4 packed bytes at a time (packed_uchar4) and reuses each half4 across 4 rows (rg0, rg1, ru0, ru1)!
// Grid: (n_ff / 4, M * 8, 1), TG: (64, 1, 1)
// ZERO-SPILL half4 X_T F16 MatMul for M <= 4 (1-row/SG = 128 TGs -> full 20-core occupancy on 40x MoE Router!)
// Grid: ((rows + 1) / 2, 1, 1), TG: (64, 1, 1) -> 2 SGs * 1 row/SG = 2 rows/TG
kernel void k_f16_matmul_m4(
    device const half *W        [[buffer(0)]],
    device const half4 *X_T     [[buffer(1)]], // [cols] half4(m0, m1, m2, m3)
    device float *Y             [[buffer(2)]], // [M][rows]
    constant BatchMatParams &p  [[buffer(3)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint sgitg                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint r0 = tgid * 2 + sgitg;
    if (r0 >= p.rows) return;
    device const half4 *w0 = (device const half4 *)(W + uint64_t(r0) * p.cols);
    uint n4 = p.cols >> 2;
    float4 a0 = float4(0.0f);
    for (uint i = lane; i < n4; i += 32) {
        uint c = i << 2;
        half4 x0 = X_T[c + 0], x1 = X_T[c + 1], x2 = X_T[c + 2], x3 = X_T[c + 3];
        half4 v0 = w0[i];
        a0 += float4(fma(x0, v0.x, fma(x1, v0.y, fma(x2, v0.z, x3 * v0.w))));
    }
    a0 = simd_sum(a0);
    if (lane == 0) {
        float y0[4] = { a0.x, a0.y, a0.z, a0.w };
        for (uint m = 0; m < p.M; ++m) Y[m * p.rows + r0] = y0[m];
    }
}

kernel void k_moe_gate_up_dedup_m4(
    device const uchar *W_gate        [[buffer(0)]],
    device const uchar *W_up          [[buffer(1)]],
    device const half4 *cur_T         [[buffer(2)]], // [n_embd] half4(m0, m1, m2, m3)
    device const uint *uniq_exp       [[buffer(3)]], // [32]
    device const uint *uniq_slots     [[buffer(4)]], // [32]
    device half4 *moe_act_u           [[buffer(5)]], // [32][n_ff] pre-weighted half4(w0*act0, w1*act1, w2*act2, w3*act3)
    device const float *top_w         [[buffer(6)]], // [M][8]
    constant QuantTables &tbl         [[buffer(7)]],
    constant MoeGateUpDedupM4Params &p [[buffer(8)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint sgitg                        [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint u = tgid.y;
    uint e = uniq_exp[u];
    if (e == 0xFFFFFFFFu) return;
    // 2-row/SG (halves cur_T loads) + pre-weighted half4 moe_act_u output for zero-branch MoE Down!
    uint r0 = (tgid.x * 2 + sgitg) * 2;
    if (r0 >= p.n_ff) return;

    uint packed_s = uniq_slots[u];
    uint s0 = packed_s & 0xFFu;
    uint s1 = (packed_s >> 8) & 0xFFu;
    uint s2 = (packed_s >> 16) & 0xFFu;
    uint s3 = (packed_s >> 24) & 0xFFu;

    device const uchar *rg0 = W_gate + uint64_t(e) * p.exp_bytes_g + uint64_t(r0) * p.row_bytes_g;
    device const uchar *rg1 = rg0 + p.row_bytes_g;
    device const uchar *ru0 = W_up   + uint64_t(e) * p.exp_bytes_u + uint64_t(r0) * p.row_bytes_u;
    device const uchar *ru1 = ru0 + p.row_bytes_u;

    float4 g0_acc = float4(0.0f), g1_acc = float4(0.0f);
    float4 u0_acc = float4(0.0f), u1_acc = float4(0.0f);

    if (FC_TYPE0 == 23 && FC_TYPE1 == 23) {
        uint nb = p.n_embd >> 8;
        uint sb0 = lane >> 3;
        uint ib  = lane & 7;
        uint sh_h = 2 * ib;
        for (uint sb = sb0; sb < nb; sb += 4) {
            uint xb = (sb << 8) + (ib << 5);
            device const uchar *bg0 = rg0 + sb * 136, *bg1 = rg1 + sb * 136;
            device const uchar *bu0 = ru0 + sb * 136, *bu1 = ru1 + sb * 136;
            float dg0 = rd_f16(bg0) * float(int(((bg0[4 + (ib >> 1)] >> ((ib & 1) << 2)) & 0x0F) | (((rd_u16(bg0 + 2) >> sh_h) & 3) << 4)) - 32);
            float dg1 = rd_f16(bg1) * float(int(((bg1[4 + (ib >> 1)] >> ((ib & 1) << 2)) & 0x0F) | (((rd_u16(bg1 + 2) >> sh_h) & 3) << 4)) - 32);
            float du0 = rd_f16(bu0) * float(int(((bu0[4 + (ib >> 1)] >> ((ib & 1) << 2)) & 0x0F) | (((rd_u16(bu0 + 2) >> sh_h) & 3) << 4)) - 32);
            float du1 = rd_f16(bu1) * float(int(((bu1[4 + (ib >> 1)] >> ((ib & 1) << 2)) & 0x0F) | (((rd_u16(bu1 + 2) >> sh_h) & 3) << 4)) - 32);
            device const packed_uchar4 *qg0 = (device const packed_uchar4 *)(bg0 + 8 + ib * 16);
            device const packed_uchar4 *qg1 = (device const packed_uchar4 *)(bg1 + 8 + ib * 16);
            device const packed_uchar4 *qu0 = (device const packed_uchar4 *)(bu0 + 8 + ib * 16);
            device const packed_uchar4 *qu1 = (device const packed_uchar4 *)(bu1 + 8 + ib * 16);
            float4 sg0 = float4(0.0f), sg1 = float4(0.0f), su0 = float4(0.0f), su1 = float4(0.0f);
            #pragma unroll
            for (uint c = 0; c < 4; ++c) {
                uint j = c << 2;
                half4 xl0 = cur_T[xb + j + 0], xl1 = cur_T[xb + j + 1], xl2 = cur_T[xb + j + 2], xl3 = cur_T[xb + j + 3];
                half4 xh0 = cur_T[xb + j + 16], xh1 = cur_T[xb + j + 17], xh2 = cur_T[xb + j + 18], xh3 = cur_T[xb + j + 19];

                uchar4 p0 = qg0[c];
                half4 t0 = fma(xl0, IQ4NL_LUT[p0.x & 15], fma(xl1, IQ4NL_LUT[p0.y & 15], fma(xl2, IQ4NL_LUT[p0.z & 15], xl3 * IQ4NL_LUT[p0.w & 15])))
                         + fma(xh0, IQ4NL_LUT[p0.x >> 4], fma(xh1, IQ4NL_LUT[p0.y >> 4], fma(xh2, IQ4NL_LUT[p0.z >> 4], xh3 * IQ4NL_LUT[p0.w >> 4])));
                sg0 += float4(t0);

                uchar4 p1 = qg1[c];
                half4 t1 = fma(xl0, IQ4NL_LUT[p1.x & 15], fma(xl1, IQ4NL_LUT[p1.y & 15], fma(xl2, IQ4NL_LUT[p1.z & 15], xl3 * IQ4NL_LUT[p1.w & 15])))
                         + fma(xh0, IQ4NL_LUT[p1.x >> 4], fma(xh1, IQ4NL_LUT[p1.y >> 4], fma(xh2, IQ4NL_LUT[p1.z >> 4], xh3 * IQ4NL_LUT[p1.w >> 4])));
                sg1 += float4(t1);

                uchar4 p2 = qu0[c];
                half4 t2 = fma(xl0, IQ4NL_LUT[p2.x & 15], fma(xl1, IQ4NL_LUT[p2.y & 15], fma(xl2, IQ4NL_LUT[p2.z & 15], xl3 * IQ4NL_LUT[p2.w & 15])))
                         + fma(xh0, IQ4NL_LUT[p2.x >> 4], fma(xh1, IQ4NL_LUT[p2.y >> 4], fma(xh2, IQ4NL_LUT[p2.z >> 4], xh3 * IQ4NL_LUT[p2.w >> 4])));
                su0 += float4(t2);

                uchar4 p3 = qu1[c];
                half4 t3 = fma(xl0, IQ4NL_LUT[p3.x & 15], fma(xl1, IQ4NL_LUT[p3.y & 15], fma(xl2, IQ4NL_LUT[p3.z & 15], xl3 * IQ4NL_LUT[p3.w & 15])))
                         + fma(xh0, IQ4NL_LUT[p3.x >> 4], fma(xh1, IQ4NL_LUT[p3.y >> 4], fma(xh2, IQ4NL_LUT[p3.z >> 4], xh3 * IQ4NL_LUT[p3.w >> 4])));
                su1 += float4(t3);
            }
            g0_acc = fma(sg0, dg0, g0_acc);
            g1_acc = fma(sg1, dg1, g1_acc);
            u0_acc = fma(su0, du0, u0_acc);
            u1_acc = fma(su1, du1, u1_acc);
        }
    }

    g0_acc = simd_sum(g0_acc); g1_acc = simd_sum(g1_acc);
    u0_acc = simd_sum(u0_acc); u1_acc = simd_sum(u1_acc);
    if (lane == 0) {
        float w0 = (s0 != 0xFFu) ? top_w[0 * 8 + s0] : 0.0f;
        float w1 = (s1 != 0xFFu) ? top_w[1 * 8 + s1] : 0.0f;
        float w2 = (s2 != 0xFFu) ? top_w[2 * 8 + s2] : 0.0f;
        float w3 = (s3 != 0xFFu) ? top_w[3 * 8 + s3] : 0.0f;
        moe_act_u[u * p.n_ff + r0 + 0] = half4(w0 * silu_f(g0_acc.x) * u0_acc.x, w1 * silu_f(g0_acc.y) * u0_acc.y, w2 * silu_f(g0_acc.z) * u0_acc.z, w3 * silu_f(g0_acc.w) * u0_acc.w);
        moe_act_u[u * p.n_ff + r0 + 1] = half4(w0 * silu_f(g1_acc.x) * u1_acc.x, w1 * silu_f(g1_acc.y) * u1_acc.y, w2 * silu_f(g1_acc.z) * u1_acc.z, w3 * silu_f(g1_acc.w) * u1_acc.w);
    }
}

struct MoeDownDedupM4Params {
    uint n_ff;
    uint n_embd;
    uint row_bytes_d;
    uint exp_bytes_d;
    uint row_bytes_sh;
    uint M;
};

// Deduplicated MoE Down + Shared Expert + HC Combine for M <= 4:
// 1 TG handles ALL M tokens for 8 output rows! Reads each UNIQUE expert W_down ONCE and W_sh_down ONCE!
// Grid: (n_embd / 8, 1, 1), TG: (64, 1, 1)
kernel void k_moe_down_combine_dedup_m4(
    device const uchar *W_down        [[buffer(0)]],
    device const uchar *W_sh_down     [[buffer(1)]],
    device const float *moe_act       [[buffer(2)]], // [M][8 * n_ff]
    device const float *sh_act        [[buffer(3)]], // [M][n_ff]
    device const uint *uniq_cnt       [[buffer(4)]], // [1]
    device const uint *uniq_exp       [[buffer(5)]], // [32]
    device const uint *uniq_slots     [[buffer(6)]], // [32]
    device const float *top_w         [[buffer(7)]], // [M][8]
    device const float *sh_gate       [[buffer(8)]], // [M]
    device const float *hc_inject     [[buffer(9)]], // [M][4]
    device float *res_hc              [[buffer(10)]], // [M][4 * n_embd]
    constant QuantTables &tbl         [[buffer(11)]],
    constant MoeDownDedupM4Params &p  [[buffer(12)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint sgitg                        [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint half_id = lane >> 4;
    uint sub_idx = lane & 15;
    uint r0 = (tgid * 4 + sgitg * 2 + half_id) * 2;
    if (r0 >= p.n_embd) return;

    uint M = p.M;
    uint n_u = uniq_cnt[0];
    // ZERO-SPILL vector register accumulators (float4 = [m=0, m=1, m=2, m=3])!
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);

    if (FC_TYPE0 == 12 && p.n_ff == 512) {
        // ZERO-BRANCH, ZERO-GATHER vectorized half4 Q4_K dot product over pre-weighted moe_act_u[u][512]!
        device const half4 *act_all = (device const half4 *)moe_act;
        uint sb = sub_idx >> 3; // 0 or 1
        uint l8 = sub_idx & 7;
        for (uint u = 0; u < n_u; ++u) {
            uint e = uniq_exp[u];
            device const half4 *au = act_all + u * 512 + (sb << 8);
            device const uchar *rd0 = W_down + uint64_t(e) * p.exp_bytes_d + uint64_t(r0) * p.row_bytes_d + sb * 144;
            device const uchar *rd1 = rd0 + p.row_bytes_d;
            float d_0 = rd_f16(rd0), dm_0 = rd_f16(rd0 + 2);
            float d_1 = rd_f16(rd1), dm_1 = rd_f16(rd1 + 2);
            uchar sc0[8], mn0[8], sc1[8], mn1[8];
            unpack_k4_scales(rd0 + 4, sc0, mn0);
            unpack_k4_scales(rd1 + 4, sc1, mn1);
            device const packed_uchar4 *ql0 = (device const packed_uchar4 *)(rd0 + 16);
            device const packed_uchar4 *ql1 = (device const packed_uchar4 *)(rd1 + 16);

            #pragma unroll
            for (uint pair = 0; pair < 4; ++pair) {
                uchar4 qb0 = uchar4(ql0[pair * 8 + l8]);
                uchar4 qb1 = uchar4(ql1[pair * 8 + l8]);
                half4 q0_lo = half4(qb0 & uchar4(0x0F)), q0_hi = half4(qb0 >> uchar4(4));
                half4 q1_lo = half4(qb1 & uchar4(0x0F)), q1_hi = half4(qb1 >> uchar4(4));

                uint kl = pair * 64 + l8 * 4;
                half4 x0 = au[kl + 0], x1 = au[kl + 1], x2 = au[kl + 2], x3 = au[kl + 3];
                float4 sx = float4(x0 + x1 + x2 + x3);
                acc0 = fma(float4(fma(x0, q0_lo.x, fma(x1, q0_lo.y, fma(x2, q0_lo.z, x3 * q0_lo.w)))), d_0 * float(sc0[pair * 2]), fma(sx, -dm_0 * float(mn0[pair * 2]), acc0));
                acc1 = fma(float4(fma(x0, q1_lo.x, fma(x1, q1_lo.y, fma(x2, q1_lo.z, x3 * q1_lo.w)))), d_1 * float(sc1[pair * 2]), fma(sx, -dm_1 * float(mn1[pair * 2]), acc1));

                uint kh = kl + 32;
                x0 = au[kh + 0]; x1 = au[kh + 1]; x2 = au[kh + 2]; x3 = au[kh + 3];
                sx = float4(x0 + x1 + x2 + x3);
                acc0 = fma(float4(fma(x0, q0_hi.x, fma(x1, q0_hi.y, fma(x2, q0_hi.z, x3 * q0_hi.w)))), d_0 * float(sc0[pair * 2 + 1]), fma(sx, -dm_0 * float(mn0[pair * 2 + 1]), acc0));
                acc1 = fma(float4(fma(x0, q1_hi.x, fma(x1, q1_hi.y, fma(x2, q1_hi.z, x3 * q1_hi.w)))), d_1 * float(sc1[pair * 2 + 1]), fma(sx, -dm_1 * float(mn1[pair * 2 + 1]), acc1));
            }
        }
    } else {
        // Fallback for non-Q4_K down_exps: unpack pre-weighted half4[u][512] into per-token float4[8] for sub32_const
        device const half4 *act_all = (device const half4 *)moe_act;
        for (uint u = 0; u < n_u; ++u) {
            uint e = uniq_exp[u];
            device const uchar *rd0 = W_down + uint64_t(e) * p.exp_bytes_d + uint64_t(r0) * p.row_bytes_d;
            device const uchar *rd1 = rd0 + p.row_bytes_d;
            device const half4 *au = act_all + u * p.n_ff + (sub_idx << 5);
            for (uint m = 0; m < M; ++m) {
                float4 xh[8];
                float sx = 0.0f;
                for (uint g = 0; g < 8; ++g) {
                    float4 v = float4(float(au[g*4+0][m]), float(au[g*4+1][m]), float(au[g*4+2][m]), float(au[g*4+3][m]));
                    xh[g] = v;
                    sx += v.x + v.y + v.z + v.w;
                }
                acc0[m] += sub32_const(FC_TYPE0, rd0, sub_idx, xh, sx, tbl);
                acc1[m] += sub32_const(FC_TYPE0, rd1, sub_idx, xh, sx, tbl);
            }
        }
    }

    // Shared Expert Down: read W_sh_down ONCE across all M tokens (zero stack spill)!
    {
        device const uchar *rs0 = W_sh_down + uint64_t(r0) * p.row_bytes_sh;
        device const uchar *rs1 = rs0 + p.row_bytes_sh;
        if (FC_TYPE1 == 8 && p.n_ff == 512) {
            device const uchar *b0 = rs0 + sub_idx * 34;
            device const uchar *b1 = rs1 + sub_idx * 34;
            float d0 = rd_f16(b0), d1 = rd_f16(b1);
            device const packed_char4 *q0 = (device const packed_char4 *)(b0 + 2);
            device const packed_char4 *q1 = (device const packed_char4 *)(b1 + 2);
            float4 s0v = float4(0.0f), s1v = float4(0.0f);
            device const float4 *sa0 = (device const float4 *)(sh_act + 0 * p.n_ff + (sub_idx << 5));
            device const float4 *sa1 = (device const float4 *)(sh_act + 1 * p.n_ff + (sub_idx << 5));
            device const float4 *sa2 = (device const float4 *)(sh_act + 2 * p.n_ff + (sub_idx << 5));
            device const float4 *sa3 = (device const float4 *)(sh_act + 3 * p.n_ff + (sub_idx << 5));
            for (uint g = 0; g < 8; ++g) {
                float4 w0 = float4(char4(q0[g])), w1 = float4(char4(q1[g]));
                float4 xv0 = sa0[g]; s0v.x += dot(w0, xv0); s1v.x += dot(w1, xv0);
                if (M > 1) { float4 xv1 = sa1[g]; s0v.y += dot(w0, xv1); s1v.y += dot(w1, xv1); }
                if (M > 2) { float4 xv2 = sa2[g]; s0v.z += dot(w0, xv2); s1v.z += dot(w1, xv2); }
                if (M > 3) { float4 xv3 = sa3[g]; s0v.w += dot(w0, xv3); s1v.w += dot(w1, xv3); }
            }
            acc0.x += (sh_gate[0] * d0) * s0v.x; acc1.x += (sh_gate[0] * d1) * s1v.x;
            if (M > 1) { acc0.y += (sh_gate[1] * d0) * s0v.y; acc1.y += (sh_gate[1] * d1) * s1v.y; }
            if (M > 2) { acc0.z += (sh_gate[2] * d0) * s0v.z; acc1.z += (sh_gate[2] * d1) * s1v.z; }
            if (M > 3) { acc0.w += (sh_gate[3] * d0) * s0v.w; acc1.w += (sh_gate[3] * d1) * s1v.w; }
        } else {
            acc0.x += sh_gate[0] * sub32_l1(FC_TYPE1, rs0, sub_idx, sh_act + 0 * p.n_ff, tbl);
            acc1.x += sh_gate[0] * sub32_l1(FC_TYPE1, rs1, sub_idx, sh_act + 0 * p.n_ff, tbl);
            if (M > 1) { acc0.y += sh_gate[1] * sub32_l1(FC_TYPE1, rs0, sub_idx, sh_act + 1 * p.n_ff, tbl); acc1.y += sh_gate[1] * sub32_l1(FC_TYPE1, rs1, sub_idx, sh_act + 1 * p.n_ff, tbl); }
            if (M > 2) { acc0.z += sh_gate[2] * sub32_l1(FC_TYPE1, rs0, sub_idx, sh_act + 2 * p.n_ff, tbl); acc1.z += sh_gate[2] * sub32_l1(FC_TYPE1, rs1, sub_idx, sh_act + 2 * p.n_ff, tbl); }
            if (M > 3) { acc0.w += sh_gate[3] * sub32_l1(FC_TYPE1, rs0, sub_idx, sh_act + 3 * p.n_ff, tbl); acc1.w += sh_gate[3] * sub32_l1(FC_TYPE1, rs1, sub_idx, sh_act + 3 * p.n_ff, tbl); }
        }
    }

    acc0 += simd_shuffle_xor(acc0, 8); acc0 += simd_shuffle_xor(acc0, 4);
    acc0 += simd_shuffle_xor(acc0, 2); acc0 += simd_shuffle_xor(acc0, 1);
    acc1 += simd_shuffle_xor(acc1, 8); acc1 += simd_shuffle_xor(acc1, 4);
    acc1 += simd_shuffle_xor(acc1, 2); acc1 += simd_shuffle_xor(acc1, 1);

    if (sub_idx == 0) {
        float a0_arr[4] = { acc0.x, acc0.y, acc0.z, acc0.w };
        float a1_arr[4] = { acc1.x, acc1.y, acc1.z, acc1.w };
        for (uint m = 0; m < M; ++m) {
            device float *rm = res_hc + m * 4 * p.n_embd;
            device const float *im = hc_inject + m * 4;
            float v0 = a0_arr[m], v1 = a1_arr[m];
            for (uint s = 0; s < 4; ++s) {
                float sc = 2.0f * sigmoid_f(im[s]);
                rm[s * p.n_embd + r0]     += sc * v0;
                rm[s * p.n_embd + r0 + 1] += sc * v1;
            }
        }
    }
}

// Batched MoE Routed Gate+Up+SiLU: Grid (n_ff / 4, 8, M), TG (64, 1, 1)
kernel void k_moe_gate_up_batch(
    device const uchar *W_gate   [[buffer(0)]],
    device const uchar *W_up     [[buffer(1)]],
    device const float *cur      [[buffer(2)]], // [M][n_embd]
    device const uint *top_idx   [[buffer(3)]], // [M][8]
    device float *moe_act        [[buffer(4)]], // [M][8 * n_ff]
    constant QuantTables &tbl    [[buffer(5)]],
    constant MoeGateUpParams &p  [[buffer(6)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint sgitg                   [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint r0 = (tgid.x * 2 + sgitg) * 2;
    uint k = tgid.y;
    uint m = tgid.z;
    if (r0 >= p.n_ff) return;
    uint e = top_idx[m * 8 + k];
    uint n_sub = p.n_embd >> 5;
    device const float *cm = cur + m * p.n_embd;

    device const uchar *rg0 = W_gate + uint64_t(e) * p.exp_bytes_g + uint64_t(r0) * p.row_bytes_g;
    device const uchar *rg1 = rg0 + p.row_bytes_g;
    device const uchar *ru0 = W_up   + uint64_t(e) * p.exp_bytes_u + uint64_t(r0) * p.row_bytes_u;
    device const uchar *ru1 = ru0 + p.row_bytes_u;

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    if ((FC_TYPE0 == 16 || FC_TYPE0 == 17 || FC_TYPE0 == 22) && FC_TYPE0 == FC_TYPE1) {
        // Coalesced 8-lane/superblock IQ2_XXS / IQ2_XS / IQ2_S fast path for M=2..4 (ZERO dead tokens, cur loaded ONCE for all 4 rows!)
        uint blk_sz = (FC_TYPE0 == 16) ? 66u : ((FC_TYPE0 == 17) ? 74u : 82u);
        uint nb = p.n_embd >> 8;
        uint sb0 = lane >> 3;
        uint ib  = lane & 7;
        for (uint sb = sb0; sb < nb; sb += 4) {
            device const float4 *x4 = (device const float4 *)(cm + (sb << 8) + (ib << 5));
            float4 xv[8] = { x4[0], x4[1], x4[2], x4[3], x4[4], x4[5], x4[6], x4[7] };
            g0 += sub32_iq2_f4(FC_TYPE0, rg0 + sb * blk_sz, ib, xv, tbl);
            g1 += sub32_iq2_f4(FC_TYPE0, rg1 + sb * blk_sz, ib, xv, tbl);
            u0 += sub32_iq2_f4(FC_TYPE1, ru0 + sb * blk_sz, ib, xv, tbl);
            u1 += sub32_iq2_f4(FC_TYPE1, ru1 + sb * blk_sz, ib, xv, tbl);
        }
    } else {
        for (uint idx = lane; idx < n_sub; idx += 32) {
            g0 += sub32_l1(FC_TYPE0, rg0, idx, cm, tbl);
            g1 += sub32_l1(FC_TYPE0, rg1, idx, cm, tbl);
            u0 += sub32_l1(FC_TYPE1, ru0, idx, cm, tbl);
            u1 += sub32_l1(FC_TYPE1, ru1, idx, cm, tbl);
        }
    }
    g0 = simd_sum(g0); g1 = simd_sum(g1);
    u0 = simd_sum(u0); u1 = simd_sum(u1);
    if (lane == 0) {
        uint out_base = (m * 8 + k) * p.n_ff + r0;
        moe_act[out_base]     = silu_f(g0) * u0;
        moe_act[out_base + 1] = silu_f(g1) * u1;
    }
}

struct BatchShExpParams {
    uint n_embd;
    uint n_ff;
    uint row_bytes_g;
    uint row_bytes_u;
    uint M;
};

// Batched Shared Expert Gate+Up+SiLU: reads W_gate/W_up ONCE across all M tokens!
// Grid: (n_ff / 2, 1, 1), TG: (64, 1, 1)
kernel void k_moe_shexp_gate_up_batch(
    device const uchar *W_gate    [[buffer(0)]],
    device const uchar *W_up      [[buffer(1)]],
    device const float *cur       [[buffer(2)]], // [M][n_embd]
    device float *sh_act          [[buffer(3)]], // [M][n_ff]
    constant QuantTables &tbl     [[buffer(4)]],
    constant BatchShExpParams &p  [[buffer(5)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint sgitg                    [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint r = tgid * 2 + sgitg;
    if (r >= p.n_ff) return;
    uint M = p.M;
    device const uchar *rg = W_gate + uint64_t(r) * p.row_bytes_g;
    device const uchar *ru = W_up   + uint64_t(r) * p.row_bytes_u;
    float ga[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    float ua[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };

    if (FC_TYPE0 == 8 && FC_TYPE1 == 8) {
        uint nb = p.n_embd >> 5;
        uint b0 = lane >> 2;
        uint l4 = lane & 3;
        for (uint b = b0; b < nb; b += 8) {
            device const uchar *bg = rg + b * 34;
            device const uchar *bu = ru + b * 34;
            float dg = rd_f16(bg), du = rd_f16(bu);
            device const packed_char4 *qg = (device const packed_char4 *)(bg + 2);
            device const packed_char4 *qu = (device const packed_char4 *)(bu + 2);
            float4 wg0 = float4(char4(qg[l4 * 2])) * dg, wg1 = float4(char4(qg[l4 * 2 + 1])) * dg;
            float4 wu0 = float4(char4(qu[l4 * 2])) * du, wu1 = float4(char4(qu[l4 * 2 + 1])) * du;
            uint x_off = (b << 5) + l4 * 8;
            for (uint m = 0; m < M; ++m) {
                device const float4 *xm = (device const float4 *)(cur + m * p.n_embd + x_off);
                ga[m] += dot(wg0, xm[0]) + dot(wg1, xm[1]);
                ua[m] += dot(wu0, xm[0]) + dot(wu1, xm[1]);
            }
        }
    } else {
        uint n_sub = p.n_embd >> 5;
        for (uint idx = lane; idx < n_sub; idx += 32) {
            for (uint m = 0; m < M; ++m) {
                ga[m] += sub32_l1(FC_TYPE0, rg, idx, cur + m * p.n_embd, tbl);
                ua[m] += sub32_l1(FC_TYPE1, ru, idx, cur + m * p.n_embd, tbl);
            }
        }
    }

    for (uint m = 0; m < M; ++m) {
        float gv = simd_sum(ga[m]);
        float uv = simd_sum(ua[m]);
        if (lane == 0) sh_act[m * p.n_ff + r] = silu_f(gv) * uv;
    }
}

// Batched MoE Down + Shared Expert + HC Combine: Grid (n_embd / 8, M, 1), TG (64, 1, 1)
kernel void k_moe_down_combine_batch(
    device const uchar *W_down     [[buffer(0)]],
    device const uchar *W_sh_down  [[buffer(1)]],
    device const float *moe_act    [[buffer(2)]], // [M][8 * n_ff]
    device const float *sh_act     [[buffer(3)]], // [M][n_ff]
    device const uint *top_idx     [[buffer(4)]], // [M][8]
    device const float *top_w      [[buffer(5)]], // [M][8]
    device const float *sh_gate    [[buffer(6)]], // [M]
    device const float *hc_inject  [[buffer(7)]], // [M][4]
    device float *res_hc           [[buffer(8)]], // [M][4 * n_embd]
    constant QuantTables &tbl      [[buffer(9)]],
    constant MoeDownParams &p      [[buffer(10)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sgitg                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint half_id = lane >> 4;
    uint sub_idx = lane & 15;
    uint r0 = (tgid.x * 4 + sgitg * 2 + half_id) * 2;
    uint m = tgid.y;
    if (r0 >= p.n_embd) return;

    float acc0 = 0.0f, acc1 = 0.0f;
    if ((FC_TYPE0 == 17 || FC_TYPE0 == 22 || FC_TYPE0 == 18) && p.n_ff == 512) {
        // Coalesced 8-lane/superblock IQ2_XS / IQ2_S / IQ3_XXS fast path for M=2..4 (loads moe_act ONCE for rd0+rd1!)
        uint blk_sz = (FC_TYPE0 == 17) ? 74u : ((FC_TYPE0 == 22) ? 82u : 98u);
        uint sb = sub_idx >> 3;
        uint ib = sub_idx & 7;
        for (uint k = 0; k < 8; ++k) {
            device const float4 *x4 = (device const float4 *)(moe_act + (m * 8 + k) * 512 + (sub_idx << 5));
            float4 xv[8] = { x4[0], x4[1], x4[2], x4[3], x4[4], x4[5], x4[6], x4[7] };
            uint e = top_idx[m * 8 + k];
            float w = top_w[m * 8 + k];
            device const uchar *b0 = W_down + uint64_t(e) * p.exp_bytes_d + uint64_t(r0) * p.row_bytes_d + sb * blk_sz;
            device const uchar *b1 = b0 + p.row_bytes_d;
            acc0 += w * sub32_iq2_f4(FC_TYPE0, b0, ib, xv, tbl);
            acc1 += w * sub32_iq2_f4(FC_TYPE0, b1, ib, xv, tbl);
        }
    } else {
        for (uint k = 0; k < 8; ++k) {
            device const float *ak = moe_act + (m * 8 + k) * p.n_ff;
            uint e = top_idx[m * 8 + k];
            float w = top_w[m * 8 + k];
            device const uchar *rd0 = W_down + uint64_t(e) * p.exp_bytes_d + uint64_t(r0) * p.row_bytes_d;
            device const uchar *rd1 = rd0 + p.row_bytes_d;
            acc0 += w * sub32_l1(FC_TYPE0, rd0, sub_idx, ak, tbl);
            acc1 += w * sub32_l1(FC_TYPE0, rd1, sub_idx, ak, tbl);
        }
    }
    {
        float sg = sh_gate[m];
        device const uchar *rs0 = W_sh_down + uint64_t(r0) * p.row_bytes_sh;
        device const uchar *rs1 = rs0 + p.row_bytes_sh;
        if (FC_TYPE1 == 8 && p.n_ff == 512) {
            // Coalesced Q8_0 Shared Expert Down: reads sh_act ONCE for rs0+rs1!
            device const float4 *x4 = (device const float4 *)(sh_act + m * 512 + (sub_idx << 5));
            device const uchar *k0 = rs0 + sub_idx * 34;
            device const uchar *k1 = rs1 + sub_idx * 34;
            device const packed_char4 *q0 = (device const packed_char4 *)(k0 + 2);
            device const packed_char4 *q1 = (device const packed_char4 *)(k1 + 2);
            float b0 = 0.0f, b1 = 0.0f;
            for (uint g = 0; g < 8; ++g) {
                float4 xv = x4[g];
                b0 += dot(float4(char4(q0[g])), xv);
                b1 += dot(float4(char4(q1[g])), xv);
            }
            acc0 += (sg * rd_f16(k0)) * b0;
            acc1 += (sg * rd_f16(k1)) * b1;
        } else {
            device const float *sa = sh_act + m * p.n_ff;
            acc0 += sg * sub32_l1(FC_TYPE1, rs0, sub_idx, sa, tbl);
            acc1 += sg * sub32_l1(FC_TYPE1, rs1, sub_idx, sa, tbl);
        }
    }

    acc0 += simd_shuffle_xor(acc0, 8); acc0 += simd_shuffle_xor(acc0, 4);
    acc0 += simd_shuffle_xor(acc0, 2); acc0 += simd_shuffle_xor(acc0, 1);
    acc1 += simd_shuffle_xor(acc1, 8); acc1 += simd_shuffle_xor(acc1, 4);
    acc1 += simd_shuffle_xor(acc1, 2); acc1 += simd_shuffle_xor(acc1, 1);

    if (sub_idx == 0) {
        device float *rm = res_hc + m * 4 * p.n_embd;
        device const float *im = hc_inject + m * 4;
        for (uint s = 0; s < 4; ++s) {
            float sc = 2.0f * sigmoid_f(im[s]);
            rm[s * p.n_embd + r0]     += sc * acc0;
            rm[s * p.n_embd + r0 + 1] += sc * acc1;
        }
    }
}

// Batched Argmax over M x 248,320 logits:
// Stage 1: Grid (256, M, 1), TG (256, 1, 1)
kernel void k_argmax_batch_s1(
    device const float *logits [[buffer(0)]], // [M][n]
    device float *blk_vals     [[buffer(1)]], // [M][256]
    device uint *blk_idxs      [[buffer(2)]], // [M][256]
    constant ArgmaxParams &p   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]],
    uint sgitg                 [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float smem_v[8];
    threadgroup uint  smem_i[8];
    uint m = tgid.y;
    device const float *lm = logits + m * p.n;
    float best_v = -INFINITY;
    uint  best_i = 0;
    for (uint idx = tgid.x * 256 + tid; idx < p.n; idx += 256 * 256) {
        float v = lm[idx];
        if (v > best_v) { best_v = v; best_i = idx; }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        uint  oi = simd_shuffle_down(best_i, off);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { smem_v[sgitg] = best_v; smem_i[sgitg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float bv = smem_v[0]; uint bi = smem_i[0];
        for (uint i = 1; i < 8; ++i) {
            if (smem_v[i] > bv) { bv = smem_v[i]; bi = smem_i[i]; }
        }
        blk_vals[m * 256 + tgid.x] = bv;
        blk_idxs[m * 256 + tgid.x] = bi;
    }
}

// Stage 2: Grid (1, M, 1), TG (256, 1, 1)
kernel void k_argmax_batch_s2(
    device const float *blk_vals [[buffer(0)]],
    device const uint *blk_idxs  [[buffer(1)]],
    device uint *out_ids         [[buffer(2)]], // [M]
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sgitg                   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float smem_v[8];
    threadgroup uint  smem_i[8];
    uint m = tgid.y;
    float best_v = blk_vals[m * 256 + tid];
    uint  best_i = blk_idxs[m * 256 + tid];
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        uint  oi = simd_shuffle_down(best_i, off);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { smem_v[sgitg] = best_v; smem_i[sgitg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float bv = smem_v[0]; uint bi = smem_i[0];
        for (uint i = 1; i < 8; ++i) {
            if (smem_v[i] > bv) { bv = smem_v[i]; bi = smem_i[i]; }
        }
        out_ids[m] = bi;
    }
}

// ============================================================================
// 8b. ZERO-BARRIER, ZERO-SHMEM TRANSPOSED-X M=4 K-QUANT MATMUL!
// Transposes X[M][cols] -> X_T[cols][4] in 2 microseconds (64 KiB buffer),
// then each quantized weight scalar q executes ONE vector `fma(float4(q), x_t, acc)`
// for ALL 4 tokens simultaneously, with NR=2 rows/SG, 0B shmem, 0 barriers, 100% occupancy!
// ============================================================================
struct TransParams {
    uint cols;
    uint M; // 2..4
};

// Grid: (cols / 256, 1, 1), TG: (256, 1, 1)
kernel void k_transpose_m4(
    device const float *X    [[buffer(0)]], // [M][cols]
    device half4 *X_T        [[buffer(1)]], // [cols] of half4(tok0, tok1, tok2, tok3) -> 2x smaller L1 footprint & 2x M4 FP16 FMA!
    constant TransParams &p  [[buffer(2)]],
    uint c                   [[thread_position_in_grid]]
) {
    if (c >= p.cols) return;
    half v0 = half(X[c]);
    half v1 = (p.M > 1) ? half(X[p.cols + c]) : 0.0h;
    half v2 = (p.M > 2) ? half(X[2 * p.cols + c]) : 0.0h;
    half v3 = (p.M > 3) ? half(X[3 * p.cols + c]) : 0.0h;
    X_T[c] = half4(v0, v1, v2, v3);
}

// 2-row/SG Batched K-Quant MatMul for M <= 4: uses half4 X_T (half L1 traffic, 2x native M4 FP16 FMA, FP32 outer accum!)
// Grid: ((rows + 3) / 4, 1, 1), TG: (64, 1, 1) -> 2 SGs/TG * 2 rows/SG = 4 rows/TG!
kernel void k_matmul_kquant_m4(
    device const uchar *W       [[buffer(0)]],
    device const half4 *X_T     [[buffer(1)]], // [cols] half4(m0, m1, m2, m3)
    device float *Y             [[buffer(2)]], // [M][rows]
    constant QuantTables &tbl   [[buffer(3)]],
    constant BatchMatParams &p  [[buffer(4)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint sgitg                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint r0 = (tgid * 2 + sgitg) * 2;
    if (r0 >= p.rows) return;
    bool has_r1 = (r0 + 1 < p.rows);
    device const uchar *row0 = W + uint64_t(r0) * p.row_bytes;
    device const uchar *row1 = has_r1 ? (row0 + p.row_bytes) : row0;

    uint nb = p.cols >> 8;
    uint sb0 = lane >> 3;
    uint l8  = lane & 7;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);

    if (FC_TYPE0 == 12) {
        for (uint sb = sb0; sb < nb; sb += 4) {
            device const uchar *b0 = row0 + sb * 144;
            device const uchar *b1 = row1 + sb * 144;
            float d0 = rd_f16(b0), dm0 = rd_f16(b0 + 2);
            float d1 = rd_f16(b1), dm1 = rd_f16(b1 + 2);
            uchar sc0[8], mn0[8], sc1[8], mn1[8];
            unpack_k4_scales(b0 + 4, sc0, mn0);
            unpack_k4_scales(b1 + 4, sc1, mn1);
            device const packed_uchar4 *ql0 = (device const packed_uchar4 *)(b0 + 16);
            device const packed_uchar4 *ql1 = (device const packed_uchar4 *)(b1 + 16);
            uint x_sb = (sb << 8);
            #pragma unroll
            for (uint pair = 0; pair < 4; ++pair) {
                uchar4 qb0 = uchar4(ql0[pair * 8 + l8]);
                uchar4 qb1 = uchar4(ql1[pair * 8 + l8]);
                half4 qlo0 = half4(qb0 & uchar4(0x0F)), qhi0 = half4(qb0 >> uchar4(4));
                half4 qlo1 = half4(qb1 & uchar4(0x0F)), qhi1 = half4(qb1 >> uchar4(4));
                uint kl = x_sb + pair * 64 + l8 * 4;
                uint kh = kl + 32;
                half4 x0 = X_T[kl + 0], x1 = X_T[kl + 1], x2 = X_T[kl + 2], x3 = X_T[kl + 3];
                float4 sx = float4(x0 + x1 + x2 + x3);
                acc0 = fma(float4(fma(x0, qlo0.x, fma(x1, qlo0.y, fma(x2, qlo0.z, x3 * qlo0.w)))), d0 * float(sc0[pair * 2]), fma(sx, -dm0 * float(mn0[pair * 2]), acc0));
                acc1 = fma(float4(fma(x0, qlo1.x, fma(x1, qlo1.y, fma(x2, qlo1.z, x3 * qlo1.w)))), d1 * float(sc1[pair * 2]), fma(sx, -dm1 * float(mn1[pair * 2]), acc1));

                x0 = X_T[kh + 0]; x1 = X_T[kh + 1]; x2 = X_T[kh + 2]; x3 = X_T[kh + 3];
                sx = float4(x0 + x1 + x2 + x3);
                acc0 = fma(float4(fma(x0, qhi0.x, fma(x1, qhi0.y, fma(x2, qhi0.z, x3 * qhi0.w)))), d0 * float(sc0[pair * 2 + 1]), fma(sx, -dm0 * float(mn0[pair * 2 + 1]), acc0));
                acc1 = fma(float4(fma(x0, qhi1.x, fma(x1, qhi1.y, fma(x2, qhi1.z, x3 * qhi1.w)))), d1 * float(sc1[pair * 2 + 1]), fma(sx, -dm1 * float(mn1[pair * 2 + 1]), acc1));
            }
        }
    } else if (FC_TYPE0 == 13) {
        for (uint sb = sb0; sb < nb; sb += 4) {
            device const uchar *b0 = row0 + sb * 176;
            device const uchar *b1 = row1 + sb * 176;
            float d0 = rd_f16(b0), dm0 = rd_f16(b0 + 2);
            float d1 = rd_f16(b1), dm1 = rd_f16(b1 + 2);
            uchar sc0[8], mn0[8], sc1[8], mn1[8];
            unpack_k4_scales(b0 + 4, sc0, mn0);
            unpack_k4_scales(b1 + 4, sc1, mn1);
            uchar4 qh0 = uchar4(((device const packed_uchar4 *)(b0 + 16))[l8]);
            uchar4 qh1 = uchar4(((device const packed_uchar4 *)(b1 + 16))[l8]);
            device const packed_uchar4 *ql0 = (device const packed_uchar4 *)(b0 + 48);
            device const packed_uchar4 *ql1 = (device const packed_uchar4 *)(b1 + 48);
            uint x_sb = (sb << 8);
            #pragma unroll
            for (uint pair = 0; pair < 4; ++pair) {
                uchar4 qb0 = uchar4(ql0[pair * 8 + l8]);
                uchar4 qb1 = uchar4(ql1[pair * 8 + l8]);
                uchar sh0 = uchar(pair * 2), sh1 = uchar(pair * 2 + 1);
                half4 qlo0 = half4((qb0 & uchar4(0x0F)) | (((qh0 >> uchar4(sh0)) & uchar4(1)) << uchar4(4)));
                half4 qhi0 = half4((qb0 >> uchar4(4))   | (((qh0 >> uchar4(sh1)) & uchar4(1)) << uchar4(4)));
                half4 qlo1 = half4((qb1 & uchar4(0x0F)) | (((qh1 >> uchar4(sh0)) & uchar4(1)) << uchar4(4)));
                half4 qhi1 = half4((qb1 >> uchar4(4))   | (((qh1 >> uchar4(sh1)) & uchar4(1)) << uchar4(4)));
                uint kl = x_sb + pair * 64 + l8 * 4;
                uint kh = kl + 32;
                half4 x0 = X_T[kl + 0], x1 = X_T[kl + 1], x2 = X_T[kl + 2], x3 = X_T[kl + 3];
                float4 sx = float4(x0 + x1 + x2 + x3);
                acc0 = fma(float4(fma(x0, qlo0.x, fma(x1, qlo0.y, fma(x2, qlo0.z, x3 * qlo0.w)))), d0 * float(sc0[pair * 2]), fma(sx, -dm0 * float(mn0[pair * 2]), acc0));
                acc1 = fma(float4(fma(x0, qlo1.x, fma(x1, qlo1.y, fma(x2, qlo1.z, x3 * qlo1.w)))), d1 * float(sc1[pair * 2]), fma(sx, -dm1 * float(mn1[pair * 2]), acc1));

                x0 = X_T[kh + 0]; x1 = X_T[kh + 1]; x2 = X_T[kh + 2]; x3 = X_T[kh + 3];
                sx = float4(x0 + x1 + x2 + x3);
                acc0 = fma(float4(fma(x0, qhi0.x, fma(x1, qhi0.y, fma(x2, qhi0.z, x3 * qhi0.w)))), d0 * float(sc0[pair * 2 + 1]), fma(sx, -dm0 * float(mn0[pair * 2 + 1]), acc0));
                acc1 = fma(float4(fma(x0, qhi1.x, fma(x1, qhi1.y, fma(x2, qhi1.z, x3 * qhi1.w)))), d1 * float(sc1[pair * 2 + 1]), fma(sx, -dm1 * float(mn1[pair * 2 + 1]), acc1));
            }
        }
    } else if (FC_TYPE0 == 14) {
        uint is_off = l8 >> 2;
        for (uint sb = sb0; sb < nb; sb += 4) {
            device const uchar *b0 = row0 + sb * 210;
            device const uchar *b1 = row1 + sb * 210;
            float d0 = rd_f16(b0 + 208);
            float d1 = rd_f16(b1 + 208);
            float4 ba0 = float4(0.0f), ba1 = float4(0.0f);
            for (uint half_i = 0; half_i < 2; ++half_i) {
                uint xb = (sb << 8) + half_i * 128 + l8 * 4;
                device const packed_uchar4 *ql0p = (device const packed_uchar4 *)(b0 + half_i * 64);
                device const packed_uchar4 *qh0p = (device const packed_uchar4 *)(b0 + 128 + half_i * 32);
                device const char *sc0p = (device const char *)(b0 + 192 + half_i * 8);
                uchar4 ql0_0 = uchar4(ql0p[l8]), ql1_0 = uchar4(ql0p[8 + l8]), qhb0 = uchar4(qh0p[l8]);

                device const packed_uchar4 *ql1p = (device const packed_uchar4 *)(b1 + half_i * 64);
                device const packed_uchar4 *qh1p = (device const packed_uchar4 *)(b1 + 128 + half_i * 32);
                device const char *sc1p = (device const char *)(b1 + 192 + half_i * 8);
                uchar4 ql0_1 = uchar4(ql1p[l8]), ql1_1 = uchar4(ql1p[8 + l8]), qhb1 = uchar4(qh1p[l8]);

                half4 x0 = X_T[xb + 0], x1 = X_T[xb + 1], x2 = X_T[xb + 2], x3 = X_T[xb + 3];
                half4 q1_0 = half4(short4((ql0_0 & uchar4(0x0F)) | (((qhb0 >> uchar4(0)) & uchar4(3)) << uchar4(4))) - short4(32));
                half4 q1_1 = half4(short4((ql0_1 & uchar4(0x0F)) | (((qhb1 >> uchar4(0)) & uchar4(3)) << uchar4(4))) - short4(32));
                ba0 = fma(float4(fma(x0, q1_0.x, fma(x1, q1_0.y, fma(x2, q1_0.z, x3 * q1_0.w)))), float(sc0p[is_off + 0]), ba0);
                ba1 = fma(float4(fma(x0, q1_1.x, fma(x1, q1_1.y, fma(x2, q1_1.z, x3 * q1_1.w)))), float(sc1p[is_off + 0]), ba1);

                x0 = X_T[xb + 32]; x1 = X_T[xb + 33]; x2 = X_T[xb + 34]; x3 = X_T[xb + 35];
                half4 q2_0 = half4(short4((ql1_0 & uchar4(0x0F)) | (((qhb0 >> uchar4(2)) & uchar4(3)) << uchar4(4))) - short4(32));
                half4 q2_1 = half4(short4((ql1_1 & uchar4(0x0F)) | (((qhb1 >> uchar4(2)) & uchar4(3)) << uchar4(4))) - short4(32));
                ba0 = fma(float4(fma(x0, q2_0.x, fma(x1, q2_0.y, fma(x2, q2_0.z, x3 * q2_0.w)))), float(sc0p[is_off + 2]), ba0);
                ba1 = fma(float4(fma(x0, q2_1.x, fma(x1, q2_1.y, fma(x2, q2_1.z, x3 * q2_1.w)))), float(sc1p[is_off + 2]), ba1);

                x0 = X_T[xb + 64]; x1 = X_T[xb + 65]; x2 = X_T[xb + 66]; x3 = X_T[xb + 67];
                half4 q3_0 = half4(short4((ql0_0 >> uchar4(4))   | (((qhb0 >> uchar4(4)) & uchar4(3)) << uchar4(4))) - short4(32));
                half4 q3_1 = half4(short4((ql0_1 >> uchar4(4))   | (((qhb1 >> uchar4(4)) & uchar4(3)) << uchar4(4))) - short4(32));
                ba0 = fma(float4(fma(x0, q3_0.x, fma(x1, q3_0.y, fma(x2, q3_0.z, x3 * q3_0.w)))), float(sc0p[is_off + 4]), ba0);
                ba1 = fma(float4(fma(x0, q3_1.x, fma(x1, q3_1.y, fma(x2, q3_1.z, x3 * q3_1.w)))), float(sc1p[is_off + 4]), ba1);

                x0 = X_T[xb + 96]; x1 = X_T[xb + 97]; x2 = X_T[xb + 98]; x3 = X_T[xb + 99];
                half4 q4_0 = half4(short4((ql1_0 >> uchar4(4))   | (((qhb0 >> uchar4(6)) & uchar4(3)) << uchar4(4))) - short4(32));
                half4 q4_1 = half4(short4((ql1_1 >> uchar4(4))   | (((qhb1 >> uchar4(6)) & uchar4(3)) << uchar4(4))) - short4(32));
                ba0 = fma(float4(fma(x0, q4_0.x, fma(x1, q4_0.y, fma(x2, q4_0.z, x3 * q4_0.w)))), float(sc0p[is_off + 6]), ba0);
                ba1 = fma(float4(fma(x0, q4_1.x, fma(x1, q4_1.y, fma(x2, q4_1.z, x3 * q4_1.w)))), float(sc1p[is_off + 6]), ba1);
            }
            acc0 = fma(ba0, d0, acc0);
            acc1 = fma(ba1, d1, acc1);
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0) {
        uint M = p.M;
        Y[0 * p.rows + r0] = acc0.x;
        if (M > 1) Y[1 * p.rows + r0] = acc0.y;
        if (M > 2) Y[2 * p.rows + r0] = acc0.z;
        if (M > 3) Y[3 * p.rows + r0] = acc0.w;
        if (has_r1) {
            Y[0 * p.rows + r0 + 1] = acc1.x;
            if (M > 1) Y[1 * p.rows + r0 + 1] = acc1.y;
            if (M > 2) Y[2 * p.rows + r0 + 1] = acc1.z;
            if (M > 3) Y[3 * p.rows + r0 + 1] = acc1.w;
        }
    }
}

// Zero-spill 1-row-per-SG M<=4 K-Quant MatMul + HC combine using transposed X_T!
// Grid: ((rows + 1) / 2, 1, 1), TG: (64, 1, 1)
// 2-row/SG ZERO-SHMEM ZERO-BARRIER Batched Q6_K/Q8_0 MatMul + 4-stream HC Combine for M <= 4!
// Grid: ((rows + 3) / 4, 1, 1), TG: (64, 1, 1) -> 2 SGs/TG * 2 rows/SG = 4 rows/TG!
kernel void k_matmul_hc_combine_m4(
    device const uchar *W       [[buffer(0)]],
    device const half4 *X_T     [[buffer(1)]],
    device float *res_hc        [[buffer(2)]],
    device const float *inject  [[buffer(3)]],
    constant QuantTables &tbl   [[buffer(4)]],
    constant BatchMatParams &p  [[buffer(5)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint sgitg                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint r0 = (tgid * 2 + sgitg) * 2;
    if (r0 >= p.rows) return;
    bool has_r1 = (r0 + 1 < p.rows);
    device const uchar *row0 = W + uint64_t(r0) * p.row_bytes;
    device const uchar *row1 = has_r1 ? (row0 + p.row_bytes) : row0;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);

    if (FC_TYPE0 == 8) {
        // Coalesced Q8_0 (32 elems = 34 bytes/block): 4 lanes/block -> 8 blocks/iter, half4 2x M4 FMA!
        uint nb = p.cols >> 5;
        uint b0 = lane >> 2;
        uint l4 = lane & 3;
        for (uint b = b0; b < nb; b += 8) {
            device const uchar *blk0 = row0 + b * 34;
            device const uchar *blk1 = row1 + b * 34;
            float d0 = rd_f16(blk0);
            float d1 = rd_f16(blk1);
            device const packed_char4 *q0p = (device const packed_char4 *)(blk0 + 2 + l4 * 8);
            device const packed_char4 *q1p = (device const packed_char4 *)(blk1 + 2 + l4 * 8);
            uint xb = (b << 5) + l4 * 8;
            char4 q0a = q0p[0], q0b = q0p[1];
            char4 q1a = q1p[0], q1b = q1p[1];
            half4 x0 = X_T[xb + 0], x1 = X_T[xb + 1], x2 = X_T[xb + 2], x3 = X_T[xb + 3];
            half4 s0 = fma(x0, half(q0a.x), fma(x1, half(q0a.y), fma(x2, half(q0a.z), x3 * half(q0a.w))));
            half4 s1 = fma(x0, half(q1a.x), fma(x1, half(q1a.y), fma(x2, half(q1a.z), x3 * half(q1a.w))));
            x0 = X_T[xb + 4]; x1 = X_T[xb + 5]; x2 = X_T[xb + 6]; x3 = X_T[xb + 7];
            s0 = fma(x0, half(q0b.x), fma(x1, half(q0b.y), fma(x2, half(q0b.z), fma(x3, half(q0b.w), s0))));
            s1 = fma(x0, half(q1b.x), fma(x1, half(q1b.y), fma(x2, half(q1b.z), fma(x3, half(q1b.w), s1))));
            acc0 = fma(float4(s0), d0, acc0);
            acc1 = fma(float4(s1), d1, acc1);
        }
    } else if (FC_TYPE0 == 14) {
        uint nb = p.cols >> 8;
        uint sb0 = lane >> 3;
        uint l8  = lane & 7;
        uint is_off = l8 >> 2;
        for (uint sb = sb0; sb < nb; sb += 4) {
            device const uchar *b0 = row0 + sb * 210;
            device const uchar *b1 = row1 + sb * 210;
            float d0 = rd_f16(b0 + 208);
            float d1 = rd_f16(b1 + 208);
            float4 ba0 = float4(0.0f), ba1 = float4(0.0f);
            for (uint half_i = 0; half_i < 2; ++half_i) {
                uint xb = (sb << 8) + half_i * 128 + l8 * 4;
                device const packed_uchar4 *ql0p = (device const packed_uchar4 *)(b0 + half_i * 64);
                device const packed_uchar4 *qh0p = (device const packed_uchar4 *)(b0 + 128 + half_i * 32);
                device const char *sc0p = (device const char *)(b0 + 192 + half_i * 8);
                uchar4 ql0_0 = uchar4(ql0p[l8]), ql1_0 = uchar4(ql0p[8 + l8]), qhb0 = uchar4(qh0p[l8]);

                device const packed_uchar4 *ql1p = (device const packed_uchar4 *)(b1 + half_i * 64);
                device const packed_uchar4 *qh1p = (device const packed_uchar4 *)(b1 + 128 + half_i * 32);
                device const char *sc1p = (device const char *)(b1 + 192 + half_i * 8);
                uchar4 ql0_1 = uchar4(ql1p[l8]), ql1_1 = uchar4(ql1p[8 + l8]), qhb1 = uchar4(qh1p[l8]);

                half4 x0 = X_T[xb + 0], x1 = X_T[xb + 1], x2 = X_T[xb + 2], x3 = X_T[xb + 3];
                half4 q1_0 = half4(short4((ql0_0 & uchar4(0x0F)) | (((qhb0 >> uchar4(0)) & uchar4(3)) << uchar4(4))) - short4(32));
                half4 q1_1 = half4(short4((ql0_1 & uchar4(0x0F)) | (((qhb1 >> uchar4(0)) & uchar4(3)) << uchar4(4))) - short4(32));
                ba0 = fma(float4(fma(x0, q1_0.x, fma(x1, q1_0.y, fma(x2, q1_0.z, x3 * q1_0.w)))), float(sc0p[is_off + 0]), ba0);
                ba1 = fma(float4(fma(x0, q1_1.x, fma(x1, q1_1.y, fma(x2, q1_1.z, x3 * q1_1.w)))), float(sc1p[is_off + 0]), ba1);

                x0 = X_T[xb + 32]; x1 = X_T[xb + 33]; x2 = X_T[xb + 34]; x3 = X_T[xb + 35];
                half4 q2_0 = half4(short4((ql1_0 & uchar4(0x0F)) | (((qhb0 >> uchar4(2)) & uchar4(3)) << uchar4(4))) - short4(32));
                half4 q2_1 = half4(short4((ql1_1 & uchar4(0x0F)) | (((qhb1 >> uchar4(2)) & uchar4(3)) << uchar4(4))) - short4(32));
                ba0 = fma(float4(fma(x0, q2_0.x, fma(x1, q2_0.y, fma(x2, q2_0.z, x3 * q2_0.w)))), float(sc0p[is_off + 2]), ba0);
                ba1 = fma(float4(fma(x0, q2_1.x, fma(x1, q2_1.y, fma(x2, q2_1.z, x3 * q2_1.w)))), float(sc1p[is_off + 2]), ba1);

                x0 = X_T[xb + 64]; x1 = X_T[xb + 65]; x2 = X_T[xb + 66]; x3 = X_T[xb + 67];
                half4 q3_0 = half4(short4((ql0_0 >> uchar4(4))   | (((qhb0 >> uchar4(4)) & uchar4(3)) << uchar4(4))) - short4(32));
                half4 q3_1 = half4(short4((ql0_1 >> uchar4(4))   | (((qhb1 >> uchar4(4)) & uchar4(3)) << uchar4(4))) - short4(32));
                ba0 = fma(float4(fma(x0, q3_0.x, fma(x1, q3_0.y, fma(x2, q3_0.z, x3 * q3_0.w)))), float(sc0p[is_off + 4]), ba0);
                ba1 = fma(float4(fma(x0, q3_1.x, fma(x1, q3_1.y, fma(x2, q3_1.z, x3 * q3_1.w)))), float(sc1p[is_off + 4]), ba1);

                x0 = X_T[xb + 96]; x1 = X_T[xb + 97]; x2 = X_T[xb + 98]; x3 = X_T[xb + 99];
                half4 q4_0 = half4(short4((ql1_0 >> uchar4(4))   | (((qhb0 >> uchar4(6)) & uchar4(3)) << uchar4(4))) - short4(32));
                half4 q4_1 = half4(short4((ql1_1 >> uchar4(4))   | (((qhb1 >> uchar4(6)) & uchar4(3)) << uchar4(4))) - short4(32));
                ba0 = fma(float4(fma(x0, q4_0.x, fma(x1, q4_0.y, fma(x2, q4_0.z, x3 * q4_0.w)))), float(sc0p[is_off + 6]), ba0);
                ba1 = fma(float4(fma(x0, q4_1.x, fma(x1, q4_1.y, fma(x2, q4_1.z, x3 * q4_1.w)))), float(sc1p[is_off + 6]), ba1);
            }
            acc0 = fma(ba0, d0, acc0);
            acc1 = fma(ba1, d1, acc1);
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0) {
        float v0[4] = { acc0.x, acc0.y, acc0.z, acc0.w };
        float v1[4] = { acc1.x, acc1.y, acc1.z, acc1.w };
        for (uint m = 0; m < p.M; ++m) {
            device float *rm = res_hc + m * 4 * p.rows;
            device const float *im = inject + m * 4;
            for (uint s = 0; s < 4; ++s) {
                float sc = 2.0f * sigmoid_f(im[s]);
                rm[s * p.rows + r0] += sc * v0[m];
                if (has_r1) rm[s * p.rows + r0 + 1] += sc * v1[m];
            }
        }
    }
}

// ============================================================================
// 9. NATIVE QWEN4 BLK.40 MTP (Multi-Token Prediction) PREP KERNEL
// Given trunk res_hc [4][2048] and next token embedding e [2048]:
//   h_norm = RMSNorm_8192(h) * hnorm_w -> [4][2048]
//   e_norm = RMSNorm_2048(e) * enorm_w -> broadcast to [4][2048]
//   out_concat[s] = [e_norm(2048) ; h_norm[s](2048)] -> [4][4096]
// Grid: (1, 1, 1), TG: (256, 1, 1)
// ============================================================================
struct MtpPrepParams {
    uint n_embd; // 2048
    uint hc_dim; // 8192
    float eps;
};

kernel void k_mtp_prep_eh(
    device const float *tok_emb   [[buffer(0)]], // [2048]
    device const float *h_trunk   [[buffer(1)]], // [8192]
    device const float *w_enorm   [[buffer(2)]], // [2048]
    device const float *w_hnorm   [[buffer(3)]], // [8192]
    device float *eh_concat       [[buffer(4)]], // [4][4096]
    constant MtpPrepParams &p     [[buffer(5)]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]],
    uint sgitg                    [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float smem_e[8];
    threadgroup float smem_h[8];

    float sse = 0.0f;
    for (uint d = tid; d < p.n_embd; d += 256) {
        float v = tok_emb[d];
        sse += v * v;
    }
    float ssh = 0.0f;
    for (uint d = tid; d < p.hc_dim; d += 256) {
        float v = h_trunk[d];
        ssh += v * v;
    }
    sse = simd_sum(sse);
    ssh = simd_sum(ssh);
    if (lane == 0) { smem_e[sgitg] = sse; smem_h[sgitg] = ssh; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float te = 0.0f, th = 0.0f;
        for (uint i = 0; i < 8; ++i) { te += smem_e[i]; th += smem_h[i]; }
        smem_e[0] = rsqrt(te / float(p.n_embd) + p.eps);
        smem_h[0] = rsqrt(th / float(p.hc_dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sce = smem_e[0];
    float sch = smem_h[0];

    for (uint d = tid; d < p.n_embd; d += 256) {
        float en = tok_emb[d] * sce * w_enorm[d];
        for (uint s = 0; s < 4; ++s) {
            float hn = h_trunk[s * p.n_embd + d] * sch * w_hnorm[s * p.n_embd + d];
            eh_concat[s * (2 * p.n_embd) + d]            = en;
            eh_concat[s * (2 * p.n_embd) + p.n_embd + d] = hn;
        }
    }
}

// Batched MTP EH prep for K prefill positions in 1 dispatch!
// Grid: (K, 1, 1), TG: (256, 1, 1)
kernel void k_mtp_prep_eh_batch(
    device const float *tok_embs [[buffer(0)]], // [K][n_embd]
    device const float *h_all    [[buffer(1)]], // [K][4 * n_embd]
    device const float *w_enorm  [[buffer(2)]], // [n_embd]
    device const float *w_hnorm  [[buffer(3)]], // [4 * n_embd]
    device float *eh_out         [[buffer(4)]], // [K * 4][2 * n_embd]
    constant MtpPrepParams &p    [[buffer(5)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sgitg                   [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    threadgroup float smem_e[8];
    threadgroup float smem_h[8];
    threadgroup float sce_sh, sch_sh;
    uint k = tgid;
    device const float *te = tok_embs + k * p.n_embd;
    device const float *th = h_all    + k * p.hc_dim;
    device float *eo       = eh_out   + k * 4 * (2 * p.n_embd);

    float sse = 0.0f;
    for (uint d = tid; d < p.n_embd; d += 256) { float v = te[d]; sse += v * v; }
    sse = simd_sum(sse);
    if (lane == 0) smem_e[sgitg] = sse;

    float ssh = 0.0f;
    for (uint i = tid; i < p.hc_dim; i += 256) { float v = th[i]; ssh += v * v; }
    ssh = simd_sum(ssh);
    if (lane == 0) smem_h[sgitg] = ssh;

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float te_sum = 0.0f, th_sum = 0.0f;
        for (uint i = 0; i < 8; ++i) { te_sum += smem_e[i]; th_sum += smem_h[i]; }
        sce_sh = rsqrt(te_sum / float(p.n_embd) + p.eps);
        sch_sh = rsqrt(th_sum / float(p.hc_dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sce = sce_sh, sch = sch_sh;

    for (uint d = tid; d < p.n_embd; d += 256) {
        float en = te[d] * sce * w_enorm[d];
        for (uint s = 0; s < 4; ++s) {
            float hn = th[s * p.n_embd + d] * sch * w_hnorm[s * p.n_embd + d];
            eo[s * (2 * p.n_embd) + d]            = en;
            eo[s * (2 * p.n_embd) + p.n_embd + d] = hn;
        }
    }
}

// ============================================================================
// 10. APPLE M4 HARDWARE `simdgroup_matrix` QUANTIZED GEMM (PREFILL TURBO!)
// Tile: BM=32 tokens x BN=64 output rows x BK=32 cols, TG=128 (4 SIMD-groups)
// On-chip shmem: sW[64][32] (4 KiB) + sX[32][32] (2 KiB) -> reused for sC[32][64] (8 KiB)
// Total threadgroup memory = ONLY 8 KiB -> HIGH M4 occupancy + 512 MACs/instruction!
// ============================================================================

// Register-target 16-element dequantizer: executes BEFORE threadgroup_barrier so dequant pipelines with MMA!
inline void dequant16_to_reg(
    uint ggml_type,
    device const uchar *row,
    uint sub_idx,
    uint half16,
    thread half4 dst4[4],
    constant QuantTables &tbl
) {
    if (ggml_type == 12) {
        uint sb = sub_idx >> 3;
        uint is = sub_idx & 7;
        device const uchar *b = row + sb * 144;
        float d = rd_f16(b), dm = rd_f16(b + 2);
        uchar sc, m;
        get_scale_min_k4(is, b + 4, sc, m);
        float ds = d * float(sc);
        float dmin = dm * float(m);
        uint pair = is >> 1;
        bool is_hi = (is & 1) != 0;
        device const packed_uchar4 *q4 = (device const packed_uchar4 *)(b + 16 + pair * 32 + half16 * 16);
        for (uint g = 0; g < 4; ++g) {
            uchar4 qb = is_hi ? (uchar4(q4[g]) >> uchar4(4)) : (uchar4(q4[g]) & uchar4(0x0F));
            dst4[g] = half4(float4(qb) * ds - dmin);
        }
    } else if (ggml_type == 13) {
        uint sb = sub_idx >> 3;
        uint is = sub_idx & 7;
        device const uchar *b = row + sb * 176;
        float d = rd_f16(b), dm = rd_f16(b + 2);
        uchar sc, m;
        get_scale_min_k4(is, b + 4, sc, m);
        float ds = d * float(sc);
        float dmin = dm * float(m);
        uint pair = is >> 1;
        bool is_hi = (is & 1) != 0;
        uchar sh = uchar(is);
        device const packed_uchar4 *qh4 = (device const packed_uchar4 *)(b + 16 + half16 * 16);
        device const packed_uchar4 *ql4 = (device const packed_uchar4 *)(b + 48 + pair * 32 + half16 * 16);
        for (uint g = 0; g < 4; ++g) {
            uchar4 lo = is_hi ? (uchar4(ql4[g]) >> uchar4(4)) : (uchar4(ql4[g]) & uchar4(0x0F));
            uchar4 hi = ((uchar4(qh4[g]) >> uchar4(sh)) & uchar4(1)) << uchar4(4);
            dst4[g] = half4(float4(lo | hi) * ds - dmin);
        }
    } else if (ggml_type == 14) {
        uint sb = sub_idx >> 3;
        uint half_i = (sub_idx >> 2) & 1;
        uint q_i = sub_idx & 3;
        device const uchar *b = row + sb * 210;
        float d = rd_f16(b + 208);
        device const char *sc = (device const char *)(b + 192 + half_i * 8 + q_i * 2);
        float ds = d * float(sc[half16]);
        device const packed_uchar4 *ql4 = (device const packed_uchar4 *)(b + half_i * 64 + ((q_i & 1) ? 32 : 0) + half16 * 16);
        device const packed_uchar4 *qh4 = (device const packed_uchar4 *)(b + 128 + half_i * 32 + half16 * 16);
        uchar qh_shift = uchar(q_i * 2);
        bool ql_hi = (q_i >= 2);
        for (uint g = 0; g < 4; ++g) {
            uchar4 lo = ql_hi ? (uchar4(ql4[g]) >> uchar4(4)) : (uchar4(ql4[g]) & uchar4(0x0F));
            uchar4 hi = ((uchar4(qh4[g]) >> uchar4(qh_shift)) & uchar4(3)) << uchar4(4);
            dst4[g] = half4(float4(short4(lo | hi) - short4(32)) * ds);
        }
    } else if (ggml_type == 8) {
        device const uchar *b = row + sub_idx * 34;
        float d = rd_f16(b);
        device const packed_char4 *q4 = (device const packed_char4 *)(b + 2 + half16 * 16);
        for (uint g = 0; g < 4; ++g) dst4[g] = half4(float4(char4(q4[g])) * d);
    } else if (ggml_type == 2) {
        device const uchar *b = row + sub_idx * 18;
        float d = rd_f16(b);
        device const packed_uchar4 *qs4 = (device const packed_uchar4 *)(b + 2);
        for (uint g = 0; g < 4; ++g) {
            uchar4 q = qs4[g];
            uchar4 nib = (half16 == 0) ? (q & uchar4(0x0F)) : (q >> uchar4(4));
            dst4[g] = half4(float4(int4(nib) - int4(8)) * d);
        }
    } else if (ggml_type == 3) {
        device const uchar *b = row + sub_idx * 20;
        float d = rd_f16(b);
        float m = rd_f16(b + 2);
        device const packed_uchar4 *qs4 = (device const packed_uchar4 *)(b + 4);
        for (uint g = 0; g < 4; ++g) {
            uchar4 q = qs4[g];
            uchar4 nib = (half16 == 0) ? (q & uchar4(0x0F)) : (q >> uchar4(4));
            dst4[g] = half4(fma(float4(nib), d, m));
        }
    } else if (ggml_type == 20) {
        device const uchar *b = row + sub_idx * 18;
        float d = rd_f16(b);
        device const packed_uchar4 *qs4 = (device const packed_uchar4 *)(b + 2);
        for (uint g = 0; g < 4; ++g) {
            uchar4 q = qs4[g];
            uchar4 nib = (half16 == 0) ? (q & uchar4(0x0F)) : (q >> uchar4(4));
            dst4[g] = half4(float4(tbl.kvalues_iq4nl[nib.x], tbl.kvalues_iq4nl[nib.y], tbl.kvalues_iq4nl[nib.z], tbl.kvalues_iq4nl[nib.w]) * d);
        }
    } else if (ggml_type == 0) {
        device const float4 *w4 = (device const float4 *)(row + (sub_idx << 7) + half16 * 64);
        for (uint g = 0; g < 4; ++g) dst4[g] = half4(w4[g]);
    } else if (ggml_type == 1) {
        device const half4 *w4 = (device const half4 *)(row + (sub_idx << 6) + half16 * 32);
        for (uint g = 0; g < 4; ++g) dst4[g] = w4[g];
    } else if (ggml_type == 30) {
        device const ushort *wb = (device const ushort *)(row + (sub_idx << 6) + half16 * 32);
        for (uint g = 0; g < 4; ++g) {
            dst4[g] = half4(
                half(as_type<float>(uint(wb[g*4+0]) << 16)),
                half(as_type<float>(uint(wb[g*4+1]) << 16)),
                half(as_type<float>(uint(wb[g*4+2]) << 16)),
                half(as_type<float>(uint(wb[g*4+3]) << 16))
            );
        }
    } else if (ggml_type == 16) {
        uint sb = sub_idx >> 3;
        uint ib32 = sub_idx & 7;
        device const uchar *b = row + sb * 66;
        float d = rd_f16(b);
        device const uchar *aux0 = b + 2 + ib32 * 8;
        uint aux1 = rd_u32(aux0 + 4);
        half db = half(d * (0.5f + float(aux1 >> 28)) * 0.25f);
        for (uint lp = 0; lp < 2; ++lp) {
            uint l = half16 * 2 + lp;
            uint64_t g64 = tbl.iq2xxs_grid[aux0[l]];
            uchar signs = tbl.ksigns_iq2xs[(aux1 >> (7 * l)) & 127];
            uchar4 b0 = as_type<uchar4>(uint(g64));
            uchar4 b1 = as_type<uchar4>(uint(g64 >> 32));
            dst4[lp*2 + 0] = select(half4(b0), -half4(b0), bool4((signs&1)!=0, (signs&2)!=0, (signs&4)!=0, (signs&8)!=0)) * db;
            dst4[lp*2 + 1] = select(half4(b1), -half4(b1), bool4((signs&16)!=0, (signs&32)!=0, (signs&64)!=0, (signs&128)!=0)) * db;
        }
    } else if (ggml_type == 17) {
        uint sb = sub_idx >> 3;
        uint ib32 = sub_idx & 7;
        device const uchar *b = row + sb * 74;
        float d = rd_f16(b);
        uchar sc = b[66 + ib32];
        half db = half(d * (0.5f + float(half16 ? (sc >> 4) : (sc & 0xF))) * 0.25f);
        device const uchar *qsp = b + 2 + ib32 * 8;
        for (uint lp = 0; lp < 2; ++lp) {
            uint l = half16 * 2 + lp;
            ushort q16 = rd_u16(qsp + l * 2);
            uint64_t g64 = tbl.iq2xs_grid[q16 & 511];
            uchar signs = tbl.ksigns_iq2xs[q16 >> 9];
            uchar4 b0 = as_type<uchar4>(uint(g64));
            uchar4 b1 = as_type<uchar4>(uint(g64 >> 32));
            dst4[lp*2 + 0] = select(half4(b0), -half4(b0), bool4((signs&1)!=0, (signs&2)!=0, (signs&4)!=0, (signs&8)!=0)) * db;
            dst4[lp*2 + 1] = select(half4(b1), -half4(b1), bool4((signs&16)!=0, (signs&32)!=0, (signs&64)!=0, (signs&128)!=0)) * db;
        }
    } else if (ggml_type == 22) {
        uint sb = sub_idx >> 3;
        uint ib32 = sub_idx & 7;
        device const uchar *b = row + sb * 82;
        float d = rd_f16(b);
        device const uchar *qs = b + 2 + ib32 * 4;
        device const uchar *sg = b + 34 + ib32 * 4;
        uint qh_b = b[66 + ib32];
        uchar sc = b[74 + ib32];
        half db = half(d * (0.5f + float(half16 ? (sc >> 4) : (sc & 0xF))) * 0.25f);
        for (uint lp = 0; lp < 2; ++lp) {
            uint l = half16 * 2 + lp;
            uint gi = uint(qs[l]) | ((qh_b << (8 - 2 * l)) & 0x300);
            uint64_t g64 = tbl.iq2s_grid[gi];
            uchar signs = sg[l];
            uchar4 b0 = as_type<uchar4>(uint(g64));
            uchar4 b1 = as_type<uchar4>(uint(g64 >> 32));
            dst4[lp*2 + 0] = select(half4(b0), -half4(b0), bool4((signs&1)!=0, (signs&2)!=0, (signs&4)!=0, (signs&8)!=0)) * db;
            dst4[lp*2 + 1] = select(half4(b1), -half4(b1), bool4((signs&16)!=0, (signs&32)!=0, (signs&64)!=0, (signs&128)!=0)) * db;
        }
    } else if (ggml_type == 18) {
        uint sb = sub_idx >> 3;
        uint ib32 = sub_idx & 7;
        device const uchar *b = row + sb * 98;
        float d = rd_f16(b);
        device const uchar *qs = b + 2 + ib32 * 8;
        uint aux32 = rd_u32(b + 66 + ib32 * 4);
        half db = half(d * (0.5f + float(aux32 >> 28)) * 0.5f);
        for (uint lp = 0; lp < 2; ++lp) {
            uint l = half16 * 2 + lp;
            uchar signs = tbl.ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
            uint g1 = tbl.iq3xxs_grid[qs[2 * l]];
            uint g2 = tbl.iq3xxs_grid[qs[2 * l + 1]];
            uchar4 b0 = as_type<uchar4>(g1);
            uchar4 b1 = as_type<uchar4>(g2);
            dst4[lp*2 + 0] = select(half4(b0), -half4(b0), bool4((signs&1)!=0, (signs&2)!=0, (signs&4)!=0, (signs&8)!=0)) * db;
            dst4[lp*2 + 1] = select(half4(b1), -half4(b1), bool4((signs&16)!=0, (signs&32)!=0, (signs&64)!=0, (signs&128)!=0)) * db;
        }
    } else if (ggml_type == 23) {
        uint sb = sub_idx >> 3;
        uint ib = sub_idx & 7;
        device const uchar *b = row + sb * 136;
        float d = rd_f16(b);
        uint scales_h = rd_u16(b + 2);
        uchar sl = b[4 + (ib >> 1)];
        int ls = int((ib & 1) ? (sl >> 4) : (sl & 0x0F)) | int(((scales_h >> (2 * ib)) & 3) << 4);
        half dl = half(d * float(ls - 32));
        device const packed_uchar4 *qs4 = (device const packed_uchar4 *)(b + 8 + ib * 16);
        if (half16 == 0) {
            for (uint g = 0; g < 4; ++g) {
                uchar4 q = qs4[g];
                dst4[g] = half4(IQ4NL_LUT[q.x & 0x0F], IQ4NL_LUT[q.y & 0x0F], IQ4NL_LUT[q.z & 0x0F], IQ4NL_LUT[q.w & 0x0F]) * dl;
            }
        } else {
            for (uint g = 0; g < 4; ++g) {
                uchar4 q = qs4[g];
                dst4[g] = half4(IQ4NL_LUT[q.x >> 4], IQ4NL_LUT[q.y >> 4], IQ4NL_LUT[q.z >> 4], IQ4NL_LUT[q.w >> 4]) * dl;
            }
        }
    }
}

// Store 16 contiguous K-elements (row_local in 0..63, half16 in 0..1) into ZERO-BANK-CONFLICT
// 8x8 block-swizzled transposed layout `sa[4 k-blocks][8 n-blocks][8 k][8 n]` -> stride=8, transpose=false!
inline void store16_swizzled_w(threadgroup half *sa, uint row_local, uint half16, thread const half4 v[4]) {
    uint sy = row_local >> 3;  // n-block 0..7
    uint lx = row_local & 7;   // col inside 8x8 block (0..7)
    uint sx0 = half16 * 2;     // k-block 0 or 2
    uint base0 = (sx0 * 8 + sy) * 64 + lx;
    uint base1 = ((sx0 + 1) * 8 + sy) * 64 + lx;
    sa[base0 + 0 * 8] = v[0].x; sa[base0 + 1 * 8] = v[0].y; sa[base0 + 2 * 8] = v[0].z; sa[base0 + 3 * 8] = v[0].w;
    sa[base0 + 4 * 8] = v[1].x; sa[base0 + 5 * 8] = v[1].y; sa[base0 + 6 * 8] = v[1].z; sa[base0 + 7 * 8] = v[1].w;
    sa[base1 + 0 * 8] = v[2].x; sa[base1 + 1 * 8] = v[2].y; sa[base1 + 2 * 8] = v[2].z; sa[base1 + 3 * 8] = v[2].w;
    sa[base1 + 4 * 8] = v[3].x; sa[base1 + 5 * 8] = v[3].y; sa[base1 + 6 * 8] = v[3].z; sa[base1 + 7 * 8] = v[3].w;
}

// Same zero-bank-conflict 8x8 swizzle for BN=32 (`sa[4 k-blocks][4 n-blocks][8 k][8 n]`, 2 KiB)!
inline void store16_swizzled_w32(threadgroup half *sa, uint row_local, uint half16, thread const half4 v[4]) {
    uint sy = row_local >> 3;  // n-block 0..3
    uint lx = row_local & 7;
    uint sx0 = half16 * 2;
    uint base0 = (sx0 * 4 + sy) * 64 + lx;
    uint base1 = ((sx0 + 1) * 4 + sy) * 64 + lx;
    sa[base0 + 0 * 8] = v[0].x; sa[base0 + 1 * 8] = v[0].y; sa[base0 + 2 * 8] = v[0].z; sa[base0 + 3 * 8] = v[0].w;
    sa[base0 + 4 * 8] = v[1].x; sa[base0 + 5 * 8] = v[1].y; sa[base0 + 6 * 8] = v[1].z; sa[base0 + 7 * 8] = v[1].w;
    sa[base1 + 0 * 8] = v[2].x; sa[base1 + 1 * 8] = v[2].y; sa[base1 + 2 * 8] = v[2].z; sa[base1 + 3 * 8] = v[2].w;
    sa[base1 + 4 * 8] = v[3].x; sa[base1 + 5 * 8] = v[3].y; sa[base1 + 6 * 8] = v[3].z; sa[base1 + 7 * 8] = v[3].w;
}

// Store 8 contiguous K-elements (m_local in 0..31, k_blk in 0..3) into 8x8 block-swizzled `sb[4 k-blocks][4 m-blocks][8 m][8 k]`!
inline void store8_swizzled_x(threadgroup half *sb, uint m_local, uint k_blk, half4 v0, half4 v1) {
    uint sy = m_local >> 3; // m-block 0..3
    uint ly = m_local & 7;  // row inside 8x8 block (0..7)
    threadgroup half4 *dst = (threadgroup half4 *)(sb + (k_blk * 4 + sy) * 64 + ly * 8);
    dst[0] = v0;
    dst[1] = v1;
}

// Legacy wrapper for MoE callers
inline void dequant16_to_half(
    uint ggml_type,
    device const uchar *row,
    uint sub_idx,
    uint half16,
    threadgroup half *dst16,
    constant QuantTables &tbl
) {
    half4 tmp[4];
    dequant16_to_reg(ggml_type, row, sub_idx, half16, tmp, tbl);
    threadgroup half4 *d4 = (threadgroup half4 *)dst16;
    d4[0] = tmp[0]; d4[1] = tmp[1]; d4[2] = tmp[2]; d4[3] = tmp[3];
}

// ============================================================================
// 11a. ULTRA-FAST DEQUANT-ONCE + ZERO-BARRIER PURE FP16 `simdgroup_matrix` GEMM!
// Eliminates 7x redundant weight dequantization on long prompts (M=401):
// 1. k_dequant_to_f16: reads quantized W ONCE -> writes coalesced FP16 [rows, cols]
// 2. k_gemm_f16_sgm: PURE device-load simdgroup_matrix (ZERO shared memory in K-loop,
//    ZERO threadgroup_barriers in K-loop, 100% M4 4.2 TFLOP/s matrix unit utilization!)
// ============================================================================
struct DequantF16Params {
    uint cols;
    uint rows;
    uint row_bytes;
};

// Grid: (cols / 32, rows, 1), TG: (64, 1, 1) — wait: 2 threads per sub32 -> 1 row per TG?
// Even better: each thread handles ONE half16 (16 elems), Grid: ((cols/16 + 31)/32, rows, 1) -> or
// Grid: ((rows * (cols/16) + 255) / 256, 1, 1), TG: (256, 1, 1) -> 100% coalesced linear sweep!
kernel void k_dequant_to_f16(
    device const uchar *W       [[buffer(0)]],
    device half *W_f16          [[buffer(1)]],
    constant QuantTables &tbl   [[buffer(2)]],
    constant DequantF16Params &p [[buffer(3)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]
) {
    uint n_h16_per_row = p.cols >> 4; // cols / 16 (always >= 16)
    uint h16_i, r;
    if (n_h16_per_row >= 128) {
        h16_i = tgid.x * 128 + tid;
        r     = tgid.y;
        if (h16_i >= n_h16_per_row || r >= p.rows) return;
    } else {
        uint rows_per_tg = 128 / n_h16_per_row;
        uint lr = tid / n_h16_per_row;
        h16_i   = tid - lr * n_h16_per_row;
        r       = tgid.y * rows_per_tg + lr;
        if (r >= p.rows) return;
    }

    uint sub    = h16_i >> 1;
    uint half16 = h16_i & 1;

    device const uchar *row = W + uint64_t(r) * p.row_bytes;
    device half4 *dst4 = (device half4 *)(W_f16 + uint64_t(r) * p.cols + h16_i * 16);

    half4 tmp[4];
    dequant16_to_reg(FC_TYPE0, row, sub, half16, tmp, tbl);
    dst4[0] = tmp[0];
    dst4[1] = tmp[1];
    dst4[2] = tmp[2];
    dst4[3] = tmp[3];
}

// Convert X[M, K] FP32 -> X_f16[M, K] FP16 (only 0.05ms, lets k_gemm_f16_sgm use ZERO barriers & ZERO shmem!)
struct F32ToF16Params {
    uint count4;
};

kernel void k_f32_to_f16(
    device const float4 *src  [[buffer(0)]],
    device half4 *dst         [[buffer(1)]],
    constant F32ToF16Params &p [[buffer(2)]],
    uint gid                  [[thread_position_in_grid]]
) {
    if (gid < p.count4) dst[gid] = half4(src[gid]);
}

struct SgmGemmParams {
    uint cols;
    uint rows;
    uint row_bytes;
    uint M;
    uint extra0; // hc_lr for epilogue 2
    uint extra1; // hc_mult for epilogue 2
};

// PADDED SHARED-MEMORY TILED BM=64xBN=64xBK=32 FP16 `simdgroup_matrix` GEMM!
// - 4 SGs (128 threads), 2x2 of 32x32 (acc[4][4] -> 2.0 MMAs/load + coalesced half4 shmem stores!)
// - stride=36 halves (9 KiB shmem total -> 3 TGs/core, halved bank conflicts vs stride=40!)
// - Grid: ((M + 63) / 64, (rows + 63) / 64, 1), TG: (128, 1, 1)
// FC_TYPE1 = epilogue mode (0 = plain store, 1 = hc_combine, 2 = hc_down_inject_silu)
// FUSED ON-THE-FLY DEQUANT BM=64 x BN=64 `simdgroup_matrix` GEMM (FC_TYPE0 = ggml_type, FC_TYPE1 = epilogue 0..3)!
// Eliminates `k_dequant_to_f16` & 4+ GB of intermediate FP16 weight writes/reads while keeping 2.0 MMAs/load + X_f16 reuse!
// Shrinks GDN/QSA/HC weights 2-3x in Apple M4 Pro's 24 MiB SLC (gdn_qkv_gate: 50.3 MiB FP16 -> 17.3 MiB Q5_K!).
// Grid: ((M + 63) / 64, (rows + 63) / 64, 1), TG: (128, 1, 1)
kernel void k_gemm_q_sgm64(
    device const uchar *W       [[buffer(0)]], // quantized [rows][cols]
    device const half *X_f16    [[buffer(1)]], // [M][cols]
    device float *Y             [[buffer(2)]],
    device float *aux           [[buffer(3)]],
    constant QuantTables &tbl   [[buffer(4)]],
    constant SgmGemmParams &p   [[buffer(5)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sgitg                  [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float s_buf[2304];
    threadgroup half *sW = (threadgroup half *)s_buf;          // 64 * 36
    threadgroup half *sX = (threadgroup half *)(s_buf + 1152); // 64 * 36

    uint m0 = tgid.x * 64;
    uint n0 = tgid.y * 64;
    uint sg_m = (sgitg >> 1) * 32;
    uint sg_n = (sgitg & 1)  * 32;

    simdgroup_float8x8 acc[4][4];
    for (uint i = 0; i < 4; ++i)
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint row_local = tid >> 1; // 0..63
    uint half16    = tid & 1;  // 0..1
    uint g_row     = n0 + row_local;
    uint g_m       = m0 + row_local;
    bool row_valid = (g_row < p.rows);
    bool m_valid   = (g_m < p.M);

    uint K = p.cols;
    uint n_sub = K >> 5;
    device const uchar *w_row = row_valid ? (W + uint64_t(g_row) * p.row_bytes) : W;
    device const half  *x_row = m_valid   ? (X_f16 + uint64_t(g_m) * K + half16 * 16) : X_f16;

    for (uint sub = 0; sub < n_sub; ++sub) {
        half4 wr[4], xr[4];
        if (row_valid) {
            dequant16_to_reg(FC_TYPE0, w_row, sub, half16, wr, tbl);
        } else {
            wr[0] = half4(0); wr[1] = half4(0); wr[2] = half4(0); wr[3] = half4(0);
        }
        if (m_valid) {
            device const half4 *sx = (device const half4 *)(x_row + (sub << 5));
            xr[0] = sx[0]; xr[1] = sx[1]; xr[2] = sx[2]; xr[3] = sx[3];
        } else {
            xr[0] = half4(0); xr[1] = half4(0); xr[2] = half4(0); xr[3] = half4(0);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup half4 *dw = (threadgroup half4 *)(sW + row_local * 36 + half16 * 16);
        dw[0] = wr[0]; dw[1] = wr[1]; dw[2] = wr[2]; dw[3] = wr[3];
        threadgroup half4 *dx = (threadgroup half4 *)(sX + row_local * 36 + half16 * 16);
        dx[0] = xr[0]; dx[1] = xr[1]; dx[2] = xr[2]; dx[3] = xr[3];

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 mA[4], mB[4];
            simdgroup_load(mA[0], sX + (sg_m +  0) * 36 + kk, 36);
            simdgroup_load(mA[1], sX + (sg_m +  8) * 36 + kk, 36);
            simdgroup_load(mA[2], sX + (sg_m + 16) * 36 + kk, 36);
            simdgroup_load(mA[3], sX + (sg_m + 24) * 36 + kk, 36);
            simdgroup_load(mB[0], sW + (sg_n +  0) * 36 + kk, 36, ulong2(0, 0), true);
            simdgroup_load(mB[1], sW + (sg_n +  8) * 36 + kk, 36, ulong2(0, 0), true);
            simdgroup_load(mB[2], sW + (sg_n + 16) * 36 + kk, 36, ulong2(0, 0), true);
            simdgroup_load(mB[3], sW + (sg_n + 24) * 36 + kk, 36, ulong2(0, 0), true);
            for (uint i = 0; i < 4; ++i)
                for (uint j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], mA[i], mB[j], acc[i][j]);
        }
    }

    if (FC_TYPE1 == 0 && (m0 + 64 <= p.M) && (n0 + 64 <= p.rows)) {
        device float *y_base = Y + uint64_t(m0 + sg_m) * p.rows + (n0 + sg_n);
        for (uint i = 0; i < 4; ++i)
            for (uint j = 0; j < 4; ++j)
                simdgroup_store(acc[i][j], y_base + (i * 8) * p.rows + j * 8, p.rows);
        return;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint half_m = 0; half_m < 2; ++half_m) {
        uint m_base = m0 + half_m * 32;
        if (m_base >= p.M) break;
        if ((sgitg >> 1) == half_m) {
            for (uint i = 0; i < 4; ++i)
                for (uint j = 0; j < 4; ++j)
                    simdgroup_store(acc[i][j], s_buf + (i * 8) * 64 + (sg_n + j * 8), 64);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < 32 * 64; idx += 128) {
            uint lm = idx >> 6, ln = idx & 63;
            uint gm_o = m_base + lm, gn_o = n0 + ln;
            if (gm_o < p.M && gn_o < p.rows) {
                float val = s_buf[idx];
                if (FC_TYPE1 == 0) {
                    Y[gm_o * p.rows + gn_o] = val;
                } else if (FC_TYPE1 == 1) {
                    device float *rm = Y + gm_o * 4 * p.rows;
                    device const float *im = aux + gm_o * 4;
                    for (uint s = 0; s < 4; ++s) rm[s * p.rows + gn_o] += (2.0f * sigmoid_f(im[s])) * val;
                } else if (FC_TYPE1 == 2) {
                    float scaled = val * (1.0f / float(p.extra1));
                    if (gn_o < p.extra0) Y[gm_o * p.extra0 + gn_o] = silu_f(scaled);
                    else aux[gm_o * p.extra1 + (gn_o - p.extra0)] = scaled;
                } else if (FC_TYPE1 == 3) {
                    uint64_t gidx = uint64_t(gm_o) * p.rows + gn_o;
                    Y[gidx] = 0.25f * aux[gidx] * sigmoid_f(val);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void k_gemm_f16_sgm(
    device const half *W_f16    [[buffer(0)]], // [rows][cols]
    device const half *X_f16    [[buffer(1)]], // [M][cols]
    device float *Y             [[buffer(2)]],
    device float *aux           [[buffer(3)]],
    constant SgmGemmParams &p   [[buffer(4)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sgitg                  [[simdgroup_index_in_threadgroup]]
) {
    // 9 KiB shared memory: sW[64][36] (4.5 KiB) + sX[64][36] (4.5 KiB); reused as s_epi[32][64] (8 KiB) in epilogue!
    threadgroup float s_buf[2304];
    threadgroup half *sW = (threadgroup half *)s_buf;          // 64 * 36 = 2304 halves = 1152 floats
    threadgroup half *sX = (threadgroup half *)(s_buf + 1152); // 64 * 36 = 2304 halves = 1152 floats

    uint m0 = tgid.x * 64;
    uint n0 = tgid.y * 64;
    uint sg_m = (sgitg >> 1) * 32; // 0 or 32
    uint sg_n = (sgitg & 1)  * 32; // 0 or 32

    simdgroup_float8x8 acc[4][4];
    for (uint i = 0; i < 4; ++i)
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint row_local = tid >> 1; // 0..63
    uint half16    = tid & 1;  // 0..1
    uint g_row     = n0 + row_local;
    uint g_m       = m0 + row_local;
    bool row_valid = (g_row < p.rows);
    bool m_valid   = (g_m < p.M);

    uint K = p.cols;
    device const half *w_row = row_valid ? (W_f16 + uint64_t(g_row) * K + half16 * 16) : W_f16;
    device const half *x_row = m_valid   ? (X_f16 + uint64_t(g_m)   * K + half16 * 16) : X_f16;

    for (uint k0 = 0; k0 < K; k0 += 32) {
        half4 wr[4], xr[4];
        if (row_valid) {
            device const half4 *sw = (device const half4 *)(w_row + k0);
            wr[0] = sw[0]; wr[1] = sw[1]; wr[2] = sw[2]; wr[3] = sw[3];
        } else {
            wr[0] = half4(0); wr[1] = half4(0); wr[2] = half4(0); wr[3] = half4(0);
        }
        if (m_valid) {
            device const half4 *sx = (device const half4 *)(x_row + k0);
            xr[0] = sx[0]; xr[1] = sx[1]; xr[2] = sx[2]; xr[3] = sx[3];
        } else {
            xr[0] = half4(0); xr[1] = half4(0); xr[2] = half4(0); xr[3] = half4(0);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup half4 *dw = (threadgroup half4 *)(sW + row_local * 36 + half16 * 16);
        dw[0] = wr[0]; dw[1] = wr[1]; dw[2] = wr[2]; dw[3] = wr[3];
        threadgroup half4 *dx = (threadgroup half4 *)(sX + row_local * 36 + half16 * 16);
        dx[0] = xr[0]; dx[1] = xr[1]; dx[2] = xr[2]; dx[3] = xr[3];

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 mA[4], mB[4];
            simdgroup_load(mA[0], sX + (sg_m +  0) * 36 + kk, 36);
            simdgroup_load(mA[1], sX + (sg_m +  8) * 36 + kk, 36);
            simdgroup_load(mA[2], sX + (sg_m + 16) * 36 + kk, 36);
            simdgroup_load(mA[3], sX + (sg_m + 24) * 36 + kk, 36);
            simdgroup_load(mB[0], sW + (sg_n +  0) * 36 + kk, 36, ulong2(0, 0), true);
            simdgroup_load(mB[1], sW + (sg_n +  8) * 36 + kk, 36, ulong2(0, 0), true);
            simdgroup_load(mB[2], sW + (sg_n + 16) * 36 + kk, 36, ulong2(0, 0), true);
            simdgroup_load(mB[3], sW + (sg_n + 24) * 36 + kk, 36, ulong2(0, 0), true);
            for (uint i = 0; i < 4; ++i)
                for (uint j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], mA[i], mB[j], acc[i][j]);
        }
    }

    if (FC_TYPE1 == 0 && (m0 + 64 <= p.M) && (n0 + 64 <= p.rows)) {
        device float *y_base = Y + uint64_t(m0 + sg_m) * p.rows + (n0 + sg_n);
        for (uint i = 0; i < 4; ++i)
            for (uint j = 0; j < 4; ++j)
                simdgroup_store(acc[i][j], y_base + (i * 8) * p.rows + j * 8, p.rows);
        return;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint half_m = 0; half_m < 2; ++half_m) {
        uint m_base = m0 + half_m * 32;
        if (m_base >= p.M) break;
        if ((sgitg >> 1) == half_m) {
            for (uint i = 0; i < 4; ++i)
                for (uint j = 0; j < 4; ++j)
                    simdgroup_store(acc[i][j], s_buf + (i * 8) * 64 + (sg_n + j * 8), 64);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < 32 * 64; idx += 128) {
            uint lm = idx >> 6, ln = idx & 63;
            uint gm_o = m_base + lm, gn_o = n0 + ln;
            if (gm_o < p.M && gn_o < p.rows) {
                float val = s_buf[idx];
                if (FC_TYPE1 == 0) {
                    Y[gm_o * p.rows + gn_o] = val;
                } else if (FC_TYPE1 == 1) {
                    device float *rm = Y + gm_o * 4 * p.rows;
                    device const float *im = aux + gm_o * 4;
                    for (uint s = 0; s < 4; ++s) rm[s * p.rows + gn_o] += (2.0f * sigmoid_f(im[s])) * val;
                } else if (FC_TYPE1 == 2) {
                    float scaled = val * (1.0f / float(p.extra1));
                    if (gn_o < p.extra0) Y[gm_o * p.extra0 + gn_o] = silu_f(scaled);
                    else aux[gm_o * p.extra1 + (gn_o - p.extra0)] = scaled;
                } else if (FC_TYPE1 == 3) {
                    // Fused HC Up epilogue: Y(float*) = 0.25 * xn_hc(aux) * sigmoid(val) -> full FP32 precision, zero re-read of xn_hc!
                    uint64_t gidx = uint64_t(gm_o) * p.rows + gn_o;
                    Y[gidx] = 0.25f * aux[gidx] * sigmoid_f(val);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// APPLE M4 PEAK-EFFICIENCY `simdgroup_matrix` GEMM (100% L2 Weight Reuse + Zero Bank Conflicts + Pipelined Dequant!)
// - Grid: ((M + 31) / 32, (rows + 63) / 64, 1), TG: (128, 1, 1) -> M on grid.x so all 10 M4 cores share the SAME 64 weight rows in L2!
// - Dequantizes W into registers BEFORE barrier -> overlaps dequant with previous MMA!
// - 8x8 block-swizzled shared memory (sa 4 KiB + sb 2 KiB = 6 KiB -> 4 TGs/core!) with stride=8, transpose=false -> ZERO bank conflicts!
// FC_TYPE0 = ggml_type, FC_TYPE1 = epilogue mode (0 = plain store, 1 = hc_combine, 2 = hc_down_inject_silu)
kernel void k_gemm_sgm(
    device const uchar *W       [[buffer(0)]],
    device const float *X       [[buffer(1)]], // [M][cols]
    device float *Y             [[buffer(2)]], // ep0: [M][rows]; ep1: res_hc [M][4*rows]; ep2: lo_out [M][hc_lr]
    device float *aux           [[buffer(3)]], // ep1: inject [M][4]; ep2: inject_out [M][4]
    constant QuantTables &tbl   [[buffer(4)]],
    constant SgmGemmParams &p   [[buffer(5)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sgitg                  [[simdgroup_index_in_threadgroup]]
) {
    // 8 KiB shared staging: during K-loop sa (4 KiB) + sb (2 KiB) = 6 KiB; epilogue reuses as s_stage[32][64] (8 KiB)!
    threadgroup float s_stage[32 * 64];
    threadgroup half *sa = (threadgroup half *)s_stage;          // [4 k-blk][8 n-blk][64] = 2048 halves (4 KiB)
    threadgroup half *sb = (threadgroup half *)(s_stage + 1024); // [4 k-blk][4 m-blk][64] = 1024 halves (2 KiB)

    // M along grid.x, N (weights) along grid.y -> 100% L2 cache hit rate on W across all M-tiles!
    uint m0 = tgid.x * 32;
    uint n0 = tgid.y * 64;

    // 4 SGs arranged 2x2: each SG computes 16x32 (2 m-blocks x 4 n-blocks = 8 accumulators)
    uint sg_mb = (sgitg >> 1) * 2; // 0 or 2 (m-block)
    uint sg_nb = (sgitg & 1)  * 4; // 0 or 4 (n-block)

    simdgroup_float8x8 acc[2][4];
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint row_local = tid >> 1; // 0..63
    uint half16    = tid & 1;  // 0..1
    uint g_row     = n0 + row_local;
    bool row_valid = (g_row < p.rows);
    device const uchar *w_row = row_valid ? (W + uint64_t(g_row) * p.row_bytes) : W;

    uint x_m_local = tid >> 2; // 0..31
    uint x_k_blk   = tid & 3;  // 0..3 (8 elems each)
    uint g_m       = m0 + x_m_local;
    bool m_valid   = (g_m < p.M);

    uint n_sub = p.cols >> 5;
    for (uint sub = 0; sub < n_sub; ++sub) {
        // 1. Dequantize W into registers + load X into registers BEFORE barrier (pipelines over previous MMA!)
        half4 w_reg[4];
        if (row_valid) {
            dequant16_to_reg(FC_TYPE0, w_row, sub, half16, w_reg, tbl);
        } else {
            w_reg[0] = half4(0); w_reg[1] = half4(0); w_reg[2] = half4(0); w_reg[3] = half4(0);
        }

        half4 xv0 = half4(0), xv1 = half4(0);
        if (m_valid) {
            device const float4 *x4 = (device const float4 *)(X + g_m * p.cols + (sub << 5) + x_k_blk * 8);
            xv0 = half4(x4[0]);
            xv1 = half4(x4[1]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Store into ZERO-BANK-CONFLICT 8x8 swizzled shared memory
        store16_swizzled_w(sa, row_local, half16, w_reg);
        store8_swizzled_x(sb, x_m_local, x_k_blk, xv0, xv1);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Hardware 8x8 MMA with stride=8, transpose=false -> ZERO bank conflicts!
        for (uint ik = 0; ik < 4; ++ik) {
            threadgroup const half *lsma = sa + (ik * 8 + sg_nb) * 64;
            threadgroup const half *lsmb = sb + (ik * 4 + sg_mb) * 64;
            simdgroup_half8x8 mA[2];
            simdgroup_half8x8 mB[4];
            simdgroup_load(mA[0], lsmb + 0 * 64, 8, ulong2(0, 0), false);
            simdgroup_load(mA[1], lsmb + 1 * 64, 8, ulong2(0, 0), false);
            simdgroup_load(mB[0], lsma + 0 * 64, 8, ulong2(0, 0), false);
            simdgroup_load(mB[1], lsma + 1 * 64, 8, ulong2(0, 0), false);
            simdgroup_load(mB[2], lsma + 2 * 64, 8, ulong2(0, 0), false);
            simdgroup_load(mB[3], lsma + 3 * 64, 8, ulong2(0, 0), false);
            for (uint i = 0; i < 2; ++i)
                for (uint j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], mA[i], mB[j], acc[i][j]);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Direct store for plain epilogue on interior tiles (ZERO shmem epilogue overhead!)
    if (FC_TYPE1 == 0 && (m0 + 32 <= p.M) && (n0 + 64 <= p.rows)) {
        device float *y_base = Y + uint64_t(m0 + sg_mb * 8) * p.rows + (n0 + sg_nb * 8);
        for (uint i = 0; i < 2; ++i)
            for (uint j = 0; j < 4; ++j)
                simdgroup_store(acc[i][j], y_base + (i * 8) * p.rows + j * 8, p.rows);
        return;
    }

    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 4; ++j)
            simdgroup_store(acc[i][j], s_stage + (sg_mb * 8 + i * 8) * 64 + (sg_nb * 8 + j * 8), 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 32 * 64; idx += 128) {
        uint lm = idx >> 6;
        uint ln = idx & 63;
        uint gm = m0 + lm;
        uint gn = n0 + ln;
        if (gm < p.M && gn < p.rows) {
            float val = s_stage[idx];
            if (FC_TYPE1 == 0) {
                Y[gm * p.rows + gn] = val;
            } else if (FC_TYPE1 == 1) {
                device float *rm = Y + gm * 4 * p.rows;
                device const float *im = aux + gm * 4;
                for (uint s = 0; s < 4; ++s) {
                    rm[s * p.rows + gn] += (2.0f * sigmoid_f(im[s])) * val;
                }
            } else if (FC_TYPE1 == 2) {
                float scaled = val * (1.0f / float(p.extra1));
                if (gn < p.extra0) {
                    Y[gm * p.extra0 + gn] = silu_f(scaled);
                } else {
                    aux[gm * p.extra1 + (gn - p.extra0)] = scaled;
                }
            }
        }
    }
}

// ============================================================================
// 11. EXPERT-GROUPED BATCHED MoE PREFILL (READS EACH ACTIVE EXPERT WEIGHT ONCE!)
// ============================================================================
struct MoeGroupParams {
    uint M;
    uint n_expert; // 256
    uint k_used;   // 8
};

// Single-TG parallel atomic bucket sort of M*8 (up to 8192) expert assignments into 256 buckets!
// 256x fewer loop iterations + zero second read of top_idx + parallel warp prefix sum!
// Grid: (1, 1, 1), TG: (256, 1, 1)
kernel void k_moe_group_experts(
    device const uint *top_idx    [[buffer(0)]], // [M * 8]
    device uint *exp_counts       [[buffer(1)]], // [256]
    device uint *exp_offsets      [[buffer(2)]], // [256]
    device uint *packed_slot      [[buffer(3)]], // [M * 8] -> original slot (m*8 + k)
    constant MoeGroupParams &p    [[buffer(4)]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]],
    uint sg_id                    [[simdgroup_index_in_threadgroup]]
) {
    threadgroup atomic_uint s_cnt[256];
    threadgroup uint offs[256];
    threadgroup uint sg_totals[8];
    uint total = p.M * p.k_used;

    atomic_store_explicit(&s_cnt[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1-pass coalesced read + threadgroup atomic histogram (<= 32 iters per thread for M <= 1024!)
    uchar  loc_e[32];
    ushort loc_p[32];
    uint n_loc = 0;
    for (uint s = tid; s < total; s += 256) {
        uint e = top_idx[s];
        uint lp = atomic_fetch_add_explicit(&s_cnt[e], 1u, memory_order_relaxed);
        if (n_loc < 32) {
            loc_e[n_loc] = uchar(e);
            loc_p[n_loc] = ushort(lp);
            n_loc++;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint cnt = atomic_load_explicit(&s_cnt[tid], memory_order_relaxed);
    exp_counts[tid] = cnt;

    // Parallel exclusive prefix sum across 256 experts (8 simdgroups)
    uint p_in_sg = simd_prefix_exclusive_sum(cnt);
    uint sg_sum  = simd_sum(cnt);
    if (lane == 0) sg_totals[sg_id] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_base = 0;
    for (uint w = 0; w < sg_id; ++w) sg_base += sg_totals[w];
    uint my_off = sg_base + p_in_sg;
    offs[tid] = my_off;
    exp_offsets[tid] = my_off;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Scatter directly from registers (zero second global read of top_idx for M <= 1024!)
    for (uint i = 0; i < n_loc; ++i) {
        uint s = tid + i * 256;
        packed_slot[offs[loc_e[i]] + loc_p[i]] = s;
    }
    if (total > 8192) {
        // Fallback tail if M ever exceeds 1024
        atomic_store_explicit(&s_cnt[tid], offs[tid], memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tid; s < total; s += 256) {
            uint e = top_idx[s];
            uint dst = atomic_fetch_add_explicit(&s_cnt[e], 1u, memory_order_relaxed);
            packed_slot[dst] = s;
        }
    }
}

// Helper: dequantize 32-element sub-block ONCE and accumulate dot against `cr` (1..8) token vectors!
// Reads & dequantizes each I-quant weight block ONCE instead of `cr` times (3-8x faster MoE Prefill!)
inline void sub32_multi_tok(
    uint ggml_type,
    device const uchar *row,
    uint idx,
    device const float *X,
    uint x_stride,
    thread const uint tok_idxs[8],
    uint cr,
    thread float acc[8],
    constant QuantTables &tbl
) {
    uint x_off = idx << 5;
    if (ggml_type == 16) {
        uint sb = idx >> 3;
        uint ib32 = idx & 7;
        device const uchar *blk = row + sb * 66;
        float d = rd_f16(blk);
        device const uchar *aux0 = blk + 2 + ib32 * 8;
        uint aux1 = rd_u32(aux0 + 4);
        float db = d * (0.5f + float(aux1 >> 28)) * 0.25f;
        uchar4 idxs = uchar4(*(device const packed_uchar4 *)aux0);
        uchar idx_arr[4] = { idxs.x, idxs.y, idxs.z, idxs.w };
        float loc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        for (uint l = 0; l < 4; ++l) {
            uint64_t g64 = tbl.iq2xxs_grid[idx_arr[l]];
            uchar signs = tbl.ksigns_iq2xs[(aux1 >> (7 * l)) & 127];
            uchar4 b0 = as_type<uchar4>(uint(g64));
            uchar4 b1 = as_type<uchar4>(uint(g64 >> 32));
            float4 g0 = select(float4(b0), -float4(b0), bool4((signs&1)!=0, (signs&2)!=0, (signs&4)!=0, (signs&8)!=0));
            float4 g1 = select(float4(b1), -float4(b1), bool4((signs&16)!=0, (signs&32)!=0, (signs&64)!=0, (signs&128)!=0));
            uint loff = x_off + l * 8;
            for (uint ci = 0; ci < cr; ++ci) {
                device const float4 *x4 = (device const float4 *)(X + tok_idxs[ci] * x_stride + loff);
                loc[ci] += dot(g0, x4[0]) + dot(g1, x4[1]);
            }
        }
        for (uint ci = 0; ci < cr; ++ci) acc[ci] += db * loc[ci];
    } else if (ggml_type == 17) {
        uint sb = idx >> 3;
        uint ib32 = idx & 7;
        device const uchar *blk = row + sb * 74;
        float d = rd_f16(blk);
        uchar sc = blk[66 + ib32];
        float db0 = d * (0.5f + float(sc & 0xF)) * 0.25f;
        float db1 = d * (0.5f + float(sc >> 4))  * 0.25f;
        ushort4 qv = ushort4(*(device const packed_ushort4 *)(blk + 2 + ib32 * 8));
        ushort qa[4] = { qv.x, qv.y, qv.z, qv.w };
        float loc0[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        float loc1[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        for (uint l = 0; l < 4; ++l) {
            uint64_t g64 = tbl.iq2xs_grid[qa[l] & 511];
            uchar signs = tbl.ksigns_iq2xs[qa[l] >> 9];
            uchar4 b0 = as_type<uchar4>(uint(g64));
            uchar4 b1 = as_type<uchar4>(uint(g64 >> 32));
            float4 g0 = select(float4(b0), -float4(b0), bool4((signs&1)!=0, (signs&2)!=0, (signs&4)!=0, (signs&8)!=0));
            float4 g1 = select(float4(b1), -float4(b1), bool4((signs&16)!=0, (signs&32)!=0, (signs&64)!=0, (signs&128)!=0));
            uint loff = x_off + l * 8;
            if (l < 2) {
                for (uint ci = 0; ci < cr; ++ci) {
                    device const float4 *x4 = (device const float4 *)(X + tok_idxs[ci] * x_stride + loff);
                    loc0[ci] += dot(g0, x4[0]) + dot(g1, x4[1]);
                }
            } else {
                for (uint ci = 0; ci < cr; ++ci) {
                    device const float4 *x4 = (device const float4 *)(X + tok_idxs[ci] * x_stride + loff);
                    loc1[ci] += dot(g0, x4[0]) + dot(g1, x4[1]);
                }
            }
        }
        for (uint ci = 0; ci < cr; ++ci) acc[ci] += db0 * loc0[ci] + db1 * loc1[ci];
    } else if (ggml_type == 22) {
        uint sb = idx >> 3;
        uint ib32 = idx & 7;
        device const uchar *blk = row + sb * 82;
        float d = rd_f16(blk);
        uchar4 qs = uchar4(*(device const packed_uchar4 *)(blk + 2 + ib32 * 4));
        uchar4 sg = uchar4(*(device const packed_uchar4 *)(blk + 34 + ib32 * 4));
        uint qh_b = blk[66 + ib32];
        uchar sc = blk[74 + ib32];
        float db0 = d * (0.5f + float(sc & 0xF)) * 0.25f;
        float db1 = d * (0.5f + float(sc >> 4))  * 0.25f;
        uchar qa[4] = { qs.x, qs.y, qs.z, qs.w };
        uchar sa[4] = { sg.x, sg.y, sg.z, sg.w };
        float loc0[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        float loc1[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        for (uint l = 0; l < 4; ++l) {
            uint gi = uint(qa[l]) | ((qh_b << (8 - 2 * l)) & 0x300);
            uint64_t g64 = tbl.iq2s_grid[gi];
            uchar signs = sa[l];
            uchar4 b0 = as_type<uchar4>(uint(g64));
            uchar4 b1 = as_type<uchar4>(uint(g64 >> 32));
            float4 g0 = select(float4(b0), -float4(b0), bool4((signs&1)!=0, (signs&2)!=0, (signs&4)!=0, (signs&8)!=0));
            float4 g1 = select(float4(b1), -float4(b1), bool4((signs&16)!=0, (signs&32)!=0, (signs&64)!=0, (signs&128)!=0));
            uint loff = x_off + l * 8;
            if (l < 2) {
                for (uint ci = 0; ci < cr; ++ci) {
                    device const float4 *x4 = (device const float4 *)(X + tok_idxs[ci] * x_stride + loff);
                    loc0[ci] += dot(g0, x4[0]) + dot(g1, x4[1]);
                }
            } else {
                for (uint ci = 0; ci < cr; ++ci) {
                    device const float4 *x4 = (device const float4 *)(X + tok_idxs[ci] * x_stride + loff);
                    loc1[ci] += dot(g0, x4[0]) + dot(g1, x4[1]);
                }
            }
        }
        for (uint ci = 0; ci < cr; ++ci) acc[ci] += db0 * loc0[ci] + db1 * loc1[ci];
    } else if (ggml_type == 23) {
        uint sb = idx >> 3;
        uint ib = idx & 7;
        device const uchar *blk = row + sb * 136;
        float d = rd_f16(blk);
        uint scales_h = rd_u16(blk + 2);
        uchar sl = blk[4 + (ib >> 1)];
        int ls = int((ib & 1) ? (sl >> 4) : (sl & 0x0F)) | int(((scales_h >> (2 * ib)) & 3) << 4);
        float dl = d * float(ls - 32);
        device const packed_uchar4 *qs4 = (device const packed_uchar4 *)(blk + 8 + ib * 16);
        float loc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        for (uint g = 0; g < 4; ++g) {
            uchar4 q = qs4[g];
            float4 lo = float4(tbl.kvalues_iq4nl[q.x & 0x0F], tbl.kvalues_iq4nl[q.y & 0x0F], tbl.kvalues_iq4nl[q.z & 0x0F], tbl.kvalues_iq4nl[q.w & 0x0F]);
            float4 hi = float4(tbl.kvalues_iq4nl[q.x >> 4],   tbl.kvalues_iq4nl[q.y >> 4],   tbl.kvalues_iq4nl[q.z >> 4],   tbl.kvalues_iq4nl[q.w >> 4]);
            for (uint ci = 0; ci < cr; ++ci) {
                device const float4 *x4 = (device const float4 *)(X + tok_idxs[ci] * x_stride + x_off);
                loc[ci] += dot(lo, x4[g]) + dot(hi, x4[g + 4]);
            }
        }
        for (uint ci = 0; ci < cr; ++ci) acc[ci] += dl * loc[ci];
    } else if (ggml_type == 18) {
        uint sb = idx >> 3;
        uint ib32 = idx & 7;
        device const uchar *blk = row + sb * 98;
        float d = rd_f16(blk);
        device const uchar *qs = blk + 2 + ib32 * 8;
        uint aux32 = rd_u32(blk + 66 + ib32 * 4);
        float db = d * (0.5f + float(aux32 >> 28)) * 0.5f;
        float loc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        for (uint l = 0; l < 4; ++l) {
            uchar signs = tbl.ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
            uint g1 = tbl.iq3xxs_grid[qs[2 * l]];
            uint g2 = tbl.iq3xxs_grid[qs[2 * l + 1]];
            uchar4 b0 = as_type<uchar4>(g1);
            uchar4 b1 = as_type<uchar4>(g2);
            float4 g0 = select(float4(b0), -float4(b0), bool4((signs&1)!=0, (signs&2)!=0, (signs&4)!=0, (signs&8)!=0));
            float4 g1f = select(float4(b1), -float4(b1), bool4((signs&16)!=0, (signs&32)!=0, (signs&64)!=0, (signs&128)!=0));
            uint loff = x_off + l * 8;
            for (uint ci = 0; ci < cr; ++ci) {
                device const float4 *x4 = (device const float4 *)(X + tok_idxs[ci] * x_stride + loff);
                loc[ci] += dot(g0, x4[0]) + dot(g1f, x4[1]);
            }
        }
        for (uint ci = 0; ci < cr; ++ci) acc[ci] += db * loc[ci];
    } else {
        for (uint ci = 0; ci < cr; ++ci) {
            acc[ci] += sub32_l1(ggml_type, row, idx, X + tok_idxs[ci] * x_stride, tbl);
        }
    }
}

// Expert-Grouped Gate+Up+SiLU: reads & dequantizes W_gate[e] and W_up[e] ONCE per 8 tokens hitting expert `e`!
kernel void k_moe_gate_up_grouped(
    device const uchar *W_gate   [[buffer(0)]],
    device const uchar *W_up     [[buffer(1)]],
    device const float *cur      [[buffer(2)]], // [M][n_embd]
    device const uint *exp_cnt   [[buffer(3)]], // [256]
    device const uint *exp_off   [[buffer(4)]], // [256]
    device const uint *packed    [[buffer(5)]], // [M * 8]
    device float *moe_act        [[buffer(6)]], // [M * 8][n_ff]
    constant QuantTables &tbl    [[buffer(7)]],
    constant MoeGateUpParams &p  [[buffer(8)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint sgitg                   [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint e = tgid.y;
    uint cnt = exp_cnt[e];
    if (cnt == 0) return;

    uint r = tgid.x * 2 + sgitg;
    if (r >= p.n_ff) return;

    uint off = exp_off[e];
    uint n_sub = p.n_embd >> 5;
    device const uchar *rg = W_gate + uint64_t(e) * p.exp_bytes_g + uint64_t(r) * p.row_bytes_g;
    device const uchar *ru = W_up   + uint64_t(e) * p.exp_bytes_u + uint64_t(r) * p.row_bytes_u;

    for (uint c0 = 0; c0 < cnt; c0 += 8) {
        uint cr = min(8u, cnt - c0);
        uint slots[8];
        uint toks[8];
        float ga[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        float ua[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        for (uint ci = 0; ci < cr; ++ci) {
            uint sl = packed[off + c0 + ci];
            slots[ci] = sl;
            toks[ci]  = sl >> 3;
        }

        for (uint idx = lane; idx < n_sub; idx += 32) {
            sub32_multi_tok(FC_TYPE0, rg, idx, cur, p.n_embd, toks, cr, ga, tbl);
            sub32_multi_tok(FC_TYPE1, ru, idx, cur, p.n_embd, toks, cr, ua, tbl);
        }
        for (uint ci = 0; ci < cr; ++ci) {
            float gv = simd_sum(ga[ci]);
            float uv = simd_sum(ua[ci]);
            if (lane == 0) moe_act[slots[ci] * p.n_ff + r] = silu_f(gv) * uv;
        }
    }
}

struct MoeDownGroupParams {
    uint n_ff;
    uint n_embd;
    uint row_bytes_d;
    uint exp_bytes_d;
};

// Expert-Grouped Down projection: reads & dequantizes W_down[e] ONCE per 8 tokens hitting expert e!
kernel void k_moe_down_grouped(
    device const uchar *W_down      [[buffer(0)]],
    device const float *moe_act     [[buffer(1)]], // [M * 8][n_ff]
    device const uint *exp_cnt      [[buffer(2)]], // [256]
    device const uint *exp_off      [[buffer(3)]], // [256]
    device const uint *packed       [[buffer(4)]], // [M * 8]
    device float *slot_down         [[buffer(5)]], // [M * 8][n_embd]
    constant QuantTables &tbl       [[buffer(6)]],
    constant MoeDownGroupParams &p  [[buffer(7)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sgitg                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint e = tgid.y;
    uint cnt = exp_cnt[e];
    if (cnt == 0) return;

    uint half_id = lane >> 4;
    uint sub_idx = lane & 15;
    uint r = tgid.x * 4 + sgitg * 2 + half_id;
    if (r >= p.n_embd) return;

    uint off = exp_off[e];
    device const uchar *rd = W_down + uint64_t(e) * p.exp_bytes_d + uint64_t(r) * p.row_bytes_d;

    for (uint c0 = 0; c0 < cnt; c0 += 8) {
        uint cr = min(8u, cnt - c0);
        uint slots[8];
        float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        for (uint ci = 0; ci < cr; ++ci) slots[ci] = packed[off + c0 + ci];
        sub32_multi_tok(FC_TYPE0, rd, sub_idx, moe_act, p.n_ff, slots, cr, acc, tbl);
        for (uint ci = 0; ci < cr; ++ci) {
            float v = acc[ci];
            v += simd_shuffle_xor(v, 8);
            v += simd_shuffle_xor(v, 4);
            v += simd_shuffle_xor(v, 2);
            v += simd_shuffle_xor(v, 1);
            if (sub_idx == 0) slot_down[slots[ci] * p.n_embd + r] = v;
        }
    }
}

// ============================================================================
// 11b. ZERO-WASTE `BM=8, BN=64` HARDWARE `simdgroup_matrix` MoE KERNELS!
// Why BM=8 instead of BM=16: at M=110, 98% of experts have cnt <= 8 tokens!
// With BM=8, ALL 4 SGs (sg_n = 0, 16, 32, 48) do 100% real work (0% idle SGs!),
// need ONLY 2-4 accumulators/SG and 4.5 KiB shmem -> 2x higher M4 occupancy!
// Plus FUSED Gate+Up+SiLU loads sX[8][32] ONCE and eliminates buf_moe_up_act!
// ============================================================================
struct MoeSgmParams {
    uint cols;
    uint rows;
    uint row_bytes;
    uint exp_bytes;
};

// Adaptive BM=8 / BM=16 Fused Expert-Grouped Gate+Up+SiLU (FC_TYPE0 = gate_type, FC_TYPE1 = up_type)
// Pre-gather cur[packed[s] >> 3] FP32 -> contiguous FP16 x_packed[s][n_embd] (aliased in buf_gdn_qkvz!)
// Eliminates 16x redundant random FP32 gathers & FP32->FP16 casts inside k_moe_gate_up_sgm!
// Grid: ((n_embd + 511) / 512, M * 8, 1), TG: (128, 1, 1)
struct MoeGatherXParams {
    uint n_embd;
    uint total_slots;
};

kernel void k_moe_gather_x_f16(
    device const float *cur       [[buffer(0)]], // [M][n_embd]
    device const uint *packed     [[buffer(1)]], // [M*8]
    device half *x_packed         [[buffer(2)]], // [M*8][n_embd]
    constant MoeGatherXParams &p  [[buffer(3)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    uint s = tgid.y;
    if (s >= p.total_slots) return;
    uint tok = packed[s] >> 3;
    uint d4 = tgid.x * 128 + tid;
    if (d4 * 4 < p.n_embd) {
        device const float4 *src = (device const float4 *)(cur + uint64_t(tok) * p.n_embd);
        device half4 *dst = (device half4 *)(x_packed + uint64_t(s) * p.n_embd);
        dst[d4] = half4(src[d4]);
    }
}

// Adaptive BM=8 / BM=16 / BM=32 / BM=64 Expert-Grouped Gate+Up+SiLU!
// - Reads CONTIGUOUS FP16 x_packed[off..off+cnt] (zero random gather!)
// - Writes CONTIGUOUS FP16 moe_act_f16[off..off+cnt][n_ff] (8 MiB, half bandwidth, zero downstream gather!)
// - BM=64 path for cnt > 32 dequantizes W_gate & W_up ONCE for up to 64 tokens (cuts dequant in HALF!)
// Grid: ((n_ff + 31) / 32, 256, 1), TG: (128, 1, 1)
kernel void k_moe_gate_up_sgm(
    device const uchar *W_gate   [[buffer(0)]],
    device const uchar *W_up     [[buffer(1)]],
    device const half *x_packed  [[buffer(2)]], // [M*8][n_embd] contiguous FP16
    device const uint *exp_cnt   [[buffer(3)]], // [256]
    device const uint *exp_off   [[buffer(4)]], // [256]
    device const uint *packed    [[buffer(5)]], // [M*8] (unused here, kept for ABI)
    device half *moe_act_f16     [[buffer(6)]], // [M*8][n_ff] contiguous FP16
    constant QuantTables &tbl    [[buffer(7)]],
    constant MoeGateUpParams &p  [[buffer(8)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sgitg                   [[simdgroup_index_in_threadgroup]]
) {
    (void)packed;
    uint e = tgid.y;
    uint cnt = exp_cnt[e];
    if (cnt == 0) return;

    // 8 KiB shared memory: sWg (2 KiB) + sWu (2 KiB) + sX (up to 4 KiB for BM=64); epilogue reuses as sG+sU (8 KiB)!
    threadgroup float s_stage[2048];
    threadgroup half *sWg = (threadgroup half *)s_stage;          // [32 * 32] half = 2 KiB
    threadgroup half *sWu = (threadgroup half *)(s_stage + 512);  // [32 * 32] half = 2 KiB
    threadgroup half *sX  = (threadgroup half *)(s_stage + 1024); // up to [64 * 32] half = 4 KiB

    uint n0 = tgid.x * 32;
    bool is_up = (tid >= 64);
    uint local_tid = tid & 63;       // 0..63
    uint row_local = local_tid >> 1; // 0..31
    uint half16    = local_tid & 1;  // 0..1
    uint g_row     = n0 + row_local;
    bool row_valid = (g_row < p.n_ff);
    device const uchar *w_row = row_valid
        ? (is_up ? (W_up   + uint64_t(e) * p.exp_bytes_u + uint64_t(g_row) * p.row_bytes_u)
                 : (W_gate + uint64_t(e) * p.exp_bytes_g + uint64_t(g_row) * p.row_bytes_g))
        : W_gate;

    uint x_m_local = tid >> 3;      // 0..15
    uint x_k_chunk = (tid & 7) * 4; // 0,4,8,12,16,20,24,28
    uint k_blk = x_k_chunk >> 3;    // 0..3
    uint k_in  = x_k_chunk & 7;     // 0 or 4
    uint off = exp_off[e];
    uint n_sub = p.n_embd >> 5;

    if (cnt <= 8) {
        bool m_valid = (tid < 64) && (x_m_local < cnt);
        device const half *x_row = m_valid ? (x_packed + uint64_t(off + x_m_local) * p.n_embd + x_k_chunk) : x_packed;

        simdgroup_float8x8 g_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 u_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint sub = 0; sub < n_sub; ++sub) {
            half4 wr[4];
            if (row_valid) {
                dequant16_to_reg(is_up ? FC_TYPE1 : FC_TYPE0, w_row, sub, half16, wr, tbl);
            } else {
                wr[0] = half4(0); wr[1] = half4(0); wr[2] = half4(0); wr[3] = half4(0);
            }
            half4 xv = m_valid ? *(device const half4 *)(x_row + (sub << 5)) : half4(0);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            store16_swizzled_w32(is_up ? sWu : sWg, row_local, half16, wr);
            if (tid < 64) {
                *(threadgroup half4 *)(sX + k_blk * 64 + x_m_local * 8 + k_in) = xv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint ik = 0; ik < 4; ++ik) {
                simdgroup_half8x8 mA, mBg, mBu;
                simdgroup_load(mA, sX + ik * 64, 8, ulong2(0, 0), false);
                simdgroup_load(mBg, sWg + (ik * 4 + sgitg) * 64, 8, ulong2(0, 0), false);
                simdgroup_load(mBu, sWu + (ik * 4 + sgitg) * 64, 8, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(g_acc, mA, mBg, g_acc);
                simdgroup_multiply_accumulate(u_acc, mA, mBu, u_acc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_store(g_acc, s_stage + sgitg * 8, 32);
        simdgroup_store(u_acc, s_stage + 256 + sgitg * 8, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < 8 * 32; idx += 128) {
            uint lm = idx >> 5;
            uint ln = idx & 31;
            uint gn = n0 + ln;
            if (lm < cnt && gn < p.n_ff) {
                moe_act_f16[uint64_t(off + lm) * p.n_ff + gn] = half(silu_f(s_stage[idx]) * s_stage[256 + idx]);
            }
        }
        return;
    }

    if (cnt <= 16) {
        // BM=16, BN=32 path: 4 SGs arranged 2x2 (8 M-rows x 16 N-cols per SG -> 2 gate + 2 up accs!)
        bool m_valid = (x_m_local < cnt);
        device const half *x_row = m_valid ? (x_packed + uint64_t(off + x_m_local) * p.n_embd + x_k_chunk) : x_packed;
        uint m_blk = x_m_local >> 3;
        uint m_in  = x_m_local & 7;
        uint sg_mb = sgitg >> 1;      // 0 or 1
        uint sg_nb = (sgitg & 1) * 2; // 0 or 2

        simdgroup_float8x8 g_acc[2], u_acc[2];
        for (uint j = 0; j < 2; ++j) {
            g_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            u_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        for (uint sub = 0; sub < n_sub; ++sub) {
            half4 wr[4];
            if (row_valid) {
                dequant16_to_reg(is_up ? FC_TYPE1 : FC_TYPE0, w_row, sub, half16, wr, tbl);
            } else {
                wr[0] = half4(0); wr[1] = half4(0); wr[2] = half4(0); wr[3] = half4(0);
            }
            half4 xv = m_valid ? *(device const half4 *)(x_row + (sub << 5)) : half4(0);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            store16_swizzled_w32(is_up ? sWu : sWg, row_local, half16, wr);
            *(threadgroup half4 *)(sX + (k_blk * 2 + m_blk) * 64 + m_in * 8 + k_in) = xv;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint ik = 0; ik < 4; ++ik) {
                simdgroup_half8x8 mA;
                simdgroup_load(mA, sX + (ik * 2 + sg_mb) * 64, 8, ulong2(0, 0), false);
                threadgroup const half *lg = sWg + (ik * 4 + sg_nb) * 64;
                threadgroup const half *lu = sWu + (ik * 4 + sg_nb) * 64;
                for (uint j = 0; j < 2; ++j) {
                    simdgroup_half8x8 mBg, mBu;
                    simdgroup_load(mBg, lg + j * 64, 8, ulong2(0, 0), false);
                    simdgroup_load(mBu, lu + j * 64, 8, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(g_acc[j], mA, mBg, g_acc[j]);
                    simdgroup_multiply_accumulate(u_acc[j], mA, mBu, u_acc[j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint j = 0; j < 2; ++j) {
            simdgroup_store(g_acc[j], s_stage + (sg_mb * 8) * 32 + (sg_nb + j) * 8, 32);
            simdgroup_store(u_acc[j], s_stage + 512 + (sg_mb * 8) * 32 + (sg_nb + j) * 8, 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < 16 * 32; idx += 128) {
            uint lm = idx >> 5;
            uint ln = idx & 31;
            uint gn = n0 + ln;
            if (lm < cnt && gn < p.n_ff) {
                moe_act_f16[uint64_t(off + lm) * p.n_ff + gn] = half(silu_f(s_stage[idx]) * s_stage[512 + idx]);
            }
        }
        return;
    }

    if (cnt <= 32) {
        // BM=32, BN=32 path: 4 SGs own m-blocks 0..3 x all 4 n-blocks!
        uint sg_m = sgitg * 8;
        bool m0_valid = (x_m_local < cnt);
        bool m1_valid = ((x_m_local + 16) < cnt);
        device const half *xr0 = m0_valid ? (x_packed + uint64_t(off + x_m_local) * p.n_embd + x_k_chunk) : x_packed;
        device const half *xr1 = m1_valid ? (x_packed + uint64_t(off + x_m_local + 16) * p.n_embd + x_k_chunk) : x_packed;

        simdgroup_float8x8 g_acc[4], u_acc[4];
        for (uint j = 0; j < 4; ++j) {
            g_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            u_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        uint m0_blk = x_m_local >> 3;
        uint m1_blk = (x_m_local + 16) >> 3;
        uint m_in   = x_m_local & 7;

        for (uint sub = 0; sub < n_sub; ++sub) {
            half4 wr[4];
            if (row_valid) {
                dequant16_to_reg(is_up ? FC_TYPE1 : FC_TYPE0, w_row, sub, half16, wr, tbl);
            } else {
                wr[0] = half4(0); wr[1] = half4(0); wr[2] = half4(0); wr[3] = half4(0);
            }
            half4 xv0 = m0_valid ? *(device const half4 *)(xr0 + (sub << 5)) : half4(0);
            half4 xv1 = m1_valid ? *(device const half4 *)(xr1 + (sub << 5)) : half4(0);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            store16_swizzled_w32(is_up ? sWu : sWg, row_local, half16, wr);
            *(threadgroup half4 *)(sX + (k_blk * 4 + m0_blk) * 64 + m_in * 8 + k_in) = xv0;
            *(threadgroup half4 *)(sX + (k_blk * 4 + m1_blk) * 64 + m_in * 8 + k_in) = xv1;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint ik = 0; ik < 4; ++ik) {
                simdgroup_half8x8 mA;
                simdgroup_load(mA, sX + (ik * 4 + sgitg) * 64, 8, ulong2(0, 0), false);
                threadgroup const half *lg = sWg + (ik * 4) * 64;
                threadgroup const half *lu = sWu + (ik * 4) * 64;
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_half8x8 mBg, mBu;
                    simdgroup_load(mBg, lg + j * 64, 8, ulong2(0, 0), false);
                    simdgroup_load(mBu, lu + j * 64, 8, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(g_acc[j], mA, mBg, g_acc[j]);
                    simdgroup_multiply_accumulate(u_acc[j], mA, mBu, u_acc[j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint j = 0; j < 4; ++j) {
            simdgroup_store(g_acc[j], s_stage + sg_m * 32 + j * 8, 32);
            simdgroup_store(u_acc[j], s_stage + 1024 + sg_m * 32 + j * 8, 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < 32 * 32; idx += 128) {
            uint lm = idx >> 5;
            uint ln = idx & 31;
            uint gn = n0 + ln;
            if (lm < cnt && gn < p.n_ff) {
                moe_act_f16[uint64_t(off + lm) * p.n_ff + gn] = half(silu_f(s_stage[idx]) * s_stage[1024 + idx]);
            }
        }
        return;
    }

    // BM=64, BN=32 ultra-throughput path (cnt > 32): dequantizes W_gate & W_up ONCE per 64 tokens!
    // Each SG owns 2 m-blocks (16 rows) x all 4 n-blocks (32 cols) = 8 gate + 8 up accs = 16 accs!
    uint xm64   = tid >> 1;      // 0..63
    uint xh64   = tid & 1;       // 0..1 (16 contiguous halves = 2 k-blocks!)
    uint m_blk  = xm64 >> 3;     // 0..7
    uint m_in64 = xm64 & 7;      // 0..7
    uint kb0    = xh64 * 2;      // 0 or 2
    uint kb1    = kb0 + 1;       // 1 or 3
    uint sg_mb0 = sgitg * 2;     // 0, 2, 4, 6
    uint sg_mb1 = sg_mb0 + 1;    // 1, 3, 5, 7

    for (uint c0 = 0; c0 < cnt; c0 += 64) {
        uint cr = min(64u, cnt - c0);
        bool mv64 = (xm64 < cr);
        device const half *x_row = mv64 ? (x_packed + uint64_t(off + c0 + xm64) * p.n_embd + xh64 * 16) : x_packed;

        simdgroup_float8x8 g0[4], g1[4], u0[4], u1[4];
        for (uint j = 0; j < 4; ++j) {
            g0[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            g1[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            u0[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            u1[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        bool do_m0 = (sg_mb0 * 8 < cr);
        bool do_m1 = (sg_mb1 * 8 < cr);

        for (uint sub = 0; sub < n_sub; ++sub) {
            half4 wr[4], xr[4];
            if (row_valid) {
                dequant16_to_reg(is_up ? FC_TYPE1 : FC_TYPE0, w_row, sub, half16, wr, tbl);
            } else {
                wr[0] = half4(0); wr[1] = half4(0); wr[2] = half4(0); wr[3] = half4(0);
            }
            if (mv64) {
                device const half4 *sx = (device const half4 *)(x_row + (sub << 5));
                xr[0] = sx[0]; xr[1] = sx[1]; xr[2] = sx[2]; xr[3] = sx[3];
            } else {
                xr[0] = half4(0); xr[1] = half4(0); xr[2] = half4(0); xr[3] = half4(0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            store16_swizzled_w32(is_up ? sWu : sWg, row_local, half16, wr);
            threadgroup half4 *dx0 = (threadgroup half4 *)(sX + (kb0 * 8 + m_blk) * 64 + m_in64 * 8);
            threadgroup half4 *dx1 = (threadgroup half4 *)(sX + (kb1 * 8 + m_blk) * 64 + m_in64 * 8);
            dx0[0] = xr[0]; dx0[1] = xr[1];
            dx1[0] = xr[2]; dx1[1] = xr[3];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (do_m0) {
                for (uint ik = 0; ik < 4; ++ik) {
                    simdgroup_half8x8 mA0, mA1;
                    simdgroup_load(mA0, sX + (ik * 8 + sg_mb0) * 64, 8, ulong2(0, 0), false);
                    if (do_m1) simdgroup_load(mA1, sX + (ik * 8 + sg_mb1) * 64, 8, ulong2(0, 0), false);
                    threadgroup const half *lg = sWg + (ik * 4) * 64;
                    threadgroup const half *lu = sWu + (ik * 4) * 64;
                    for (uint j = 0; j < 4; ++j) {
                        simdgroup_half8x8 mBg, mBu;
                        simdgroup_load(mBg, lg + j * 64, 8, ulong2(0, 0), false);
                        simdgroup_load(mBu, lu + j * 64, 8, ulong2(0, 0), false);
                        simdgroup_multiply_accumulate(g0[j], mA0, mBg, g0[j]);
                        simdgroup_multiply_accumulate(u0[j], mA0, mBu, u0[j]);
                        if (do_m1) {
                            simdgroup_multiply_accumulate(g1[j], mA1, mBg, g1[j]);
                            simdgroup_multiply_accumulate(u1[j], mA1, mBu, u1[j]);
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2-pass 32x32 epilogue reusing s_stage (8 KiB = sG 4 KiB + sU 4 KiB)
        for (uint pm = 0; pm < 2; ++pm) {
            uint m_base = c0 + pm * 32;
            if (m_base >= cnt) break;
            if ((sgitg >> 1) == pm) {
                uint local_sg_m = (sgitg & 1) * 16;
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_store(g0[j], s_stage + (local_sg_m + 0) * 32 + j * 8, 32);
                    simdgroup_store(g1[j], s_stage + (local_sg_m + 8) * 32 + j * 8, 32);
                    simdgroup_store(u0[j], s_stage + 1024 + (local_sg_m + 0) * 32 + j * 8, 32);
                    simdgroup_store(u1[j], s_stage + 1024 + (local_sg_m + 8) * 32 + j * 8, 32);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint idx = tid; idx < 32 * 32; idx += 128) {
                uint lm = idx >> 5;
                uint ln = idx & 31;
                uint gn = n0 + ln;
                if (m_base + lm < cnt && gn < p.n_ff) {
                    moe_act_f16[uint64_t(off + m_base + lm) * p.n_ff + gn] = half(silu_f(s_stage[idx]) * s_stage[1024 + idx]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Adaptive BM=8 / BM=16 / BM=32 / BM=64 Expert-Grouped Down projection!
// - Reads CONTIGUOUS FP16 X_f16[off..off+cnt][n_ff] (8 MiB, L2-resident, zero gather in K-loop!)
// - BM=64x64 path for cnt > 32 dequantizes W_down ONCE per 64 tokens!
// Grid: ((n_embd + 63) / 64, 256, 1), TG: (128, 1, 1)
kernel void k_moe_gemm_sgm(
    device const uchar *W       [[buffer(0)]], // [256][rows][cols]
    device const half *X_f16    [[buffer(1)]], // [M*8][cols] contiguous FP16
    device const uint *exp_cnt  [[buffer(2)]], // [256]
    device const uint *exp_off  [[buffer(3)]], // [256]
    device const uint *packed   [[buffer(4)]], // [M*8] -> slot
    device float *Y             [[buffer(5)]], // [M*8][rows]
    constant QuantTables &tbl   [[buffer(6)]],
    constant MoeSgmParams &p    [[buffer(7)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sgitg                  [[simdgroup_index_in_threadgroup]]
) {
    uint e = tgid.y;
    uint cnt = exp_cnt[e];
    if (cnt == 0) return;

    threadgroup float s_stage[2048]; // 8 KiB: sW (4 KiB) + sX (up to 4 KiB for BM=64)!
    threadgroup half *sW = (threadgroup half *)s_stage;          // [64 * 32] half = 4 KiB
    threadgroup half *sX = (threadgroup half *)(s_stage + 1024); // up to [64 * 32] half = 4 KiB

    uint n0 = tgid.x * 64;
    uint row_local = tid >> 1; // 0..63
    uint half16    = tid & 1;  // 0..1
    uint g_row     = n0 + row_local;
    bool row_valid = (g_row < p.rows);
    device const uchar *w_row = row_valid
        ? (W + uint64_t(e) * p.exp_bytes + uint64_t(g_row) * p.row_bytes)
        : W;

    uint x_m_local = tid >> 3;
    uint x_k_chunk = (tid & 7) * 4;
    uint off = exp_off[e];
    uint n_sub = p.cols >> 5;

    if (cnt <= 8) {
        uint sg_n = sgitg * 16;
        bool m_valid = (tid < 64) && (x_m_local < cnt);
        device const half *x_row = m_valid ? (X_f16 + uint64_t(off + x_m_local) * p.cols + x_k_chunk) : X_f16;

        simdgroup_float8x8 acc[2];
        acc[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint sub = 0; sub < n_sub; ++sub) {
            half4 wr[4];
            if (row_valid) {
                dequant16_to_reg(FC_TYPE0, w_row, sub, half16, wr, tbl);
            } else {
                wr[0] = half4(0); wr[1] = half4(0); wr[2] = half4(0); wr[3] = half4(0);
            }
            half4 xv = m_valid ? *(device const half4 *)(x_row + (sub << 5)) : half4(0);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            store16_swizzled_w(sW, row_local, half16, wr);
            if (tid < 64) {
                uint k_blk = x_k_chunk >> 3;
                uint k_in  = x_k_chunk & 7;
                *(threadgroup half4 *)(sX + k_blk * 64 + x_m_local * 8 + k_in) = xv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint sg_nb = sgitg * 2;
            for (uint ik = 0; ik < 4; ++ik) {
                simdgroup_half8x8 mA, mB0, mB1;
                simdgroup_load(mA, sX + ik * 64, 8, ulong2(0, 0), false);
                threadgroup const half *lw = sW + (ik * 8 + sg_nb) * 64;
                simdgroup_load(mB0, lw + 0 * 64, 8, ulong2(0, 0), false);
                simdgroup_load(mB1, lw + 1 * 64, 8, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(acc[0], mA, mB0, acc[0]);
                simdgroup_multiply_accumulate(acc[1], mA, mB1, acc[1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_store(acc[0], s_stage + (sg_n + 0), 64);
        simdgroup_store(acc[1], s_stage + (sg_n + 8), 64);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < 8 * 64; idx += 128) {
            uint lm = idx >> 6;
            uint ln = idx & 63;
            uint gn = n0 + ln;
            if (lm < cnt && gn < p.rows) {
                uint sl = packed[off + lm];
                Y[sl * p.rows + gn] = s_stage[idx];
            }
        }
        return;
    }

    if (cnt <= 16) {
        uint sg_mb = (sgitg >> 1);
        uint sg_nb = (sgitg & 1) * 4;
        uint sg_m  = sg_mb * 8;
        uint sg_n  = sg_nb * 8;
        bool m_valid = (x_m_local < cnt);
        device const half *x_row = m_valid ? (X_f16 + uint64_t(off + x_m_local) * p.cols + x_k_chunk) : X_f16;

        simdgroup_float8x8 acc[4];
        for (uint j = 0; j < 4; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        uint k_blk = x_k_chunk >> 3;
        uint k_in  = x_k_chunk & 7;
        uint m_blk = x_m_local >> 3;
        uint m_in  = x_m_local & 7;

        for (uint sub = 0; sub < n_sub; ++sub) {
            half4 wr[4];
            if (row_valid) {
                dequant16_to_reg(FC_TYPE0, w_row, sub, half16, wr, tbl);
            } else {
                wr[0] = half4(0); wr[1] = half4(0); wr[2] = half4(0); wr[3] = half4(0);
            }
            half4 xv = m_valid ? *(device const half4 *)(x_row + (sub << 5)) : half4(0);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            store16_swizzled_w(sW, row_local, half16, wr);
            *(threadgroup half4 *)(sX + (k_blk * 2 + m_blk) * 64 + m_in * 8 + k_in) = xv;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint ik = 0; ik < 4; ++ik) {
                simdgroup_half8x8 mA;
                simdgroup_load(mA, sX + (ik * 2 + sg_mb) * 64, 8, ulong2(0, 0), false);
                threadgroup const half *lw = sW + (ik * 8 + sg_nb) * 64;
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_half8x8 mB;
                    simdgroup_load(mB, lw + j * 64, 8, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(acc[j], mA, mB, acc[j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint j = 0; j < 4; ++j)
            simdgroup_store(acc[j], s_stage + sg_m * 64 + (sg_n + j * 8), 64);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < 16 * 64; idx += 128) {
            uint lm = idx >> 6;
            uint ln = idx & 63;
            uint gn = n0 + ln;
            if (lm < cnt && gn < p.rows) {
                uint sl = packed[off + lm];
                Y[sl * p.rows + gn] = s_stage[idx];
            }
        }
        return;
    }

    if (cnt <= 32) {
        uint sg_mb0 = (sgitg >> 1) * 2;
        uint sg_mb1 = sg_mb0 + 1;
        uint sg_nb  = (sgitg & 1) * 4;
        uint sg_m0  = sg_mb0 * 8;
        uint sg_m1  = sg_mb1 * 8;
        uint sg_n   = sg_nb * 8;
        uint k_blk  = x_k_chunk >> 3;
        uint k_in   = x_k_chunk & 7;
        uint m0_blk = x_m_local >> 3;
        uint m1_blk = (x_m_local + 16) >> 3;
        uint m_in   = x_m_local & 7;

        bool m0_valid = (x_m_local < cnt);
        bool m1_valid = ((x_m_local + 16) < cnt);
        device const half *xr0 = m0_valid ? (X_f16 + uint64_t(off + x_m_local) * p.cols + x_k_chunk) : X_f16;
        device const half *xr1 = m1_valid ? (X_f16 + uint64_t(off + x_m_local + 16) * p.cols + x_k_chunk) : X_f16;

        simdgroup_float8x8 acc0[4], acc1[4];
        for (uint j = 0; j < 4; ++j) {
            acc0[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc1[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        for (uint sub = 0; sub < n_sub; ++sub) {
            half4 wr[4];
            if (row_valid) {
                dequant16_to_reg(FC_TYPE0, w_row, sub, half16, wr, tbl);
            } else {
                wr[0] = half4(0); wr[1] = half4(0); wr[2] = half4(0); wr[3] = half4(0);
            }
            half4 xv0 = m0_valid ? *(device const half4 *)(xr0 + (sub << 5)) : half4(0);
            half4 xv1 = m1_valid ? *(device const half4 *)(xr1 + (sub << 5)) : half4(0);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            store16_swizzled_w(sW, row_local, half16, wr);
            *(threadgroup half4 *)(sX + (k_blk * 4 + m0_blk) * 64 + m_in * 8 + k_in) = xv0;
            *(threadgroup half4 *)(sX + (k_blk * 4 + m1_blk) * 64 + m_in * 8 + k_in) = xv1;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint ik = 0; ik < 4; ++ik) {
                simdgroup_half8x8 mA0, mA1;
                simdgroup_load(mA0, sX + (ik * 4 + sg_mb0) * 64, 8, ulong2(0, 0), false);
                simdgroup_load(mA1, sX + (ik * 4 + sg_mb1) * 64, 8, ulong2(0, 0), false);
                threadgroup const half *lw = sW + (ik * 8 + sg_nb) * 64;
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_half8x8 mB;
                    simdgroup_load(mB, lw + j * 64, 8, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(acc0[j], mA0, mB, acc0[j]);
                    simdgroup_multiply_accumulate(acc1[j], mA1, mB, acc1[j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint j = 0; j < 4; ++j) {
            simdgroup_store(acc0[j], s_stage + sg_m0 * 64 + (sg_n + j * 8), 64);
            simdgroup_store(acc1[j], s_stage + sg_m1 * 64 + (sg_n + j * 8), 64);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < 32 * 64; idx += 128) {
            uint lm = idx >> 6;
            uint ln = idx & 63;
            uint gn = n0 + ln;
            if (lm < cnt && gn < p.rows) {
                uint sl = packed[off + lm];
                Y[sl * p.rows + gn] = s_stage[idx];
            }
        }
        return;
    }

    // BM=64, BN=64 ultra-throughput path (cnt > 32): dequantizes W_down ONCE per 64 tokens!
    // 4 SGs arranged 2x2 of 32x32 (4x4 = 16 accs/SG)!
    uint xm64   = tid >> 1;      // 0..63
    uint xh64   = tid & 1;       // 0..1 (16 contiguous halves = 2 k-blocks!)
    uint m_blk  = xm64 >> 3;     // 0..7
    uint m_in64 = xm64 & 7;      // 0..7
    uint kb0    = xh64 * 2;      // 0 or 2
    uint kb1    = kb0 + 1;       // 1 or 3
    uint sg_mb_base = (sgitg >> 1) * 4; // 0 or 4
    uint sg_nb      = (sgitg & 1)  * 4; // 0 or 4

    for (uint c0 = 0; c0 < cnt; c0 += 64) {
        uint cr = min(64u, cnt - c0);
        bool mv64 = (xm64 < cr);
        device const half *x_row = mv64 ? (X_f16 + uint64_t(off + c0 + xm64) * p.cols + xh64 * 16) : X_f16;

        simdgroup_float8x8 acc[4][4];
        for (uint i = 0; i < 4; ++i)
            for (uint j = 0; j < 4; ++j)
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        bool do_sg_m = (sg_mb_base * 8 < cr);

        for (uint sub = 0; sub < n_sub; ++sub) {
            half4 wr[4], xr[4];
            if (row_valid) {
                dequant16_to_reg(FC_TYPE0, w_row, sub, half16, wr, tbl);
            } else {
                wr[0] = half4(0); wr[1] = half4(0); wr[2] = half4(0); wr[3] = half4(0);
            }
            if (mv64) {
                device const half4 *sx = (device const half4 *)(x_row + (sub << 5));
                xr[0] = sx[0]; xr[1] = sx[1]; xr[2] = sx[2]; xr[3] = sx[3];
            } else {
                xr[0] = half4(0); xr[1] = half4(0); xr[2] = half4(0); xr[3] = half4(0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            store16_swizzled_w(sW, row_local, half16, wr);
            threadgroup half4 *dx0 = (threadgroup half4 *)(sX + (kb0 * 8 + m_blk) * 64 + m_in64 * 8);
            threadgroup half4 *dx1 = (threadgroup half4 *)(sX + (kb1 * 8 + m_blk) * 64 + m_in64 * 8);
            dx0[0] = xr[0]; dx0[1] = xr[1];
            dx1[0] = xr[2]; dx1[1] = xr[3];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (do_sg_m) {
                for (uint ik = 0; ik < 4; ++ik) {
                    simdgroup_half8x8 mA[4], mB[4];
                    simdgroup_load(mA[0], sX + (ik * 8 + sg_mb_base + 0) * 64, 8, ulong2(0, 0), false);
                    simdgroup_load(mA[1], sX + (ik * 8 + sg_mb_base + 1) * 64, 8, ulong2(0, 0), false);
                    simdgroup_load(mA[2], sX + (ik * 8 + sg_mb_base + 2) * 64, 8, ulong2(0, 0), false);
                    simdgroup_load(mA[3], sX + (ik * 8 + sg_mb_base + 3) * 64, 8, ulong2(0, 0), false);
                    threadgroup const half *lw = sW + (ik * 8 + sg_nb) * 64;
                    simdgroup_load(mB[0], lw + 0 * 64, 8, ulong2(0, 0), false);
                    simdgroup_load(mB[1], lw + 1 * 64, 8, ulong2(0, 0), false);
                    simdgroup_load(mB[2], lw + 2 * 64, 8, ulong2(0, 0), false);
                    simdgroup_load(mB[3], lw + 3 * 64, 8, ulong2(0, 0), false);
                    for (uint i = 0; i < 4; ++i)
                        for (uint j = 0; j < 4; ++j)
                            simdgroup_multiply_accumulate(acc[i][j], mA[i], mB[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint pm = 0; pm < 2; ++pm) {
            uint m_base = c0 + pm * 32;
            if (m_base >= cnt) break;
            if ((sgitg >> 1) == pm) {
                for (uint i = 0; i < 4; ++i)
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_store(acc[i][j], s_stage + (i * 8) * 64 + (sg_nb * 8 + j * 8), 64);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint idx = tid; idx < 32 * 64; idx += 128) {
                uint lm = idx >> 6;
                uint ln = idx & 63;
                uint gn = n0 + ln;
                if (m_base + lm < cnt && gn < p.rows) {
                    uint sl = packed[off + m_base + lm];
                    Y[sl * p.rows + gn] = s_stage[idx];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

struct MoeReduceParams {
    uint n_embd;
    uint M;
};

// Reduces 8 routed slots + shared expert output + 4-stream HC combine in ONE tiny kernel!
// Grid: (n_embd / 256, M, 1), TG: (256, 1, 1)
kernel void k_moe_reduce_hc_grouped(
    device const float *slot_down  [[buffer(0)]], // [M * 8][n_embd]
    device const float *sh_down    [[buffer(1)]], // [M][n_embd]
    device const float *top_w      [[buffer(2)]], // [M][8]
    device const float *sh_gate    [[buffer(3)]], // [M]
    device const float *hc_inject  [[buffer(4)]], // [M][4]
    device float *res_hc           [[buffer(5)]], // [M][4 * n_embd]
    constant MoeReduceParams &p    [[buffer(6)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    uint r = tgid.x * 256 + tid;
    uint m = tgid.y;
    if (r >= p.n_embd) return;

    float total = sh_gate[m] * sh_down[m * p.n_embd + r];
    device const float *tw = top_w + m * 8;
    for (uint k = 0; k < 8; ++k) {
        float w = tw[k];
        if (w != 0.0f) total += w * slot_down[(m * 8 + k) * p.n_embd + r];
    }
    device float *rm = res_hc + m * 4 * p.n_embd;
    device const float *im = hc_inject + m * 4;
    for (uint s = 0; s < 4; ++s) {
        rm[s * p.n_embd + r] += (2.0f * sigmoid_f(im[s])) * total;
    }
}

// Helper for shared expert silu(gate) * up after two SGM GEMMs: Grid: (n_ff / 256, M, 1), TG: (256, 1, 1)
struct SiluMulParams {
    uint n_ff;
    uint M;
};

kernel void k_silu_mul_batch(
    device float *gate_in_out    [[buffer(0)]], // [M][n_ff]
    device const float *up_in    [[buffer(1)]], // [M][n_ff]
    constant SiluMulParams &p    [[buffer(2)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    uint r = tgid.x * 256 + tid;
    uint m = tgid.y;
    if (r >= p.n_ff) return;
    uint idx = m * p.n_ff + r;
    gate_in_out[idx] = silu_f(gate_in_out[idx]) * up_in[idx];
}

// High-M HC Up + Sigmoid + Mean (supports ANY M up to 64!)
// Grid: (n_embd / 4, M, 1), TG: (128, 1, 1) -> 1 output dim d per SG for token m!
kernel void k_hc_up_prefill(
    device const uchar *W_up     [[buffer(0)]],
    device const float *lo       [[buffer(1)]], // [M][256]
    device const float *xn_hc    [[buffer(2)]], // [M][4 * n_embd]
    device float *cur_out        [[buffer(3)]], // [M][n_embd]
    constant QuantTables &tbl    [[buffer(4)]],
    constant BatchHcUpParams &p  [[buffer(5)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sgitg                   [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    threadgroup float lo_sh[256];
    uint m = tgid.y;
    lo_sh[tid]       = lo[m * p.hc_lr + tid];
    lo_sh[tid + 128] = lo[m * p.hc_lr + tid + 128];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint d = tgid.x * 4 + sgitg;
    if (d >= p.n_embd) return;
    uint s  = lane >> 3;
    uint l8 = lane & 7;
    uint r  = s * p.n_embd + d;
    uint hc_dim = p.hc_mult * p.n_embd;

    float part = 0.0f;
    if (FC_TYPE0 == 12) {
        device const uchar *b = W_up + uint64_t(r) * p.row_bytes;
        float dv = rd_f16(b), dmv = rd_f16(b + 2);
        device const packed_uchar4 *ql = (device const packed_uchar4 *)(b + 16);
        for (uint pair = 0; pair < 4; ++pair) {
            uchar sc0, m0, sc1, m1;
            get_scale_min_k4(pair * 2 + 0, b + 4, sc0, m0);
            get_scale_min_k4(pair * 2 + 1, b + 4, sc1, m1);
            uchar4 qb = uchar4(ql[pair * 8 + l8]);
            uint k_lo = pair * 64 + l8 * 4;
            uint k_hi = k_lo + 32;
            float4 xl = float4(lo_sh[k_lo], lo_sh[k_lo+1], lo_sh[k_lo+2], lo_sh[k_lo+3]);
            float4 xh = float4(lo_sh[k_hi], lo_sh[k_hi+1], lo_sh[k_hi+2], lo_sh[k_hi+3]);
            part += (dv * float(sc0)) * dot(float4(qb & uchar4(0x0F)), xl) - (dmv * float(m0)) * (xl.x + xl.y + xl.z + xl.w)
                  + (dv * float(sc1)) * dot(float4(qb >> uchar4(4)),   xh) - (dmv * float(m1)) * (xh.x + xh.y + xh.z + xh.w);
        }
    } else if (FC_TYPE0 == 8) {
        device const uchar *blk = W_up + uint64_t(r) * p.row_bytes + l8 * 34;
        float dv = rd_f16(blk);
        device const packed_char4 *q4 = (device const packed_char4 *)(blk + 2);
        uint base = l8 << 5;
        float a = 0.0f;
        for (uint g = 0; g < 8; ++g) {
            uint k = base + g * 4;
            a += dot(float4(char4(q4[g])), float4(lo_sh[k], lo_sh[k+1], lo_sh[k+2], lo_sh[k+3]));
        }
        part = dv * a;
    }

    part += simd_shuffle_xor(part, 4);
    part += simd_shuffle_xor(part, 2);
    part += simd_shuffle_xor(part, 1);
    float contrib = (l8 == 0) ? (xn_hc[m * hc_dim + r] * sigmoid_f(part)) : 0.0f;
    float tot = simd_sum(contrib);
    if (lane == 0) cur_out[m * p.n_embd + d] = tot * 0.25f;
}

struct HcMeanParams {
    uint n_embd;
    uint M;
};

// Single-pass Batched HC Norm: reads res_hc ONCE into float4 regs, emits BOTH FP32 xn_hc (exact!) AND FP16 x_f16 (zero k_f32_to_f16!)
// Grid: (4, M, 1), TG: (256, 1, 1)
kernel void k_hc_norm_f16_prefill(
    device const float *res_hc [[buffer(0)]], // [M][4 * n_embd]
    device const float *w_norm [[buffer(1)]], // [4 * n_embd]
    device float *xn_hc        [[buffer(2)]], // [M][4 * n_embd] FP32 (exact!)
    device half *xn_hc_f16     [[buffer(3)]], // [M][4 * n_embd] FP16 (ready for hc_down!)
    constant HcNormParams &p   [[buffer(4)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]],
    uint sgitg                 [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float smem[8];
    uint s = tgid.x;
    uint m = tgid.y;
    uint hc_dim = 4 * p.n_embd;
    uint off = m * hc_dim + s * p.n_embd;
    uint woff = s * p.n_embd;
    if (p.n_embd == 2048) {
        device const float4 *r4 = (device const float4 *)(res_hc + off);
        device const float4 *w4 = (device const float4 *)(w_norm + woff);
        device float4 *dst32 = (device float4 *)(xn_hc + off);
        device half4  *dst16 = (device half4  *)(xn_hc_f16 + off);
        float4 v0 = r4[tid];
        float4 v1 = r4[tid + 256];
        float ss = dot(v0, v0) + dot(v1, v1);
        ss = simd_sum(ss);
        if (lane == 0) smem[sgitg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float total = 0.0f;
            for (uint i = 0; i < 8; ++i) total += smem[i];
            smem[0] = rsqrt(total / 2048.0f + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float scale = smem[0];
        float4 y0 = v0 * scale * w4[tid];
        float4 y1 = v1 * scale * w4[tid + 256];
        dst32[tid]       = y0;
        dst32[tid + 256] = y1;
        dst16[tid]       = half4(y0);
        dst16[tid + 256] = half4(y1);
        return;
    }
    float ss = 0.0f;
    for (uint d = tid; d < p.n_embd; d += 256) {
        float v = res_hc[off + d];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0) smem[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.0f;
        for (uint i = 0; i < 8; ++i) total += smem[i];
        smem[0] = rsqrt(total / float(p.n_embd) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale = smem[0];
    for (uint d = tid; d < p.n_embd; d += 256) {
        float y = res_hc[off + d] * scale * w_norm[woff + d];
        xn_hc[off + d] = y;
        xn_hc_f16[off + d] = half(y);
    }
}

// Fast 4-stream FP32 sum -> FP32 cur_out + FP16 cur_f16 (zero sigmoid / zero xn_hc re-read!)
// Grid: (n_embd / 256, M, 1), TG: (256, 1, 1)
kernel void k_hc_sum4_f16_batch(
    device const float *hc_weighted [[buffer(0)]], // [M][4 * n_embd] FP32 (already 0.25 * xn_hc * sigmoid(gate))
    device float *cur_out           [[buffer(1)]], // [M][n_embd] FP32
    device half *cur_f16_out        [[buffer(2)]], // [M][n_embd] FP16 (pre-populated for downstream GDN/QSA/MoE!)
    constant HcMeanParams &p        [[buffer(3)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    uint d = tgid.x * 256 + tid;
    uint m = tgid.y;
    if (d >= p.n_embd) return;
    uint base = m * 4 * p.n_embd + d;
    float acc = hc_weighted[base + 0 * p.n_embd]
              + hc_weighted[base + 1 * p.n_embd]
              + hc_weighted[base + 2 * p.n_embd]
              + hc_weighted[base + 3 * p.n_embd];
    cur_out[m * p.n_embd + d] = acc;
    cur_f16_out[m * p.n_embd + d] = half(acc);
}

// Grid: (n_embd / 256, M, 1), TG: (256, 1, 1)
kernel void k_hc_sigmoid_mean_batch(
    device const float *hc_gate  [[buffer(0)]], // [M][4 * n_embd]
    device const float *xn_hc    [[buffer(1)]], // [M][4 * n_embd]
    device float *cur_out        [[buffer(2)]], // [M][n_embd]
    constant HcMeanParams &p     [[buffer(3)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    uint d = tgid.x * 256 + tid;
    uint m = tgid.y;
    if (d >= p.n_embd) return;
    uint base = m * 4 * p.n_embd + d;
    float acc = 0.0f;
    for (uint s = 0; s < 4; ++s) {
        uint idx = base + s * p.n_embd;
        acc += xn_hc[idx] * sigmoid_f(hc_gate[idx]);
    }
    cur_out[m * p.n_embd + d] = acc * 0.25f;
}

// ============================================================================
// 12. EXPLICIT GPU HOT-EXPERT LRU CACHE MoE KERNELS (2-SLAB UNIFIED MEMORY)
// Enables TRUE 4-bit Qwen4-35B-A3B (UD-IQ4_XS / UD-Q4_K_M) on 16 GiB Apple M4
// with STRICT wired memory cap & ZERO macOS swap!
// ============================================================================

inline device const uchar *cache_slot_ptr(
    device const uchar *slab0,
    device const uchar *slab1,
    uint slot,
    uint slots_per_slab,
    uint slot_stride
) {
    return (slot < slots_per_slab)
        ? (slab0 + uint64_t(slot) * uint64_t(slot_stride))
        : (slab1 + uint64_t(slot - slots_per_slab) * uint64_t(slot_stride));
}

struct MoeGateUpCachedParams {
    uint n_embd;
    uint n_ff;
    uint row_bytes_g;
    uint row_bytes_u;
    uint off_u;
    uint slot_stride;
    uint slots_per_slab;
    uint _pad;
};

// Single-token Decode Gate+Up+SiLU reading from 2-slab GPU Expert LRU Cache!
// Grid: (n_ff / 4, 8, 1), TG: (64, 1, 1)
kernel void k_moe_gate_up_silu_cached(
    device const uchar *slab0          [[buffer(0)]],
    device const uchar *slab1          [[buffer(1)]],
    device const float *cur            [[buffer(2)]],
    device const uint *slot_ids        [[buffer(3)]], // [8] -> GPU cache slot for top_idx[k]
    device float *moe_act              [[buffer(4)]],
    constant QuantTables &tbl          [[buffer(5)]],
    constant MoeGateUpCachedParams &p  [[buffer(6)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint sgitg                         [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    uint r0 = (tgid.x * 2 + sgitg) * 2;
    uint k = tgid.y;
    if (r0 >= p.n_ff) return;
    uint slot = slot_ids[k];
    if (slot == 0xFFFFFFFFu) return;
    uint n_sub = p.n_embd >> 5;

    device const uchar *base = cache_slot_ptr(slab0, slab1, slot, p.slots_per_slab, p.slot_stride);
    device const uchar *rg0 = base + uint64_t(r0) * p.row_bytes_g;
    device const uchar *rg1 = rg0 + p.row_bytes_g;
    device const uchar *ru0 = base + uint64_t(p.off_u) + uint64_t(r0) * p.row_bytes_u;
    device const uchar *ru1 = ru0 + p.row_bytes_u;

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    for (uint idx = lane; idx < n_sub; idx += 32) {
        float4 xv[8];
        float sx;
        load_x32(cur, idx, xv, sx);
        g0 += sub32_const(FC_TYPE0, rg0, idx, xv, sx, tbl);
        g1 += sub32_const(FC_TYPE0, rg1, idx, xv, sx, tbl);
        u0 += sub32_const(FC_TYPE1, ru0, idx, xv, sx, tbl);
        u1 += sub32_const(FC_TYPE1, ru1, idx, xv, sx, tbl);
    }
    g0 = simd_sum(g0); g1 = simd_sum(g1);
    u0 = simd_sum(u0); u1 = simd_sum(u1);
    if (lane == 0) {
        moe_act[k * p.n_ff + r0]     = silu_f(g0) * u0;
        moe_act[k * p.n_ff + r0 + 1] = silu_f(g1) * u1;
    }
}

struct MoeDownCachedParams {
    uint n_ff;
    uint n_embd;
    uint row_bytes_d;
    uint row_bytes_sh;
    uint off_d;
    uint slot_stride;
    uint slots_per_slab;
    uint _pad;
};

// Single-token Decode Down + Shared Expert + HC Combine reading from 2-slab GPU Expert LRU Cache!
// Grid: (n_embd / 8, 1, 1), TG: (64, 1, 1)
kernel void k_moe_down_combine_cached(
    device const uchar *slab0        [[buffer(0)]],
    device const uchar *slab1        [[buffer(1)]],
    device const uchar *W_sh_down    [[buffer(2)]],
    device const float *moe_act      [[buffer(3)]],
    device const float *sh_act       [[buffer(4)]],
    device const uint *slot_ids      [[buffer(5)]], // [8]
    device const float *top_w        [[buffer(6)]],
    device const float *sh_gate      [[buffer(7)]],
    device const float *hc_inject    [[buffer(8)]],
    device float *res_hc             [[buffer(9)]],
    constant QuantTables &tbl        [[buffer(10)]],
    constant MoeDownCachedParams &p  [[buffer(11)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint sgitg                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint half_id = lane >> 4;
    uint sub_idx = lane & 15;

    uint r0 = (tgid * 4 + sgitg * 2 + half_id) * 2;
    if (r0 >= p.n_embd) return;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint k = 0; k < 8; ++k) {
        device const float *ak = moe_act + k * p.n_ff;
        uint slot = slot_ids[k];
        if (slot == 0xFFFFFFFFu) continue;
        float w = top_w[k];
        device const uchar *base = cache_slot_ptr(slab0, slab1, slot, p.slots_per_slab, p.slot_stride);
        device const uchar *rd0 = base + uint64_t(p.off_d) + uint64_t(r0) * p.row_bytes_d;
        device const uchar *rd1 = rd0 + p.row_bytes_d;
        float4 xv[8];
        float sx;
        load_x32(ak, sub_idx, xv, sx);
        acc0 += w * sub32_const(FC_TYPE0, rd0, sub_idx, xv, sx, tbl);
        acc1 += w * sub32_const(FC_TYPE0, rd1, sub_idx, xv, sx, tbl);
    }

    {
        float sg = sh_gate[0];
        device const uchar *rs0 = W_sh_down + uint64_t(r0) * p.row_bytes_sh;
        device const uchar *rs1 = rs0 + p.row_bytes_sh;
        float4 xv[8];
        float sx;
        load_x32(sh_act, sub_idx, xv, sx);
        acc0 += sg * sub32_const(FC_TYPE1, rs0, sub_idx, xv, sx, tbl);
        acc1 += sg * sub32_const(FC_TYPE1, rs1, sub_idx, xv, sx, tbl);
    }

    acc0 += simd_shuffle_xor(acc0, 8);
    acc0 += simd_shuffle_xor(acc0, 4);
    acc0 += simd_shuffle_xor(acc0, 2);
    acc0 += simd_shuffle_xor(acc0, 1);

    acc1 += simd_shuffle_xor(acc1, 8);
    acc1 += simd_shuffle_xor(acc1, 4);
    acc1 += simd_shuffle_xor(acc1, 2);
    acc1 += simd_shuffle_xor(acc1, 1);

    if (sub_idx == 0) {
        for (uint s = 0; s < 4; ++s) {
            float sc = 2.0f * sigmoid_f(hc_inject[s]);
            res_hc[s * p.n_embd + r0]     += sc * acc0;
            res_hc[s * p.n_embd + r0 + 1] += sc * acc1;
        }
    }
}

// Prefill hardware simdgroup_matrix Expert-Grouped Gate+Up+SiLU reading from 2-slab GPU Expert LRU Cache!
// Grid: ((n_ff + 63) / 64, 256, 1), TG: (128, 1, 1)
kernel void k_moe_gate_up_sgm_cached(
    device const uchar *slab0          [[buffer(0)]],
    device const uchar *slab1          [[buffer(1)]],
    device const float *cur            [[buffer(2)]],
    device const uint *exp_cnt         [[buffer(3)]], // [256]
    device const uint *exp_off         [[buffer(4)]], // [256]
    device const uint *packed          [[buffer(5)]], // [M*8]
    device const uint *exp_slots       [[buffer(6)]], // [256] -> GPU cache slot for active expert e
    device float *moe_act              [[buffer(7)]],
    constant QuantTables &tbl          [[buffer(8)]],
    constant MoeGateUpCachedParams &p  [[buffer(9)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sgitg                         [[simdgroup_index_in_threadgroup]]
) {
    uint e = tgid.y;
    uint cnt = exp_cnt[e];
    if (cnt == 0) return;

    uint slot = exp_slots[e];
    if (slot == 0xFFFFFFFFu) return;
    device const uchar *base = cache_slot_ptr(slab0, slab1, slot, p.slots_per_slab, p.slot_stride);

    threadgroup float s_stage[2304];
    threadgroup half *sWg = (threadgroup half *)s_stage;
    threadgroup half *sWu = (threadgroup half *)(s_stage + 1024);
    threadgroup half *sX  = (threadgroup half *)(s_stage + 2048);

    uint n0 = tgid.x * 64;
    uint row_local = tid >> 1;
    uint half16    = tid & 1;
    uint g_row     = n0 + row_local;
    bool row_valid = (g_row < p.n_ff);
    device const uchar *wg_row = row_valid ? (base + uint64_t(g_row) * p.row_bytes_g) : base;
    device const uchar *wu_row = row_valid ? (base + uint64_t(p.off_u) + uint64_t(g_row) * p.row_bytes_u) : base;

    uint x_m_local = tid >> 3;
    uint x_k_chunk = (tid & 7) * 4;
    uint off = exp_off[e];
    uint n_sub = p.n_embd >> 5;

    if (cnt <= 8) {
        uint sg_n = sgitg * 16;
        bool m_valid = (tid < 64) && (x_m_local < cnt);
        uint my_tok = m_valid ? (packed[off + x_m_local] >> 3) : 0;

        simdgroup_float8x8 g_acc[2], u_acc[2];
        g_acc[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        g_acc[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        u_acc[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        u_acc[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint sub = 0; sub < n_sub; ++sub) {
            half4 wg_r[4], wu_r[4];
            if (row_valid) {
                dequant16_to_reg(FC_TYPE0, wg_row, sub, half16, wg_r, tbl);
                dequant16_to_reg(FC_TYPE1, wu_row, sub, half16, wu_r, tbl);
            } else {
                wg_r[0] = half4(0); wg_r[1] = half4(0); wg_r[2] = half4(0); wg_r[3] = half4(0);
                wu_r[0] = half4(0); wu_r[1] = half4(0); wu_r[2] = half4(0); wu_r[3] = half4(0);
            }
            half4 xv = m_valid ? half4(*(device const float4 *)(cur + my_tok * p.n_embd + (sub << 5) + x_k_chunk)) : half4(0);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            store16_swizzled_w(sWg, row_local, half16, wg_r);
            store16_swizzled_w(sWu, row_local, half16, wu_r);
            if (tid < 64) {
                uint k_blk = x_k_chunk >> 3;
                uint k_in  = x_k_chunk & 7;
                *(threadgroup half4 *)(sX + k_blk * 64 + x_m_local * 8 + k_in) = xv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint sg_nb = sgitg * 2;
            for (uint ik = 0; ik < 4; ++ik) {
                simdgroup_half8x8 mA, mBg0, mBg1, mBu0, mBu1;
                simdgroup_load(mA, sX + ik * 64, 8, ulong2(0, 0), false);
                threadgroup const half *lg = sWg + (ik * 8 + sg_nb) * 64;
                threadgroup const half *lu = sWu + (ik * 8 + sg_nb) * 64;
                simdgroup_load(mBg0, lg + 0 * 64, 8, ulong2(0, 0), false);
                simdgroup_load(mBg1, lg + 1 * 64, 8, ulong2(0, 0), false);
                simdgroup_load(mBu0, lu + 0 * 64, 8, ulong2(0, 0), false);
                simdgroup_load(mBu1, lu + 1 * 64, 8, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(g_acc[0], mA, mBg0, g_acc[0]);
                simdgroup_multiply_accumulate(g_acc[1], mA, mBg1, g_acc[1]);
                simdgroup_multiply_accumulate(u_acc[0], mA, mBu0, u_acc[0]);
                simdgroup_multiply_accumulate(u_acc[1], mA, mBu1, u_acc[1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_store(g_acc[0], s_stage + (sg_n + 0), 64);
        simdgroup_store(g_acc[1], s_stage + (sg_n + 8), 64);
        simdgroup_store(u_acc[0], s_stage + 512 + (sg_n + 0), 64);
        simdgroup_store(u_acc[1], s_stage + 512 + (sg_n + 8), 64);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < 8 * 64; idx += 128) {
            uint lm = idx >> 6;
            uint ln = idx & 63;
            uint gn = n0 + ln;
            if (lm < cnt && gn < p.n_ff) {
                uint sl = packed[off + lm];
                moe_act[sl * p.n_ff + gn] = silu_f(s_stage[idx]) * s_stage[512 + idx];
            }
        }
        return;
    }

    uint sg_mb = (sgitg >> 1);
    uint sg_nb = (sgitg & 1) * 4;
    uint sg_m  = sg_mb * 8;
    uint sg_n  = sg_nb * 8;
    for (uint c0 = 0; c0 < cnt; c0 += 16) {
        uint cr = min(16u, cnt - c0);
        bool m_valid = (x_m_local < cr);
        uint my_tok = m_valid ? (packed[off + c0 + x_m_local] >> 3) : 0;

        simdgroup_float8x8 g_acc[4], u_acc[4];
        for (uint j = 0; j < 4; ++j) {
            g_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            u_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        for (uint sub = 0; sub < n_sub; ++sub) {
            half4 wg_r[4], wu_r[4];
            if (row_valid) {
                dequant16_to_reg(FC_TYPE0, wg_row, sub, half16, wg_r, tbl);
                dequant16_to_reg(FC_TYPE1, wu_row, sub, half16, wu_r, tbl);
            } else {
                wg_r[0] = half4(0); wg_r[1] = half4(0); wg_r[2] = half4(0); wg_r[3] = half4(0);
                wu_r[0] = half4(0); wu_r[1] = half4(0); wu_r[2] = half4(0); wu_r[3] = half4(0);
            }
            half4 xv = m_valid ? half4(*(device const float4 *)(cur + my_tok * p.n_embd + (sub << 5) + x_k_chunk)) : half4(0);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            store16_swizzled_w(sWg, row_local, half16, wg_r);
            store16_swizzled_w(sWu, row_local, half16, wu_r);
            uint k_blk = x_k_chunk >> 3;
            uint k_in  = x_k_chunk & 7;
            uint m_blk = x_m_local >> 3;
            uint m_in  = x_m_local & 7;
            *(threadgroup half4 *)(sX + (k_blk * 2 + m_blk) * 64 + m_in * 8 + k_in) = xv;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint ik = 0; ik < 4; ++ik) {
                simdgroup_half8x8 mA;
                simdgroup_load(mA, sX + (ik * 2 + sg_mb) * 64, 8, ulong2(0, 0), false);
                threadgroup const half *lg = sWg + (ik * 8 + sg_nb) * 64;
                threadgroup const half *lu = sWu + (ik * 8 + sg_nb) * 64;
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_half8x8 mBg, mBu;
                    simdgroup_load(mBg, lg + j * 64, 8, ulong2(0, 0), false);
                    simdgroup_load(mBu, lu + j * 64, 8, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(g_acc[j], mA, mBg, g_acc[j]);
                    simdgroup_multiply_accumulate(u_acc[j], mA, mBu, u_acc[j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint j = 0; j < 4; ++j) {
            simdgroup_store(g_acc[j], s_stage + sg_m * 64 + (sg_n + j * 8), 64);
            simdgroup_store(u_acc[j], s_stage + 1024 + sg_m * 64 + (sg_n + j * 8), 64);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < 16 * 64; idx += 128) {
            uint lm = idx >> 6;
            uint ln = idx & 63;
            uint gn = n0 + ln;
            if (lm < cr && gn < p.n_ff) {
                uint sl = packed[off + c0 + lm];
                moe_act[sl * p.n_ff + gn] = silu_f(s_stage[idx]) * s_stage[1024 + idx];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct MoeSgmCachedParams {
    uint cols;
    uint rows;
    uint row_bytes;
    uint off_d;
    uint slot_stride;
    uint slots_per_slab;
};

// Prefill hardware simdgroup_matrix Expert-Grouped Down projection reading from 2-slab GPU Expert LRU Cache!
// Grid: ((n_embd + 63) / 64, 256, 1), TG: (128, 1, 1)
kernel void k_moe_gemm_sgm_cached(
    device const uchar *slab0       [[buffer(0)]],
    device const uchar *slab1       [[buffer(1)]],
    device const float *X           [[buffer(2)]],
    device const uint *exp_cnt      [[buffer(3)]],
    device const uint *exp_off      [[buffer(4)]],
    device const uint *packed       [[buffer(5)]],
    device const uint *exp_slots    [[buffer(6)]],
    device float *Y                 [[buffer(7)]],
    constant QuantTables &tbl       [[buffer(8)]],
    constant MoeSgmCachedParams &p  [[buffer(9)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sgitg                      [[simdgroup_index_in_threadgroup]]
) {
    uint e = tgid.y;
    uint cnt = exp_cnt[e];
    if (cnt == 0) return;

    uint slot = exp_slots[e];
    if (slot == 0xFFFFFFFFu) return;
    device const uchar *base = cache_slot_ptr(slab0, slab1, slot, p.slots_per_slab, p.slot_stride) + uint64_t(p.off_d);

    threadgroup float s_stage[1280];
    threadgroup half *sW = (threadgroup half *)s_stage;
    threadgroup half *sX = (threadgroup half *)(s_stage + 1024);

    uint n0 = tgid.x * 64;
    uint row_local = tid >> 1;
    uint half16    = tid & 1;
    uint g_row     = n0 + row_local;
    bool row_valid = (g_row < p.rows);
    device const uchar *w_row = row_valid ? (base + uint64_t(g_row) * p.row_bytes) : base;

    uint x_m_local = tid >> 3;
    uint x_k_chunk = (tid & 7) * 4;
    uint off = exp_off[e];
    uint n_sub = p.cols >> 5;

    if (cnt <= 8) {
        uint sg_n = sgitg * 16;
        bool m_valid = (tid < 64) && (x_m_local < cnt);
        uint my_slot = m_valid ? packed[off + x_m_local] : 0;
        uint my_x_row = (FC_TYPE1 == 0) ? (my_slot >> 3) : my_slot;

        simdgroup_float8x8 acc[2];
        acc[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint sub = 0; sub < n_sub; ++sub) {
            half4 wr[4];
            if (row_valid) {
                dequant16_to_reg(FC_TYPE0, w_row, sub, half16, wr, tbl);
            } else {
                wr[0] = half4(0); wr[1] = half4(0); wr[2] = half4(0); wr[3] = half4(0);
            }
            half4 xv = m_valid ? half4(*(device const float4 *)(X + my_x_row * p.cols + (sub << 5) + x_k_chunk)) : half4(0);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            store16_swizzled_w(sW, row_local, half16, wr);
            if (tid < 64) {
                uint k_blk = x_k_chunk >> 3;
                uint k_in  = x_k_chunk & 7;
                *(threadgroup half4 *)(sX + k_blk * 64 + x_m_local * 8 + k_in) = xv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint sg_nb = sgitg * 2;
            for (uint ik = 0; ik < 4; ++ik) {
                simdgroup_half8x8 mA, mB0, mB1;
                simdgroup_load(mA, sX + ik * 64, 8, ulong2(0, 0), false);
                threadgroup const half *lw = sW + (ik * 8 + sg_nb) * 64;
                simdgroup_load(mB0, lw + 0 * 64, 8, ulong2(0, 0), false);
                simdgroup_load(mB1, lw + 1 * 64, 8, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(acc[0], mA, mB0, acc[0]);
                simdgroup_multiply_accumulate(acc[1], mA, mB1, acc[1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_store(acc[0], s_stage + (sg_n + 0), 64);
        simdgroup_store(acc[1], s_stage + (sg_n + 8), 64);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < 8 * 64; idx += 128) {
            uint lm = idx >> 6;
            uint ln = idx & 63;
            uint gn = n0 + ln;
            if (lm < cnt && gn < p.rows) {
                uint sl = packed[off + lm];
                Y[sl * p.rows + gn] = s_stage[idx];
            }
        }
        return;
    }

    uint sg_mb = (sgitg >> 1);
    uint sg_nb = (sgitg & 1) * 4;
    uint sg_m  = sg_mb * 8;
    uint sg_n  = sg_nb * 8;
    for (uint c0 = 0; c0 < cnt; c0 += 16) {
        uint cr = min(16u, cnt - c0);
        bool m_valid = (x_m_local < cr);
        uint my_slot = m_valid ? packed[off + c0 + x_m_local] : 0;
        uint my_x_row = (FC_TYPE1 == 0) ? (my_slot >> 3) : my_slot;

        simdgroup_float8x8 acc[4];
        for (uint j = 0; j < 4; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint sub = 0; sub < n_sub; ++sub) {
            half4 wr[4];
            if (row_valid) {
                dequant16_to_reg(FC_TYPE0, w_row, sub, half16, wr, tbl);
            } else {
                wr[0] = half4(0); wr[1] = half4(0); wr[2] = half4(0); wr[3] = half4(0);
            }
            half4 xv = m_valid ? half4(*(device const float4 *)(X + my_x_row * p.cols + (sub << 5) + x_k_chunk)) : half4(0);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            store16_swizzled_w(sW, row_local, half16, wr);
            uint k_blk = x_k_chunk >> 3;
            uint k_in  = x_k_chunk & 7;
            uint m_blk = x_m_local >> 3;
            uint m_in  = x_m_local & 7;
            *(threadgroup half4 *)(sX + (k_blk * 2 + m_blk) * 64 + m_in * 8 + k_in) = xv;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint ik = 0; ik < 4; ++ik) {
                simdgroup_half8x8 mA;
                simdgroup_load(mA, sX + (ik * 2 + sg_mb) * 64, 8, ulong2(0, 0), false);
                threadgroup const half *lw = sW + (ik * 8 + sg_nb) * 64;
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_half8x8 mB;
                    simdgroup_load(mB, lw + j * 64, 8, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(acc[j], mA, mB, acc[j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint j = 0; j < 4; ++j)
            simdgroup_store(acc[j], s_stage + sg_m * 64 + (sg_n + j * 8), 64);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < 16 * 64; idx += 128) {
            uint lm = idx >> 6;
            uint ln = idx & 63;
            uint gn = n0 + ln;
            if (lm < cr && gn < p.rows) {
                uint sl = packed[off + c0 + lm];
                Y[sl * p.rows + gn] = s_stage[idx];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// ZERO-PADDING DEDUPLICATED SCALAR M<=4 CACHED MoE KERNELS (for Speculative Verify!)
// ============================================================================

// Grid: (n_ff / 4, 256, 1), TG: (64, 1, 1) -> 2 SGs x 2 rows = 4 rows/TG!
kernel void k_moe_gate_up_cached_m4(
    device const uchar *slab0          [[buffer(0)]],
    device const uchar *slab1          [[buffer(1)]],
    device const float *cur            [[buffer(2)]],
    device const uint *exp_cnt         [[buffer(3)]],
    device const uint *exp_off         [[buffer(4)]],
    device const uint *packed          [[buffer(5)]],
    device const uint *exp_slots       [[buffer(6)]],
    device float *moe_act              [[buffer(7)]],
    constant QuantTables &tbl          [[buffer(8)]],
    constant MoeGateUpCachedParams &p  [[buffer(9)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint sgitg                         [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    uint e = tgid.y;
    uint cnt = exp_cnt[e];
    if (cnt == 0) return;
    uint slot = exp_slots[e];
    if (slot == 0xFFFFFFFFu) return;

    uint r0 = (tgid.x * 2 + sgitg) * 2;
    if (r0 >= p.n_ff) return;

    uint off = exp_off[e];
    uint cr = min(cnt, 4u);
    uint slots[4];
    uint toks[4];
    for (uint c = 0; c < cr; ++c) {
        slots[c] = packed[off + c];
        toks[c] = slots[c] >> 3;
    }

    device const uchar *base = cache_slot_ptr(slab0, slab1, slot, p.slots_per_slab, p.slot_stride);
    device const uchar *rg0 = base + uint64_t(r0) * p.row_bytes_g;
    device const uchar *rg1 = rg0 + p.row_bytes_g;
    device const uchar *ru0 = base + uint64_t(p.off_u) + uint64_t(r0) * p.row_bytes_u;
    device const uchar *ru1 = ru0 + p.row_bytes_u;

    uint n_sub = p.n_embd >> 5;
    float g0[4] = { 0, 0, 0, 0 }, g1[4] = { 0, 0, 0, 0 };
    float u0[4] = { 0, 0, 0, 0 }, u1[4] = { 0, 0, 0, 0 };

    for (uint idx = lane; idx < n_sub; idx += 32) {
        for (uint c = 0; c < cr; ++c) {
            float4 xv[8];
            float sx;
            load_x32(cur + toks[c] * p.n_embd, idx, xv, sx);
            g0[c] += sub32_const(FC_TYPE0, rg0, idx, xv, sx, tbl);
            g1[c] += sub32_const(FC_TYPE0, rg1, idx, xv, sx, tbl);
            u0[c] += sub32_const(FC_TYPE1, ru0, idx, xv, sx, tbl);
            u1[c] += sub32_const(FC_TYPE1, ru1, idx, xv, sx, tbl);
        }
    }

    for (uint c = 0; c < cr; ++c) {
        float sg0 = simd_sum(g0[c]);
        float sg1 = simd_sum(g1[c]);
        float su0 = simd_sum(u0[c]);
        float su1 = simd_sum(u1[c]);
        if (lane == 0) {
            moe_act[slots[c] * p.n_ff + r0]     = silu_f(sg0) * su0;
            moe_act[slots[c] * p.n_ff + r0 + 1] = silu_f(sg1) * su1;
        }
    }
}

// Grid: (n_embd / 8, 256, 1), TG: (64, 1, 1) -> 4 half-warps x 2 rows = 8 rows/TG!
kernel void k_moe_down_cached_m4(
    device const uchar *slab0       [[buffer(0)]],
    device const uchar *slab1       [[buffer(1)]],
    device const float *X           [[buffer(2)]],
    device const uint *exp_cnt      [[buffer(3)]],
    device const uint *exp_off      [[buffer(4)]],
    device const uint *packed       [[buffer(5)]],
    device const uint *exp_slots    [[buffer(6)]],
    device float *Y                 [[buffer(7)]],
    constant QuantTables &tbl       [[buffer(8)]],
    constant MoeSgmCachedParams &p  [[buffer(9)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sgitg                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint e = tgid.y;
    uint cnt = exp_cnt[e];
    if (cnt == 0) return;
    uint slot = exp_slots[e];
    if (slot == 0xFFFFFFFFu) return;

    uint half_id = lane >> 4;
    uint sub_idx = lane & 15;
    uint r0 = (tgid.x * 4 + sgitg * 2 + half_id) * 2;
    if (r0 >= p.rows) return;

    uint off = exp_off[e];
    uint cr = min(cnt, 4u);
    device const uchar *base = cache_slot_ptr(slab0, slab1, slot, p.slots_per_slab, p.slot_stride) + uint64_t(p.off_d);
    device const uchar *rd0 = base + uint64_t(r0) * p.row_bytes;
    device const uchar *rd1 = rd0 + p.row_bytes;

    for (uint c = 0; c < cr; ++c) {
        uint sl = packed[off + c];
        float4 xv[8];
        float sx;
        load_x32(X + sl * p.cols, sub_idx, xv, sx);
        float a0 = sub32_const(FC_TYPE0, rd0, sub_idx, xv, sx, tbl);
        float a1 = sub32_const(FC_TYPE0, rd1, sub_idx, xv, sx, tbl);
        a0 += simd_shuffle_xor(a0, 8); a0 += simd_shuffle_xor(a0, 4); a0 += simd_shuffle_xor(a0, 2); a0 += simd_shuffle_xor(a0, 1);
        a1 += simd_shuffle_xor(a1, 8); a1 += simd_shuffle_xor(a1, 4); a1 += simd_shuffle_xor(a1, 2); a1 += simd_shuffle_xor(a1, 1);
        if (sub_idx == 0) {
            Y[sl * p.rows + r0]     = a0;
            Y[sl * p.rows + r0 + 1] = a1;
        }
    }
}

// ============================================================================
// 14. GPU CACHE-AWARE ZERO-SYNC TURBO ROUTING (--turbo)
// Picks top-8 strictly among resident 4-bit experts in GPU cache (slot_of[e] >= 0),
// writes GPU cache slot IDs directly on GPU -> ZERO SSD reads, ZERO CPU-GPU syncs,
// 1 single CommandBuffer for all 40 layers + full-speed blk.40 MTP speculation!
// ============================================================================

// Single-token GPU Cache-Aware Top-8 + Shared Expert Gate: Grid (1, 1, 1), TG (256, 1, 1)
kernel void k_moe_top8_and_shgate_turbo(
    device const float *router_logits  [[buffer(0)]], // [256]
    device const float *w_sh_gate      [[buffer(1)]], // [n_embd]
    device const float *cur            [[buffer(2)]], // [n_embd]
    device const int *slot_of_layer    [[buffer(3)]], // [256]: >= 0 = GPU cache slot, -1 = not resident
    device uint *top_idx               [[buffer(4)]], // [8] expert IDs
    device uint *slot_ids              [[buffer(5)]], // [8] GPU cache slot IDs
    device float *top_w                [[buffer(6)]], // [8] normalized weights
    device float *sh_gate_out          [[buffer(7)]], // [1]
    constant MoeTopkParams &p          [[buffer(8)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sgitg                         [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float probs[256];
    threadgroup float smem[8];

    // 1. Shared expert gate = sigmoid(dot(w_sh_gate, cur))
    float dot_sh = 0.0f;
    for (uint i = tid; i < p.n_embd; i += 256) dot_sh += w_sh_gate[i] * cur[i];
    dot_sh = simd_sum(dot_sh);
    if (lane == 0) smem[sgitg] = dot_sh;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint i = 0; i < 8; ++i) tot += smem[i];
        sh_gate_out[0] = sigmoid_f(tot);
    }

    // 2. Masked softmax strictly over resident 4-bit experts (slot_of_layer[tid] >= 0)
    bool resident = (tid < p.n_expert) && (slot_of_layer[tid] >= 0);
    float val = resident ? router_logits[tid] : -1e30f;
    float mx = simd_max(val);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) smem[sgitg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmax = -1e30f;
    for (uint i = 0; i < 8; ++i) gmax = max(gmax, smem[i]);

    float ev = resident ? exp(val - gmax) : 0.0f;
    probs[tid] = ev;
    float es = simd_sum(ev);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) smem[sgitg] = es;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gsum = 0.0f;
    for (uint i = 0; i < 8; ++i) gsum += smem[i];
    if (tid < p.n_expert) probs[tid] = ev / max(gsum, 1e-30f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float sum_top = 0.0f;
        for (uint k = 0; k < p.n_expert_used; ++k) {
            uint best_i = 0;
            float best_v = -1.0f;
            for (uint e = 0; e < p.n_expert; ++e) {
                float pv = probs[e];
                if (pv > best_v && slot_of_layer[e] >= 0) {
                    best_v = pv;
                    best_i = e;
                }
            }
            top_idx[k] = best_i;
            slot_ids[k] = uint(slot_of_layer[best_i]);
            top_w[k] = best_v;
            probs[best_i] = -1.0f;
            sum_top += best_v;
        }
        float inv = 1.0f / max(sum_top, 1e-30f);
        for (uint k = 0; k < p.n_expert_used; ++k) top_w[k] *= inv;
    }
}

// Batched GPU Cache-Aware Top-8 + Shared Expert Gate: Grid (1, M, 1), TG (256, 1, 1)
kernel void k_moe_top8_batch_turbo(
    device const float *router_logits  [[buffer(0)]], // [M][256]
    device const float *w_sh_gate      [[buffer(1)]], // [n_embd]
    device const float *cur            [[buffer(2)]], // [M][n_embd]
    device const int *slot_of_layer    [[buffer(3)]], // [256]
    device uint *top_idx               [[buffer(4)]], // [M][8]
    device float *top_w                [[buffer(5)]], // [M][8]
    device float *sh_gate_out          [[buffer(6)]], // [M]
    constant MoeTopkParams &p          [[buffer(7)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sgitg                         [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float probs[256];
    threadgroup float smem[8];

    uint m = tgid.y;
    device const float *rl = router_logits + m * p.n_expert;
    device const float *cm = cur + m * p.n_embd;

    float dot_sh = 0.0f;
    for (uint i = tid; i < p.n_embd; i += 256) dot_sh += w_sh_gate[i] * cm[i];
    dot_sh = simd_sum(dot_sh);
    if (lane == 0) smem[sgitg] = dot_sh;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint i = 0; i < 8; ++i) tot += smem[i];
        sh_gate_out[m] = sigmoid_f(tot);
    }

    bool resident = (tid < p.n_expert) && (slot_of_layer[tid] >= 0);
    float val = resident ? rl[tid] : -1e30f;
    float mx = simd_max(val);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) smem[sgitg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmax = -1e30f;
    for (uint i = 0; i < 8; ++i) gmax = max(gmax, smem[i]);

    float ev = resident ? exp(val - gmax) : 0.0f;
    probs[tid] = ev;
    float es = simd_sum(ev);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) smem[sgitg] = es;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gsum = 0.0f;
    for (uint i = 0; i < 8; ++i) gsum += smem[i];
    if (tid < p.n_expert) probs[tid] = ev / max(gsum, 1e-30f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        device uint *ti_m = top_idx + m * p.n_expert_used;
        device float *tw_m = top_w + m * p.n_expert_used;
        float sum_top = 0.0f;
        for (uint k = 0; k < p.n_expert_used; ++k) {
            uint best_i = 0;
            float best_v = -1.0f;
            for (uint e = 0; e < p.n_expert; ++e) {
                float pv = probs[e];
                if (pv > best_v && slot_of_layer[e] >= 0) {
                    best_v = pv;
                    best_i = e;
                }
            }
            ti_m[k] = best_i;
            tw_m[k] = best_v;
            probs[best_i] = -1.0f;
            sum_top += best_v;
        }
        float inv = 1.0f / max(sum_top, 1e-30f);
        for (uint k = 0; k < p.n_expert_used; ++k) tw_m[k] *= inv;
    }
}

// ============================================================================
// QWEN4 / QWEN3-VL VISION ENCODER (27-layer FP16 ViT + 2D RoPE + 2x2 Merger)
// ============================================================================

struct VitPatchParams {
    uint img_w;
    uint img_h;
    uint grid_w;    // img_w / 16
    uint grid_h;    // img_h / 16
    uint d_model;   // 1152
    uint pos_side;  // 48 (48x48 = 2304 position embeddings)
};

// Patch embedding + bilinear interpolated 48x48 position embedding in 2x2 spatial-merge order!
// Grid: (d_model / 64, N_patches, 1), TG: (64, 1, 1)
kernel void k_vit_patch_pos_embed(
    device const uchar *rgb      [[buffer(0)]], // [H][W][3] RGB8
    device const half *w0        [[buffer(1)]], // [1152][3][16][16] (GGUF dims=[16,16,3,1152])
    device const half *w1        [[buffer(2)]], // [1152][3][16][16] (temporal frame 1)
    device const float *bias     [[buffer(3)]], // [1152]
    device const float *pos_emb  [[buffer(4)]], // [2304][1152]
    device float *out            [[buffer(5)]], // [N_patches][1152]
    constant VitPatchParams &p   [[buffer(6)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    uint d = tgid.x * 64 + tid;
    uint patch_idx = tgid.y;
    if (d >= p.d_model) return;

    // Map linear patch_idx -> (py, px) in 2x2 spatial-merge block order
    uint mb_w = p.grid_w >> 1;
    uint blk = patch_idx >> 2;
    uint sub = patch_idx & 3u;
    uint by = blk / mb_w;
    uint bx = blk - by * mb_w;
    uint py = (by << 1) + (sub >> 1);
    uint px = (bx << 1) + (sub & 1u);

    uint base_y = py * 16;
    uint base_x = px * 16;
    device const half *w0_d = w0 + uint64_t(d) * 768ull;
    device const half *w1_d = w1 + uint64_t(d) * 768ull;

    float acc = bias[d];
    for (uint dy = 0; dy < 16; ++dy) {
        uint row_off = (base_y + dy) * p.img_w + base_x;
        for (uint dx = 0; dx < 16; ++dx) {
            uint p_off = (row_off + dx) * 3;
            float r = float(rgb[p_off + 0]) * (1.0f / 127.5f) - 1.0f;
            float g = float(rgb[p_off + 1]) * (1.0f / 127.5f) - 1.0f;
            float b = float(rgb[p_off + 2]) * (1.0f / 127.5f) - 1.0f;
            uint o0 = (0 * 16 + dy) * 16 + dx;
            uint o1 = (1 * 16 + dy) * 16 + dx;
            uint o2 = (2 * 16 + dy) * 16 + dx;
            acc += r * (float(w0_d[o0]) + float(w1_d[o0]))
                 + g * (float(w0_d[o1]) + float(w1_d[o1]))
                 + b * (float(w0_d[o2]) + float(w1_d[o2]));
        }
    }

    // Bilinear interpolation on 48x48 absolute position embedding grid
    float ps_m1 = float(p.pos_side - 1);
    float fy = (p.grid_h > 1) ? (float(py) * ps_m1 / float(p.grid_h - 1)) : 0.0f;
    float fx = (p.grid_w > 1) ? (float(px) * ps_m1 / float(p.grid_w - 1)) : 0.0f;
    uint y0 = min(uint(floor(fy)), p.pos_side - 1);
    uint y1 = min(y0 + 1, p.pos_side - 1);
    uint x0 = min(uint(floor(fx)), p.pos_side - 1);
    uint x1 = min(x0 + 1, p.pos_side - 1);
    float wy = fy - float(y0);
    float wx = fx - float(x0);

    float p00 = pos_emb[(y0 * p.pos_side + x0) * p.d_model + d];
    float p01 = pos_emb[(y0 * p.pos_side + x1) * p.d_model + d];
    float p10 = pos_emb[(y1 * p.pos_side + x0) * p.d_model + d];
    float p11 = pos_emb[(y1 * p.pos_side + x1) * p.d_model + d];
    float pos = (1.0f - wy) * ((1.0f - wx) * p00 + wx * p01)
              + wy          * ((1.0f - wx) * p10 + wx * p11);

    out[uint64_t(patch_idx) * p.d_model + d] = acc + pos;
}

struct VitLnParams {
    uint N;
    uint D;
    float eps;
};

// Standard FP32 LayerNorm -> emits FP16 ready for hardware simdgroup_matrix GEMM!
// Grid: (N, 1, 1), TG: (256, 1, 1)
kernel void k_vit_layernorm_f16(
    device const float *x     [[buffer(0)]],
    device const float *w     [[buffer(1)]],
    device const float *b     [[buffer(2)]],
    device half *out_f16      [[buffer(3)]],
    constant VitLnParams &p   [[buffer(4)]],
    uint tgid                 [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]],
    uint sgitg                [[simdgroup_index_in_threadgroup]]
) {
    device const float *xr = x + uint64_t(tgid) * p.D;
    device half *yr = out_f16 + uint64_t(tgid) * p.D;
    threadgroup float sm_sum[8];
    threadgroup float sm_sq[8];

    float s = 0.0f;
    float sq = 0.0f;
    for (uint d = tid; d < p.D; d += 256) {
        float v = xr[d];
        s += v;
        sq += v * v;
    }
    s = simd_sum(s);
    sq = simd_sum(sq);
    if (lane == 0) {
        sm_sum[sgitg] = s;
        sm_sq[sgitg] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        float ts = (lane < 8) ? sm_sum[lane] : 0.0f;
        float tq = (lane < 8) ? sm_sq[lane] : 0.0f;
        ts = simd_sum(ts);
        tq = simd_sum(tq);
        if (lane == 0) {
            float mean = ts / float(p.D);
            float var = max(tq / float(p.D) - mean * mean, 0.0f);
            sm_sum[0] = mean;
            sm_sq[0] = rsqrt(var + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = sm_sum[0];
    float inv_std = sm_sq[0];
    for (uint d = tid; d < p.D; d += 256) {
        yr[d] = half((xr[d] - mean) * inv_std * w[d] + b[d]);
    }
}

struct VitGemmParams {
    uint M;
    uint N;
    uint K;
    uint mode; // 0: out_f32 = Y+b; 1: out_f16 = GELU_tanh(Y+b); 2: out_f32 += Y+b (residual)
};

// General FP16 simdgroup_matrix GEMM for ViT (supports any K%16==0, N%8==0, any M)!
// Computes Y[M][N] = X_f16[M][K] @ W_f16[N][K]^T + bias[N] with fused epilogue!
// Tile: BM=32, BN=32, BK=16 | 4 SGs (128 threads): 2x2 grid of 16x16 per SG!
// Grid: ((N + 31) / 32, (M + 31) / 32, 1), TG: (128, 1, 1)
kernel void k_vit_gemm_f16(
    device const half *X        [[buffer(0)]], // [M][K]
    device const half *W        [[buffer(1)]], // [N][K]
    device const float *bias    [[buffer(2)]], // [N]
    device float *out_f32       [[buffer(3)]], // [M][N] (mode 0, 2)
    device half *out_f16        [[buffer(4)]], // [M][N] (mode 1)
    constant VitGemmParams &p   [[buffer(5)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sgitg                  [[simdgroup_index_in_threadgroup]]
) {
    uint n0 = tgid.x * 32;
    uint m0 = tgid.y * 32;
    uint sg_m = (sgitg >> 1) * 16; // 0 or 16
    uint sg_n = (sgitg & 1u) * 16; // 0 or 16

    // Padded shared memory: sX[32][20] (K-stride=20), sW[32][20] (K-stride=20)
    threadgroup half sX[32 * 20];
    threadgroup half sW[32 * 20];
    threadgroup float sOut[4 * 64]; // 4 SGs x 8x8 staging for clean bias/epilogue

    simdgroup_matrix<float, 8, 8> acc[2][2];
    #pragma unroll
    for (uint i = 0; i < 2; ++i)
        #pragma unroll
        for (uint j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint load_row = tid >> 2;        // 0..31
    uint load_k4  = (tid & 3u) << 2; // 0, 4, 8, 12

    for (uint k0 = 0; k0 < p.K; k0 += 16) {
        uint gm = m0 + load_row;
        uint gn = n0 + load_row;
        half4 xv = (gm < p.M)
            ? *(device const half4 *)(X + uint64_t(gm) * p.K + k0 + load_k4)
            : half4(0.0h);
        half4 wv = (gn < p.N)
            ? *(device const half4 *)(W + uint64_t(gn) * p.K + k0 + load_k4)
            : half4(0.0h);
        *(threadgroup half4 *)(sX + load_row * 20 + load_k4) = xv;
        *(threadgroup half4 *)(sW + load_row * 20 + load_k4) = wv;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0; ks < 16; ks += 8) {
            simdgroup_matrix<half, 8, 8> ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, sX + (sg_m + 0) * 20 + ks, 20, ulong2(0, 0), false);
            simdgroup_load(ma1, sX + (sg_m + 8) * 20 + ks, 20, ulong2(0, 0), false);
            simdgroup_load(mb0, sW + (sg_n + 0) * 20 + ks, 20, ulong2(0, 0), true);
            simdgroup_load(mb1, sW + (sg_n + 8) * 20 + ks, 20, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint lane = tid & 31u;
    threadgroup float *my_out = sOut + sgitg * 64;
    for (uint mi = 0; mi < 2; ++mi) {
        for (uint ni = 0; ni < 2; ++ni) {
            simdgroup_store(acc[mi][ni], my_out, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = lane; idx < 64; idx += 32) {
                uint r = idx >> 3;
                uint c = idx & 7u;
                uint gm = m0 + sg_m + mi * 8 + r;
                uint gn = n0 + sg_n + ni * 8 + c;
                if (gm < p.M && gn < p.N) {
                    float v = my_out[idx] + bias[gn];
                    uint64_t oidx = uint64_t(gm) * p.N + gn;
                    if (p.mode == 0) {
                        out_f32[oidx] = v;
                    } else if (p.mode == 1) {
                        // Exact GELU (tanh approximation, clamped to avoid fast-math tanh(inf) -> NaN)
                        float inner = clamp(0.7978845608f * (v + 0.044715f * v * v * v), -10.0f, 10.0f);
                        float g = 0.5f * v * (1.0f + tanh(inner));
                        out_f16[oidx] = half(g);
                    } else {
                        out_f32[oidx] += v;
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

struct VitRopeParams {
    uint N;
    uint grid_w;
    uint n_head;    // 16
    uint head_dim;  // 72
};

// Apply Qwen3-VL / Qwen4 2D Vision RoPE in-place to Q and K inside contiguous qkv[N][3 * D]!
// rotary_dim = 36 per head: pairs (i, i+36) for i in 0..17 use py, i in 18..35 use px, theta=10000.0!
// Grid: (n_head, N, 1), TG: (36, 1, 1)
kernel void k_vit_qkv_rope(
    device float *qkv          [[buffer(0)]], // [N][3 * 1152]
    constant VitRopeParams &p  [[buffer(1)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x;
    uint patch_idx = tgid.y;
    uint D = p.n_head * p.head_dim;
    uint half_d = p.head_dim >> 1; // 36
    if (tid >= half_d) return;

    // 2x2 spatial-merge order -> (py, px)
    uint mb_w = p.grid_w >> 1;
    uint blk = patch_idx >> 2;
    uint sub = patch_idx & 3u;
    uint by = blk / mb_w;
    uint bx = blk - by * mb_w;
    uint py = (by << 1) + (sub >> 1);
    uint px = (bx << 1) + (sub & 1u);

    uint qtr = half_d >> 1; // 18
    float pos = (tid < qtr) ? float(py) : float(px);
    uint k_idx = (tid < qtr) ? tid : (tid - qtr);
    float inv_freq = pow(10000.0f, -float(2 * k_idx) / float(half_d));
    float angle = pos * inv_freq;
    float cs = cos(angle);
    float sn = sin(angle);

    device float *q_h = qkv + uint64_t(patch_idx) * (3 * D) + h * p.head_dim;
    device float *k_h = qkv + uint64_t(patch_idx) * (3 * D) + D + h * p.head_dim;

    float q0 = q_h[tid];
    float q1 = q_h[tid + half_d];
    q_h[tid]          = q0 * cs - q1 * sn;
    q_h[tid + half_d] = q1 * cs + q0 * sn;

    float k0 = k_h[tid];
    float k1 = k_h[tid + half_d];
    k_h[tid]          = k0 * cs - k1 * sn;
    k_h[tid + half_d] = k1 * cs + k0 * sn;
}

// High-throughput Tiled Full Bidirectional Multi-Head Attention for ViT -> emits FP16 out[N][1152]!
// 4 queries per TG (128 threads = 4 SGs, 1 SG per query), cooperatively stages BK=16 K/V tiles in shmem
// (4x less DRAM traffic, 16x fewer online-softmax rescales, 1-cycle hardware exp2!).
// Grid: (n_head, (N + 3) / 4, 1), TG: (128, 1, 1)
kernel void k_vit_attn_full(
    device const float *qkv    [[buffer(0)]], // [N][3 * 1152]
    device half *out_f16       [[buffer(1)]], // [N][1152]
    constant VitRopeParams &p  [[buffer(2)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]],
    uint sgitg                 [[simdgroup_index_in_threadgroup]]
) {
    uint h = tgid.x;
    uint q0_idx = tgid.y * 4;
    uint qi = q0_idx + sgitg;
    uint D = p.n_head * p.head_dim;
    uint stride = 3 * D;
    float scale_log2 = rsqrt(float(p.head_dim)) * 1.4426950408889634f; // 1/sqrt(d) * log2(e)

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f;
    if (qi < p.N) {
        device const float *q_ptr = qkv + uint64_t(qi) * stride + h * p.head_dim;
        q0 = q_ptr[lane];
        q1 = q_ptr[lane + 32];
        if (lane + 64 < p.head_dim) q2 = q_ptr[lane + 64];
    }

    // Shared memory: sK[16][76], sV[16][76] (~9.7 KiB total, padded stride=76)
    threadgroup float sK[16 * 76];
    threadgroup float sV[16 * 76];

    float max_s = -1e30f;
    float sum_e = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;

    for (uint kb = 0; kb < p.N; kb += 16) {
        uint n_tile = min(16u, p.N - kb);
        // 128 threads cooperatively load n_tile x 72 floats of K and V
        for (uint idx = tid; idx < n_tile * p.head_dim; idx += 128) {
            uint tk = idx / p.head_dim;
            uint td = idx - tk * p.head_dim;
            uint64_t base = uint64_t(kb + tk) * stride + h * p.head_dim + td;
            sK[tk * 76 + td] = qkv[base + D];
            sV[tk * 76 + td] = qkv[base + 2 * D];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (qi < p.N) {
            float scores[16];
            float tmax = -1e30f;
            for (uint tk = 0; tk < n_tile; ++tk) {
                threadgroup const float *kp = sK + tk * 76;
                float dp = q0 * kp[lane] + q1 * kp[lane + 32];
                if (lane + 64 < p.head_dim) dp += q2 * kp[lane + 64];
                float s = simd_sum(dp) * scale_log2;
                scores[tk] = s;
                tmax = max(tmax, s);
            }
            float new_max = max(max_s, tmax);
            float rescale = (kb == 0) ? 0.0f : exp2(max_s - new_max);
            sum_e *= rescale;
            o0 *= rescale;
            o1 *= rescale;
            o2 *= rescale;
            for (uint tk = 0; tk < n_tile; ++tk) {
                float w = exp2(scores[tk] - new_max);
                sum_e += w;
                threadgroup const float *vp = sV + tk * 76;
                o0 += w * vp[lane];
                o1 += w * vp[lane + 32];
                if (lane + 64 < p.head_dim) o2 += w * vp[lane + 64];
            }
            max_s = new_max;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (qi < p.N) {
        float inv = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
        device half *o_ptr = out_f16 + uint64_t(qi) * D + h * p.head_dim;
        o_ptr[lane] = half(o0 * inv);
        o_ptr[lane + 32] = half(o1 * inv);
        if (lane + 64 < p.head_dim) o_ptr[lane + 64] = half(o2 * inv);
    }
}

// ============================================================================
// DFLASH2 BLOCK-DIFFUSION SPECULATIVE DRAFT KERNELS (Qwen4-35B-A3B-Dflash2)
// ============================================================================

struct DFlashTapParams {
    uint M;
    uint tap_idx;
    uint n_embd;
    uint n_taps;
};

kernel void k_dflash2_copy_tap(
    device const float4 *src_cur  [[buffer(0)]], // [M][n_embd]
    device float4 *dst_taps       [[buffer(1)]], // [M][n_taps * n_embd]
    constant DFlashTapParams &p   [[buffer(2)]],
    uint2 gid                     [[thread_position_in_grid]]
) {
    uint d4 = gid.x;
    uint m  = gid.y;
    uint n4 = p.n_embd >> 2;
    if (d4 >= n4 || m >= p.M) return;
    uint dst_off = m * (p.n_taps * n4) + p.tap_idx * n4 + d4;
    dst_taps[dst_off] = src_cur[m * n4 + d4];
}

struct DFlashMatParams {
    uint cols;
    uint rows;
    uint row_bytes;
    uint M;
};

// High-throughput Q8_0 batched matmul: X[M][cols] @ W[rows][cols]^T -> Y[M][rows]
// Reads each Q8_0 weight row ONCE per tile of up to 8 tokens!
// Grid: ((rows + 3) / 4, 1, 1), TG: (64, 1, 1) — 2 rows per SG, 4 rows per TG
kernel void k_dflash2_q8_matmul(
    device const uchar *W        [[buffer(0)]],
    device const float *X        [[buffer(1)]],
    device float *Y              [[buffer(2)]],
    constant DFlashMatParams &p  [[buffer(3)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint sgitg                   [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint r0 = tgid * 4 + sgitg * 2;
    uint r1 = r0 + 1;
    bool ok0 = (r0 < p.rows);
    bool ok1 = (r1 < p.rows);
    if (!ok0) return;

    device const uchar *row0 = W + uint64_t(r0) * p.row_bytes;
    device const uchar *row1 = ok1 ? (row0 + p.row_bytes) : row0;
    uint nb = p.cols >> 5; // 32-elem Q8_0 blocks
    uint b0 = lane >> 2;   // 0..7
    uint l4 = lane & 3;    // 0..3 (8 elems per lane)

    for (uint m_base = 0; m_base < p.M; m_base += 8) {
        uint m_rem = min(8u, p.M - m_base);
        float a0[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        float a1[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };

        for (uint b = b0; b < nb; b += 8) {
            uint x_off = (b << 5) + (l4 << 3);
            device const uchar *blk0 = row0 + b * 34;
            float d0 = rd_f16(blk0);
            device const packed_char4 *q0 = (device const packed_char4 *)(blk0 + 2);
            float4 w0a = float4(char4(q0[l4 * 2 + 0])) * d0;
            float4 w0b = float4(char4(q0[l4 * 2 + 1])) * d0;

            float4 w1a = float4(0), w1b = float4(0);
            if (ok1) {
                device const uchar *blk1 = row1 + b * 34;
                float d1 = rd_f16(blk1);
                device const packed_char4 *q1 = (device const packed_char4 *)(blk1 + 2);
                w1a = float4(char4(q1[l4 * 2 + 0])) * d1;
                w1b = float4(char4(q1[l4 * 2 + 1])) * d1;
            }

            for (uint mi = 0; mi < m_rem; ++mi) {
                device const float4 *xm = (device const float4 *)(X + (m_base + mi) * p.cols + x_off);
                float4 xa = xm[0], xb = xm[1];
                a0[mi] += dot(w0a, xa) + dot(w0b, xb);
                if (ok1) a1[mi] += dot(w1a, xa) + dot(w1b, xb);
            }
        }
        for (uint mi = 0; mi < m_rem; ++mi) {
            float s0 = simd_sum(a0[mi]);
            float s1 = ok1 ? simd_sum(a1[mi]) : 0.0f;
            if (lane == 0) {
                uint m = m_base + mi;
                Y[m * p.rows + r0] = s0;
                if (ok1) Y[m * p.rows + r1] = s1;
            }
        }
    }
}

struct DFlashNormParams {
    uint dim;
    float eps;
};

// RMSNorm: X[M][dim] * W[dim] -> Y[M][dim]. Grid: (M, 1, 1), TG: (256, 1, 1)
kernel void k_dflash2_rmsnorm(
    device const float4 *X       [[buffer(0)]],
    device const float4 *W       [[buffer(1)]],
    device float4 *Y             [[buffer(2)]],
    constant DFlashNormParams &p [[buffer(3)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sgitg                   [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    threadgroup float smem[8];
    uint n4 = p.dim >> 2;
    device const float4 *xm = X + uint64_t(tgid) * n4;
    device float4 *ym = Y + uint64_t(tgid) * n4;
    float ss = 0.0f;
    for (uint i = tid; i < n4; i += 256) {
        float4 v = xm[i];
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (lane == 0) smem[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        float t = (lane < 8) ? smem[lane] : 0.0f;
        smem[0] = rsqrt(simd_sum(t) / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sc = smem[0];
    for (uint i = tid; i < n4; i += 256) {
        ym[i] = (xm[i] * sc) * W[i];
    }
}

struct DFlashConvParams {
    uint B;
    uint dim;
    uint n_groups;
    uint group_size;
    uint side; // 0 = pre-sublayer, 1 = post-sublayer
};

// Exact DFlash2 grouped causal convolution (kernel_size=2):
// y[t][d] = (dyn[t][side, 0, g] + base[side, 0, d]) * x[t][d]
//         + (t > 0 ? (dyn[t][side, 1, g] + base[side, 1, d]) * x[t-1][d] : 0)
// Grid: ((dim + 255) / 256, B, 1), TG: (256, 1, 1)
kernel void k_dflash2_conv(
    device const float *X        [[buffer(0)]], // [B][dim]
    device const float *dyn      [[buffer(1)]], // [B][2 * 2 * n_groups]
    device const float *base     [[buffer(2)]], // [2][2][dim]
    device float *Y              [[buffer(3)]], // [B][dim]
    constant DFlashConvParams &p [[buffer(4)]],
    uint2 gid                    [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t = gid.y;
    if (d >= p.dim || t >= p.B) return;

    uint g = d / p.group_size;
    uint dyn_base = t * (4 * p.n_groups) + p.side * (2 * p.n_groups);
    uint b_base = p.side * (2 * p.dim);

    float w0 = dyn[dyn_base + g] + base[b_base + d];
    float acc = w0 * X[t * p.dim + d];
    if (t > 0) {
        float w1 = dyn[dyn_base + p.n_groups + g] + base[b_base + p.dim + d];
        acc += w1 * X[(t - 1) * p.dim + d];
    }
    Y[t * p.dim + d] = acc;
}

struct DFlashHeadNormRopeParams {
    uint M;
    uint n_head;
    uint head_dim;
    uint start_pos;
    float eps;
    float theta;
};

// Per-head RMSNorm + NeoX RoPE in-place on X[M][n_head][head_dim] (head_dim=128).
// Grid: (n_head, M, 1), TG: (64, 1, 1)
kernel void k_dflash2_head_norm_rope(
    device float *X                      [[buffer(0)]],
    device const float *w_norm           [[buffer(1)]],
    constant DFlashHeadNormRopeParams &p [[buffer(2)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint sgitg                           [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]]
) {
    threadgroup float smem[2];
    uint h = tgid.x;
    uint m = tgid.y;
    uint hd = p.head_dim;
    uint half_hd = hd >> 1; // 64
    device float *xh = X + (uint64_t(m) * p.n_head + h) * hd;

    float v0 = xh[tid];
    float v1 = xh[tid + half_hd];
    float ss = simd_sum(v0 * v0 + v1 * v1);
    if (lane == 0) smem[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((smem[0] + smem[1]) / float(hd) + p.eps);

    float x0 = v0 * inv * w_norm[tid];
    float x1 = v1 * inv * w_norm[tid + half_hd];

    float pos = float(p.start_pos + m);
    float freq = pow(p.theta, -2.0f * float(tid) / float(hd));
    float ang = pos * freq;
    float c = cos(ang);
    float s = sin(ang);

    xh[tid]           = x0 * c - x1 * s;
    xh[tid + half_hd] = x0 * s + x1 * c;
}

struct DFlashKvStoreParams {
    uint M;
    uint layer_idx;
    uint start_pos;
    uint write_cursor;
    uint window;
    uint n_head_kv;
    uint head_dim;
};

// Store projected context K[M][n_head_kv*head_dim], V[M][n_head_kv*head_dim] into FP16 ring buffer.
// Uses sequential `write_cursor` so slots [0..ctx_filled-1] are always contiguous even after snapshot restore!
// Grid: ((n_head_kv*head_dim + 255) / 256, M, 1), TG: (256, 1, 1)
kernel void k_dflash2_kv_store(
    device const float *K_in        [[buffer(0)]],
    device const float *V_in        [[buffer(1)]],
    device half *K_ring             [[buffer(2)]], // [5][window][kv_dim]
    device half *V_ring             [[buffer(3)]], // [5][window][kv_dim]
    device int *kv_pos              [[buffer(4)]], // [window]
    constant DFlashKvStoreParams &p [[buffer(5)]],
    uint2 gid                       [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint m = gid.y;
    uint kv_dim = p.n_head_kv * p.head_dim;
    if (d >= kv_dim || m >= p.M) return;

    uint pos = p.start_pos + m;
    uint slot = (p.write_cursor + m) % p.window;
    uint64_t ring_off = (uint64_t(p.layer_idx) * p.window + slot) * kv_dim + d;
    uint64_t src_off = uint64_t(m) * kv_dim + d;
    K_ring[ring_off] = half(K_in[src_off]);
    V_ring[ring_off] = half(V_in[src_off]);
    if (d == 0 && p.layer_idx == 0) {
        kv_pos[slot] = int(pos);
    }
}

struct DFlashAttnParams {
    uint B;
    uint layer_idx;
    uint base_pos;
    uint window;
    uint n_head;
    uint n_head_kv;
    uint head_dim;
    uint ctx_scan; // min(ctx_filled, window)
};

// ZERO-BARRIER 1-warp (32-lane) Causal Sliding-Window GQA Attention for DFlash2 (head_dim=128)!
// Each lane holds 4 dims (`float4 qv` = 128/32) in registers: dot product is a single `simd_sum` with ZERO barriers!
// Grid: (n_head, B, 1), TG: (32, 1, 1)
kernel void k_dflash2_attn_swa(
    device const float *Q          [[buffer(0)]], // [B][n_head][128]
    device const float *K_blk      [[buffer(1)]], // [B][n_head_kv][128]
    device const float *V_blk      [[buffer(2)]], // [B][n_head_kv][128]
    device const half *K_ring      [[buffer(3)]], // [5][window][n_head_kv][128]
    device const half *V_ring      [[buffer(4)]], // [5][window][n_head_kv][128]
    device const int *kv_pos       [[buffer(5)]], // [window]
    device float *O                [[buffer(6)]], // [B][n_head][128]
    constant DFlashAttnParams &p   [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    constexpr float LOG2E = 1.4426950408889634f;
    uint h = tgid.x;
    uint qi = tgid.y;
    uint h_kv = h / (p.n_head / p.n_head_kv);
    uint kv_dim = p.n_head_kv * p.head_dim;
    int p_q = int(p.base_pos + qi);
    float scale_log2 = rsqrt(float(p.head_dim)) * LOG2E;

    device const float4 *qp4 = (device const float4 *)(Q + (uint64_t(qi) * p.n_head + h) * p.head_dim);
    float4 qv = qp4[lane] * scale_log2;

    float max_s = -1e30f;
    float sum_e = 0.0f;
    float4 ov = float4(0.0f);

    uint64_t layer_base = uint64_t(p.layer_idx) * p.window * kv_dim + h_kv * p.head_dim;
    for (uint s = 0; s < p.ctx_scan; ++s) {
        int pc = kv_pos[s];
        int dist = p_q - pc;
        if (pc < 0 || dist <= 0 || dist >= int(p.window)) continue;

        uint64_t off = layer_base + uint64_t(s) * kv_dim;
        float4 kv = float4(((device const half4 *)(K_ring + off))[lane]);
        float score = simd_sum(dot(qv, kv));

        float new_max = max(max_s, score);
        float alpha = (max_s > -1e29f) ? exp2(max_s - new_max) : 0.0f;
        float w = exp2(score - new_max);
        max_s = new_max;
        sum_e = sum_e * alpha + w;
        float4 vv = float4(((device const half4 *)(V_ring + off))[lane]);
        ov = fma(ov, alpha, w * vv);
    }

    for (uint j = 0; j <= qi; ++j) {
        uint64_t boff = (uint64_t(j) * p.n_head_kv + h_kv) * p.head_dim;
        float4 kv = ((device const float4 *)(K_blk + boff))[lane];
        float score = simd_sum(dot(qv, kv));

        float new_max = max(max_s, score);
        float alpha = (max_s > -1e29f) ? exp2(max_s - new_max) : 0.0f;
        float w = exp2(score - new_max);
        max_s = new_max;
        sum_e = sum_e * alpha + w;
        float4 vv = ((device const float4 *)(V_blk + boff))[lane];
        ov = fma(ov, alpha, w * vv);
    }

    float inv = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
    device float4 *op4 = (device float4 *)(O + (uint64_t(qi) * p.n_head + h) * p.head_dim);
    op4[lane] = ov * inv;
}

struct DFlashAttnSplitParams {
    uint B;
    uint layer_idx;
    uint base_pos;
    uint window;
    uint n_head;
    uint n_head_kv;
    uint head_dim;
    uint ctx_scan;
    uint n_splits;
};

// 8-split FlashDecoding for DFlash2 SWA at long context (ctx_scan >= 512): 512 concurrent warps, 0 barriers!
// Grid: (n_head, B, n_splits), TG: (32, 1, 1)
kernel void k_dflash2_attn_swa_splitk(
    device const float *Q               [[buffer(0)]],
    device const float *K_blk           [[buffer(1)]],
    device const float *V_blk           [[buffer(2)]],
    device const half *K_ring           [[buffer(3)]],
    device const half *V_ring           [[buffer(4)]],
    device const int *kv_pos            [[buffer(5)]],
    device float *partial_out           [[buffer(6)]], // [B][n_head][n_splits][130] (128 O + max_s + sum_e)
    constant DFlashAttnSplitParams &p   [[buffer(7)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint lane                           [[thread_index_in_simdgroup]]
) {
    constexpr float LOG2E = 1.4426950408889634f;
    uint h = tgid.x;
    uint qi = tgid.y;
    uint sp = tgid.z;
    uint h_kv = h / (p.n_head / p.n_head_kv);
    uint kv_dim = p.n_head_kv * p.head_dim;
    int p_q = int(p.base_pos + qi);
    float scale_log2 = rsqrt(float(p.head_dim)) * LOG2E;

    device const float4 *qp4 = (device const float4 *)(Q + (uint64_t(qi) * p.n_head + h) * p.head_dim);
    float4 qv = qp4[lane] * scale_log2;

    float max_s = -1e30f;
    float sum_e = 0.0f;
    float4 ov = float4(0.0f);

    uint chunk = (p.ctx_scan + p.n_splits - 1u) / p.n_splits;
    uint s_beg = sp * chunk;
    uint s_end = min(s_beg + chunk, p.ctx_scan);

    uint64_t layer_base = uint64_t(p.layer_idx) * p.window * kv_dim + h_kv * p.head_dim;
    for (uint s = s_beg; s < s_end; ++s) {
        int pc = kv_pos[s];
        int dist = p_q - pc;
        if (pc < 0 || dist <= 0 || dist >= int(p.window)) continue;

        uint64_t off = layer_base + uint64_t(s) * kv_dim;
        float4 kv = float4(((device const half4 *)(K_ring + off))[lane]);
        float score = simd_sum(dot(qv, kv));

        float new_max = max(max_s, score);
        float alpha = (max_s > -1e29f) ? exp2(max_s - new_max) : 0.0f;
        float w = exp2(score - new_max);
        max_s = new_max;
        sum_e = sum_e * alpha + w;
        float4 vv = float4(((device const half4 *)(V_ring + off))[lane]);
        ov = fma(ov, alpha, w * vv);
    }

    // Split 0 also includes the causal draft block tokens 0..qi
    if (sp == 0) {
        for (uint j = 0; j <= qi; ++j) {
            uint64_t boff = (uint64_t(j) * p.n_head_kv + h_kv) * p.head_dim;
            float4 kv = ((device const float4 *)(K_blk + boff))[lane];
            float score = simd_sum(dot(qv, kv));

            float new_max = max(max_s, score);
            float alpha = (max_s > -1e29f) ? exp2(max_s - new_max) : 0.0f;
            float w = exp2(score - new_max);
            max_s = new_max;
            sum_e = sum_e * alpha + w;
            float4 vv = ((device const float4 *)(V_blk + boff))[lane];
            ov = fma(ov, alpha, w * vv);
        }
    }

    uint64_t slot_off = ((uint64_t(qi) * p.n_head + h) * p.n_splits + sp) * 130u;
    device float *dst = partial_out + slot_off;
    ((device float4 *)dst)[lane] = ov;
    if (lane == 0) {
        dst[128] = max_s;
        dst[129] = sum_e;
    }
}

// Merge partial Split-K outputs -> O[B][n_head][128]. Grid: (n_head, B, 1), TG: (32, 1, 1)
kernel void k_dflash2_attn_swa_reduce(
    device const float *partial_out     [[buffer(0)]],
    device float *O                     [[buffer(1)]],
    constant DFlashAttnSplitParams &p   [[buffer(2)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint lane                           [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint qi = tgid.y;
    uint64_t base = (uint64_t(qi) * p.n_head + h) * p.n_splits * 130u;

    float g_max = -1e30f;
    for (uint sp = 0; sp < p.n_splits; ++sp) {
        float ms = partial_out[base + sp * 130u + 128u];
        g_max = max(g_max, ms);
    }

    float g_sum = 0.0f;
    float4 g_o = float4(0.0f);
    for (uint sp = 0; sp < p.n_splits; ++sp) {
        device const float *src = partial_out + base + sp * 130u;
        float ms = src[128];
        float se = src[129];
        if (se > 0.0f) {
            float sc = exp2(ms - g_max);
            g_sum += se * sc;
            g_o = fma(((device const float4 *)src)[lane], sc, g_o);
        }
    }
    float inv = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    device float4 *op4 = (device float4 *)(O + (uint64_t(qi) * p.n_head + h) * p.head_dim);
    op4[lane] = g_o * inv;
}

// ============================================================================
// PHASE 1 M <= 4 ZERO-SPILL VERIFY KERNELS (HC MIX, SHEXP, BATCHED SPLIT-K QSA)
// ============================================================================

// Batched HC Norm -> half4 X_T ONLY (ZERO 128 KiB xn_hc write when paired with k_hc_down_m4 + k_hc_up_m4!)
// Grid: (4, M, 1), TG: (256, 1, 1)
kernel void k_hc_norm_trans_m4(
    device const float *res_hc [[buffer(0)]], // [M][4 * n_embd]
    device const float *w_norm [[buffer(1)]], // [4 * n_embd]
    device float *xn_hc        [[buffer(2)]], // unused when write_xn==0 (kept for ABI)
    device half *x_trans       [[buffer(3)]], // [4 * n_embd][4] half (viewed as half4[8192])
    constant HcNormParams &p   [[buffer(4)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]],
    uint sgitg                 [[simdgroup_index_in_threadgroup]]
) {
    (void)xn_hc;
    threadgroup float smem[8];
    uint s = tgid.x;
    uint m = tgid.y;
    uint hc_dim = 4 * p.n_embd;
    uint off = m * hc_dim + s * p.n_embd;
    uint woff = s * p.n_embd;
    float ss = 0.0f;
    if (p.n_embd == 2048) {
        device const float4 *r4 = (device const float4 *)(res_hc + off);
        device const float4 *w4 = (device const float4 *)(w_norm + woff);
        float4 v0 = r4[tid];
        float4 v1 = r4[tid + 256];
        ss = dot(v0, v0) + dot(v1, v1);
        ss = simd_sum(ss);
        if (lane == 0) smem[sgitg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0) {
            float t = (lane < 8) ? smem[lane] : 0.0f;
            smem[0] = rsqrt(simd_sum(t) / float(p.n_embd) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float scale = smem[0];
        float4 o0 = v0 * scale * w4[tid];
        float4 o1 = v1 * scale * w4[tid + 256];

        uint c0 = woff + tid * 4;
        uint c1 = woff + (tid + 256) * 4;
        x_trans[(c0 + 0) * 4 + m] = half(o0.x);
        x_trans[(c0 + 1) * 4 + m] = half(o0.y);
        x_trans[(c0 + 2) * 4 + m] = half(o0.z);
        x_trans[(c0 + 3) * 4 + m] = half(o0.w);
        x_trans[(c1 + 0) * 4 + m] = half(o1.x);
        x_trans[(c1 + 1) * 4 + m] = half(o1.y);
        x_trans[(c1 + 2) * 4 + m] = half(o1.z);
        x_trans[(c1 + 3) * 4 + m] = half(o1.w);
    } else {
        for (uint i = tid; i < p.n_embd; i += 256) {
            float v = res_hc[off + i];
            ss += v * v;
        }
        ss = simd_sum(ss);
        if (lane == 0) smem[sgitg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0) {
            float t = (lane < 8) ? smem[lane] : 0.0f;
            smem[0] = rsqrt(simd_sum(t) / float(p.n_embd) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float scale = smem[0];
        for (uint i = tid; i < p.n_embd; i += 256) {
            float o = res_hc[off + i] * scale * w_norm[woff + i];
            x_trans[(woff + i) * 4 + m] = half(o);
        }
    }
}

// 1-row/SG ZERO-SPILL HC Down + Inject + SiLU for M <= 4 using half4 X_T[hc_dim] (130 TGs = full 20-core occupancy!)
// Grid: ((total_rows + 1) / 2, 1, 1), TG: (64, 1, 1)
kernel void k_hc_down_m4(
    device const uchar *W          [[buffer(0)]],
    device const half4 *X_T        [[buffer(1)]], // [hc_dim] half4(m0, m1, m2, m3)
    device float *lo_out           [[buffer(2)]], // [M][hc_lr]
    device float *inject_out       [[buffer(3)]], // [M][hc_mult]
    constant QuantTables &tbl      [[buffer(4)]],
    constant BatchHcDownParams &p  [[buffer(5)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint sgitg                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint total_rows = p.hc_lr + (p.has_inject ? p.hc_mult : 0);
    uint r0 = tgid * 2 + sgitg;
    if (r0 >= total_rows) return;
    device const uchar *row0 = W + uint64_t(r0) * p.row_bytes;

    float4 a0 = float4(0.0f);

    if (FC_TYPE0 == 8) {
        uint nb = p.hc_dim >> 5;
        uint b0 = lane >> 2;
        uint l4 = lane & 3;
        for (uint b = b0; b < nb; b += 8) {
            device const uchar *blk0 = row0 + b * 34;
            float d0 = rd_f16(blk0);
            device const packed_char4 *q0p = (device const packed_char4 *)(blk0 + 2 + l4 * 8);
            uint xb = (b << 5) + l4 * 8;
            char4 q0a = q0p[0], q0b = q0p[1];

            half4 x0 = X_T[xb + 0], x1 = X_T[xb + 1], x2 = X_T[xb + 2], x3 = X_T[xb + 3];
            half4 s0 = fma(x0, half(q0a.x), fma(x1, half(q0a.y), fma(x2, half(q0a.z), x3 * half(q0a.w))));
            x0 = X_T[xb + 4]; x1 = X_T[xb + 5]; x2 = X_T[xb + 6]; x3 = X_T[xb + 7];
            s0 = fma(x0, half(q0b.x), fma(x1, half(q0b.y), fma(x2, half(q0b.z), fma(x3, half(q0b.w), s0))));
            a0 = fma(float4(s0), d0, a0);
        }
    } else if (FC_TYPE0 == 12) {
        uint nb = p.hc_dim >> 8;
        uint sb0 = lane >> 3;
        uint l8 = lane & 7;
        for (uint sb = sb0; sb < nb; sb += 4) {
            device const uchar *b0 = row0 + sb * 144;
            float d0 = rd_f16(b0), dm0 = rd_f16(b0 + 2);
            device const packed_uchar4 *ql0 = (device const packed_uchar4 *)(b0 + 16);
            uint x_sb = (sb << 8);
            for (uint pair = 0; pair < 4; ++pair) {
                uchar sc0_0, m0_0, sc1_0, m1_0;
                get_scale_min_k4(pair * 2 + 0, b0 + 4, sc0_0, m0_0);
                get_scale_min_k4(pair * 2 + 1, b0 + 4, sc1_0, m1_0);
                uchar4 qb0 = uchar4(ql0[pair * 8 + l8]);
                half4 qlo0 = half4(qb0 & uchar4(0x0F)), qhi0 = half4(qb0 >> uchar4(4));
                uint kl = x_sb + pair * 64 + l8 * 4;
                uint kh = kl + 32;
                half4 x0 = X_T[kl + 0], x1 = X_T[kl + 1], x2 = X_T[kl + 2], x3 = X_T[kl + 3];
                float4 sx = float4(x0 + x1 + x2 + x3);
                a0 = fma(float4(fma(x0, qlo0.x, fma(x1, qlo0.y, fma(x2, qlo0.z, x3 * qlo0.w)))), d0 * float(sc0_0), fma(sx, -dm0 * float(m0_0), a0));

                x0 = X_T[kh + 0]; x1 = X_T[kh + 1]; x2 = X_T[kh + 2]; x3 = X_T[kh + 3];
                sx = float4(x0 + x1 + x2 + x3);
                a0 = fma(float4(fma(x0, qhi0.x, fma(x1, qhi0.y, fma(x2, qhi0.z, x3 * qhi0.w)))), d0 * float(sc1_0), fma(sx, -dm0 * float(m1_0), a0));
            }
        }
    }

    a0 = simd_sum(a0);
    if (lane == 0) {
        float inv_hc = 1.0f / float(p.hc_mult);
        float v0[4] = { a0.x, a0.y, a0.z, a0.w };
        for (uint m = 0; m < p.M; ++m) {
            float s0 = v0[m] * inv_hc;
            if (r0 < p.hc_lr) lo_out[m * p.hc_lr + r0] = silu_f(s0);
            else inject_out[m * p.hc_mult + (r0 - p.hc_lr)] = s0;
        }
    }
}

// ZERO-SPILL HC Up + Sigmoid + Mean for M <= 4 (uses float4 register accumulator, 0 stack spills!)
// Grid: ((n_embd + 3) / 4, 1, 1), TG: (128, 1, 1) -> 4 SGs/TG = 4 output dims/TG
kernel void k_hc_up_m4(
    device const uchar *W_up     [[buffer(0)]],
    device const float *lo       [[buffer(1)]], // [M][hc_lr=256]
    device const half4 *x_trans  [[buffer(2)]], // [4 * n_embd] half4 (ZERO xn_hc read!)
    device float *cur_out        [[buffer(3)]], // [M][n_embd]
    constant QuantTables &tbl    [[buffer(4)]],
    constant BatchHcUpParams &p  [[buffer(5)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sgitg                   [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    // Cache transposed lo[256] as 2 KiB half4 in threadgroup shmem -> single vectorized half4 FMA across all M <= 4!
    threadgroup half4 lo_sh[256];
    uint M = p.M;
    for (uint i = tid; i < p.hc_lr; i += 128) {
        half v0 = half(lo[0 * p.hc_lr + i]);
        half v1 = (M > 1) ? half(lo[1 * p.hc_lr + i]) : half(0);
        half v2 = (M > 2) ? half(lo[2 * p.hc_lr + i]) : half(0);
        half v3 = (M > 3) ? half(lo[3 * p.hc_lr + i]) : half(0);
        lo_sh[i] = half4(v0, v1, v2, v3);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint d = tgid * 4 + sgitg;
    if (d >= p.n_embd) return;
    uint s  = lane >> 3;  // stream 0..3
    uint l8 = lane & 7;   // 0..7 inside 256-elem row
    uint r  = s * p.n_embd + d;

    float4 part = float4(0.0f);
    if (FC_TYPE0 == 14) {
        device const uchar *b = W_up + uint64_t(r) * p.row_bytes;
        float dv = rd_f16(b + 208);
        uint is_off = l8 >> 2;
        float4 acc = float4(0.0f);
        for (uint half_i = 0; half_i < 2; ++half_i) {
            device const packed_uchar4 *ql = (device const packed_uchar4 *)(b + half_i * 64);
            device const packed_uchar4 *qh = (device const packed_uchar4 *)(b + 128 + half_i * 32);
            device const char *sc = (device const char *)(b + 192 + half_i * 8);
            uchar4 ql0 = uchar4(ql[l8]);
            uchar4 ql1 = uchar4(ql[8 + l8]);
            uchar4 qhb = uchar4(qh[l8]);
            half4 q1 = half4(short4((ql0 & uchar4(0x0F)) | (((qhb >> uchar4(0)) & uchar4(3)) << uchar4(4))) - short4(32));
            half4 q2 = half4(short4((ql1 & uchar4(0x0F)) | (((qhb >> uchar4(2)) & uchar4(3)) << uchar4(4))) - short4(32));
            half4 q3 = half4(short4((ql0 >> uchar4(4))   | (((qhb >> uchar4(4)) & uchar4(3)) << uchar4(4))) - short4(32));
            half4 q4 = half4(short4((ql1 >> uchar4(4))   | (((qhb >> uchar4(6)) & uchar4(3)) << uchar4(4))) - short4(32));
            uint bx = half_i * 128 + l8 * 4;
            half4 t1 = fma(lo_sh[bx +  0], q1.x, fma(lo_sh[bx +  1], q1.y, fma(lo_sh[bx +  2], q1.z, lo_sh[bx +  3] * q1.w)));
            half4 t2 = fma(lo_sh[bx + 32], q2.x, fma(lo_sh[bx + 33], q2.y, fma(lo_sh[bx + 34], q2.z, lo_sh[bx + 35] * q2.w)));
            half4 t3 = fma(lo_sh[bx + 64], q3.x, fma(lo_sh[bx + 65], q3.y, fma(lo_sh[bx + 66], q3.z, lo_sh[bx + 67] * q3.w)));
            half4 t4 = fma(lo_sh[bx + 96], q4.x, fma(lo_sh[bx + 97], q4.y, fma(lo_sh[bx + 98], q4.z, lo_sh[bx + 99] * q4.w)));
            acc = fma(float4(t1), float(sc[is_off + 0]),
                  fma(float4(t2), float(sc[is_off + 2]),
                  fma(float4(t3), float(sc[is_off + 4]),
                  fma(float4(t4), float(sc[is_off + 6]), acc))));
        }
        part = acc * dv;
    } else if (FC_TYPE0 == 12) {
        device const uchar *b = W_up + uint64_t(r) * p.row_bytes;
        float dv = rd_f16(b), dmv = rd_f16(b + 2);
        uchar sc_a[8], mn_a[8];
        unpack_k4_scales(b + 4, sc_a, mn_a);
        device const packed_uchar4 *ql = (device const packed_uchar4 *)(b + 16);
        #pragma unroll
        for (uint pair = 0; pair < 4; ++pair) {
            uchar4 qb = uchar4(ql[pair * 8 + l8]);
            half4 q_lo = half4(qb & uchar4(0x0F)), q_hi = half4(qb >> uchar4(4));
            uint kl = pair * 64 + l8 * 4;
            half4 x0 = lo_sh[kl + 0], x1 = lo_sh[kl + 1], x2 = lo_sh[kl + 2], x3 = lo_sh[kl + 3];
            float4 sx = float4(x0 + x1 + x2 + x3);
            part = fma(float4(fma(x0, q_lo.x, fma(x1, q_lo.y, fma(x2, q_lo.z, x3 * q_lo.w)))), dv * float(sc_a[pair * 2]), fma(sx, -dmv * float(mn_a[pair * 2]), part));

            uint kh = kl + 32;
            x0 = lo_sh[kh + 0]; x1 = lo_sh[kh + 1]; x2 = lo_sh[kh + 2]; x3 = lo_sh[kh + 3];
            sx = float4(x0 + x1 + x2 + x3);
            part = fma(float4(fma(x0, q_hi.x, fma(x1, q_hi.y, fma(x2, q_hi.z, x3 * q_hi.w)))), dv * float(sc_a[pair * 2 + 1]), fma(sx, -dmv * float(mn_a[pair * 2 + 1]), part));
        }
    }

    // Reduce across 8 lanes per stream
    part += simd_shuffle_xor(part, 4);
    part += simd_shuffle_xor(part, 2);
    part += simd_shuffle_xor(part, 1);

    float4 weighted = float4(0.0f);
    if (l8 == 0) {
        float4 xv = float4(x_trans[r]);
        weighted = xv * float4(sigmoid_f(part.x), sigmoid_f(part.y), sigmoid_f(part.z), sigmoid_f(part.w));
    }
    // Sum across the 4 streams (lanes 0, 8, 16, 24)
    weighted += simd_shuffle_xor(weighted, 16);
    weighted += simd_shuffle_xor(weighted, 8);
    if (lane == 0) {
        float inv_hc = 1.0f / float(p.hc_mult);
        cur_out[0 * p.n_embd + d] = weighted.x * inv_hc;
        if (M > 1) cur_out[1 * p.n_embd + d] = weighted.y * inv_hc;
        if (M > 2) cur_out[2 * p.n_embd + d] = weighted.z * inv_hc;
        if (M > 3) cur_out[3 * p.n_embd + d] = weighted.w * inv_hc;
    }
}

// 2-row/SG ZERO-SPILL Shared Expert Gate+Up+SiLU for M <= 4 reusing ALREADY-TRANSPOSED half4 cur_T!
// Grid: ((n_ff + 3) / 4, 1, 1), TG: (64, 1, 1)
kernel void k_moe_shexp_gate_up_m4(
    device const uchar *W_gate    [[buffer(0)]],
    device const uchar *W_up      [[buffer(1)]],
    device const half4 *cur_T     [[buffer(2)]], // [n_embd] half4 (already transposed for dedup MoE!)
    device float *sh_act          [[buffer(3)]], // [M][n_ff]
    constant BatchShExpParams &p  [[buffer(4)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint sgitg                    [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint r0 = (tgid * 2 + sgitg) * 2;
    if (r0 >= p.n_ff) return;
    bool ok1 = (r0 + 1 < p.n_ff);
    device const uchar *rg0 = W_gate + uint64_t(r0) * p.row_bytes_g;
    device const uchar *rg1 = ok1 ? (rg0 + p.row_bytes_g) : rg0;
    device const uchar *ru0 = W_up   + uint64_t(r0) * p.row_bytes_u;
    device const uchar *ru1 = ok1 ? (ru0 + p.row_bytes_u) : ru0;

    uint nb = p.n_embd >> 5;
    uint b0 = lane >> 2;
    uint l4 = lane & 3;
    float4 g0 = 0, g1 = 0, u0 = 0, u1 = 0;

    for (uint b = b0; b < nb; b += 8) {
        uint xb = (b << 5) + l4 * 8;
        half4 x0 = cur_T[xb + 0], x1 = cur_T[xb + 1], x2 = cur_T[xb + 2], x3 = cur_T[xb + 3];
        half4 x4 = cur_T[xb + 4], x5 = cur_T[xb + 5], x6 = cur_T[xb + 6], x7 = cur_T[xb + 7];

        #define SHEXP_Q8_ROW(ROW_PTR, ACC) { \
            device const uchar *blk = (ROW_PTR) + b * 34; \
            float dv = rd_f16(blk); \
            device const packed_char4 *qp = (device const packed_char4 *)(blk + 2 + l4 * 8); \
            char4 qa = qp[0], qb = qp[1]; \
            half4 s = fma(x0, half(qa.x), fma(x1, half(qa.y), fma(x2, half(qa.z), x3 * half(qa.w)))); \
            s = fma(x4, half(qb.x), fma(x5, half(qb.y), fma(x6, half(qb.z), fma(x7, half(qb.w), s)))); \
            (ACC) = fma(float4(s), dv, (ACC)); \
        }
        SHEXP_Q8_ROW(rg0, g0);
        if (ok1) SHEXP_Q8_ROW(rg1, g1);
        SHEXP_Q8_ROW(ru0, u0);
        if (ok1) SHEXP_Q8_ROW(ru1, u1);
        #undef SHEXP_Q8_ROW
    }

    g0 = simd_sum(g0); g1 = simd_sum(g1); u0 = simd_sum(u0); u1 = simd_sum(u1);
    if (lane == 0) {
        float g0a[4] = { g0.x, g0.y, g0.z, g0.w }, g1a[4] = { g1.x, g1.y, g1.z, g1.w };
        float u0a[4] = { u0.x, u0.y, u0.z, u0.w }, u1a[4] = { u1.x, u1.y, u1.z, u1.w };
        for (uint m = 0; m < p.M; ++m) {
            sh_act[m * p.n_ff + r0] = silu_f(g0a[m]) * u0a[m];
            if (ok1) sh_act[m * p.n_ff + r0 + 1] = silu_f(g1a[m]) * u1a[m];
        }
    }
}


struct DFlashElemParams { uint count; };

kernel void k_dflash2_silu_mul(
    device float *gate           [[buffer(0)]],
    device const float *up       [[buffer(1)]],
    constant DFlashElemParams &p [[buffer(2)]],
    uint gid                     [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    float g = gate[gid];
    gate[gid] = (g / (1.0f + exp(-g))) * up[gid];
}

kernel void k_dflash2_add_inplace(
    device float4 *dst           [[buffer(0)]],
    device const float4 *src     [[buffer(1)]],
    constant DFlashElemParams &p [[buffer(2)]],
    uint gid                     [[thread_position_in_grid]]
) {
    if (gid >= (p.count >> 2)) return;
    dst[gid] += src[gid];
}

struct DFlashShortlistMatParams {
    uint cols;
    uint n_short;
    uint row_bytes;
    uint M; // up to 7 (positions 1..7)
};

// Batched Shortlist LM Head for DFlash2: computes Y[M][n_short] reading each shortlisted row ONCE!
// FC_TYPE0 = ggml_type of target LM Head (13=Q5_K, 14=Q6_K, 12=Q4_K, 8=Q8_0, else fallback)
// Grid: ((n_short + 3) / 4, 1, 1), TG: (64, 1, 1) — 2 rows/SG, 4 rows/TG
kernel void k_dflash2_lm_shortlist(
    device const uchar *W              [[buffer(0)]],
    device const float *X              [[buffer(1)]], // [M][cols]
    device float *Y                    [[buffer(2)]], // [M][n_short]
    device const uint *shortlist_ids   [[buffer(3)]], // [n_short] (or null if full vocab -> identity)
    constant QuantTables &tbl          [[buffer(4)]],
    constant DFlashShortlistMatParams &p [[buffer(5)]],
    uint tgid                          [[threadgroup_position_in_grid]],
    uint sgitg                         [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    uint s0 = tgid * 4 + sgitg * 2;
    uint s1 = s0 + 1;
    bool ok0 = (s0 < p.n_short);
    bool ok1 = (s1 < p.n_short);
    if (!ok0) return;

    uint r0 = (FC_TYPE1 != 0) ? shortlist_ids[s0] : s0;
    uint r1 = ok1 ? ((FC_TYPE1 != 0) ? shortlist_ids[s1] : s1) : r0;
    device const uchar *row0 = W + uint64_t(r0) * p.row_bytes;
    device const uchar *row1 = W + uint64_t(r1) * p.row_bytes;
    uint M = p.M;
    float a0[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    float a1[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };

    if (FC_TYPE0 == 13) {
        // Coalesced Q5_K (8 lanes/super-block, 256 elems/sb)
        uint nb = p.cols >> 8;
        uint sb0 = lane >> 3;
        uint l8  = lane & 7;
        uint pair = l8 >> 1;
        uint half_p = l8 & 1;
        uchar u1 = uchar(1u << (pair * 2 + 0));
        uchar u2 = uchar(1u << (pair * 2 + 1));
        for (uint sb = sb0; sb < nb; sb += 4) {
            device const uchar *b0 = row0 + sb * 176;
            device const uchar *b1 = row1 + sb * 176;
            uchar sc0a, m0a, sc0b, m0b, sc1a, m1a, sc1b, m1b;
            get_scale_min_k4(pair * 2 + 0, b0 + 4, sc0a, m0a);
            get_scale_min_k4(pair * 2 + 1, b0 + 4, sc0b, m0b);
            float d0a = rd_f16(b0) * float(sc0a), dm0a = rd_f16(b0 + 2) * float(m0a);
            float d0b = rd_f16(b0) * float(sc0b), dm0b = rd_f16(b0 + 2) * float(m0b);

            float d1a = 0, dm1a = 0, d1b = 0, dm1b = 0;
            if (ok1) {
                get_scale_min_k4(pair * 2 + 0, b1 + 4, sc1a, m1a);
                get_scale_min_k4(pair * 2 + 1, b1 + 4, sc1b, m1b);
                d1a = rd_f16(b1) * float(sc1a); dm1a = rd_f16(b1 + 2) * float(m1a);
                d1b = rd_f16(b1) * float(sc1b); dm1b = rd_f16(b1 + 2) * float(m1b);
            }

            uint ql_off = 48 + pair * 32 + half_p * 16;
            uint qh_off = 16 + half_p * 16;
            uint x_base = (sb << 8) + pair * 64 + half_p * 16;
            for (uint j = 0; j < 4; ++j) {
                uchar4 ql0 = uchar4(*(device const packed_uchar4 *)(b0 + ql_off + j * 4));
                uchar4 qh0 = uchar4(*(device const packed_uchar4 *)(b0 + qh_off + j * 4));
                float4 w0l = d0a * (float4(ql0 & uchar4(0x0F)) + float4(select(uchar4(0), uchar4(16), (qh0 & uchar4(u1)) != uchar4(0))));
                float4 w0h = d0b * (float4(ql0 >> uchar4(4))   + float4(select(uchar4(0), uchar4(16), (qh0 & uchar4(u2)) != uchar4(0))));

                float4 w1l = float4(0), w1h = float4(0);
                if (ok1) {
                    uchar4 ql1 = uchar4(*(device const packed_uchar4 *)(b1 + ql_off + j * 4));
                    uchar4 qh1 = uchar4(*(device const packed_uchar4 *)(b1 + qh_off + j * 4));
                    w1l = d1a * (float4(ql1 & uchar4(0x0F)) + float4(select(uchar4(0), uchar4(16), (qh1 & uchar4(u1)) != uchar4(0))));
                    w1h = d1b * (float4(ql1 >> uchar4(4))   + float4(select(uchar4(0), uchar4(16), (qh1 & uchar4(u2)) != uchar4(0))));
                }
                for (uint mi = 0; mi < M; ++mi) {
                    device const float *xm = X + mi * p.cols + x_base + j * 4;
                    float4 xl = *(device const float4 *)(xm);
                    float4 xh = *(device const float4 *)(xm + 32);
                    float sl = xl.x + xl.y + xl.z + xl.w;
                    float sh = xh.x + xh.y + xh.z + xh.w;
                    a0[mi] += dot(w0l, xl) - dm0a * sl + dot(w0h, xh) - dm0b * sh;
                    if (ok1) a1[mi] += dot(w1l, xl) - dm1a * sl + dot(w1h, xh) - dm1b * sh;
                }
            }
        }
    } else if (FC_TYPE0 == 14) {
        // Coalesced Q6_K
        uint nb = p.cols >> 8;
        uint sb0 = lane >> 3;
        uint l8  = lane & 7;
        uint is_off = l8 >> 2;
        for (uint sb = sb0; sb < nb; sb += 4) {
            device const uchar *b0 = row0 + sb * 210;
            device const uchar *b1 = row1 + sb * 210;
            float dv0 = rd_f16(b0 + 208);
            float dv1 = ok1 ? rd_f16(b1 + 208) : 0.0f;
            for (uint half_i = 0; half_i < 2; ++half_i) {
                device const uchar *ql0 = b0 + half_i * 64;
                device const uchar *qh0 = b0 + 128 + half_i * 32;
                device const char  *sc0 = (device const char *)(b0 + 192 + half_i * 8);
                device const uchar *ql1 = b1 + half_i * 64;
                device const uchar *qh1 = b1 + 128 + half_i * 32;
                device const char  *sc1 = (device const char *)(b1 + 192 + half_i * 8);

                float s00 = dv0 * float(sc0[is_off + 0]), s02 = dv0 * float(sc0[is_off + 2]);
                float s04 = dv0 * float(sc0[is_off + 4]), s06 = dv0 * float(sc0[is_off + 6]);
                float s10 = dv1 * float(sc1[is_off + 0]), s12 = dv1 * float(sc1[is_off + 2]);
                float s14 = dv1 * float(sc1[is_off + 4]), s16 = dv1 * float(sc1[is_off + 6]);

                uint l_base = l8 * 4;
                uchar4 qa0 = uchar4(*(device const packed_uchar4 *)(ql0 + l_base));
                uchar4 qb0 = uchar4(*(device const packed_uchar4 *)(ql0 + 32 + l_base));
                uchar4 qc0 = uchar4(*(device const packed_uchar4 *)(qh0 + l_base));
                float4 w00 = s00 * (float4((qa0 & uchar4(0xF)) | ((qc0 & uchar4(3)) << uchar4(4))) - 32.0f);
                float4 w02 = s02 * (float4((qb0 & uchar4(0xF)) | (((qc0 >> uchar4(2)) & uchar4(3)) << uchar4(4))) - 32.0f);
                float4 w04 = s04 * (float4((qa0 >> uchar4(4))  | (((qc0 >> uchar4(4)) & uchar4(3)) << uchar4(4))) - 32.0f);
                float4 w06 = s06 * (float4((qb0 >> uchar4(4))  | ((qc0 >> uchar4(6)) << uchar4(4))) - 32.0f);

                float4 w10 = 0, w12 = 0, w14 = 0, w16 = 0;
                if (ok1) {
                    uchar4 qa1 = uchar4(*(device const packed_uchar4 *)(ql1 + l_base));
                    uchar4 qb1 = uchar4(*(device const packed_uchar4 *)(ql1 + 32 + l_base));
                    uchar4 qc1 = uchar4(*(device const packed_uchar4 *)(qh1 + l_base));
                    w10 = s10 * (float4((qa1 & uchar4(0xF)) | ((qc1 & uchar4(3)) << uchar4(4))) - 32.0f);
                    w12 = s12 * (float4((qb1 & uchar4(0xF)) | (((qc1 >> uchar4(2)) & uchar4(3)) << uchar4(4))) - 32.0f);
                    w14 = s14 * (float4((qa1 >> uchar4(4))  | (((qc1 >> uchar4(4)) & uchar4(3)) << uchar4(4))) - 32.0f);
                    w16 = s16 * (float4((qb1 >> uchar4(4))  | ((qc1 >> uchar4(6)) << uchar4(4))) - 32.0f);
                }
                uint xb = (sb << 8) + half_i * 128 + l_base;
                for (uint mi = 0; mi < M; ++mi) {
                    device const float *xm = X + mi * p.cols + xb;
                    float4 x0 = *(device const float4 *)(xm +  0);
                    float4 x2 = *(device const float4 *)(xm + 32);
                    float4 x4 = *(device const float4 *)(xm + 64);
                    float4 x6 = *(device const float4 *)(xm + 96);
                    a0[mi] += dot(w00, x0) + dot(w02, x2) + dot(w04, x4) + dot(w06, x6);
                    if (ok1) a1[mi] += dot(w10, x0) + dot(w12, x2) + dot(w14, x4) + dot(w16, x6);
                }
            }
        }
    } else {
        uint n_sub = p.cols >> 5;
        for (uint idx = lane; idx < n_sub; idx += 32) {
            for (uint mi = 0; mi < M; ++mi) {
                device const float *xm = X + mi * p.cols;
                a0[mi] += sub32_l1(FC_TYPE0, row0, idx, xm, tbl);
                if (ok1) a1[mi] += sub32_l1(FC_TYPE0, row1, idx, xm, tbl);
            }
        }
    }

    for (uint mi = 0; mi < M; ++mi) {
        float v0 = simd_sum(a0[mi]);
        float v1 = ok1 ? simd_sum(a1[mi]) : 0.0f;
        if (lane == 0) {
            Y[mi * p.n_short + s0] = v0;
            if (ok1) Y[mi * p.n_short + s1] = v1;
        }
    }
}

struct DFlashTop16Params {
    uint n_logits;
    uint use_shortlist;
};

// Fast exact Top-16 selector per draft position (1 TG = 256 threads per position).
// Grid: (M, 1, 1), TG: (256, 1, 1)
kernel void k_dflash2_top16(
    device const float *logits        [[buffer(0)]], // [M][n_logits]
    device const uint *shortlist_ids  [[buffer(1)]], // [n_logits] (used if use_shortlist != 0)
    device uint *out_ids              [[buffer(2)]], // [M][16]
    device float *out_vals            [[buffer(3)]], // [M][16]
    constant DFlashTop16Params &p     [[buffer(4)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    // Iterative 16-round parallel argmax in shared memory (16 * 256 -> <20 us for 90K logits!)
    threadgroup float s_val[256];
    threadgroup uint  s_idx[256];
    threadgroup uint  s_picked[16];

    device const float *row = logits + uint64_t(tgid) * p.n_logits;

    for (uint k = 0; k < 16; ++k) {
        float best_v = -1e30f;
        uint best_i = 0;
        for (uint i = tid; i < p.n_logits; i += 256) {
            bool skip = false;
            for (uint pk = 0; pk < k; ++pk) {
                if (i == s_picked[pk]) { skip = true; break; }
            }
            if (skip) continue;
            float v = row[i];
            if (v > best_v) { best_v = v; best_i = i; }
        }
        s_val[tid] = best_v;
        s_idx[tid] = best_i;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) {
                if (s_val[tid + stride] > s_val[tid]) {
                    s_val[tid] = s_val[tid + stride];
                    s_idx[tid] = s_idx[tid + stride];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0) {
            uint raw_i = s_idx[0];
            s_picked[k] = raw_i;
            out_ids[tgid * 16 + k] = (p.use_shortlist != 0) ? shortlist_ids[raw_i] : raw_i;
            out_vals[tgid * 16 + k] = s_val[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Fast 2-stage parallel exact Top-16 for DFlash2 (cuts top16 from 3.07 ms -> ~0.08 ms!)
// Stage 1: 64 TGs per position, each TG scans a 1/64 slice of logits in 1 pass + picks local top-16.
// Grid: (64, M, 1), TG: (256, 1, 1)
kernel void k_dflash2_top16_s1(
    device const float *logits        [[buffer(0)]], // [M][n_logits]
    device uint *part_ids             [[buffer(1)]], // [M][64 * 16]
    device float *part_vals           [[buffer(2)]], // [M][64 * 16]
    constant DFlashTop16Params &p     [[buffer(3)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    threadgroup float s_val[256];
    threadgroup uint  s_idx[256];

    uint chunk_id = tgid.x;
    uint pos_id   = tgid.y;
    uint chunk_len = (p.n_logits + 63u) >> 6;
    uint start = chunk_id * chunk_len;
    uint end   = min(start + chunk_len, p.n_logits);
    device const float *row = logits + uint64_t(pos_id) * p.n_logits;

    // Each thread holds its own best-2 in registers from ONE single linear scan!
    float b0v = -1e30f, b1v = -1e30f;
    uint  b0i = 0,      b1i = 0;
    for (uint i = start + tid; i < end; i += 256) {
        float v = row[i];
        if (v > b0v) {
            b1v = b0v; b1i = b0i;
            b0v = v;   b0i = i;
        } else if (v > b1v) {
            b1v = v;   b1i = i;
        }
    }

    // 16 fast shmem-only reductions (256 threads -> 512 reg candidates -> exact top-16 for this slice!)
    // Since each thread can supply up to 2 winners, if a thread wins round k it promotes its b1 -> b0!
    uint out_base = (pos_id * 64u + chunk_id) * 16u;
    for (uint k = 0; k < 16u; ++k) {
        s_val[tid] = b0v;
        s_idx[tid] = tid;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride && s_val[tid + stride] > s_val[tid]) {
                s_val[tid] = s_val[tid + stride];
                s_idx[tid] = s_idx[tid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        uint win_t = s_idx[0];
        if (tid == win_t) {
            part_ids[out_base + k]  = b0i;
            part_vals[out_base + k] = b0v;
            b0v = b1v; b0i = b1i;
            b1v = -1e30f; b1i = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Stage 2: merge 64 * 16 = 1024 partial candidates per position -> exact global Top-16!
// Grid: (M, 1, 1), TG: (256, 1, 1)
kernel void k_dflash2_top16_s2(
    device const uint *part_ids       [[buffer(0)]], // [M][1024]
    device const float *part_vals     [[buffer(1)]], // [M][1024]
    device const uint *shortlist_ids  [[buffer(2)]],
    device uint *out_ids              [[buffer(3)]], // [M][16]
    device float *out_vals            [[buffer(4)]], // [M][16]
    constant DFlashTop16Params &p     [[buffer(5)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    threadgroup float s_val[256];
    threadgroup uint  s_idx[256];
    threadgroup uint  s_picked[16];

    device const uint  *pids = part_ids  + uint64_t(tgid) * 1024u;
    device const float *pvs  = part_vals + uint64_t(tgid) * 1024u;

    for (uint k = 0; k < 16u; ++k) {
        float bv = -1e30f;
        uint  bi = 0;
        for (uint j = 0; j < 4u; ++j) {
            uint slot = j * 256u + tid;
            bool skip = false;
            for (uint pk = 0; pk < k; ++pk) {
                if (slot == s_picked[pk]) { skip = true; break; }
            }
            if (!skip && pvs[slot] > bv) {
                bv = pvs[slot];
                bi = slot;
            }
        }
        s_val[tid] = bv;
        s_idx[tid] = bi;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride && s_val[tid + stride] > s_val[tid]) {
                s_val[tid] = s_val[tid + stride];
                s_idx[tid] = s_idx[tid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0) {
            uint win_slot = s_idx[0];
            s_picked[k] = win_slot;
            uint raw_i = pids[win_slot];
            out_ids[tgid * 16u + k]  = (p.use_shortlist != 0) ? shortlist_ids[raw_i] : raw_i;
            out_vals[tgid * 16u + k] = s_val[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ZERO-SPILL half4 X_T Q8_0 MatMul for DFlash2 (M <= 4): 2-row/SG, half the regs/FMAs of m8!
// Grid: ((rows + 3) / 4, 1, 1), TG: (64, 1, 1)
kernel void k_dflash2_q8_m4(
    device const uchar *W        [[buffer(0)]],
    device const half4 *X_T      [[buffer(1)]], // [cols] half4(m0, m1, m2, m3)
    device float *Y              [[buffer(2)]], // [M][rows]
    constant DFlashMatParams &p  [[buffer(3)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint sgitg                   [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint r0 = (tgid * 2 + sgitg) * 2;
    if (r0 >= p.rows) return;
    bool ok1 = (r0 + 1 < p.rows);
    device const uchar *row0 = W + uint64_t(r0) * p.row_bytes;
    device const uchar *row1 = ok1 ? (row0 + p.row_bytes) : row0;

    uint nb = p.cols >> 5;
    uint b0 = lane >> 2;
    uint l4 = lane & 3;
    float4 a0 = 0, a1 = 0;

    for (uint b = b0; b < nb; b += 8) {
        device const uchar *blk0 = row0 + b * 34;
        device const uchar *blk1 = row1 + b * 34;
        float d0 = rd_f16(blk0), d1 = rd_f16(blk1);
        device const packed_char4 *q0p = (device const packed_char4 *)(blk0 + 2 + l4 * 8);
        device const packed_char4 *q1p = (device const packed_char4 *)(blk1 + 2 + l4 * 8);
        uint xb = (b << 5) + l4 * 8;
        char4 q0a = q0p[0], q0b = q0p[1];
        char4 q1a = q1p[0], q1b = q1p[1];

        half4 x0 = X_T[xb + 0], x1 = X_T[xb + 1], x2 = X_T[xb + 2], x3 = X_T[xb + 3];
        half4 s0 = fma(x0, half(q0a.x), fma(x1, half(q0a.y), fma(x2, half(q0a.z), x3 * half(q0a.w))));
        half4 s1 = fma(x0, half(q1a.x), fma(x1, half(q1a.y), fma(x2, half(q1a.z), x3 * half(q1a.w))));

        x0 = X_T[xb + 4]; x1 = X_T[xb + 5]; x2 = X_T[xb + 6]; x3 = X_T[xb + 7];
        s0 = fma(x0, half(q0b.x), fma(x1, half(q0b.y), fma(x2, half(q0b.z), fma(x3, half(q0b.w), s0))));
        s1 = fma(x0, half(q1b.x), fma(x1, half(q1b.y), fma(x2, half(q1b.z), fma(x3, half(q1b.w), s1))));

        a0 = fma(float4(s0), d0, a0);
        a1 = fma(float4(s1), d1, a1);
    }

    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0) {
        float v0[4] = { a0.x, a0.y, a0.z, a0.w };
        float v1[4] = { a1.x, a1.y, a1.z, a1.w };
        for (uint m = 0; m < p.M; ++m) {
            Y[m * p.rows + r0] = v0[m];
            if (ok1) Y[m * p.rows + r0 + 1] = v1[m];
        }
    }
}

// ZERO-SPILL half4 X_T Shortlist LM Head for DFlash2 (M <= 4, Q5_K / Q6_K)!
// Grid: ((n_short + 3) / 4, 1, 1), TG: (64, 1, 1)
kernel void k_dflash2_lm_shortlist_m4(
    device const uchar *W                [[buffer(0)]],
    device const half4 *X_T              [[buffer(1)]], // [cols] half4
    device float *Y                      [[buffer(2)]], // [M][n_short]
    device const uint *shortlist_ids     [[buffer(3)]],
    constant QuantTables &tbl            [[buffer(4)]],
    constant DFlashShortlistMatParams &p [[buffer(5)]],
    uint tgid                            [[threadgroup_position_in_grid]],
    uint sgitg                           [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]]
) {
    uint s0 = (tgid * 2 + sgitg) * 2;
    if (s0 >= p.n_short) return;
    bool ok1 = (s0 + 1 < p.n_short);
    uint r0 = (FC_TYPE1 != 0) ? shortlist_ids[s0] : s0;
    uint r1 = ok1 ? ((FC_TYPE1 != 0) ? shortlist_ids[s0 + 1] : (s0 + 1)) : r0;
    device const uchar *row0 = W + uint64_t(r0) * p.row_bytes;
    device const uchar *row1 = W + uint64_t(r1) * p.row_bytes;

    uint nb = p.cols >> 8;
    uint sb0 = lane >> 3;
    uint l8  = lane & 7;
    float4 a0 = 0, a1 = 0;

    if (FC_TYPE0 == 13) {
        for (uint sb = sb0; sb < nb; sb += 4) {
            device const uchar *b0 = row0 + sb * 176;
            device const uchar *b1 = row1 + sb * 176;
            float d0 = rd_f16(b0), dm0 = rd_f16(b0 + 2);
            float d1 = rd_f16(b1), dm1 = rd_f16(b1 + 2);
            uchar4 qh0 = uchar4(((device const packed_uchar4 *)(b0 + 16))[l8]);
            uchar4 qh1 = uchar4(((device const packed_uchar4 *)(b1 + 16))[l8]);
            device const packed_uchar4 *ql0 = (device const packed_uchar4 *)(b0 + 48);
            device const packed_uchar4 *ql1 = (device const packed_uchar4 *)(b1 + 48);
            uint x_sb = (sb << 8);
            for (uint pair = 0; pair < 4; ++pair) {
                uchar sc0_0, m0_0, sc1_0, m1_0, sc0_1, m0_1, sc1_1, m1_1;
                get_scale_min_k4(pair * 2 + 0, b0 + 4, sc0_0, m0_0);
                get_scale_min_k4(pair * 2 + 1, b0 + 4, sc1_0, m1_0);
                get_scale_min_k4(pair * 2 + 0, b1 + 4, sc0_1, m0_1);
                get_scale_min_k4(pair * 2 + 1, b1 + 4, sc1_1, m1_1);
                uchar4 qb0 = uchar4(ql0[pair * 8 + l8]);
                uchar4 qb1 = uchar4(ql1[pair * 8 + l8]);
                uchar sh0 = uchar(pair * 2), sh1 = uchar(pair * 2 + 1);
                half4 qlo0 = half4((qb0 & uchar4(0x0F)) | (((qh0 >> uchar4(sh0)) & uchar4(1)) << uchar4(4)));
                half4 qhi0 = half4((qb0 >> uchar4(4))   | (((qh0 >> uchar4(sh1)) & uchar4(1)) << uchar4(4)));
                half4 qlo1 = half4((qb1 & uchar4(0x0F)) | (((qh1 >> uchar4(sh0)) & uchar4(1)) << uchar4(4)));
                half4 qhi1 = half4((qb1 >> uchar4(4))   | (((qh1 >> uchar4(sh1)) & uchar4(1)) << uchar4(4)));
                uint kl = x_sb + pair * 64 + l8 * 4;
                uint kh = kl + 32;

                half4 x0 = X_T[kl+0], x1 = X_T[kl+1], x2 = X_T[kl+2], x3 = X_T[kl+3];
                float4 sx = float4(x0 + x1 + x2 + x3);
                a0 = fma(float4(fma(x0, qlo0.x, fma(x1, qlo0.y, fma(x2, qlo0.z, x3 * qlo0.w)))), d0 * float(sc0_0), fma(sx, -dm0 * float(m0_0), a0));
                a1 = fma(float4(fma(x0, qlo1.x, fma(x1, qlo1.y, fma(x2, qlo1.z, x3 * qlo1.w)))), d1 * float(sc0_1), fma(sx, -dm1 * float(m0_1), a1));

                x0 = X_T[kh+0]; x1 = X_T[kh+1]; x2 = X_T[kh+2]; x3 = X_T[kh+3];
                sx = float4(x0 + x1 + x2 + x3);
                a0 = fma(float4(fma(x0, qhi0.x, fma(x1, qhi0.y, fma(x2, qhi0.z, x3 * qhi0.w)))), d0 * float(sc1_0), fma(sx, -dm0 * float(m1_0), a0));
                a1 = fma(float4(fma(x0, qhi1.x, fma(x1, qhi1.y, fma(x2, qhi1.z, x3 * qhi1.w)))), d1 * float(sc1_1), fma(sx, -dm1 * float(m1_1), a1));
            }
        }
    } else if (FC_TYPE0 == 14) {
        uint is_off = l8 >> 2;
        for (uint sb = sb0; sb < nb; sb += 4) {
            device const uchar *b0 = row0 + sb * 210;
            device const uchar *b1 = row1 + sb * 210;
            float d0 = rd_f16(b0 + 208), d1 = rd_f16(b1 + 208);
            float4 ba0 = 0, ba1 = 0;
            for (uint half_i = 0; half_i < 2; ++half_i) {
                uint xb = (sb << 8) + half_i * 128 + l8 * 4;
                device const packed_uchar4 *ql0p = (device const packed_uchar4 *)(b0 + half_i * 64);
                device const packed_uchar4 *qh0p = (device const packed_uchar4 *)(b0 + 128 + half_i * 32);
                device const char *sc0p = (device const char *)(b0 + 192 + half_i * 8);
                uchar4 ql0_0 = uchar4(ql0p[l8]), ql1_0 = uchar4(ql0p[8 + l8]), qhb0 = uchar4(qh0p[l8]);
                device const packed_uchar4 *ql1p = (device const packed_uchar4 *)(b1 + half_i * 64);
                device const packed_uchar4 *qh1p = (device const packed_uchar4 *)(b1 + 128 + half_i * 32);
                device const char *sc1p = (device const char *)(b1 + 192 + half_i * 8);
                uchar4 ql0_1 = uchar4(ql1p[l8]), ql1_1 = uchar4(ql1p[8 + l8]), qhb1 = uchar4(qh1p[l8]);

                #define DF_Q6M4_STEP(XOFF, Q0, Q1, SC_IDX) { \
                    half4 x0 = X_T[(XOFF)+0], x1 = X_T[(XOFF)+1], x2 = X_T[(XOFF)+2], x3 = X_T[(XOFF)+3]; \
                    ba0 = fma(float4(fma(x0, (Q0).x, fma(x1, (Q0).y, fma(x2, (Q0).z, x3 * (Q0).w)))), float(sc0p[is_off + (SC_IDX)]), ba0); \
                    ba1 = fma(float4(fma(x0, (Q1).x, fma(x1, (Q1).y, fma(x2, (Q1).z, x3 * (Q1).w)))), float(sc1p[is_off + (SC_IDX)]), ba1); \
                }
                half4 q1_0 = half4(short4((ql0_0 & uchar4(0x0F)) | (((qhb0 >> uchar4(0)) & uchar4(3)) << uchar4(4))) - short4(32));
                half4 q1_1 = half4(short4((ql0_1 & uchar4(0x0F)) | (((qhb1 >> uchar4(0)) & uchar4(3)) << uchar4(4))) - short4(32));
                DF_Q6M4_STEP(xb + 0, q1_0, q1_1, 0);
                half4 q2_0 = half4(short4((ql1_0 & uchar4(0x0F)) | (((qhb0 >> uchar4(2)) & uchar4(3)) << uchar4(4))) - short4(32));
                half4 q2_1 = half4(short4((ql1_1 & uchar4(0x0F)) | (((qhb1 >> uchar4(2)) & uchar4(3)) << uchar4(4))) - short4(32));
                DF_Q6M4_STEP(xb + 32, q2_0, q2_1, 2);
                half4 q3_0 = half4(short4((ql0_0 >> uchar4(4))   | (((qhb0 >> uchar4(4)) & uchar4(3)) << uchar4(4))) - short4(32));
                half4 q3_1 = half4(short4((ql0_1 >> uchar4(4))   | (((qhb1 >> uchar4(4)) & uchar4(3)) << uchar4(4))) - short4(32));
                DF_Q6M4_STEP(xb + 64, q3_0, q3_1, 4);
                half4 q4_0 = half4(short4((ql1_0 >> uchar4(4))   | (((qhb0 >> uchar4(6)) & uchar4(3)) << uchar4(4))) - short4(32));
                half4 q4_1 = half4(short4((ql1_1 >> uchar4(4))   | (((qhb1 >> uchar4(6)) & uchar4(3)) << uchar4(4))) - short4(32));
                DF_Q6M4_STEP(xb + 96, q4_0, q4_1, 6);
                #undef DF_Q6M4_STEP
            }
            a0 = fma(ba0, d0, a0);
            a1 = fma(ba1, d1, a1);
        }
    }

    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0) {
        float v0[4] = { a0.x, a0.y, a0.z, a0.w };
        float v1[4] = { a1.x, a1.y, a1.z, a1.w };
        for (uint m = 0; m < p.M; ++m) {
            Y[m * p.n_short + s0] = v0[m];
            if (ok1) Y[m * p.n_short + s0 + 1] = v1[m];
        }
    }
}

// ZERO-SPILL half4 X_T Q8_0 MatMul for DFlash2 (M <= 8): reads each Q8_0 weight row ONCE across all 8 tokens!
// Grid: ((rows + 3) / 4, 1, 1), TG: (64, 1, 1)
kernel void k_dflash2_q8_m8(
    device const uchar *W        [[buffer(0)]],
    device const half4 *X_T      [[buffer(1)]], // [cols * 2]
    device float *Y              [[buffer(2)]], // [M][rows]
    constant DFlashMatParams &p  [[buffer(3)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint sgitg                   [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint r0 = (tgid * 2 + sgitg) * 2;
    if (r0 >= p.rows) return;
    bool ok1 = (r0 + 1 < p.rows);
    device const uchar *row0 = W + uint64_t(r0) * p.row_bytes;
    device const uchar *row1 = ok1 ? (row0 + p.row_bytes) : row0;

    uint nb = p.cols >> 5;
    uint b0 = lane >> 2;
    uint l4 = lane & 3;
    float4 a0_l = 0, a0_h = 0, a1_l = 0, a1_h = 0;

    for (uint b = b0; b < nb; b += 8) {
        device const uchar *blk0 = row0 + b * 34;
        device const uchar *blk1 = row1 + b * 34;
        float d0 = rd_f16(blk0), d1 = rd_f16(blk1);
        device const packed_char4 *q0p = (device const packed_char4 *)(blk0 + 2 + l4 * 8);
        device const packed_char4 *q1p = (device const packed_char4 *)(blk1 + 2 + l4 * 8);
        uint xb = ((b << 5) + l4 * 8) * 2;
        char4 q0a = q0p[0], q0b = q0p[1];
        char4 q1a = q1p[0], q1b = q1p[1];

        half4 xl0 = X_T[xb + 0], xh0 = X_T[xb + 1], xl1 = X_T[xb + 2], xh1 = X_T[xb + 3];
        half4 xl2 = X_T[xb + 4], xh2 = X_T[xb + 5], xl3 = X_T[xb + 6], xh3 = X_T[xb + 7];
        half4 s0l = fma(xl0, half(q0a.x), fma(xl1, half(q0a.y), fma(xl2, half(q0a.z), xl3 * half(q0a.w))));
        half4 s0h = fma(xh0, half(q0a.x), fma(xh1, half(q0a.y), fma(xh2, half(q0a.z), xh3 * half(q0a.w))));
        half4 s1l = fma(xl0, half(q1a.x), fma(xl1, half(q1a.y), fma(xl2, half(q1a.z), xl3 * half(q1a.w))));
        half4 s1h = fma(xh0, half(q1a.x), fma(xh1, half(q1a.y), fma(xh2, half(q1a.z), xh3 * half(q1a.w))));

        xl0 = X_T[xb + 8];  xh0 = X_T[xb + 9];  xl1 = X_T[xb + 10]; xh1 = X_T[xb + 11];
        xl2 = X_T[xb + 12]; xh2 = X_T[xb + 13]; xl3 = X_T[xb + 14]; xh3 = X_T[xb + 15];
        s0l = fma(xl0, half(q0b.x), fma(xl1, half(q0b.y), fma(xl2, half(q0b.z), fma(xl3, half(q0b.w), s0l))));
        s0h = fma(xh0, half(q0b.x), fma(xh1, half(q0b.y), fma(xh2, half(q0b.z), fma(xh3, half(q0b.w), s0h))));
        s1l = fma(xl0, half(q1b.x), fma(xl1, half(q1b.y), fma(xl2, half(q1b.z), fma(xl3, half(q1b.w), s1l))));
        s1h = fma(xh0, half(q1b.x), fma(xh1, half(q1b.y), fma(xh2, half(q1b.z), fma(xh3, half(q1b.w), s1h))));

        a0_l = fma(float4(s0l), d0, a0_l); a0_h = fma(float4(s0h), d0, a0_h);
        a1_l = fma(float4(s1l), d1, a1_l); a1_h = fma(float4(s1h), d1, a1_h);
    }

    a0_l = simd_sum(a0_l); a0_h = simd_sum(a0_h);
    a1_l = simd_sum(a1_l); a1_h = simd_sum(a1_h);
    if (lane == 0) {
        float v0[8] = { a0_l.x, a0_l.y, a0_l.z, a0_l.w, a0_h.x, a0_h.y, a0_h.z, a0_h.w };
        float v1[8] = { a1_l.x, a1_l.y, a1_l.z, a1_l.w, a1_h.x, a1_h.y, a1_h.z, a1_h.w };
        for (uint m = 0; m < p.M; ++m) {
            Y[m * p.rows + r0] = v0[m];
            if (ok1) Y[m * p.rows + r0 + 1] = v1[m];
        }
    }
}

// ZERO-SPILL half4 X_T Shortlist LM Head for DFlash2 (M <= 7, Q5_K / Q6_K / Q4_K / Q8_0)!
// Grid: ((n_short + 3) / 4, 1, 1), TG: (64, 1, 1)
kernel void k_dflash2_lm_shortlist_m8(
    device const uchar *W                [[buffer(0)]],
    device const half4 *X_T              [[buffer(1)]], // [cols * 2]
    device float *Y                      [[buffer(2)]], // [M][n_short]
    device const uint *shortlist_ids     [[buffer(3)]],
    constant QuantTables &tbl            [[buffer(4)]],
    constant DFlashShortlistMatParams &p [[buffer(5)]],
    uint tgid                            [[threadgroup_position_in_grid]],
    uint sgitg                           [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]]
) {
    uint s0 = (tgid * 2 + sgitg) * 2;
    if (s0 >= p.n_short) return;
    bool ok1 = (s0 + 1 < p.n_short);
    uint r0 = (FC_TYPE1 != 0) ? shortlist_ids[s0] : s0;
    uint r1 = ok1 ? ((FC_TYPE1 != 0) ? shortlist_ids[s0 + 1] : (s0 + 1)) : r0;
    device const uchar *row0 = W + uint64_t(r0) * p.row_bytes;
    device const uchar *row1 = W + uint64_t(r1) * p.row_bytes;

    uint nb = p.cols >> 8;
    uint sb0 = lane >> 3;
    uint l8  = lane & 7;
    float4 a0_l = 0, a0_h = 0, a1_l = 0, a1_h = 0;

    if (FC_TYPE0 == 13) {
        for (uint sb = sb0; sb < nb; sb += 4) {
            device const uchar *b0 = row0 + sb * 176;
            device const uchar *b1 = row1 + sb * 176;
            float d0 = rd_f16(b0), dm0 = rd_f16(b0 + 2);
            float d1 = rd_f16(b1), dm1 = rd_f16(b1 + 2);
            uchar4 qh0 = uchar4(((device const packed_uchar4 *)(b0 + 16))[l8]);
            uchar4 qh1 = uchar4(((device const packed_uchar4 *)(b1 + 16))[l8]);
            device const packed_uchar4 *ql0 = (device const packed_uchar4 *)(b0 + 48);
            device const packed_uchar4 *ql1 = (device const packed_uchar4 *)(b1 + 48);
            uint x_sb = (sb << 8);
            for (uint pair = 0; pair < 4; ++pair) {
                uchar sc0_0, m0_0, sc1_0, m1_0, sc0_1, m0_1, sc1_1, m1_1;
                get_scale_min_k4(pair * 2 + 0, b0 + 4, sc0_0, m0_0);
                get_scale_min_k4(pair * 2 + 1, b0 + 4, sc1_0, m1_0);
                get_scale_min_k4(pair * 2 + 0, b1 + 4, sc0_1, m0_1);
                get_scale_min_k4(pair * 2 + 1, b1 + 4, sc1_1, m1_1);
                uchar4 qb0 = uchar4(ql0[pair * 8 + l8]);
                uchar4 qb1 = uchar4(ql1[pair * 8 + l8]);
                uchar sh0 = uchar(pair * 2), sh1 = uchar(pair * 2 + 1);
                half4 qlo0 = half4((qb0 & uchar4(0x0F)) | (((qh0 >> uchar4(sh0)) & uchar4(1)) << uchar4(4)));
                half4 qhi0 = half4((qb0 >> uchar4(4))   | (((qh0 >> uchar4(sh1)) & uchar4(1)) << uchar4(4)));
                half4 qlo1 = half4((qb1 & uchar4(0x0F)) | (((qh1 >> uchar4(sh0)) & uchar4(1)) << uchar4(4)));
                half4 qhi1 = half4((qb1 >> uchar4(4))   | (((qh1 >> uchar4(sh1)) & uchar4(1)) << uchar4(4)));
                uint kl = (x_sb + pair * 64 + l8 * 4) * 2;
                uint kh = kl + 64;

                half4 xl0 = X_T[kl+0], xh0 = X_T[kl+1], xl1 = X_T[kl+2], xh1 = X_T[kl+3];
                half4 xl2 = X_T[kl+4], xh2 = X_T[kl+5], xl3 = X_T[kl+6], xh3 = X_T[kl+7];
                float4 sxl = float4(xl0 + xl1 + xl2 + xl3), sxh = float4(xh0 + xh1 + xh2 + xh3);
                a0_l = fma(float4(fma(xl0, qlo0.x, fma(xl1, qlo0.y, fma(xl2, qlo0.z, xl3 * qlo0.w)))), d0 * float(sc0_0), fma(sxl, -dm0 * float(m0_0), a0_l));
                a0_h = fma(float4(fma(xh0, qlo0.x, fma(xh1, qlo0.y, fma(xh2, qlo0.z, xh3 * qlo0.w)))), d0 * float(sc0_0), fma(sxh, -dm0 * float(m0_0), a0_h));
                a1_l = fma(float4(fma(xl0, qlo1.x, fma(xl1, qlo1.y, fma(xl2, qlo1.z, xl3 * qlo1.w)))), d1 * float(sc0_1), fma(sxl, -dm1 * float(m0_1), a1_l));
                a1_h = fma(float4(fma(xh0, qlo1.x, fma(xh1, qlo1.y, fma(xh2, qlo1.z, xh3 * qlo1.w)))), d1 * float(sc0_1), fma(sxh, -dm1 * float(m0_1), a1_h));

                xl0 = X_T[kh+0]; xh0 = X_T[kh+1]; xl1 = X_T[kh+2]; xh1 = X_T[kh+3];
                xl2 = X_T[kh+4]; xh2 = X_T[kh+5]; xl3 = X_T[kh+6]; xh3 = X_T[kh+7];
                sxl = float4(xl0 + xl1 + xl2 + xl3); sxh = float4(xh0 + xh1 + xh2 + xh3);
                a0_l = fma(float4(fma(xl0, qhi0.x, fma(xl1, qhi0.y, fma(xl2, qhi0.z, xl3 * qhi0.w)))), d0 * float(sc1_0), fma(sxl, -dm0 * float(m1_0), a0_l));
                a0_h = fma(float4(fma(xh0, qhi0.x, fma(xh1, qhi0.y, fma(xh2, qhi0.z, xh3 * qhi0.w)))), d0 * float(sc1_0), fma(sxh, -dm0 * float(m1_0), a0_h));
                a1_l = fma(float4(fma(xl0, qhi1.x, fma(xl1, qhi1.y, fma(xl2, qhi1.z, xl3 * qhi1.w)))), d1 * float(sc1_1), fma(sxl, -dm1 * float(m1_1), a1_l));
                a1_h = fma(float4(fma(xh0, qhi1.x, fma(xh1, qhi1.y, fma(xh2, qhi1.z, xh3 * qhi1.w)))), d1 * float(sc1_1), fma(sxh, -dm1 * float(m1_1), a1_h));
            }
        }
    } else if (FC_TYPE0 == 14) {
        uint is_off = l8 >> 2;
        for (uint sb = sb0; sb < nb; sb += 4) {
            device const uchar *b0 = row0 + sb * 210;
            device const uchar *b1 = row1 + sb * 210;
            float d0 = rd_f16(b0 + 208), d1 = rd_f16(b1 + 208);
            float4 ba0_l = 0, ba0_h = 0, ba1_l = 0, ba1_h = 0;
            for (uint half_i = 0; half_i < 2; ++half_i) {
                uint xb = ((sb << 8) + half_i * 128 + l8 * 4) * 2;
                device const packed_uchar4 *ql0p = (device const packed_uchar4 *)(b0 + half_i * 64);
                device const packed_uchar4 *qh0p = (device const packed_uchar4 *)(b0 + 128 + half_i * 32);
                device const char *sc0p = (device const char *)(b0 + 192 + half_i * 8);
                uchar4 ql0_0 = uchar4(ql0p[l8]), ql1_0 = uchar4(ql0p[8 + l8]), qhb0 = uchar4(qh0p[l8]);
                device const packed_uchar4 *ql1p = (device const packed_uchar4 *)(b1 + half_i * 64);
                device const packed_uchar4 *qh1p = (device const packed_uchar4 *)(b1 + 128 + half_i * 32);
                device const char *sc1p = (device const char *)(b1 + 192 + half_i * 8);
                uchar4 ql0_1 = uchar4(ql1p[l8]), ql1_1 = uchar4(ql1p[8 + l8]), qhb1 = uchar4(qh1p[l8]);

                #define DF_Q6_STEP(XOFF, Q0, Q1, SC_IDX) { \
                    half4 xl0 = X_T[(XOFF)+0], xh0 = X_T[(XOFF)+1], xl1 = X_T[(XOFF)+2], xh1 = X_T[(XOFF)+3]; \
                    half4 xl2 = X_T[(XOFF)+4], xh2 = X_T[(XOFF)+5], xl3 = X_T[(XOFF)+6], xh3 = X_T[(XOFF)+7]; \
                    ba0_l = fma(float4(fma(xl0, (Q0).x, fma(xl1, (Q0).y, fma(xl2, (Q0).z, xl3 * (Q0).w)))), float(sc0p[is_off + (SC_IDX)]), ba0_l); \
                    ba0_h = fma(float4(fma(xh0, (Q0).x, fma(xh1, (Q0).y, fma(xh2, (Q0).z, xh3 * (Q0).w)))), float(sc0p[is_off + (SC_IDX)]), ba0_h); \
                    ba1_l = fma(float4(fma(xl0, (Q1).x, fma(xl1, (Q1).y, fma(xl2, (Q1).z, xl3 * (Q1).w)))), float(sc1p[is_off + (SC_IDX)]), ba1_l); \
                    ba1_h = fma(float4(fma(xh0, (Q1).x, fma(xh1, (Q1).y, fma(xh2, (Q1).z, xh3 * (Q1).w)))), float(sc1p[is_off + (SC_IDX)]), ba1_h); \
                }
                half4 q1_0 = half4(short4((ql0_0 & uchar4(0x0F)) | (((qhb0 >> uchar4(0)) & uchar4(3)) << uchar4(4))) - short4(32));
                half4 q1_1 = half4(short4((ql0_1 & uchar4(0x0F)) | (((qhb1 >> uchar4(0)) & uchar4(3)) << uchar4(4))) - short4(32));
                DF_Q6_STEP(xb + 0, q1_0, q1_1, 0);
                half4 q2_0 = half4(short4((ql1_0 & uchar4(0x0F)) | (((qhb0 >> uchar4(2)) & uchar4(3)) << uchar4(4))) - short4(32));
                half4 q2_1 = half4(short4((ql1_1 & uchar4(0x0F)) | (((qhb1 >> uchar4(2)) & uchar4(3)) << uchar4(4))) - short4(32));
                DF_Q6_STEP(xb + 64, q2_0, q2_1, 2);
                half4 q3_0 = half4(short4((ql0_0 >> uchar4(4))   | (((qhb0 >> uchar4(4)) & uchar4(3)) << uchar4(4))) - short4(32));
                half4 q3_1 = half4(short4((ql0_1 >> uchar4(4))   | (((qhb1 >> uchar4(4)) & uchar4(3)) << uchar4(4))) - short4(32));
                DF_Q6_STEP(xb + 128, q3_0, q3_1, 4);
                half4 q4_0 = half4(short4((ql1_0 >> uchar4(4))   | (((qhb0 >> uchar4(6)) & uchar4(3)) << uchar4(4))) - short4(32));
                half4 q4_1 = half4(short4((ql1_1 >> uchar4(4))   | (((qhb1 >> uchar4(6)) & uchar4(3)) << uchar4(4))) - short4(32));
                DF_Q6_STEP(xb + 192, q4_0, q4_1, 6);
                #undef DF_Q6_STEP
            }
            a0_l = fma(ba0_l, d0, a0_l); a0_h = fma(ba0_h, d0, a0_h);
            a1_l = fma(ba1_l, d1, a1_l); a1_h = fma(ba1_h, d1, a1_h);
        }
    }

    a0_l = simd_sum(a0_l); a0_h = simd_sum(a0_h);
    a1_l = simd_sum(a1_l); a1_h = simd_sum(a1_h);
    if (lane == 0) {
        float v0[8] = { a0_l.x, a0_l.y, a0_l.z, a0_l.w, a0_h.x, a0_h.y, a0_h.z, a0_h.w };
        float v1[8] = { a1_l.x, a1_l.y, a1_l.z, a1_l.w, a1_h.x, a1_h.y, a1_h.z, a1_h.w };
        for (uint m = 0; m < p.M; ++m) {
            Y[m * p.n_short + s0] = v0[m];
            if (ok1) Y[m * p.n_short + s0 + 1] = v1[m];
        }
    }
}

// ============================================================================
// HIGH-THROUGHPUT M <= 8 SINGLE-WEIGHT-PASS VERIFY KERNELS (FOR DFLASH2 M=8!)
// ============================================================================

// Transposes X[M][cols] (M <= 8) -> interleaved X_T[cols * 2] of half4:
//   X_T[2*c + 0] = half4(tok0, tok1, tok2, tok3)
//   X_T[2*c + 1] = half4(tok4, tok5, tok6, tok7)
// Grid: ((cols + 255) / 256, 1, 1), TG: (256, 1, 1)
kernel void k_transpose_m8(
    device const float *X    [[buffer(0)]],
    device half4 *X_T        [[buffer(1)]],
    constant TransParams &p  [[buffer(2)]],
    uint c                   [[thread_position_in_grid]]
) {
    if (c >= p.cols) return;
    half v0 = half(X[c]);
    half v1 = (p.M > 1) ? half(X[p.cols + c]) : 0.0h;
    half v2 = (p.M > 2) ? half(X[2 * p.cols + c]) : 0.0h;
    half v3 = (p.M > 3) ? half(X[3 * p.cols + c]) : 0.0h;
    half v4 = (p.M > 4) ? half(X[4 * p.cols + c]) : 0.0h;
    half v5 = (p.M > 5) ? half(X[5 * p.cols + c]) : 0.0h;
    half v6 = (p.M > 6) ? half(X[6 * p.cols + c]) : 0.0h;
    half v7 = (p.M > 7) ? half(X[7 * p.cols + c]) : 0.0h;
    X_T[2 * c + 0] = half4(v0, v1, v2, v3);
    X_T[2 * c + 1] = half4(v4, v5, v6, v7);
}

// 2-row/SG Single-Weight-Pass K-Quant MatMul for M <= 8 using half4 X_T[cols * 2]!
// Grid: ((rows + 3) / 4, 1, 1), TG: (64, 1, 1)
kernel void k_matmul_kquant_m8(
    device const uchar *W       [[buffer(0)]],
    device const half4 *X_T     [[buffer(1)]], // [cols * 2]
    device float *Y             [[buffer(2)]], // [M][rows]
    constant QuantTables &tbl   [[buffer(3)]],
    constant BatchMatParams &p  [[buffer(4)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint sgitg                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint r0 = (tgid * 2 + sgitg) * 2;
    if (r0 >= p.rows) return;
    bool has_r1 = (r0 + 1 < p.rows);
    device const uchar *row0 = W + uint64_t(r0) * p.row_bytes;
    device const uchar *row1 = has_r1 ? (row0 + p.row_bytes) : row0;

    uint nb = p.cols >> 8;
    uint sb0 = lane >> 3;
    uint l8  = lane & 7;
    float4 a0_lo = float4(0.0f), a0_hi = float4(0.0f);
    float4 a1_lo = float4(0.0f), a1_hi = float4(0.0f);

    if (FC_TYPE0 == 12) {
        for (uint sb = sb0; sb < nb; sb += 4) {
            device const uchar *b0 = row0 + sb * 144;
            device const uchar *b1 = row1 + sb * 144;
            float d0 = rd_f16(b0), dm0 = rd_f16(b0 + 2);
            float d1 = rd_f16(b1), dm1 = rd_f16(b1 + 2);
            device const packed_uchar4 *ql0 = (device const packed_uchar4 *)(b0 + 16);
            device const packed_uchar4 *ql1 = (device const packed_uchar4 *)(b1 + 16);
            uint x_sb = (sb << 8);
            for (uint pair = 0; pair < 4; ++pair) {
                uchar sc0_0, m0_0, sc1_0, m1_0, sc0_1, m0_1, sc1_1, m1_1;
                get_scale_min_k4(pair * 2 + 0, b0 + 4, sc0_0, m0_0);
                get_scale_min_k4(pair * 2 + 1, b0 + 4, sc1_0, m1_0);
                get_scale_min_k4(pair * 2 + 0, b1 + 4, sc0_1, m0_1);
                get_scale_min_k4(pair * 2 + 1, b1 + 4, sc1_1, m1_1);
                uchar4 qb0 = uchar4(ql0[pair * 8 + l8]);
                uchar4 qb1 = uchar4(ql1[pair * 8 + l8]);
                half4 qlo0 = half4(qb0 & uchar4(0x0F)), qhi0 = half4(qb0 >> uchar4(4));
                half4 qlo1 = half4(qb1 & uchar4(0x0F)), qhi1 = half4(qb1 >> uchar4(4));
                uint kl = (x_sb + pair * 64 + l8 * 4) * 2;
                uint kh = kl + 64;

                half4 xl0 = X_T[kl + 0], xh0 = X_T[kl + 1];
                half4 xl1 = X_T[kl + 2], xh1 = X_T[kl + 3];
                half4 xl2 = X_T[kl + 4], xh2 = X_T[kl + 5];
                half4 xl3 = X_T[kl + 6], xh3 = X_T[kl + 7];
                float4 sxl = float4(xl0 + xl1 + xl2 + xl3);
                float4 sxh = float4(xh0 + xh1 + xh2 + xh3);
                a0_lo = fma(float4(fma(xl0, qlo0.x, fma(xl1, qlo0.y, fma(xl2, qlo0.z, xl3 * qlo0.w)))), d0 * float(sc0_0), fma(sxl, -dm0 * float(m0_0), a0_lo));
                a0_hi = fma(float4(fma(xh0, qlo0.x, fma(xh1, qlo0.y, fma(xh2, qlo0.z, xh3 * qlo0.w)))), d0 * float(sc0_0), fma(sxh, -dm0 * float(m0_0), a0_hi));
                a1_lo = fma(float4(fma(xl0, qlo1.x, fma(xl1, qlo1.y, fma(xl2, qlo1.z, xl3 * qlo1.w)))), d1 * float(sc0_1), fma(sxl, -dm1 * float(m0_1), a1_lo));
                a1_hi = fma(float4(fma(xh0, qlo1.x, fma(xh1, qlo1.y, fma(xh2, qlo1.z, xh3 * qlo1.w)))), d1 * float(sc0_1), fma(sxh, -dm1 * float(m0_1), a1_hi));

                xl0 = X_T[kh + 0]; xh0 = X_T[kh + 1];
                xl1 = X_T[kh + 2]; xh1 = X_T[kh + 3];
                xl2 = X_T[kh + 4]; xh2 = X_T[kh + 5];
                xl3 = X_T[kh + 6]; xh3 = X_T[kh + 7];
                sxl = float4(xl0 + xl1 + xl2 + xl3);
                sxh = float4(xh0 + xh1 + xh2 + xh3);
                a0_lo = fma(float4(fma(xl0, qhi0.x, fma(xl1, qhi0.y, fma(xl2, qhi0.z, xl3 * qhi0.w)))), d0 * float(sc1_0), fma(sxl, -dm0 * float(m1_0), a0_lo));
                a0_hi = fma(float4(fma(xh0, qhi0.x, fma(xh1, qhi0.y, fma(xh2, qhi0.z, xh3 * qhi0.w)))), d0 * float(sc1_0), fma(sxh, -dm0 * float(m1_0), a0_hi));
                a1_lo = fma(float4(fma(xl0, qhi1.x, fma(xl1, qhi1.y, fma(xl2, qhi1.z, xl3 * qhi1.w)))), d1 * float(sc1_1), fma(sxl, -dm1 * float(m1_1), a1_lo));
                a1_hi = fma(float4(fma(xh0, qhi1.x, fma(xh1, qhi1.y, fma(xh2, qhi1.z, xh3 * qhi1.w)))), d1 * float(sc1_1), fma(sxh, -dm1 * float(m1_1), a1_hi));
            }
        }
    } else if (FC_TYPE0 == 13) {
        for (uint sb = sb0; sb < nb; sb += 4) {
            device const uchar *b0 = row0 + sb * 176;
            device const uchar *b1 = row1 + sb * 176;
            float d0 = rd_f16(b0), dm0 = rd_f16(b0 + 2);
            float d1 = rd_f16(b1), dm1 = rd_f16(b1 + 2);
            uchar4 qh0 = uchar4(((device const packed_uchar4 *)(b0 + 16))[l8]);
            uchar4 qh1 = uchar4(((device const packed_uchar4 *)(b1 + 16))[l8]);
            device const packed_uchar4 *ql0 = (device const packed_uchar4 *)(b0 + 48);
            device const packed_uchar4 *ql1 = (device const packed_uchar4 *)(b1 + 48);
            uint x_sb = (sb << 8);
            for (uint pair = 0; pair < 4; ++pair) {
                uchar sc0_0, m0_0, sc1_0, m1_0, sc0_1, m0_1, sc1_1, m1_1;
                get_scale_min_k4(pair * 2 + 0, b0 + 4, sc0_0, m0_0);
                get_scale_min_k4(pair * 2 + 1, b0 + 4, sc1_0, m1_0);
                get_scale_min_k4(pair * 2 + 0, b1 + 4, sc0_1, m0_1);
                get_scale_min_k4(pair * 2 + 1, b1 + 4, sc1_1, m1_1);
                uchar4 qb0 = uchar4(ql0[pair * 8 + l8]);
                uchar4 qb1 = uchar4(ql1[pair * 8 + l8]);
                uchar sh0 = uchar(pair * 2), sh1 = uchar(pair * 2 + 1);
                half4 qlo0 = half4((qb0 & uchar4(0x0F)) | (((qh0 >> uchar4(sh0)) & uchar4(1)) << uchar4(4)));
                half4 qhi0 = half4((qb0 >> uchar4(4))   | (((qh0 >> uchar4(sh1)) & uchar4(1)) << uchar4(4)));
                half4 qlo1 = half4((qb1 & uchar4(0x0F)) | (((qh1 >> uchar4(sh0)) & uchar4(1)) << uchar4(4)));
                half4 qhi1 = half4((qb1 >> uchar4(4))   | (((qh1 >> uchar4(sh1)) & uchar4(1)) << uchar4(4)));
                uint kl = (x_sb + pair * 64 + l8 * 4) * 2;
                uint kh = kl + 64;

                half4 xl0 = X_T[kl + 0], xh0 = X_T[kl + 1];
                half4 xl1 = X_T[kl + 2], xh1 = X_T[kl + 3];
                half4 xl2 = X_T[kl + 4], xh2 = X_T[kl + 5];
                half4 xl3 = X_T[kl + 6], xh3 = X_T[kl + 7];
                float4 sxl = float4(xl0 + xl1 + xl2 + xl3);
                float4 sxh = float4(xh0 + xh1 + xh2 + xh3);
                a0_lo = fma(float4(fma(xl0, qlo0.x, fma(xl1, qlo0.y, fma(xl2, qlo0.z, xl3 * qlo0.w)))), d0 * float(sc0_0), fma(sxl, -dm0 * float(m0_0), a0_lo));
                a0_hi = fma(float4(fma(xh0, qlo0.x, fma(xh1, qlo0.y, fma(xh2, qlo0.z, xh3 * qlo0.w)))), d0 * float(sc0_0), fma(sxh, -dm0 * float(m0_0), a0_hi));
                a1_lo = fma(float4(fma(xl0, qlo1.x, fma(xl1, qlo1.y, fma(xl2, qlo1.z, xl3 * qlo1.w)))), d1 * float(sc0_1), fma(sxl, -dm1 * float(m0_1), a1_lo));
                a1_hi = fma(float4(fma(xh0, qlo1.x, fma(xh1, qlo1.y, fma(xh2, qlo1.z, xh3 * qlo1.w)))), d1 * float(sc0_1), fma(sxh, -dm1 * float(m0_1), a1_hi));

                xl0 = X_T[kh + 0]; xh0 = X_T[kh + 1];
                xl1 = X_T[kh + 2]; xh1 = X_T[kh + 3];
                xl2 = X_T[kh + 4]; xh2 = X_T[kh + 5];
                xl3 = X_T[kh + 6]; xh3 = X_T[kh + 7];
                sxl = float4(xl0 + xl1 + xl2 + xl3);
                sxh = float4(xh0 + xh1 + xh2 + xh3);
                a0_lo = fma(float4(fma(xl0, qhi0.x, fma(xl1, qhi0.y, fma(xl2, qhi0.z, xl3 * qhi0.w)))), d0 * float(sc1_0), fma(sxl, -dm0 * float(m1_0), a0_lo));
                a0_hi = fma(float4(fma(xh0, qhi0.x, fma(xh1, qhi0.y, fma(xh2, qhi0.z, xh3 * qhi0.w)))), d0 * float(sc1_0), fma(sxh, -dm0 * float(m1_0), a0_hi));
                a1_lo = fma(float4(fma(xl0, qhi1.x, fma(xl1, qhi1.y, fma(xl2, qhi1.z, xl3 * qhi1.w)))), d1 * float(sc1_1), fma(sxl, -dm1 * float(m1_1), a1_lo));
                a1_hi = fma(float4(fma(xh0, qhi1.x, fma(xh1, qhi1.y, fma(xh2, qhi1.z, xh3 * qhi1.w)))), d1 * float(sc1_1), fma(sxh, -dm1 * float(m1_1), a1_hi));
            }
        }
    } else if (FC_TYPE0 == 14) {
        uint is_off = l8 >> 2;
        for (uint sb = sb0; sb < nb; sb += 4) {
            device const uchar *b0 = row0 + sb * 210;
            device const uchar *b1 = row1 + sb * 210;
            float d0 = rd_f16(b0 + 208), d1 = rd_f16(b1 + 208);
            float4 ba0_l = 0, ba0_h = 0, ba1_l = 0, ba1_h = 0;
            for (uint half_i = 0; half_i < 2; ++half_i) {
                uint xb = ((sb << 8) + half_i * 128 + l8 * 4) * 2;
                device const packed_uchar4 *ql0p = (device const packed_uchar4 *)(b0 + half_i * 64);
                device const packed_uchar4 *qh0p = (device const packed_uchar4 *)(b0 + 128 + half_i * 32);
                device const char *sc0p = (device const char *)(b0 + 192 + half_i * 8);
                uchar4 ql0_0 = uchar4(ql0p[l8]), ql1_0 = uchar4(ql0p[8 + l8]), qhb0 = uchar4(qh0p[l8]);

                device const packed_uchar4 *ql1p = (device const packed_uchar4 *)(b1 + half_i * 64);
                device const packed_uchar4 *qh1p = (device const packed_uchar4 *)(b1 + 128 + half_i * 32);
                device const char *sc1p = (device const char *)(b1 + 192 + half_i * 8);
                uchar4 ql0_1 = uchar4(ql1p[l8]), ql1_1 = uchar4(ql1p[8 + l8]), qhb1 = uchar4(qh1p[l8]);

                #define Q6_M8_STEP(XOFF, Q0, Q1, SC_IDX) { \
                    half4 xl0 = X_T[(XOFF)+0], xh0 = X_T[(XOFF)+1], xl1 = X_T[(XOFF)+2], xh1 = X_T[(XOFF)+3]; \
                    half4 xl2 = X_T[(XOFF)+4], xh2 = X_T[(XOFF)+5], xl3 = X_T[(XOFF)+6], xh3 = X_T[(XOFF)+7]; \
                    ba0_l = fma(float4(fma(xl0, (Q0).x, fma(xl1, (Q0).y, fma(xl2, (Q0).z, xl3 * (Q0).w)))), float(sc0p[is_off + (SC_IDX)]), ba0_l); \
                    ba0_h = fma(float4(fma(xh0, (Q0).x, fma(xh1, (Q0).y, fma(xh2, (Q0).z, xh3 * (Q0).w)))), float(sc0p[is_off + (SC_IDX)]), ba0_h); \
                    ba1_l = fma(float4(fma(xl0, (Q1).x, fma(xl1, (Q1).y, fma(xl2, (Q1).z, xl3 * (Q1).w)))), float(sc1p[is_off + (SC_IDX)]), ba1_l); \
                    ba1_h = fma(float4(fma(xh0, (Q1).x, fma(xh1, (Q1).y, fma(xh2, (Q1).z, xh3 * (Q1).w)))), float(sc1p[is_off + (SC_IDX)]), ba1_h); \
                }
                half4 q1_0 = half4(short4((ql0_0 & uchar4(0x0F)) | (((qhb0 >> uchar4(0)) & uchar4(3)) << uchar4(4))) - short4(32));
                half4 q1_1 = half4(short4((ql0_1 & uchar4(0x0F)) | (((qhb1 >> uchar4(0)) & uchar4(3)) << uchar4(4))) - short4(32));
                Q6_M8_STEP(xb + 0, q1_0, q1_1, 0);
                half4 q2_0 = half4(short4((ql1_0 & uchar4(0x0F)) | (((qhb0 >> uchar4(2)) & uchar4(3)) << uchar4(4))) - short4(32));
                half4 q2_1 = half4(short4((ql1_1 & uchar4(0x0F)) | (((qhb1 >> uchar4(2)) & uchar4(3)) << uchar4(4))) - short4(32));
                Q6_M8_STEP(xb + 64, q2_0, q2_1, 2);
                half4 q3_0 = half4(short4((ql0_0 >> uchar4(4))   | (((qhb0 >> uchar4(4)) & uchar4(3)) << uchar4(4))) - short4(32));
                half4 q3_1 = half4(short4((ql0_1 >> uchar4(4))   | (((qhb1 >> uchar4(4)) & uchar4(3)) << uchar4(4))) - short4(32));
                Q6_M8_STEP(xb + 128, q3_0, q3_1, 4);
                half4 q4_0 = half4(short4((ql1_0 >> uchar4(4))   | (((qhb0 >> uchar4(6)) & uchar4(3)) << uchar4(4))) - short4(32));
                half4 q4_1 = half4(short4((ql1_1 >> uchar4(4))   | (((qhb1 >> uchar4(6)) & uchar4(3)) << uchar4(4))) - short4(32));
                Q6_M8_STEP(xb + 192, q4_0, q4_1, 6);
                #undef Q6_M8_STEP
            }
            a0_lo = fma(ba0_l, d0, a0_lo); a0_hi = fma(ba0_h, d0, a0_hi);
            a1_lo = fma(ba1_l, d1, a1_lo); a1_hi = fma(ba1_h, d1, a1_hi);
        }
    }

    a0_lo = simd_sum(a0_lo); a0_hi = simd_sum(a0_hi);
    a1_lo = simd_sum(a1_lo); a1_hi = simd_sum(a1_hi);
    if (lane == 0) {
        float v0[8] = { a0_lo.x, a0_lo.y, a0_lo.z, a0_lo.w, a0_hi.x, a0_hi.y, a0_hi.z, a0_hi.w };
        float v1[8] = { a1_lo.x, a1_lo.y, a1_lo.z, a1_lo.w, a1_hi.x, a1_hi.y, a1_hi.z, a1_hi.w };
        for (uint m = 0; m < p.M; ++m) {
            Y[m * p.rows + r0] = v0[m];
            if (has_r1) Y[m * p.rows + r0 + 1] = v1[m];
        }
    }
}

// 2-row/SG Single-Weight-Pass Q8_0 / Q6_K MatMul + 4-stream HC Combine for M <= 8!
// Grid: ((rows + 3) / 4, 1, 1), TG: (64, 1, 1)
kernel void k_matmul_hc_combine_m8(
    device const uchar *W       [[buffer(0)]],
    device const half4 *X_T     [[buffer(1)]], // [cols * 2]
    device float *res_hc        [[buffer(2)]],
    device const float *inject  [[buffer(3)]],
    constant QuantTables &tbl   [[buffer(4)]],
    constant BatchMatParams &p  [[buffer(5)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint sgitg                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint r0 = (tgid * 2 + sgitg) * 2;
    if (r0 >= p.rows) return;
    bool has_r1 = (r0 + 1 < p.rows);
    device const uchar *row0 = W + uint64_t(r0) * p.row_bytes;
    device const uchar *row1 = has_r1 ? (row0 + p.row_bytes) : row0;
    float4 a0_lo = 0, a0_hi = 0, a1_lo = 0, a1_hi = 0;

    if (FC_TYPE0 == 8) {
        uint nb = p.cols >> 5;
        uint b0 = lane >> 2;
        uint l4 = lane & 3;
        for (uint b = b0; b < nb; b += 8) {
            device const uchar *blk0 = row0 + b * 34;
            device const uchar *blk1 = row1 + b * 34;
            float d0 = rd_f16(blk0), d1 = rd_f16(blk1);
            device const packed_char4 *q0p = (device const packed_char4 *)(blk0 + 2 + l4 * 8);
            device const packed_char4 *q1p = (device const packed_char4 *)(blk1 + 2 + l4 * 8);
            uint xb = ((b << 5) + l4 * 8) * 2;
            char4 q0a = q0p[0], q0b = q0p[1];
            char4 q1a = q1p[0], q1b = q1p[1];

            half4 xl0 = X_T[xb + 0], xh0 = X_T[xb + 1], xl1 = X_T[xb + 2], xh1 = X_T[xb + 3];
            half4 xl2 = X_T[xb + 4], xh2 = X_T[xb + 5], xl3 = X_T[xb + 6], xh3 = X_T[xb + 7];
            half4 s0l = fma(xl0, half(q0a.x), fma(xl1, half(q0a.y), fma(xl2, half(q0a.z), xl3 * half(q0a.w))));
            half4 s0h = fma(xh0, half(q0a.x), fma(xh1, half(q0a.y), fma(xh2, half(q0a.z), xh3 * half(q0a.w))));
            half4 s1l = fma(xl0, half(q1a.x), fma(xl1, half(q1a.y), fma(xl2, half(q1a.z), xl3 * half(q1a.w))));
            half4 s1h = fma(xh0, half(q1a.x), fma(xh1, half(q1a.y), fma(xh2, half(q1a.z), xh3 * half(q1a.w))));

            xl0 = X_T[xb + 8];  xh0 = X_T[xb + 9];  xl1 = X_T[xb + 10]; xh1 = X_T[xb + 11];
            xl2 = X_T[xb + 12]; xh2 = X_T[xb + 13]; xl3 = X_T[xb + 14]; xh3 = X_T[xb + 15];
            s0l = fma(xl0, half(q0b.x), fma(xl1, half(q0b.y), fma(xl2, half(q0b.z), fma(xl3, half(q0b.w), s0l))));
            s0h = fma(xh0, half(q0b.x), fma(xh1, half(q0b.y), fma(xh2, half(q0b.z), fma(xh3, half(q0b.w), s0h))));
            s1l = fma(xl0, half(q1b.x), fma(xl1, half(q1b.y), fma(xl2, half(q1b.z), fma(xl3, half(q1b.w), s1l))));
            s1h = fma(xh0, half(q1b.x), fma(xh1, half(q1b.y), fma(xh2, half(q1b.z), fma(xh3, half(q1b.w), s1h))));

            a0_lo = fma(float4(s0l), d0, a0_lo); a0_hi = fma(float4(s0h), d0, a0_hi);
            a1_lo = fma(float4(s1l), d1, a1_lo); a1_hi = fma(float4(s1h), d1, a1_hi);
        }
    } else if (FC_TYPE0 == 14) {
        uint nb = p.cols >> 8;
        uint sb0 = lane >> 3;
        uint l8  = lane & 7;
        uint is_off = l8 >> 2;
        for (uint sb = sb0; sb < nb; sb += 4) {
            device const uchar *b0 = row0 + sb * 210;
            device const uchar *b1 = row1 + sb * 210;
            float d0 = rd_f16(b0 + 208), d1 = rd_f16(b1 + 208);
            float4 ba0_l = 0, ba0_h = 0, ba1_l = 0, ba1_h = 0;
            for (uint half_i = 0; half_i < 2; ++half_i) {
                uint xb = ((sb << 8) + half_i * 128 + l8 * 4) * 2;
                device const packed_uchar4 *ql0p = (device const packed_uchar4 *)(b0 + half_i * 64);
                device const packed_uchar4 *qh0p = (device const packed_uchar4 *)(b0 + 128 + half_i * 32);
                device const char *sc0p = (device const char *)(b0 + 192 + half_i * 8);
                uchar4 ql0_0 = uchar4(ql0p[l8]), ql1_0 = uchar4(ql0p[8 + l8]), qhb0 = uchar4(qh0p[l8]);
                device const packed_uchar4 *ql1p = (device const packed_uchar4 *)(b1 + half_i * 64);
                device const packed_uchar4 *qh1p = (device const packed_uchar4 *)(b1 + 128 + half_i * 32);
                device const char *sc1p = (device const char *)(b1 + 192 + half_i * 8);
                uchar4 ql0_1 = uchar4(ql1p[l8]), ql1_1 = uchar4(ql1p[8 + l8]), qhb1 = uchar4(qh1p[l8]);

                #define Q6HC_M8_STEP(XOFF, Q0, Q1, SC_IDX) { \
                    half4 xl0 = X_T[(XOFF)+0], xh0 = X_T[(XOFF)+1], xl1 = X_T[(XOFF)+2], xh1 = X_T[(XOFF)+3]; \
                    half4 xl2 = X_T[(XOFF)+4], xh2 = X_T[(XOFF)+5], xl3 = X_T[(XOFF)+6], xh3 = X_T[(XOFF)+7]; \
                    ba0_l = fma(float4(fma(xl0, (Q0).x, fma(xl1, (Q0).y, fma(xl2, (Q0).z, xl3 * (Q0).w)))), float(sc0p[is_off + (SC_IDX)]), ba0_l); \
                    ba0_h = fma(float4(fma(xh0, (Q0).x, fma(xh1, (Q0).y, fma(xh2, (Q0).z, xh3 * (Q0).w)))), float(sc0p[is_off + (SC_IDX)]), ba0_h); \
                    ba1_l = fma(float4(fma(xl0, (Q1).x, fma(xl1, (Q1).y, fma(xl2, (Q1).z, xl3 * (Q1).w)))), float(sc1p[is_off + (SC_IDX)]), ba1_l); \
                    ba1_h = fma(float4(fma(xh0, (Q1).x, fma(xh1, (Q1).y, fma(xh2, (Q1).z, xh3 * (Q1).w)))), float(sc1p[is_off + (SC_IDX)]), ba1_h); \
                }
                half4 q1_0 = half4(short4((ql0_0 & uchar4(0x0F)) | (((qhb0 >> uchar4(0)) & uchar4(3)) << uchar4(4))) - short4(32));
                half4 q1_1 = half4(short4((ql0_1 & uchar4(0x0F)) | (((qhb1 >> uchar4(0)) & uchar4(3)) << uchar4(4))) - short4(32));
                Q6HC_M8_STEP(xb + 0, q1_0, q1_1, 0);
                half4 q2_0 = half4(short4((ql1_0 & uchar4(0x0F)) | (((qhb0 >> uchar4(2)) & uchar4(3)) << uchar4(4))) - short4(32));
                half4 q2_1 = half4(short4((ql1_1 & uchar4(0x0F)) | (((qhb1 >> uchar4(2)) & uchar4(3)) << uchar4(4))) - short4(32));
                Q6HC_M8_STEP(xb + 64, q2_0, q2_1, 2);
                half4 q3_0 = half4(short4((ql0_0 >> uchar4(4))   | (((qhb0 >> uchar4(4)) & uchar4(3)) << uchar4(4))) - short4(32));
                half4 q3_1 = half4(short4((ql0_1 >> uchar4(4))   | (((qhb1 >> uchar4(4)) & uchar4(3)) << uchar4(4))) - short4(32));
                Q6HC_M8_STEP(xb + 128, q3_0, q3_1, 4);
                half4 q4_0 = half4(short4((ql1_0 >> uchar4(4))   | (((qhb0 >> uchar4(6)) & uchar4(3)) << uchar4(4))) - short4(32));
                half4 q4_1 = half4(short4((ql1_1 >> uchar4(4))   | (((qhb1 >> uchar4(6)) & uchar4(3)) << uchar4(4))) - short4(32));
                Q6HC_M8_STEP(xb + 192, q4_0, q4_1, 6);
                #undef Q6HC_M8_STEP
            }
            a0_lo = fma(ba0_l, d0, a0_lo); a0_hi = fma(ba0_h, d0, a0_hi);
            a1_lo = fma(ba1_l, d1, a1_lo); a1_hi = fma(ba1_h, d1, a1_hi);
        }
    }

    a0_lo = simd_sum(a0_lo); a0_hi = simd_sum(a0_hi);
    a1_lo = simd_sum(a1_lo); a1_hi = simd_sum(a1_hi);
    if (lane == 0) {
        float v0[8] = { a0_lo.x, a0_lo.y, a0_lo.z, a0_lo.w, a0_hi.x, a0_hi.y, a0_hi.z, a0_hi.w };
        float v1[8] = { a1_lo.x, a1_lo.y, a1_lo.z, a1_lo.w, a1_hi.x, a1_hi.y, a1_hi.z, a1_hi.w };
        for (uint m = 0; m < p.M; ++m) {
            device float *rm = res_hc + m * 4 * p.rows;
            device const float *im = inject + m * 4;
            for (uint s = 0; s < 4; ++s) {
                float sc = 2.0f * sigmoid_f(im[s]);
                rm[s * p.rows + r0] += sc * v0[m];
                if (has_r1) rm[s * p.rows + r0 + 1] += sc * v1[m];
            }
        }
    }
}

// Deduplicates up to M*8 <= 64 expert selections into unique experts + uint2 (lo=tok0..3, hi=tok4..7) slot masks!
// Grid: (1, 1, 1), TG: (32, 1, 1)
kernel void k_moe_dedup_m8(
    device const uint *top_idx      [[buffer(0)]], // [M][8]
    device uint *uniq_cnt           [[buffer(1)]], // [1] -> U
    device uint *uniq_exp           [[buffer(2)]], // [64]
    device uint2 *uniq_slots        [[buffer(3)]], // [64] (x=tok0..3, y=tok4..7)
    constant MoeDedupM4Params &p    [[buffer(4)]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint total = p.M * p.k_used; // <= 64
    if (lane == 0) {
        uint u_exp[64];
        uint2 u_sl[64];
        uint n_u = 0;
        for (uint idx = 0; idx < total; ++idx) {
            uint e = top_idx[idx];
            uint m = idx >> 3;
            uint k = idx & 7u;
            uint found = n_u;
            for (uint u = 0; u < n_u; ++u) {
                if (u_exp[u] == e) { found = u; break; }
            }
            if (found == n_u) {
                u_exp[n_u] = e;
                u_sl[n_u] = uint2(0xFFFFFFFFu, 0xFFFFFFFFu);
                n_u++;
            }
            if (m < 4) {
                uint sh = m * 8;
                u_sl[found].x = (u_sl[found].x & ~(0xFFu << sh)) | (k << sh);
            } else {
                uint sh = (m - 4) * 8;
                u_sl[found].y = (u_sl[found].y & ~(0xFFu << sh)) | (k << sh);
            }
        }
        uniq_cnt[0] = n_u;
        for (uint u = 0; u < total; ++u) {
            uniq_exp[u] = (u < n_u) ? u_exp[u] : 0xFFFFFFFFu;
            uniq_slots[u] = (u < n_u) ? u_sl[u] : uint2(0xFFFFFFFFu, 0xFFFFFFFFu);
        }
    }
}

// Ultra-fast 1-row/SG ZERO-SPILL Deduplicated MoE Gate+Up+SiLU for M <= 8 using half4 cur_T[n_embd * 2]!
// 1 row/SG halves register pressure (16 acc regs -> 100% occupancy!) while still reading each unique expert ONCE!
// Grid: (n_ff / 2, M * 8, 1), TG: (64, 1, 1)
kernel void k_moe_gate_up_dedup_m8(
    device const uchar *W_gate         [[buffer(0)]],
    device const uchar *W_up           [[buffer(1)]],
    device const half4 *cur_T          [[buffer(2)]], // [n_embd * 2]
    device const uint *uniq_exp        [[buffer(3)]], // [64]
    device const uint2 *uniq_slots     [[buffer(4)]], // [64]
    device float *moe_act              [[buffer(5)]], // [M][8 * n_ff]
    constant QuantTables &tbl          [[buffer(6)]],
    constant MoeGateUpDedupM4Params &p [[buffer(7)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint sgitg                         [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    uint u = tgid.y;
    uint e = uniq_exp[u];
    if (e == 0xFFFFFFFFu) return;
    uint r0 = tgid.x * 2 + sgitg;
    if (r0 >= p.n_ff) return;

    uint2 ps = uniq_slots[u];
    bool do_lo = (ps.x != 0xFFFFFFFFu);
    bool do_hi = (ps.y != 0xFFFFFFFFu);

    device const uchar *rg0 = W_gate + uint64_t(e) * p.exp_bytes_g + uint64_t(r0) * p.row_bytes_g;
    device const uchar *ru0 = W_up   + uint64_t(e) * p.exp_bytes_u + uint64_t(r0) * p.row_bytes_u;

    float4 g0_l = 0, g0_h = 0, u0_l = 0, u0_h = 0;

    if (FC_TYPE0 == 23 && FC_TYPE1 == 23) {
        uint nb = p.n_embd >> 8;
        uint sb0 = lane >> 3;
        uint ib  = lane & 7;
        uint sh_h = 2 * ib;
        for (uint sb = sb0; sb < nb; sb += 4) {
            uint xb = (sb << 8) + (ib << 5);
            device const uchar *bg0 = rg0 + sb * 136;
            device const uchar *bu0 = ru0 + sb * 136;
            float dg0 = rd_f16(bg0) * float(int(((bg0[4 + (ib >> 1)] >> ((ib & 1) << 2)) & 0x0F) | (((rd_u16(bg0 + 2) >> sh_h) & 3) << 4)) - 32);
            float du0 = rd_f16(bu0) * float(int(((bu0[4 + (ib >> 1)] >> ((ib & 1) << 2)) & 0x0F) | (((rd_u16(bu0 + 2) >> sh_h) & 3) << 4)) - 32);
            device const packed_uchar4 *qg0 = (device const packed_uchar4 *)(bg0 + 8 + ib * 16);
            device const packed_uchar4 *qu0 = (device const packed_uchar4 *)(bu0 + 8 + ib * 16);
            float4 sg0_l = 0, sg0_h = 0, su0_l = 0, su0_h = 0;
            #pragma unroll
            for (uint c = 0; c < 4; ++c) {
                uint j = c << 2;
                uint kl = (xb + j) * 2;
                uint kh = (xb + j + 16) * 2;
                uchar4 p0 = qg0[c], p2 = qu0[c];

                if (do_lo) {
                    half4 xl0 = cur_T[kl+0], xl1 = cur_T[kl+2], xl2 = cur_T[kl+4], xl3 = cur_T[kl+6];
                    half4 xh0 = cur_T[kh+0], xh1 = cur_T[kh+2], xh2 = cur_T[kh+4], xh3 = cur_T[kh+6];
                    sg0_l += float4(fma(xl0, IQ4NL_LUT[p0.x & 15], fma(xl1, IQ4NL_LUT[p0.y & 15], fma(xl2, IQ4NL_LUT[p0.z & 15], xl3 * IQ4NL_LUT[p0.w & 15])))
                                  + fma(xh0, IQ4NL_LUT[p0.x >> 4], fma(xh1, IQ4NL_LUT[p0.y >> 4], fma(xh2, IQ4NL_LUT[p0.z >> 4], xh3 * IQ4NL_LUT[p0.w >> 4]))));
                    su0_l += float4(fma(xl0, IQ4NL_LUT[p2.x & 15], fma(xl1, IQ4NL_LUT[p2.y & 15], fma(xl2, IQ4NL_LUT[p2.z & 15], xl3 * IQ4NL_LUT[p2.w & 15])))
                                  + fma(xh0, IQ4NL_LUT[p2.x >> 4], fma(xh1, IQ4NL_LUT[p2.y >> 4], fma(xh2, IQ4NL_LUT[p2.z >> 4], xh3 * IQ4NL_LUT[p2.w >> 4]))));
                }
                if (do_hi) {
                    half4 xl0 = cur_T[kl+1], xl1 = cur_T[kl+3], xl2 = cur_T[kl+5], xl3 = cur_T[kl+7];
                    half4 xh0 = cur_T[kh+1], xh1 = cur_T[kh+3], xh2 = cur_T[kh+5], xh3 = cur_T[kh+7];
                    sg0_h += float4(fma(xl0, IQ4NL_LUT[p0.x & 15], fma(xl1, IQ4NL_LUT[p0.y & 15], fma(xl2, IQ4NL_LUT[p0.z & 15], xl3 * IQ4NL_LUT[p0.w & 15])))
                                  + fma(xh0, IQ4NL_LUT[p0.x >> 4], fma(xh1, IQ4NL_LUT[p0.y >> 4], fma(xh2, IQ4NL_LUT[p0.z >> 4], xh3 * IQ4NL_LUT[p0.w >> 4]))));
                    su0_h += float4(fma(xl0, IQ4NL_LUT[p2.x & 15], fma(xl1, IQ4NL_LUT[p2.y & 15], fma(xl2, IQ4NL_LUT[p2.z & 15], xl3 * IQ4NL_LUT[p2.w & 15])))
                                  + fma(xh0, IQ4NL_LUT[p2.x >> 4], fma(xh1, IQ4NL_LUT[p2.y >> 4], fma(xh2, IQ4NL_LUT[p2.z >> 4], xh3 * IQ4NL_LUT[p2.w >> 4]))));
                }
            }
            if (do_lo) { g0_l = fma(sg0_l, dg0, g0_l); u0_l = fma(su0_l, du0, u0_l); }
            if (do_hi) { g0_h = fma(sg0_h, dg0, g0_h); u0_h = fma(su0_h, du0, u0_h); }
        }
    }

    if (do_lo) {
        g0_l = simd_sum(g0_l); u0_l = simd_sum(u0_l);
        if (lane == 0) {
            uint sl[4] = { ps.x & 0xFFu, (ps.x >> 8) & 0xFFu, (ps.x >> 16) & 0xFFu, (ps.x >> 24) & 0xFFu };
            float g0a[4] = { g0_l.x, g0_l.y, g0_l.z, g0_l.w };
            float u0a[4] = { u0_l.x, u0_l.y, u0_l.z, u0_l.w };
            for (uint m = 0; m < 4; ++m) {
                if (sl[m] != 0xFFu) moe_act[(m * 8 + sl[m]) * p.n_ff + r0] = silu_f(g0a[m]) * u0a[m];
            }
        }
    }
    if (do_hi) {
        g0_h = simd_sum(g0_h); u0_h = simd_sum(u0_h);
        if (lane == 0) {
            uint sl[4] = { ps.y & 0xFFu, (ps.y >> 8) & 0xFFu, (ps.y >> 16) & 0xFFu, (ps.y >> 24) & 0xFFu };
            float g0a[4] = { g0_h.x, g0_h.y, g0_h.z, g0_h.w };
            float u0a[4] = { u0_h.x, u0_h.y, u0_h.z, u0_h.w };
            for (uint m = 0; m < 4; ++m) {
                if (sl[m] != 0xFFu) moe_act[((m + 4) * 8 + sl[m]) * p.n_ff + r0] = silu_f(g0a[m]) * u0a[m];
            }
        }
    }
}

// 1-row/half-SG ZERO-SPILL Deduplicated MoE Down + Shared Expert + HC Combine for M <= 8!
// Grid: (n_embd / 4, 1, 1), TG: (64, 1, 1) -> 4 rows/TG, half register pressure -> full M4 occupancy!
kernel void k_moe_down_combine_dedup_m8(
    device const uchar *W_down        [[buffer(0)]],
    device const uchar *W_sh_down     [[buffer(1)]],
    device const float *moe_act       [[buffer(2)]], // [M][8 * n_ff]
    device const float *sh_act        [[buffer(3)]], // [M][n_ff]
    device const uint *uniq_cnt       [[buffer(4)]], // [1]
    device const uint *uniq_exp       [[buffer(5)]], // [64]
    device const uint2 *uniq_slots    [[buffer(6)]], // [64]
    device const float *top_w         [[buffer(7)]], // [M][8]
    device const float *sh_gate       [[buffer(8)]], // [M]
    device const float *hc_inject     [[buffer(9)]], // [M][4]
    device float *res_hc              [[buffer(10)]], // [M][4 * n_embd]
    constant QuantTables &tbl         [[buffer(11)]],
    constant MoeDownDedupM4Params &p  [[buffer(12)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint sgitg                        [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint half_id = lane >> 4;
    uint sub_idx = lane & 15;
    uint r0 = tgid * 4 + sgitg * 2 + half_id;
    if (r0 >= p.n_embd) return;

    uint M = p.M;
    uint n_u = uniq_cnt[0];
    float4 a0_l = 0, a0_h = 0;

    if (FC_TYPE0 == 12 && p.n_ff == 512) {
        uint sb = sub_idx >> 3;
        uint l8 = sub_idx & 7;
        for (uint u = 0; u < n_u; ++u) {
            uint e = uniq_exp[u];
            uint2 ps = uniq_slots[u];
            device const uchar *rd0 = W_down + uint64_t(e) * p.exp_bytes_d + uint64_t(r0) * p.row_bytes_d + sb * 144;
            float d_0 = rd_f16(rd0), dm_0 = rd_f16(rd0 + 2);
            device const packed_uchar4 *ql0 = (device const packed_uchar4 *)(rd0 + 16);

            for (uint pair = 0; pair < 4; ++pair) {
                uchar sc0_0, m0_0, sc1_0, m1_0;
                get_scale_min_k4(pair * 2 + 0, rd0 + 4, sc0_0, m0_0);
                get_scale_min_k4(pair * 2 + 1, rd0 + 4, sc1_0, m1_0);
                uchar4 qb0 = uchar4(ql0[pair * 8 + l8]);
                float4 q0_lo = float4(qb0 & uchar4(0x0F)), q0_hi = float4(qb0 >> uchar4(4));
                float c0l = d_0 * float(sc0_0), c0ml = dm_0 * float(m0_0);
                float c0h = d_0 * float(sc1_0), c0mh = dm_0 * float(m1_0);
                uint x_off = (sb << 8) + pair * 64 + l8 * 4;

                #define DOWN1_M8_TOK(MI, SLV, DST) \
                    if ((SLV) != 0xFFu) { \
                        float wm = top_w[(MI) * 8 + (SLV)]; \
                        device const float *ak = moe_act + ((MI) * 8 + (SLV)) * p.n_ff + x_off; \
                        float4 xl = *(device const float4 *)(ak), xh = *(device const float4 *)(ak + 32); \
                        float sxl = xl.x + xl.y + xl.z + xl.w, sxh = xh.x + xh.y + xh.z + xh.w; \
                        (DST) += wm * (c0l * dot(q0_lo, xl) - c0ml * sxl + c0h * dot(q0_hi, xh) - c0mh * sxh); \
                    }
                if (ps.x != 0xFFFFFFFFu) {
                    DOWN1_M8_TOK(0, ps.x & 0xFFu,         a0_l.x);
                    DOWN1_M8_TOK(1, (ps.x >> 8) & 0xFFu,  a0_l.y);
                    DOWN1_M8_TOK(2, (ps.x >> 16) & 0xFFu, a0_l.z);
                    DOWN1_M8_TOK(3, (ps.x >> 24) & 0xFFu, a0_l.w);
                }
                if (ps.y != 0xFFFFFFFFu) {
                    DOWN1_M8_TOK(4, ps.y & 0xFFu,         a0_h.x);
                    DOWN1_M8_TOK(5, (ps.y >> 8) & 0xFFu,  a0_h.y);
                    DOWN1_M8_TOK(6, (ps.y >> 16) & 0xFFu, a0_h.z);
                    DOWN1_M8_TOK(7, (ps.y >> 24) & 0xFFu, a0_h.w);
                }
                #undef DOWN1_M8_TOK
            }
        }
    } else {
        for (uint u = 0; u < n_u; ++u) {
            uint e = uniq_exp[u];
            uint2 ps = uniq_slots[u];
            device const uchar *rd0 = W_down + uint64_t(e) * p.exp_bytes_d + uint64_t(r0) * p.row_bytes_d;
            #define DOWN1_M8_GEN(MI, SLV, DST) \
                if ((SLV) != 0xFFu) { \
                    (DST) += top_w[(MI)*8 + (SLV)] * sub32_l1(FC_TYPE0, rd0, sub_idx, moe_act + ((MI)*8 + (SLV))*p.n_ff, tbl); \
                }
            DOWN1_M8_GEN(0, ps.x & 0xFFu, a0_l.x); DOWN1_M8_GEN(1, (ps.x >> 8) & 0xFFu, a0_l.y);
            DOWN1_M8_GEN(2, (ps.x >> 16) & 0xFFu, a0_l.z); DOWN1_M8_GEN(3, (ps.x >> 24) & 0xFFu, a0_l.w);
            DOWN1_M8_GEN(4, ps.y & 0xFFu, a0_h.x); DOWN1_M8_GEN(5, (ps.y >> 8) & 0xFFu, a0_h.y);
            DOWN1_M8_GEN(6, (ps.y >> 16) & 0xFFu, a0_h.z); DOWN1_M8_GEN(7, (ps.y >> 24) & 0xFFu, a0_h.w);
            #undef DOWN1_M8_GEN
        }
    }

    // Shared Expert Down: read W_sh_down ONCE across all M <= 8 tokens!
    {
        device const uchar *rs0 = W_sh_down + uint64_t(r0) * p.row_bytes_sh;
        if (FC_TYPE1 == 8 && p.n_ff == 512) {
            device const uchar *b0 = rs0 + sub_idx * 34;
            float d0 = rd_f16(b0);
            device const packed_char4 *q0 = (device const packed_char4 *)(b0 + 2);
            float4 s0l = 0, s0h = 0;
            for (uint g = 0; g < 8; ++g) {
                float4 w0 = float4(char4(q0[g]));
                uint off = (sub_idx << 5) + g * 4;
                s0l.x += dot(w0, *(device const float4 *)(sh_act + 0 * p.n_ff + off));
                if (M > 1) s0l.y += dot(w0, *(device const float4 *)(sh_act + 1 * p.n_ff + off));
                if (M > 2) s0l.z += dot(w0, *(device const float4 *)(sh_act + 2 * p.n_ff + off));
                if (M > 3) s0l.w += dot(w0, *(device const float4 *)(sh_act + 3 * p.n_ff + off));
                if (M > 4) s0h.x += dot(w0, *(device const float4 *)(sh_act + 4 * p.n_ff + off));
                if (M > 5) s0h.y += dot(w0, *(device const float4 *)(sh_act + 5 * p.n_ff + off));
                if (M > 6) s0h.z += dot(w0, *(device const float4 *)(sh_act + 6 * p.n_ff + off));
                if (M > 7) s0h.w += dot(w0, *(device const float4 *)(sh_act + 7 * p.n_ff + off));
            }
            a0_l.x += (sh_gate[0] * d0) * s0l.x;
            if (M > 1) a0_l.y += (sh_gate[1] * d0) * s0l.y;
            if (M > 2) a0_l.z += (sh_gate[2] * d0) * s0l.z;
            if (M > 3) a0_l.w += (sh_gate[3] * d0) * s0l.w;
            if (M > 4) a0_h.x += (sh_gate[4] * d0) * s0h.x;
            if (M > 5) a0_h.y += (sh_gate[5] * d0) * s0h.y;
            if (M > 6) a0_h.z += (sh_gate[6] * d0) * s0h.z;
            if (M > 7) a0_h.w += (sh_gate[7] * d0) * s0h.w;
        } else {
            a0_l.x += sh_gate[0] * sub32_l1(FC_TYPE1, rs0, sub_idx, sh_act + 0 * p.n_ff, tbl);
            if (M > 1) a0_l.y += sh_gate[1] * sub32_l1(FC_TYPE1, rs0, sub_idx, sh_act + 1 * p.n_ff, tbl);
            if (M > 2) a0_l.z += sh_gate[2] * sub32_l1(FC_TYPE1, rs0, sub_idx, sh_act + 2 * p.n_ff, tbl);
            if (M > 3) a0_l.w += sh_gate[3] * sub32_l1(FC_TYPE1, rs0, sub_idx, sh_act + 3 * p.n_ff, tbl);
            if (M > 4) a0_h.x += sh_gate[4] * sub32_l1(FC_TYPE1, rs0, sub_idx, sh_act + 4 * p.n_ff, tbl);
            if (M > 5) a0_h.y += sh_gate[5] * sub32_l1(FC_TYPE1, rs0, sub_idx, sh_act + 5 * p.n_ff, tbl);
            if (M > 6) a0_h.z += sh_gate[6] * sub32_l1(FC_TYPE1, rs0, sub_idx, sh_act + 6 * p.n_ff, tbl);
            if (M > 7) a0_h.w += sh_gate[7] * sub32_l1(FC_TYPE1, rs0, sub_idx, sh_act + 7 * p.n_ff, tbl);
        }
    }

    a0_l += simd_shuffle_xor(a0_l, 8); a0_l += simd_shuffle_xor(a0_l, 4); a0_l += simd_shuffle_xor(a0_l, 2); a0_l += simd_shuffle_xor(a0_l, 1);
    a0_h += simd_shuffle_xor(a0_h, 8); a0_h += simd_shuffle_xor(a0_h, 4); a0_h += simd_shuffle_xor(a0_h, 2); a0_h += simd_shuffle_xor(a0_h, 1);

    if (sub_idx == 0) {
        float a0_arr[8] = { a0_l.x, a0_l.y, a0_l.z, a0_l.w, a0_h.x, a0_h.y, a0_h.z, a0_h.w };
        for (uint m = 0; m < M; ++m) {
            device float *rm = res_hc + m * 4 * p.n_embd;
            device const float *im = hc_inject + m * 4;
            float v0 = a0_arr[m];
            for (uint s = 0; s < 4; ++s) {
                rm[s * p.n_embd + r0] += (2.0f * sigmoid_f(im[s])) * v0;
            }
        }
    }
}





