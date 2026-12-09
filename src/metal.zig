const std = @import("std");
const Allocator = std.mem.Allocator;
const gguf = @import("gguf.zig");
const quant = @import("quant.zig");
const tables = @import("quant_tables.zig");
const qwen4 = @import("qwen4.zig");
const expert_cache = @import("expert_cache.zig");
const dflash2_mod = @import("dflash2.zig");
const tokenizer = @import("tokenizer.zig");

extern "c" fn madvise(addr: *anyopaque, len: usize, advice: c_int) c_int;
extern "c" fn sysctlbyname(name: [*:0]const u8, oldp: ?*anyopaque, oldlenp: *usize, newp: ?*anyopaque, newlen: usize) c_int;
const MADV_WILLNEED_MACOS: c_int = 3;
const MADV_DONTNEED_MACOS: c_int = 4;

fn getPhysicalRamBytes() usize {
    var mem: u64 = 0;
    var len: usize = @sizeOf(u64);
    if (sysctlbyname("hw.memsize", &mem, &len, null, 0) == 0 and mem > 0) {
        return @intCast(mem);
    }
    return 0;
}

/// Compute the maximum Shard-0 trunk weight size allowed for zero-copy full-resident mode.
/// Strictly respects `MTLDevice.recommendedMaxWorkingSetSize` (which is a hard ceiling on
/// macOS Paravirtual GPUs / VMs such as 10.67 GiB on 16 GiB VMs: exceeding it causes Metal
/// command buffer OOM). Reserves exact KV + QSA Indexer + scratch + safety headroom so:
/// - 16 GiB physical M4 Macs (~12.0 GiB working_set) run 10.33 GiB `UD-IQ2_XXS` full-resident;
/// - 16 GiB VMs (~10.67 GiB working_set) safely fall back to Streaming GPU LRU instead of OOMing.
fn computeSafeResidentLimit(working_set: usize, kv_idx_bytes: usize, prefill_cap: usize) usize {
    const scratch_est: usize = if (prefill_cap >= 1024) 380 * 1024 * 1024 else 220 * 1024 * 1024;
    const safety_margin: usize = 350 * 1024 * 1024;
    const overhead: usize = kv_idx_bytes + scratch_est + safety_margin;
    return if (working_set > overhead) working_set - overhead else 0;
}

const c = struct {
    pub const MtlCtx = opaque {};
    pub const MtlBuf = opaque {};
    pub const MtlPipe = opaque {};
    pub const MtlEnc = opaque {};

    pub extern fn mtl_init(msl_source: [*]const u8, msl_len: usize) ?*MtlCtx;
    pub extern fn mtl_deinit(ctx: *MtlCtx) void;
    pub extern fn mtl_device_name(ctx: *MtlCtx) [*:0]const u8;
    pub extern fn mtl_max_buffer_length(ctx: *MtlCtx) u64;
    pub extern fn mtl_recommended_working_set(ctx: *MtlCtx) u64;

    pub extern fn mtl_buf_alloc_shared(ctx: *MtlCtx, len: usize) ?*MtlBuf;
    pub extern fn mtl_buf_alloc_private(ctx: *MtlCtx, len: usize) ?*MtlBuf;
    pub extern fn mtl_buf_wrap_nocopy(ctx: *MtlCtx, page_aligned_ptr: *anyopaque, page_aligned_len: usize) ?*MtlBuf;
    pub extern fn mtl_buf_contents(buf: *MtlBuf) *anyopaque;
    pub extern fn mtl_buf_free(buf: *MtlBuf) void;

    pub extern fn mtl_pipe_create(ctx: *MtlCtx, fn_name: [*:0]const u8) ?*MtlPipe;
    pub extern fn mtl_pipe_create_spec(ctx: *MtlCtx, fn_name: [*:0]const u8, fc0: u32, fc1: u32) ?*MtlPipe;
    pub extern fn mtl_pipe_free(pipe: *MtlPipe) void;

    pub extern fn mtl_enc_begin(ctx: *MtlCtx) *MtlEnc;
    pub extern fn mtl_enc_set_pipe(enc: *MtlEnc, pipe: *MtlPipe) void;
    pub extern fn mtl_enc_set_buf(enc: *MtlEnc, buf: *MtlBuf, offset: u64, index: u32) void;
    pub extern fn mtl_enc_set_bytes(enc: *MtlEnc, data: *const anyopaque, len: usize, index: u32) void;
    pub extern fn mtl_enc_set_tg_mem(enc: *MtlEnc, len: usize, index: u32) void;
    pub extern fn mtl_enc_dispatch(enc: *MtlEnc, gx: u32, gy: u32, gz: u32, tx: u32, ty: u32, tz: u32) void;
    pub extern fn mtl_enc_run(
        enc: *MtlEnc,
        pipe: *MtlPipe,
        bufs: [*]const *MtlBuf,
        offsets: [*]const u64,
        n_bufs: u32,
        params: ?*const anyopaque,
        params_len: usize,
        gx: u32,
        gy: u32,
        gz: u32,
        tx: u32,
        ty: u32,
        tz: u32,
    ) void;
    pub extern fn mtl_enc_commit_async(enc: *MtlEnc) void;
    pub extern fn mtl_enc_commit_and_wait(enc: *MtlEnc) f64;
};

const MSL_SOURCE = @embedFile("qwen4.metal");
const PAGE_SIZE: usize = 16384;

const QuantTablesC = extern struct {
    iq2xxs_grid: [256]u64,
    iq2xs_grid: [512]u64,
    iq2s_grid: [1024]u64,
    iq3xxs_grid: [256]u32,
    ksigns_iq2xs: [128]u8,
    kvalues_iq4nl: [16]i8,
    iq1s_grid: [2048]u64,
    iq3s_grid: [512]u32,
};

const MatVecParams = extern struct { cols: u32, rows: u32, row_bytes: u32, ggml_type: u32 };
const HcNormParams = extern struct { n_embd: u32, eps: f32 };
const HcDownParams = extern struct { hc_dim: u32, hc_lr: u32, hc_mult: u32, row_bytes: u32, ggml_type: u32, has_inject: u32 };
const HcUpParams = extern struct { n_embd: u32, hc_lr: u32, hc_mult: u32, row_bytes: u32, ggml_type: u32 };
const PleParams = extern struct { n_embd: u32, hc_dim: u32, kern: u32, dil: u32, hist_len: u32, eps: f32 };
const GdnConvParams = extern struct { conv_dim: u32, kern: u32 };
const L2NormParams = extern struct { head_dim: u32, eps: f32 };
const GdnRecParams = extern struct { S: u32, H_k: u32, H_v: u32, key_dim: u32, eps: f32 };
const QsaPrepParams = extern struct { n_head: u32, n_head_kv: u32, head_dim: u32, rope_dim: u32, pos: u32, max_ctx: u32, eps: f32 };
const QsaAttnParams = extern struct { n_head: u32, n_head_kv: u32, head_dim: u32, seq_len: u32 };
const QsaSplitParams = extern struct { n_head: u32, n_head_kv: u32, head_dim: u32, seq_len: u32, n_splits: u32 };
const QsaFlashParams = extern struct { n_head: u32, n_head_kv: u32, head_dim: u32, base_pos: u32, M: u32 };
const QsaIdxStoreParams = extern struct { idx_dim: u32, kpool: u32, rope_dim: u32, base_pos: u32, M: u32, eps: f32 };
const QsaIdxPoolParams = extern struct { idx_dim: u32, kpool: u32, rope_dim: u32, first_blk: u32, eps: f32 };
const QsaIdxQPrepParams = extern struct { idx_heads: u32, idx_dim: u32, rope_dim: u32, base_pos: u32, eps: f32 };
const QsaIdxSelectParams = extern struct { idx_dim: u32, kpool: u32, base_pos: u32, M: u32, group_size: u32, max_sel_blks: u32 };
const QsaSparseFlashParams = extern struct { n_head: u32, n_head_kv: u32, head_dim: u32, base_pos: u32, M: u32, kpool: u32, max_sel_blks: u32 };
const QsaSparseSplitParams = extern struct { n_head: u32, n_head_kv: u32, head_dim: u32, seq_len: u32, n_splits: u32, kpool: u32 };

/// Q8_0 packed KV cache bytes per token per QSA layer:
/// Each head stores [half scales[head_dim/32]] (16 B) + [int8 qs[head_dim]] (256 B) = 272 B (16-byte aligned).
/// For n_head_kv=2, head_dim=256: 544 bytes/tok (46.9% smaller than 1024 B FP16, and divisible by 2 for u16 copy!).
fn kvTokenBytes(cfg: *const qwen4.Config) usize {
    return cfg.n_head_kv * ((cfg.head_dim / 32) * 2 + cfg.head_dim);
}

const QSA_MAX_SPLITS: usize = 16;
const MoeTopkParams = extern struct { n_expert: u32, n_expert_used: u32, n_embd: u32 };
const MoeGateUpParams = extern struct {
    n_embd: u32,
    n_ff: u32,
    row_bytes_g: u32,
    row_bytes_u: u32,
    exp_bytes_g: u32,
    exp_bytes_u: u32,
    type_g: u32,
    type_u: u32,
};
const MoeDownParams = extern struct {
    n_ff: u32,
    n_embd: u32,
    row_bytes_d: u32,
    exp_bytes_d: u32,
    type_d: u32,
    row_bytes_sh: u32,
    type_sh: u32,
};
const ArgmaxParams = extern struct { n: u32 };
const MoeGateUpCachedParams = extern struct {
    n_embd: u32,
    n_ff: u32,
    row_bytes_g: u32,
    row_bytes_u: u32,
    off_u: u32,
    slot_stride: u32,
    slots_per_slab: u32,
    _pad: u32 = 0,
};
const MoeDownCachedParams = extern struct {
    n_ff: u32,
    n_embd: u32,
    row_bytes_d: u32,
    row_bytes_sh: u32,
    off_d: u32,
    slot_stride: u32,
    slots_per_slab: u32,
    _pad: u32 = 0,
};
const MoeSgmCachedParams = extern struct {
    cols: u32,
    rows: u32,
    row_bytes: u32,
    off_d: u32,
    slot_stride: u32,
    slots_per_slab: u32,
};

const GpuRegion = struct {
    buf: *c.MtlBuf,
    abs_start: usize,
    abs_end: usize,
};

const GpuTensor = struct {
    buf: *c.MtlBuf,
    offset: u64,
    ggml_type: gguf.GgmlType,
    cols: u32,
    rows: u32,
    row_bytes: u32,
    exp_bytes: u32,
    /// Pre-resolved specialized pipeline (set during precompilePipelines -> 0 hash lookups per token!)
    pipe: ?*c.MtlPipe = null,
    pipe_b: ?*c.MtlPipe = null,
    grid_x: u32 = 0,
    tg_x: u32 = 128,
};

const LayerGpu = struct {
    hc_attn_norm: u64,
    hc_attn_down_inject: GpuTensor,
    hc_attn_up: GpuTensor,
    hc_ffn_norm: u64,
    hc_ffn_down_inject: GpuTensor,
    hc_ffn_up: GpuTensor,

    has_ple: bool = false,
    ple_key: GpuTensor = undefined,
    ple_value: GpuTensor = undefined,
    ple_norm_key: u64 = 0,
    ple_norm_query: u64 = 0,
    ple_norm_conv: u64 = 0,
    ple_conv1d: u64 = 0,

    is_recr: bool = false,
    gdn_qkv_gate: GpuTensor = undefined,
    gdn_beta_alpha: GpuTensor = undefined,
    gdn_conv1d: u64 = 0,
    gdn_dt_bias: u64 = 0,
    gdn_ssm_a: u64 = 0,
    gdn_ssm_norm: u64 = 0,
    gdn_ssm_out: GpuTensor = undefined,

    qsa_wq: GpuTensor = undefined,
    qsa_wk: GpuTensor = undefined,
    qsa_wv: GpuTensor = undefined,
    qsa_wo: GpuTensor = undefined,
    qsa_q_norm: u64 = 0,
    qsa_k_norm: u64 = 0,
    // Native Qwen4 QSA Lightning Indexer (bf16 weights + f32 norms)
    qsa_idx_q_proj: GpuTensor = undefined,
    qsa_idx_k_proj: GpuTensor = undefined,
    qsa_idx_q_norm: u64 = 0,
    qsa_idx_k_norm: u64 = 0,
    has_qsa_idx: bool = false,

    moe_gate_inp: GpuTensor,
    moe_gate_exps: GpuTensor,
    moe_up_exps: GpuTensor,
    moe_down_exps: GpuTensor,
    moe_gate_inp_shexp: u64,
    moe_gate_shexp: GpuTensor,
    moe_up_shexp: GpuTensor,
    moe_down_shexp: GpuTensor,

    // Pre-resolved fused pipelines
    p_moe_gate_up: ?*c.MtlPipe = null,
    p_moe_shexp_gate_up: ?*c.MtlPipe = null,
    p_moe_down: ?*c.MtlPipe = null,
    p_moe_gate_up_b: ?*c.MtlPipe = null,
    p_moe_shexp_gate_up_b: ?*c.MtlPipe = null,
    p_moe_down_b: ?*c.MtlPipe = null,
    p_moe_gate_up_cached: ?*c.MtlPipe = null,
    p_moe_down_cached: ?*c.MtlPipe = null,
};

const BatchMatParams = extern struct { cols: u32, rows: u32, row_bytes: u32, ggml_type: u32, M: u32 };
const BatchHcDownParams = extern struct { hc_dim: u32, hc_lr: u32, hc_mult: u32, row_bytes: u32, ggml_type: u32, has_inject: u32, M: u32 };
const BatchHcUpParams = extern struct { n_embd: u32, hc_lr: u32, hc_mult: u32, row_bytes: u32, ggml_type: u32, M: u32 };
const BatchPleConvParams = extern struct { hc_dim: u32, kern: u32, dil: u32, hist_len: u32, M: u32, update_res: u32 };
const BatchGdnConvParams = extern struct { conv_dim: u32, qkvz_stride: u32, kern: u32, M: u32, write_out: u32 };
const BatchL2Params = extern struct { head_dim: u32, conv_dim: u32, eps: f32 };
const BatchGdnRecParams = extern struct { S: u32, H_k: u32, H_v: u32, key_dim: u32, conv_dim: u32, qkvz_stride: u32, M: u32, write_out: u32, eps: f32 };
const BatchShExpParams = extern struct { n_embd: u32, n_ff: u32, row_bytes_g: u32, row_bytes_u: u32, M: u32 };
const TransParams = extern struct { cols: u32, M: u32 };
const SgmGemmParams = extern struct { cols: u32, rows: u32, row_bytes: u32, M: u32, extra0: u32, extra1: u32 };
const MoeGroupParams = extern struct { M: u32, n_expert: u32, k_used: u32 };
const MoeGatherXParams = extern struct { n_embd: u32, total_slots: u32 };
const MoeDownGroupParams = extern struct { n_ff: u32, n_embd: u32, row_bytes_d: u32, exp_bytes_d: u32 };
const MoeSgmParams = extern struct { cols: u32, rows: u32, row_bytes: u32, exp_bytes: u32 };
const DequantF16Params = extern struct { cols: u32, rows: u32, row_bytes: u32 };
const F32ToF16Params = extern struct { count4: u32 };
const MoeReduceParams = extern struct { n_embd: u32, M: u32 };
const SiluMulParams = extern struct { n_ff: u32, M: u32 };
const HcMeanParams = extern struct { n_embd: u32, M: u32 };

pub const MAX_BATCH: usize = 8; // Speculative verify max batch (M <= 8 for DFlash2 / MTP)
pub const PREFILL_CHUNK: usize = 1024; // Large chunk amortizes MoE 256-expert weight reads on 24GB/48GB+ Macs!

const PipeKey = struct {
    kind: u8,
    fc0: u32,
    fc1: u32,
};

const PipeKind = struct {
    const matvec: u8 = 0;
    const matvec_hc_combine: u8 = 1;
    const hc_down: u8 = 2;
    const hc_up: u8 = 3;
    const moe_gate_up: u8 = 4;
    const moe_shexp_gate_up: u8 = 5;
    const moe_down: u8 = 6;
    const matvec_kquant: u8 = 7;
    const matvec_1row: u8 = 8;
    // Batched M-token (M = 2..8) specialized pipelines
    const matmul_kquant_b: u8 = 9;
    const matmul_generic_b: u8 = 10;
    const matmul_hc_combine_b: u8 = 11;
    const hc_down_b: u8 = 12;
    const hc_up_b: u8 = 13;
    const moe_gate_up_b: u8 = 14;
    const moe_shexp_gate_up_b: u8 = 15;
    const moe_down_b: u8 = 16;
    const matmul_kquant_m4: u8 = 17;
    const matmul_hc_combine_m4: u8 = 18;
    // Hardware simdgroup_matrix GEMM + Expert-Grouped MoE Prefill
    const gemm_sgm: u8 = 19;
    const moe_gate_up_grp: u8 = 20;
    const moe_down_grp: u8 = 21;
    const moe_gemm_sgm: u8 = 22;
    const moe_gate_up_sgm: u8 = 23;
    const dequant_f16: u8 = 24;
    const gemm_f16_sgm: u8 = 25;
    // GPU Hot-Expert LRU Cache streaming MoE pipelines
    const moe_gate_up_cached: u8 = 26;
    const moe_down_cached: u8 = 27;
    const moe_gate_up_sgm_cached: u8 = 28;
    const moe_gemm_sgm_cached: u8 = 29;
    const moe_gate_up_cached_m4: u8 = 30;
    const moe_down_cached_m4: u8 = 31;
    // Deduplicated small-M (M <= 4) MoE for fast speculative verification
    const moe_gate_up_dedup_m4: u8 = 32;
    const moe_down_dedup_m4: u8 = 33;
    // Zero-extra-weight-RAM shortlist LM Head for fast blk.40 MTP drafting
    const matvec_shortlist: u8 = 34;
    // Single-weight-pass M <= 8 kernels for DFlash2 M=8 verification
    const matmul_kquant_m8: u8 = 35;
    const matmul_hc_combine_m8: u8 = 36;
    const moe_gate_up_dedup_m8: u8 = 37;
    const moe_down_dedup_m8: u8 = 38;
    // Phase 1 zero-spill M <= 4 verify kernels
    const hc_down_m4: u8 = 39;
    const hc_up_m4: u8 = 40;
    // Phase 3 fused on-the-fly dequant BM=64xBN=64 SGM GEMM for prefill
    const gemm_q_sgm64: u8 = 41;
};

const MoeDedupM4Params = extern struct { M: u32, k_used: u32 };
const MoeGateUpDedupM4Params = extern struct { n_embd: u32, n_ff: u32, row_bytes_g: u32, row_bytes_u: u32, exp_bytes_g: u32, exp_bytes_u: u32, M: u32 };
const MoeDownDedupM4Params = extern struct { n_ff: u32, n_embd: u32, row_bytes_d: u32, exp_bytes_d: u32, row_bytes_sh: u32, M: u32 };

const MtpPrepParams = extern struct { n_embd: u32, hc_dim: u32, eps: f32 };

const MtpGpu = struct {
    eh_proj: GpuTensor, // [4096, 2048] q4_k
    enorm: u64,
    hnorm: u64,
    hc_attn_norm: u64,
    hc_attn_down_inject: GpuTensor,
    hc_attn_up: GpuTensor,
    wq: GpuTensor,
    wk: GpuTensor,
    wv: GpuTensor,
    wo: GpuTensor,
    q_norm: u64,
    k_norm: u64,
    hc_ffn_norm: u64,
    hc_ffn_down_inject: GpuTensor,
    hc_ffn_up: GpuTensor,
    moe_gate_inp: GpuTensor,
    moe_gate_exps: GpuTensor,
    moe_up_exps: GpuTensor,
    moe_down_exps: GpuTensor,
    moe_gate_inp_shexp: u64,
    moe_gate_shexp: GpuTensor,
    moe_up_shexp: GpuTensor,
    moe_down_shexp: GpuTensor,
    hc_head_norm: u64,
    hc_head_down: GpuTensor,
    hc_head_up: GpuTensor,
    p_moe_gate_up: ?*c.MtlPipe = null,
    p_moe_shexp_gate_up: ?*c.MtlPipe = null,
    p_moe_down: ?*c.MtlPipe = null,
};

pub const MetalEngine = struct {
    allocator: Allocator,
    ctx: *c.MtlCtx,
    cfg: qwen4.Config,
    max_ctx: usize,
    prefill_cap: usize,
    pos: usize = 0,
    bank: u1 = 0, // Active recurrent state bank (0 or 1) for zero-copy speculative commit/rollback!
    tok_history: []u32,
    embed_override: ?struct {
        start_pos: usize,
        n_tokens: usize,
        data: []const f32, // [n_tokens * n_embd]
    } = null,

    // Non-overlapping zero-copy Shard 0 regions (skips unused blk.40 MTP & CPU-resident token_embd!)
    regions: [8]?GpuRegion,
    n_regions: usize,
    total_gpu_bytes: usize,

    // CPU-resident lazy mmap tables (only 1 row / 16 rows read per token!)
    tok_embd_cpu: qwen4.WeightView,
    ple_tok_embd: ?qwen4.WeightView,
    ple_tok_embd_scale: f32,

    buf_tables: *c.MtlBuf,
    buf_f32: *c.MtlBuf,
    buf_router_f16: ?*c.MtlBuf = null,

    hc_head_norm: u64,
    hc_head_down: GpuTensor,
    hc_head_up: GpuTensor,
    output: GpuTensor,
    rope_inv_freq_off: u64,
    layers: []LayerGpu,
    mtp: ?MtpGpu = null,
    mtp_kv_pos: usize = 0,

    // Optional Explicit GPU Hot-Expert LRU Cache (auto-enabled when model > working_set, e.g. 4-bit UD-IQ4_XS on 16 GiB Mac!)
    exp_cache: ?*expert_cache.ExpertCache = null,
    turbo_mode: bool = false, // GPU Cache-Aware Zero-Sync 1-CommandBuffer mode (--turbo)
    buf_dense: ?*c.MtlBuf = null,
    buf_cache_0: ?*c.MtlBuf = null,
    buf_cache_1: ?*c.MtlBuf = null,
    buf_moe_slot_ids: ?*c.MtlBuf = null,
    buf_moe_exp_slots: ?*c.MtlBuf = null,
    buf_slot_of: ?*c.MtlBuf = null, // [n_layer * 256] i32 shared with GPU for zero-sync --turbo routing!
    p_moe_top8_shgate_turbo: *c.MtlPipe,
    p_moe_top8_b_turbo: *c.MtlPipe,

    // MTP runtime scratch & KV cache (~1.5 MiB total)
    buf_mtp_tok_emb: *c.MtlBuf,
    buf_mtp_eh: *c.MtlBuf,
    buf_mtp_h: *c.MtlBuf,
    buf_mtp_kv_k: *c.MtlBuf,
    buf_mtp_kv_v: *c.MtlBuf,
    buf_mtp_shortlist: ?*c.MtlBuf = null,
    mtp_shortlist_ids: []u32 = &.{},
    p_mtp_shortlist: ?*c.MtlPipe = null,
    dflash2: ?dflash2_mod.DFlash2Drafter = null,
    buf_x_trans: *c.MtlBuf,
    p_mtp_prep_eh: *c.MtlPipe,
    p_mtp_prep_eh_b: *c.MtlPipe,
    p_transpose_m4: *c.MtlPipe,

    // Runtime state & scratch buffers
    buf_ple_emb: *c.MtlBuf,
    buf_res_hc: *c.MtlBuf,
    buf_xn_hc: *c.MtlBuf,
    buf_hc_lo: *c.MtlBuf,
    buf_hc_inject: *c.MtlBuf,
    buf_cur: *c.MtlBuf,

    buf_ple_key: *c.MtlBuf,
    buf_ple_val: *c.MtlBuf,
    buf_ple_gated: *c.MtlBuf,
    buf_ple_normed: *c.MtlBuf,
    buf_ple_conv_hist: [2]*c.MtlBuf,

    buf_gdn_qkvz: *c.MtlBuf,
    buf_gdn_ba: *c.MtlBuf,
    buf_gdn_conv_out: *c.MtlBuf,
    buf_gdn_attn_out: *c.MtlBuf,
    buf_gdn_conv_hist: [2]*c.MtlBuf,
    buf_gdn_ssm_state: [2]*c.MtlBuf,
    // Saved per-layer inputs for ultra-fast (<0.5ms) rollback replay on partial speculative accept
    buf_save_gdn_qkvz: *c.MtlBuf,
    buf_save_gdn_conv_out: *c.MtlBuf,
    buf_save_gdn_ba: *c.MtlBuf,

    buf_qsa_qfull: *c.MtlBuf,
    buf_qsa_q: *c.MtlBuf,
    buf_qsa_gate: *c.MtlBuf,
    buf_qsa_k: *c.MtlBuf,
    buf_qsa_v: *c.MtlBuf,
    buf_qsa_out: *c.MtlBuf,
    buf_qsa_split: *c.MtlBuf, // FlashDecoding Split-K scratch: [n_head][QSA_MAX_SPLITS][2 + head_dim] f32 (~264 KiB)
    buf_kv_k: *c.MtlBuf,
    buf_kv_v: *c.MtlBuf,
    // Native Qwen4 QSA Lightning Indexer caches & scratch
    buf_idx_k_raw: *c.MtlBuf,    // [n_qsa_layers][max_ctx][idx_head_dim] f16
    buf_idx_k_pooled: *c.MtlBuf, // [n_qsa_layers][max_blocks][idx_head_dim] f16
    buf_idx_k_tmp: *c.MtlBuf,    // [prefill_cap][idx_head_dim] f32
    buf_idx_q_tmp: *c.MtlBuf,    // [prefill_cap][idx_n_head * idx_head_dim] f32
    buf_idx_q_f16: *c.MtlBuf,    // [prefill_cap][idx_n_head * idx_head_dim] f16
    buf_idx_sel_blks: *c.MtlBuf, // [prefill_cap / 4 + 1][max_sel_blks] u32
    buf_idx_sel_cnts: *c.MtlBuf, // [prefill_cap / 4 + 1] u32
    idx_max_blocks: usize,
    idx_max_sel_blks: usize,
    has_qsa_indexer: bool,

    buf_moe_router: *c.MtlBuf,
    buf_moe_top_idx: *c.MtlBuf,
    buf_moe_top_w: *c.MtlBuf,
    buf_moe_sh_gate: *c.MtlBuf,
    buf_moe_act: *c.MtlBuf,
    buf_moe_up_act: *c.MtlBuf,
    buf_moe_sh_act: *c.MtlBuf,
    buf_moe_sh_up: *c.MtlBuf,
    buf_moe_sh_down: *c.MtlBuf,
    buf_moe_exp_cnt: *c.MtlBuf,
    buf_moe_exp_off: *c.MtlBuf,
    buf_moe_packed: *c.MtlBuf,
    buf_moe_slot_down: *c.MtlBuf,
    buf_hc_gate: *c.MtlBuf,
    buf_w_f16: *c.MtlBuf,
    buf_x_f16: *c.MtlBuf,
    buf_w_f16_bytes: usize,
    buf_x_f16_bytes: usize,

    buf_logits: *c.MtlBuf,
    buf_argmax_vals: *c.MtlBuf,
    buf_argmax_idxs: *c.MtlBuf,
    buf_argmax_out: *c.MtlBuf,

    // Specialized pipeline cache (keyed by (kind, fc0, fc1))
    spec_pipes: std.AutoHashMapUnmanaged(PipeKey, *c.MtlPipe),

    // Non-specialized pipelines
    p_hc_norm: *c.MtlPipe,
    p_ple_gate_norm: *c.MtlPipe,
    p_ple_conv_add: *c.MtlPipe,
    p_gdn_conv_silu: *c.MtlPipe,
    p_gdn_l2norm_qk: *c.MtlPipe,
    p_gdn_rec_norm_gate: *c.MtlPipe,
    p_qsa_qk_norm_rope_kv: *c.MtlPipe,
    p_qsa_attn_gate: *c.MtlPipe,
    p_qsa_attn_splitk: *c.MtlPipe,
    p_qsa_attn_reduce: *c.MtlPipe,
    p_moe_top8_shgate: *c.MtlPipe,
    p_argmax_s1: *c.MtlPipe,
    p_argmax_s2: *c.MtlPipe,

    // Batched M-token non-specialized pipelines
    p_hc_norm_b: *c.MtlPipe,
    p_ple_gate_norm_b: *c.MtlPipe,
    p_ple_conv_add_b: *c.MtlPipe,
    p_gdn_conv_silu_b: *c.MtlPipe,
    p_gdn_l2norm_qk_b: *c.MtlPipe,
    p_gdn_rec_b: *c.MtlPipe,
    p_gdn_norm_gate_b: *c.MtlPipe,
    p_f32_to_f16: *c.MtlPipe,
    p_qsa_qk_norm_rope_kv_b: *c.MtlPipe,
    p_qsa_attn_gate_b: *c.MtlPipe,
    p_qsa_attn_flash: *c.MtlPipe,
    p_qsa_idx_store_raw: *c.MtlPipe,
    p_qsa_idx_pool_blocks: *c.MtlPipe,
    p_qsa_idx_q_prep: *c.MtlPipe,
    p_qsa_idx_select_top512: *c.MtlPipe,
    p_qsa_attn_sparse_flash: *c.MtlPipe,
    p_qsa_attn_sparse_splitk: *c.MtlPipe,
    p_moe_top8_b: *c.MtlPipe,
    p_argmax_b_s1: *c.MtlPipe,
    p_argmax_b_s2: *c.MtlPipe,
    p_moe_group_experts: *c.MtlPipe,
    p_moe_dedup_m4: *c.MtlPipe,
    p_moe_dedup_m8: *c.MtlPipe,
    p_transpose_m8: *c.MtlPipe,
    p_q8_matmul_m4: *c.MtlPipe,
    p_q8_matmul_m8: *c.MtlPipe,
    p_moe_shexp_gu_m4: *c.MtlPipe,
    p_hc_norm_trans_m4: *c.MtlPipe,
    p_f16_matmul_m4: *c.MtlPipe,
    p_moe_gather_x_f16: *c.MtlPipe,
    p_moe_reduce_hc_grp: *c.MtlPipe,
    p_silu_mul_b: *c.MtlPipe,
    p_hc_sigmoid_mean_b: *c.MtlPipe,
    p_hc_norm_f16_prefill: *c.MtlPipe,
    p_hc_sum4_f16_b: *c.MtlPipe,

    pub fn init(allocator: Allocator, model: *const gguf.GgufModel, cfg: qwen4.Config, max_ctx: usize, enable_mtp_req: bool, prefill_hint: usize, cache_mb_override: usize) !MetalEngine {
        const ctx = c.mtl_init(MSL_SOURCE.ptr, MSL_SOURCE.len) orelse return error.MetalInitFailed;
        errdefer c.mtl_deinit(ctx);

        const shard0 = model.shards.items[0];
        const base_ptr: [*]u8 = @constCast(shard0.bytes.ptr);
        const working_set: usize = @intCast(c.mtl_recommended_working_set(ctx));

        // Measure exact Shard 0 trunk weight size vs dense-only size to auto-detect Streaming 4-bit Expert Cache mode!
        var total_trunk_bytes: usize = 0;
        var dense_pack_bytes: usize = 0;
        {
            var tit0 = model.tensors.iterator();
            while (tit0.next()) |entry| {
                const t = entry.value_ptr.*;
                if (t.shard_index != 0) continue;
                if (std.mem.eql(u8, t.name, "token_embd.weight")) continue;
                if (!enable_mtp_req and std.mem.startsWith(u8, t.name, "blk.40.")) continue;
                const bs: usize = @intCast(t.byteSize());
                total_trunk_bytes += bs;
                const is_moe_exp = !std.mem.startsWith(u8, t.name, "blk.40.") and
                    (std.mem.endsWith(u8, t.name, ".ffn_gate_exps.weight") or
                    std.mem.endsWith(u8, t.name, ".ffn_up_exps.weight") or
                    std.mem.endsWith(u8, t.name, ".ffn_down_exps.weight"));
                if (!is_moe_exp) {
                    dense_pack_bytes += ((bs + 63) & ~@as(usize, 63));
                }
            }
        }

        const phys_ram = getPhysicalRamBytes();
        const prefill_cap_est: usize = @min(PREFILL_CHUNK, @max(MAX_BATCH, prefill_hint));
        const kv_est_bytes: usize = cfg.n_qsa_layers * max_ctx * kvTokenBytes(&cfg) * 2;
        const idx_est_bytes: usize = if (cfg.idx_top_k > 0 and cfg.idx_head_dim == 128 and cfg.idx_n_head == 4)
            (cfg.n_qsa_layers * max_ctx * cfg.idx_head_dim * 2 +
                cfg.n_qsa_layers * ((max_ctx + @max(1, cfg.idx_kpool) - 1) / @max(1, cfg.idx_kpool)) * cfg.idx_head_dim * 2)
        else
            0;
        const safe_resident_limit = computeSafeResidentLimit(working_set, kv_est_bytes + idx_est_bytes, prefill_cap_est);
        const stream_mode = (shard0.path != null) and ((cache_mb_override > 0) or (total_trunk_bytes > safe_resident_limit));
        const enable_mtp = enable_mtp_req and !stream_mode;

        var regions: [8]?GpuRegion = @splat(null);
        var n_regions: usize = 0;
        var total_gpu_bytes: usize = 0;

        var fd_nocache: c_int = -1;
        var buf_dense: ?*c.MtlBuf = null;
        var dense_ptr: ?[*]u8 = null;
        var dense_cursor: usize = 0;

        const dev_name = std.mem.sliceTo(c.mtl_device_name(ctx), 0);

        if (stream_mode) {
            fd_nocache = try expert_cache.openNoCacheFd(allocator, shard0.path.?);
            const alloc_dense = @max(@as(usize, 4096), dense_pack_bytes + 4096);
            buf_dense = c.mtl_buf_alloc_shared(ctx, alloc_dense) orelse return error.OutOfMemory;
            dense_ptr = @ptrCast(c.mtl_buf_contents(buf_dense.?));
        } else {
            // Compute tight non-overlapping zero-copy regions for Shard 0 (handles 10 GiB IQ2, 19+ GiB IQ4 on 48 GiB Macs, etc.!)
            // Each region is strictly <= min(MTLDevice.maxBufferLength, 5.6 GiB) and splits only at exact tensor boundaries.
            const Span = struct { start: usize, end: usize };
            var spans: std.ArrayList(Span) = .empty;
            defer spans.deinit(allocator);

            var tit = model.tensors.iterator();
            while (tit.next()) |entry| {
                const t = entry.value_ptr.*;
                if (t.shard_index != 0) continue;
                if (!enable_mtp and std.mem.startsWith(u8, t.name, "blk.40.")) continue;
                if (std.mem.eql(u8, t.name, "token_embd.weight")) continue;
                if (std.mem.eql(u8, t.name, "output.weight")) continue;
                const s: usize = @intCast(shard0.data_offset + t.rel_offset);
                const e: usize = s + @as(usize, @intCast(t.byteSize()));
                try spans.append(allocator, .{ .start = s, .end = e });
            }
            std.mem.sort(Span, spans.items, {}, struct {
                fn lt(_: void, a: Span, b: Span) bool {
                    return a.start < b.start;
                }
            }.lt);

            const max_reg_bytes: usize = @intCast(@min(c.mtl_max_buffer_length(ctx), @as(u64, 5600) * 1024 * 1024));
            if (spans.items.len > 0) {
                var reg_start: usize = alignPageDown(spans.items[0].start);
                var reg_end: usize = alignPageUp(spans.items[0].end);
                for (spans.items[1..]) |sp| {
                    const cand_end = alignPageUp(sp.end);
                    if (cand_end - reg_start > max_reg_bytes and n_regions + 2 < regions.len) {
                        const b = c.mtl_buf_wrap_nocopy(ctx, base_ptr + reg_start, reg_end - reg_start) orelse return error.MetalNoCopyFailed;
                        regions[n_regions] = .{ .buf = b, .abs_start = reg_start, .abs_end = reg_end };
                        n_regions += 1;
                        total_gpu_bytes += (reg_end - reg_start);
                        reg_start = alignPageDown(sp.start);
                        reg_end = cand_end;
                    } else if (cand_end > reg_end) {
                        reg_end = cand_end;
                    }
                }
                const b_last = c.mtl_buf_wrap_nocopy(ctx, base_ptr + reg_start, reg_end - reg_start) orelse return error.MetalNoCopyFailed;
                regions[n_regions] = .{ .buf = b_last, .abs_start = reg_start, .abs_end = reg_end };
                n_regions += 1;
                total_gpu_bytes += (reg_end - reg_start);
            }

            // Dedicated tight region for output.weight (333 MiB)
            if (model.getTensor("output.weight")) |out_t| {
                const os: usize = @intCast(shard0.data_offset + out_t.rel_offset);
                const oe: usize = os + @as(usize, @intCast(out_t.byteSize()));
                const ps = alignPageDown(os);
                const pe = alignPageUp(oe);
                const bo = c.mtl_buf_wrap_nocopy(ctx, base_ptr + ps, pe - ps) orelse return error.MetalNoCopyFailed;
                regions[n_regions] = .{ .buf = bo, .abs_start = ps, .abs_end = pe };
                n_regions += 1;
                total_gpu_bytes += (pe - ps);
            }

            const clr: []const u8 = if (std.c.isatty(2) != 0) "\r\x1b[K" else "";
            std.debug.print("{s}[airmind-metal] Device: {s} | mapped {d} non-overlapping regions = {d:.1} MiB (working_set={d} MiB)\n", .{
                clr,
                dev_name,
                n_regions,
                @as(f64, @floatFromInt(total_gpu_bytes)) / (1024.0 * 1024.0),
                working_set / (1024 * 1024),
            });
        }

        var loader = TensorLoader{
            .stream_mode = stream_mode,
            .regions = regions[0..n_regions],
            .fd_nocache = fd_nocache,
            .buf_dense = buf_dense,
            .dense_ptr = dense_ptr,
            .dense_cursor = &dense_cursor,
        };

        // Upload QuantTables
        const buf_tables = c.mtl_buf_alloc_shared(ctx, @sizeOf(QuantTablesC)) orelse return error.OutOfMemory;
        const tbl_ptr: *QuantTablesC = @ptrCast(@alignCast(c.mtl_buf_contents(buf_tables)));
        tbl_ptr.* = .{
            .iq2xxs_grid = tables.iq2xxs_grid,
            .iq2xs_grid = tables.iq2xs_grid,
            .iq2s_grid = tables.iq2s_grid,
            .iq3xxs_grid = tables.iq3xxs_grid,
            .ksigns_iq2xs = tables.ksigns_iq2xs,
            .kvalues_iq4nl = tables.kvalues_iq4nl,
            .iq1s_grid = tables.iq1s_grid,
            .iq3s_grid = tables.iq3s_grid,
        };

        // CPU-resident token_embd.weight & per_layer_token_embd.weight
        const tok_info = model.getTensor("token_embd.weight") orelse return error.MissingTokenEmbd;
        const tok_embd_cpu: qwen4.WeightView = .{
            .bytes = try model.tensorBytes(tok_info),
            .ggml_type = tok_info.ggml_type,
            .cols = @intCast(tok_info.dims[0]),
            .rows = @intCast(tok_info.dims[1]),
            .slices = 1,
        };

        var ple_tok_embd: ?qwen4.WeightView = null;
        var ple_scale: f32 = 1.0;
        if (cfg.ple_layer != null) {
            const info = model.getTensor("per_layer_token_embd.weight") orelse return error.MissingPleTable;
            ple_tok_embd = .{
                .bytes = try model.tensorBytes(info),
                .ggml_type = info.ggml_type,
                .cols = @intCast(info.dims[0]),
                .rows = @intCast(info.dims[1]),
                .slices = 1,
            };
            if (model.getTensor("per_layer_token_embd.scale")) |si| {
                var tmp: [1]f32 = undefined;
                quant.dequantizeRow(si.ggml_type, try model.tensorBytes(si), &tmp);
                ple_scale = tmp[0];
            }
        }

        // Pack all small f32 weights + rope_inv_freq
        var f32_pack: std.ArrayList(f32) = .empty;
        defer f32_pack.deinit(allocator);

        const rope_inv_freq_off = f32_pack.items.len * 4;
        const half_rope = cfg.rope_dim / 2;
        for (0..half_rope) |i| {
            const exp_val = @as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(cfg.rope_dim));
            try f32_pack.append(allocator, @floatCast(1.0 / std.math.pow(f64, @as(f64, cfg.rope_freq_base), exp_val)));
        }

        const hc_head_norm = try appendF32Tensor(&f32_pack, allocator, model, "output_hc_norm.weight");
        const hc_head_down = try mapRegionTensor(model, "output_hc_down.weight", &loader);
        const hc_head_up = try mapRegionTensor(model, "output_hc_up.weight", &loader);
        const output = try mapRegionTensor(model, "output.weight", &loader);

        const layers = try allocator.alloc(LayerGpu, cfg.n_layer);
        errdefer allocator.free(layers);

        const layer_disk = try allocator.alloc(expert_cache.LayerDiskInfo, cfg.n_layer);
        defer allocator.free(layer_disk);
        @memset(layer_disk, .{});

        var nb: [128]u8 = undefined;
        for (0..cfg.n_layer) |il| {
            var lg: LayerGpu = .{
                .hc_attn_norm = try appendF32Tensor(&f32_pack, allocator, model, fmt(&nb, "blk.{d}.hc_attn_norm.weight", il)),
                .hc_attn_down_inject = try mapRegionTensor(model, fmt(&nb, "blk.{d}.hc_attn_down_inject.weight", il), &loader),
                .hc_attn_up = try mapRegionTensor(model, fmt(&nb, "blk.{d}.hc_attn_up.weight", il), &loader),
                .hc_ffn_norm = try appendF32Tensor(&f32_pack, allocator, model, fmt(&nb, "blk.{d}.hc_ffn_norm.weight", il)),
                .hc_ffn_down_inject = try mapRegionTensor(model, fmt(&nb, "blk.{d}.hc_ffn_down_inject.weight", il), &loader),
                .hc_ffn_up = try mapRegionTensor(model, fmt(&nb, "blk.{d}.hc_ffn_up.weight", il), &loader),
                .moe_gate_inp = try mapRegionTensor(model, fmt(&nb, "blk.{d}.ffn_gate_inp.weight", il), &loader),
                .moe_gate_exps = try mapRegionTensor(model, fmt(&nb, "blk.{d}.ffn_gate_exps.weight", il), &loader),
                .moe_up_exps = try mapRegionTensor(model, fmt(&nb, "blk.{d}.ffn_up_exps.weight", il), &loader),
                .moe_down_exps = try mapRegionTensor(model, fmt(&nb, "blk.{d}.ffn_down_exps.weight", il), &loader),
                .moe_gate_inp_shexp = try appendF32Tensor(&f32_pack, allocator, model, fmt(&nb, "blk.{d}.ffn_gate_inp_shexp.weight", il)),
                .moe_gate_shexp = try mapRegionTensor(model, fmt(&nb, "blk.{d}.ffn_gate_shexp.weight", il), &loader),
                .moe_up_shexp = try mapRegionTensor(model, fmt(&nb, "blk.{d}.ffn_up_shexp.weight", il), &loader),
                .moe_down_shexp = try mapRegionTensor(model, fmt(&nb, "blk.{d}.ffn_down_shexp.weight", il), &loader),
            };

            if (stream_mode) {
                const ti_g = model.getTensor(fmt(&nb, "blk.{d}.ffn_gate_exps.weight", il)).?;
                const ti_u = model.getTensor(fmt(&nb, "blk.{d}.ffn_up_exps.weight", il)).?;
                const ti_d = model.getTensor(fmt(&nb, "blk.{d}.ffn_down_exps.weight", il)).?;
                layer_disk[il] = .{
                    .gate_file_off = shard0.data_offset + ti_g.rel_offset,
                    .up_file_off = shard0.data_offset + ti_u.rel_offset,
                    .down_file_off = shard0.data_offset + ti_d.rel_offset,
                    .exp_bytes_g = lg.moe_gate_exps.exp_bytes,
                    .exp_bytes_u = lg.moe_up_exps.exp_bytes,
                    .exp_bytes_d = lg.moe_down_exps.exp_bytes,
                };
            }

            if (cfg.ple_layer != null and cfg.ple_layer.? == il) {
                lg.has_ple = true;
                lg.ple_key = try mapRegionTensor(model, fmt(&nb, "blk.{d}.ple_key.weight", il), &loader);
                lg.ple_value = try mapRegionTensor(model, fmt(&nb, "blk.{d}.ple_value.weight", il), &loader);
                lg.ple_norm_key = try appendF32Tensor(&f32_pack, allocator, model, fmt(&nb, "blk.{d}.ple_norm_key.weight", il));
                lg.ple_norm_query = try appendF32Tensor(&f32_pack, allocator, model, fmt(&nb, "blk.{d}.ple_norm_query.weight", il));
                lg.ple_norm_conv = try appendF32Tensor(&f32_pack, allocator, model, fmt(&nb, "blk.{d}.ple_norm_conv.weight", il));
                lg.ple_conv1d = try appendF32Tensor(&f32_pack, allocator, model, fmt(&nb, "blk.{d}.ple_conv1d.weight", il));
            }

            if (cfg.is_recr[il]) {
                lg.is_recr = true;
                lg.gdn_qkv_gate = try mapRegionTensor(model, fmt(&nb, "blk.{d}.attn_qkv_gate.weight", il), &loader);
                lg.gdn_beta_alpha = try mapRegionTensor(model, fmt(&nb, "blk.{d}.ssm_beta_alpha.weight", il), &loader);
                lg.gdn_conv1d = try appendF32Tensor(&f32_pack, allocator, model, fmt(&nb, "blk.{d}.ssm_conv1d.weight", il));
                lg.gdn_dt_bias = try appendF32Tensor(&f32_pack, allocator, model, fmt(&nb, "blk.{d}.ssm_dt.bias", il));
                lg.gdn_ssm_a = try appendF32Tensor(&f32_pack, allocator, model, fmt(&nb, "blk.{d}.ssm_a", il));
                lg.gdn_ssm_norm = try appendF32Tensor(&f32_pack, allocator, model, fmt(&nb, "blk.{d}.ssm_norm.weight", il));
                lg.gdn_ssm_out = try mapRegionTensor(model, fmt(&nb, "blk.{d}.ssm_out.weight", il), &loader);
            } else {
                lg.qsa_wq = try mapRegionTensor(model, fmt(&nb, "blk.{d}.attn_q.weight", il), &loader);
                lg.qsa_wk = try mapRegionTensor(model, fmt(&nb, "blk.{d}.attn_k.weight", il), &loader);
                lg.qsa_wv = try mapRegionTensor(model, fmt(&nb, "blk.{d}.attn_v.weight", il), &loader);
                lg.qsa_wo = try mapRegionTensor(model, fmt(&nb, "blk.{d}.attn_output.weight", il), &loader);
                lg.qsa_q_norm = try appendF32Tensor(&f32_pack, allocator, model, fmt(&nb, "blk.{d}.attn_q_norm.weight", il));
                lg.qsa_k_norm = try appendF32Tensor(&f32_pack, allocator, model, fmt(&nb, "blk.{d}.attn_k_norm.weight", il));
                if (cfg.idx_top_k > 0 and cfg.idx_head_dim == 128 and cfg.idx_n_head == 4 and
                    model.getTensor(fmt(&nb, "blk.{d}.indexer.q_proj.weight", il)) != null and
                    model.getTensor(fmt(&nb, "blk.{d}.indexer.k_proj.weight", il)) != null)
                {
                    lg.qsa_idx_q_proj = try mapRegionTensor(model, fmt(&nb, "blk.{d}.indexer.q_proj.weight", il), &loader);
                    lg.qsa_idx_k_proj = try mapRegionTensor(model, fmt(&nb, "blk.{d}.indexer.k_proj.weight", il), &loader);
                    lg.qsa_idx_q_norm = try appendF32Tensor(&f32_pack, allocator, model, fmt(&nb, "blk.{d}.indexer.q_norm.weight", il));
                    lg.qsa_idx_k_norm = try appendF32Tensor(&f32_pack, allocator, model, fmt(&nb, "blk.{d}.indexer.k_norm.weight", il));
                    lg.has_qsa_idx = true;
                }
            }
            layers[il] = lg;
        }

        // Load optional native Qwen4 MTP layer (blk.{n_layer}.*, e.g. blk.40.*)
        var mtp_opt: ?MtpGpu = null;
        if (enable_mtp and model.getTensor(fmt(&nb, "blk.{d}.nextn.eh_proj.weight", cfg.n_layer)) != null) {
            const il = cfg.n_layer;
            mtp_opt = .{
                .eh_proj = try mapRegionTensor(model, fmt(&nb, "blk.{d}.nextn.eh_proj.weight", il), &loader),
                .enorm = try appendF32Tensor(&f32_pack, allocator, model, fmt(&nb, "blk.{d}.nextn.enorm.weight", il)),
                .hnorm = try appendF32Tensor(&f32_pack, allocator, model, fmt(&nb, "blk.{d}.nextn.hnorm.weight", il)),
                .hc_attn_norm = try appendF32Tensor(&f32_pack, allocator, model, fmt(&nb, "blk.{d}.hc_attn_norm.weight", il)),
                .hc_attn_down_inject = try mapRegionTensor(model, fmt(&nb, "blk.{d}.hc_attn_down_inject.weight", il), &loader),
                .hc_attn_up = try mapRegionTensor(model, fmt(&nb, "blk.{d}.hc_attn_up.weight", il), &loader),
                .wq = try mapRegionTensor(model, fmt(&nb, "blk.{d}.attn_q.weight", il), &loader),
                .wk = try mapRegionTensor(model, fmt(&nb, "blk.{d}.attn_k.weight", il), &loader),
                .wv = try mapRegionTensor(model, fmt(&nb, "blk.{d}.attn_v.weight", il), &loader),
                .wo = try mapRegionTensor(model, fmt(&nb, "blk.{d}.attn_output.weight", il), &loader),
                .q_norm = try appendF32Tensor(&f32_pack, allocator, model, fmt(&nb, "blk.{d}.attn_q_norm.weight", il)),
                .k_norm = try appendF32Tensor(&f32_pack, allocator, model, fmt(&nb, "blk.{d}.attn_k_norm.weight", il)),
                .hc_ffn_norm = try appendF32Tensor(&f32_pack, allocator, model, fmt(&nb, "blk.{d}.hc_ffn_norm.weight", il)),
                .hc_ffn_down_inject = try mapRegionTensor(model, fmt(&nb, "blk.{d}.hc_ffn_down_inject.weight", il), &loader),
                .hc_ffn_up = try mapRegionTensor(model, fmt(&nb, "blk.{d}.hc_ffn_up.weight", il), &loader),
                .moe_gate_inp = try mapRegionTensor(model, fmt(&nb, "blk.{d}.ffn_gate_inp.weight", il), &loader),
                .moe_gate_exps = try mapRegionTensor(model, fmt(&nb, "blk.{d}.ffn_gate_exps.weight", il), &loader),
                .moe_up_exps = try mapRegionTensor(model, fmt(&nb, "blk.{d}.ffn_up_exps.weight", il), &loader),
                .moe_down_exps = try mapRegionTensor(model, fmt(&nb, "blk.{d}.ffn_down_exps.weight", il), &loader),
                .moe_gate_inp_shexp = try appendF32Tensor(&f32_pack, allocator, model, fmt(&nb, "blk.{d}.ffn_gate_inp_shexp.weight", il)),
                .moe_gate_shexp = try mapRegionTensor(model, fmt(&nb, "blk.{d}.ffn_gate_shexp.weight", il), &loader),
                .moe_up_shexp = try mapRegionTensor(model, fmt(&nb, "blk.{d}.ffn_up_shexp.weight", il), &loader),
                .moe_down_shexp = try mapRegionTensor(model, fmt(&nb, "blk.{d}.ffn_down_shexp.weight", il), &loader),
                .hc_head_norm = try appendF32Tensor(&f32_pack, allocator, model, fmt(&nb, "blk.{d}.nextn.hc_head_norm.weight", il)),
                .hc_head_down = try mapRegionTensor(model, fmt(&nb, "blk.{d}.nextn.hc_head_down.weight", il), &loader),
                .hc_head_up = try mapRegionTensor(model, fmt(&nb, "blk.{d}.nextn.hc_head_up.weight", il), &loader),
            };
        }

        // Build Explicit GPU Hot-Expert LRU Cache when streaming mode is active!
        var exp_cache_opt: ?*expert_cache.ExpertCache = null;
        var buf_cache_0: ?*c.MtlBuf = null;
        var buf_cache_1: ?*c.MtlBuf = null;
        var buf_moe_slot_ids: ?*c.MtlBuf = null;
        var buf_moe_exp_slots: ?*c.MtlBuf = null;
        var buf_slot_of: ?*c.MtlBuf = null;

        if (stream_mode) {
            // Immediately release any OS mmap pages touched during header/f32 reading so macOS page cache stays clean!
            _ = madvise(base_ptr, shard0.bytes.len, MADV_DONTNEED_MACOS);

            const layout = expert_cache.ExpertCache.computeSlotLayout(layer_disk);
            const total_experts = cfg.n_layer * cfg.n_expert;
            // Scale headroom dynamically with Q8_0 KV + QSA Indexer cache + state snapshots so 24K stays lag-free!
            const kv_total_bytes: usize = cfg.n_qsa_layers * max_ctx * kvTokenBytes(&cfg) * 2;
            const idx_total_bytes: usize = cfg.n_qsa_layers * max_ctx * cfg.idx_head_dim * 2 +
                cfg.n_qsa_layers * ((max_ctx + @max(1, cfg.idx_kpool) - 1) / @max(1, cfg.idx_kpool)) * cfg.idx_head_dim * 2;
            const headroom: usize = @as(usize, 950) * 1024 * 1024 + (kv_total_bytes + idx_total_bytes) * 2;
            const default_budget: usize = if (working_set > dense_cursor + headroom)
                working_set - dense_cursor - headroom
            else
                @as(usize, 2048) * 1024 * 1024;
            const budget_bytes: usize = if (cache_mb_override > 0) cache_mb_override * 1024 * 1024 else default_budget;
            const num_slots: u32 = @intCast(@min(total_experts, @max(cfg.n_expert, budget_bytes / layout.stride)));

            const max_buf: usize = @intCast(@min(c.mtl_max_buffer_length(ctx), @as(u64, 4500) * 1024 * 1024));
            const max_slots_per_slab: u32 = @intCast(@max(@as(usize, 1), max_buf / layout.stride));
            const slots_per_slab: u32 = @min(num_slots, max_slots_per_slab);
            const slab0_bytes = @as(usize, slots_per_slab) * layout.stride;
            buf_cache_0 = c.mtl_buf_alloc_shared(ctx, slab0_bytes) orelse return error.OutOfMemory;
            const slab0_ptr: [*]u8 = @ptrCast(c.mtl_buf_contents(buf_cache_0.?));

            var slab1_ptr: ?[*]u8 = null;
            var n_slabs: usize = 1;
            if (num_slots > slots_per_slab) {
                const rem_slots = num_slots - slots_per_slab;
                const slab1_bytes = @as(usize, rem_slots) * layout.stride;
                buf_cache_1 = c.mtl_buf_alloc_shared(ctx, slab1_bytes) orelse return error.OutOfMemory;
                slab1_ptr = @ptrCast(c.mtl_buf_contents(buf_cache_1.?));
                n_slabs = 2;
            }
            buf_moe_slot_ids = try allocZeroed(ctx, 3 * 16 * 4); // [hit(16) | miss(16) | all(16)]
            buf_moe_exp_slots = try allocZeroed(ctx, 3 * 256 * 4); // [hit(256) | miss(256) | all(256)]
            buf_slot_of = try allocZeroed(ctx, cfg.n_layer * cfg.n_expert * 4);
            const slot_of_ptr: [*]i32 = @ptrCast(@alignCast(c.mtl_buf_contents(buf_slot_of.?)));

            exp_cache_opt = try expert_cache.ExpertCache.init(
                allocator,
                fd_nocache,
                cfg.n_layer,
                cfg.n_expert,
                layer_disk,
                slab0_ptr,
                slab1_ptr,
                slots_per_slab,
                num_slots,
                slot_of_ptr[0 .. cfg.n_layer * cfg.n_expert],
            );
            const cache_gib = @as(f64, @floatFromInt(@as(u64, num_slots) * layout.stride)) / (1024.0 * 1024.0 * 1024.0);
            const dense_gib = @as(f64, @floatFromInt(dense_cursor)) / (1024.0 * 1024.0 * 1024.0);
            const cov_pct = 100.0 * @as(f64, @floatFromInt(num_slots)) / @as(f64, @floatFromInt(total_experts));
            const clr_s: []const u8 = if (std.c.isatty(2) != 0) "\r\x1b[K" else "";
            std.debug.print(
                "{s}[airmind-metal] Device: {s} | STREAMING GPU EXPERT CACHE (trunk={d:.1} MiB > limit={d:.1} MiB, ws={d} MiB, ram={d} MiB): dense={d:.2} GiB pinned | LRU cache={d:.2} GiB ({d}/{d} experts = {d:.1}%, {d} slab(s), {d} KiB/exp) | F_NOCACHE 8-thread NVMe\n",
                .{
                    clr_s,
                    dev_name,
                    @as(f64, @floatFromInt(total_trunk_bytes)) / (1024.0 * 1024.0),
                    @as(f64, @floatFromInt(safe_resident_limit)) / (1024.0 * 1024.0),
                    working_set / (1024 * 1024),
                    phys_ram / (1024 * 1024),
                    dense_gib,
                    cache_gib,
                    num_slots,
                    total_experts,
                    cov_pct,
                    n_slabs,
                    layout.stride / 1024,
                },
            );
        }

        const f32_bytes = f32_pack.items.len * 4;
        const buf_f32 = c.mtl_buf_alloc_shared(ctx, f32_bytes) orelse return error.OutOfMemory;
        @memcpy(@as([*]u8, @ptrCast(c.mtl_buf_contents(buf_f32)))[0..f32_bytes], std.mem.sliceAsBytes(f32_pack.items));

        // Load-time lossless F32 -> F16 repack of all 40 (+ optional blk.40) MoE Router matrices:
        // cuts router bandwidth in HALF (84 MB -> 42 MB), enables 2x-throughput half4 FMA & skips Prefill dequant!
        var buf_router_f16: ?*c.MtlBuf = null;
        {
            var total_f16_elems: usize = 0;
            for (layers) |lg| {
                if (lg.moe_gate_inp.ggml_type == .f32) {
                    total_f16_elems += @as(usize, lg.moe_gate_inp.rows) * @as(usize, lg.moe_gate_inp.cols);
                }
            }
            if (mtp_opt) |m| {
                if (m.moe_gate_inp.ggml_type == .f32) {
                    total_f16_elems += @as(usize, m.moe_gate_inp.rows) * @as(usize, m.moe_gate_inp.cols);
                }
            }
            if (total_f16_elems > 0) {
                if (c.mtl_buf_alloc_shared(ctx, total_f16_elems * 2)) |rbuf| {
                    buf_router_f16 = rbuf;
                    const dst_all: [*]f16 = @ptrCast(@alignCast(c.mtl_buf_contents(rbuf)));
                    var cursor_e: usize = 0;
                    for (layers) |*lg| {
                        if (lg.moe_gate_inp.ggml_type == .f32) {
                            const n_el = @as(usize, lg.moe_gate_inp.rows) * @as(usize, lg.moe_gate_inp.cols);
                            const src_u8: [*]const u8 = @ptrCast(c.mtl_buf_contents(lg.moe_gate_inp.buf));
                            const src_f32: [*]align(1) const f32 = @ptrCast(src_u8 + lg.moe_gate_inp.offset);
                            for (0..n_el) |ei| dst_all[cursor_e + ei] = @floatCast(src_f32[ei]);
                            lg.moe_gate_inp.buf = rbuf;
                            lg.moe_gate_inp.offset = @intCast(cursor_e * 2);
                            lg.moe_gate_inp.ggml_type = .f16;
                            lg.moe_gate_inp.row_bytes = lg.moe_gate_inp.cols * 2;
                            cursor_e += n_el;
                        }
                    }
                    if (mtp_opt) |*m| {
                        if (m.moe_gate_inp.ggml_type == .f32) {
                            const n_el = @as(usize, m.moe_gate_inp.rows) * @as(usize, m.moe_gate_inp.cols);
                            const src_u8: [*]const u8 = @ptrCast(c.mtl_buf_contents(m.moe_gate_inp.buf));
                            const src_f32: [*]align(1) const f32 = @ptrCast(src_u8 + m.moe_gate_inp.offset);
                            for (0..n_el) |ei| dst_all[cursor_e + ei] = @floatCast(src_f32[ei]);
                            m.moe_gate_inp.buf = rbuf;
                            m.moe_gate_inp.offset = @intCast(cursor_e * 2);
                            m.moe_gate_inp.ggml_type = .f16;
                            m.moe_gate_inp.row_bytes = m.moe_gate_inp.cols * 2;
                            cursor_e += n_el;
                        }
                    }
                }
            }
        }

        const hc_dim = cfg.hc_mult * cfg.n_embd;
        const key_dim = cfg.ssm_state_size * cfg.ssm_n_k_heads;
        const val_dim = cfg.ssm_state_size * cfg.ssm_n_v_heads;
        const conv_dim = key_dim * 2 + val_dim;
        const kv_dim = cfg.n_head_kv * cfg.head_dim;
        const ple_hist_len = if (cfg.ple_layer != null) (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size else 1;

        const prefill_cap: usize = @min(PREFILL_CHUNK, @max(MAX_BATCH, prefill_hint));
        var has_qsa_indexer = (cfg.n_qsa_layers > 0 and cfg.idx_top_k > 0 and cfg.idx_kpool > 0 and cfg.idx_head_dim == 128 and cfg.idx_n_head == 4);
        if (has_qsa_indexer) {
            for (layers) |lg| {
                if (!lg.is_recr and !lg.has_qsa_idx) {
                    has_qsa_indexer = false;
                    break;
                }
            }
        }
        const idx_max_blocks: usize = if (has_qsa_indexer) (max_ctx + cfg.idx_kpool - 1) / cfg.idx_kpool else 1;
        const idx_max_sel_blks: usize = if (has_qsa_indexer) @max(1, cfg.idx_top_k / cfg.idx_kpool) else 1;
        const idx_max_groups: usize = (prefill_cap + 3) / 4;
        // Only allocate 56-64 MiB private FP16 GEMM scratch on >=24 GiB Macs (working_set >= 14 GiB) so 16 GiB Macs stay swap-free!
        const use_f16_scratch = (exp_cache_opt == null and prefill_cap >= 128 and working_set >= @as(usize, 14) * 1024 * 1024 * 1024);
        const max_dense_w_elems: usize = @max(
            (conv_dim + val_dim) * cfg.n_embd,
            @max(2 * cfg.n_head * cfg.head_dim * cfg.n_embd, hc_dim * @max(cfg.hc_low_rank + cfg.hc_mult, 256)),
        );
        const w_f16_bytes: usize = if (use_f16_scratch) max_dense_w_elems * 2 else 0;
        const x_f16_bytes: usize = if (use_f16_scratch) prefill_cap * @max(hc_dim, val_dim) * 2 else 0;
        const buf_w_f16 = if (w_f16_bytes > 0)
            (c.mtl_buf_alloc_private(ctx, w_f16_bytes) orelse return error.MetalBufferAllocFailed)
        else
            try allocZeroed(ctx, 4);
        const buf_x_f16 = if (x_f16_bytes > 0)
            (c.mtl_buf_alloc_private(ctx, x_f16_bytes) orelse return error.MetalBufferAllocFailed)
        else
            try allocZeroed(ctx, 4);
        var eng: MetalEngine = .{
            .allocator = allocator,
            .ctx = ctx,
            .cfg = cfg,
            .max_ctx = max_ctx,
            .prefill_cap = prefill_cap,
            .tok_history = try allocator.alloc(u32, max_ctx),
            .regions = regions,
            .n_regions = n_regions,
            .total_gpu_bytes = total_gpu_bytes,
            .tok_embd_cpu = tok_embd_cpu,
            .ple_tok_embd = ple_tok_embd,
            .ple_tok_embd_scale = ple_scale,
            .buf_tables = buf_tables,
            .buf_f32 = buf_f32,
            .buf_router_f16 = buf_router_f16,
            .hc_head_norm = hc_head_norm,
            .hc_head_down = hc_head_down,
            .hc_head_up = hc_head_up,
            .output = output,
            .rope_inv_freq_off = rope_inv_freq_off,
            .layers = layers,
            .mtp = mtp_opt,
            .exp_cache = exp_cache_opt,
            .buf_dense = buf_dense,
            .buf_cache_0 = buf_cache_0,
            .buf_cache_1 = buf_cache_1,
            .buf_moe_slot_ids = buf_moe_slot_ids,
            .buf_moe_exp_slots = buf_moe_exp_slots,
            .buf_slot_of = buf_slot_of,
            .p_moe_top8_shgate_turbo = try makePipe(ctx, "k_moe_top8_and_shgate_turbo"),
            .p_moe_top8_b_turbo = try makePipe(ctx, "k_moe_top8_batch_turbo"),

            .buf_mtp_tok_emb = try allocZeroed(ctx, if (mtp_opt != null) cfg.n_embd * 4 else 4),
            .buf_mtp_eh = try allocZeroed(ctx, if (mtp_opt != null) cfg.hc_mult * 2 * cfg.n_embd * 4 else 4),
            .buf_mtp_h = try allocZeroed(ctx, if (mtp_opt != null) hc_dim * 4 else 4),
            .buf_mtp_kv_k = try allocZeroed(ctx, if (mtp_opt != null) max_ctx * kvTokenBytes(&cfg) else 4),
            .buf_mtp_kv_v = try allocZeroed(ctx, if (mtp_opt != null) max_ctx * kvTokenBytes(&cfg) else 4),
            .buf_x_trans = try allocZeroed(ctx, 8192 * 4 * 4),
            .p_mtp_prep_eh = try makePipe(ctx, "k_mtp_prep_eh"),
            .p_mtp_prep_eh_b = try makePipe(ctx, "k_mtp_prep_eh_batch"),
            .p_transpose_m4 = try makePipe(ctx, "k_transpose_m4"),

            .buf_ple_emb = try allocZeroed(ctx, prefill_cap * @max(1, cfg.ple_n_heads * cfg.ple_head_dim) * 4),
            .buf_res_hc = try allocZeroed(ctx, prefill_cap * hc_dim * 4),
            .buf_xn_hc = try allocZeroed(ctx, prefill_cap * hc_dim * 4),
            .buf_hc_lo = try allocZeroed(ctx, prefill_cap * cfg.hc_low_rank * 4),
            .buf_hc_inject = try allocZeroed(ctx, prefill_cap * cfg.hc_mult * 4),
            .buf_cur = try allocZeroed(ctx, prefill_cap * cfg.n_embd * 4),

            .buf_ple_key = try allocZeroed(ctx, 4),    // aliased to buf_moe_slot_down during PLE!
            .buf_ple_val = try allocZeroed(ctx, prefill_cap * cfg.n_embd * 4),
            .buf_ple_gated = try allocZeroed(ctx, MAX_BATCH * hc_dim * 4),  // 256 KiB: preserved across layers for exact rollbackBatch()!
            .buf_ple_normed = try allocZeroed(ctx, MAX_BATCH * hc_dim * 4), // 256 KiB: preserved across layers for exact rollbackBatch()!
            .buf_ple_conv_hist = .{
                try allocZeroed(ctx, ple_hist_len * hc_dim * 4),
                try allocZeroed(ctx, ple_hist_len * hc_dim * 4),
            },

            .buf_gdn_qkvz = try allocZeroed(ctx, prefill_cap * (conv_dim + val_dim) * 4),
            .buf_gdn_ba = try allocZeroed(ctx, prefill_cap * 2 * cfg.ssm_n_v_heads * 4),
            .buf_gdn_conv_out = try allocZeroed(ctx, prefill_cap * conv_dim * 4),
            .buf_gdn_attn_out = try allocZeroed(ctx, prefill_cap * val_dim * 4),
            .buf_gdn_conv_hist = .{
                try allocZeroed(ctx, cfg.n_recr_layers * (cfg.ssm_conv_kernel - 1) * conv_dim * 4),
                try allocZeroed(ctx, cfg.n_recr_layers * (cfg.ssm_conv_kernel - 1) * conv_dim * 4),
            },
            .buf_gdn_ssm_state = .{
                try allocZeroed(ctx, cfg.n_recr_layers * cfg.ssm_n_v_heads * cfg.ssm_state_size * cfg.ssm_state_size * 4),
                try allocZeroed(ctx, cfg.n_recr_layers * cfg.ssm_n_v_heads * cfg.ssm_state_size * cfg.ssm_state_size * 4),
            },
            .buf_save_gdn_qkvz = try allocZeroed(ctx, cfg.n_recr_layers * MAX_BATCH * (conv_dim + val_dim) * 4),
            .buf_save_gdn_conv_out = try allocZeroed(ctx, cfg.n_recr_layers * MAX_BATCH * conv_dim * 4),
            .buf_save_gdn_ba = try allocZeroed(ctx, cfg.n_recr_layers * MAX_BATCH * 2 * cfg.ssm_n_v_heads * 4),

            .buf_qsa_qfull = try allocZeroed(ctx, prefill_cap * 2 * cfg.n_head * cfg.head_dim * 4),
            .buf_qsa_q = try allocZeroed(ctx, prefill_cap * cfg.n_head * cfg.head_dim * 4),
            .buf_qsa_gate = try allocZeroed(ctx, prefill_cap * cfg.n_head * cfg.head_dim * 4),
            .buf_qsa_k = try allocZeroed(ctx, prefill_cap * kv_dim * 4),
            .buf_qsa_v = try allocZeroed(ctx, prefill_cap * kv_dim * 4),
            .buf_qsa_out = try allocZeroed(ctx, prefill_cap * cfg.n_head * cfg.head_dim * 4),
            .buf_qsa_split = try allocZeroed(ctx, cfg.n_head * QSA_MAX_SPLITS * (2 + cfg.head_dim) * 4),
            .buf_kv_k = try allocZeroed(ctx, cfg.n_qsa_layers * max_ctx * kvTokenBytes(&cfg)),
            .buf_kv_v = try allocZeroed(ctx, cfg.n_qsa_layers * max_ctx * kvTokenBytes(&cfg)),
            .buf_idx_k_raw = try allocZeroed(ctx, if (has_qsa_indexer) cfg.n_qsa_layers * max_ctx * cfg.idx_head_dim * 2 else 4),
            .buf_idx_k_pooled = try allocZeroed(ctx, if (has_qsa_indexer) cfg.n_qsa_layers * idx_max_blocks * cfg.idx_head_dim * 2 else 4),
            .buf_idx_k_tmp = try allocZeroed(ctx, if (has_qsa_indexer) prefill_cap * cfg.idx_head_dim * 4 else 4),
            .buf_idx_q_tmp = try allocZeroed(ctx, if (has_qsa_indexer) prefill_cap * cfg.idx_n_head * cfg.idx_head_dim * 4 else 4),
            .buf_idx_q_f16 = try allocZeroed(ctx, if (has_qsa_indexer) prefill_cap * cfg.idx_n_head * cfg.idx_head_dim * 2 else 4),
            .buf_idx_sel_blks = try allocZeroed(ctx, if (has_qsa_indexer) idx_max_groups * idx_max_sel_blks * 4 else 4),
            .buf_idx_sel_cnts = try allocZeroed(ctx, if (has_qsa_indexer) idx_max_groups * 4 else 4),
            .idx_max_blocks = idx_max_blocks,
            .idx_max_sel_blks = idx_max_sel_blks,
            .has_qsa_indexer = has_qsa_indexer,

            .buf_moe_router = try allocZeroed(ctx, prefill_cap * cfg.n_expert * 4),
            .buf_moe_top_idx = try allocZeroed(ctx, prefill_cap * 8 * 4),
            .buf_moe_top_w = try allocZeroed(ctx, prefill_cap * 8 * 4),
            .buf_moe_sh_gate = try allocZeroed(ctx, prefill_cap * 4),
            .buf_moe_act = try allocZeroed(ctx, prefill_cap * cfg.n_expert_used * cfg.n_ff_exp * 4),
            .buf_moe_up_act = try allocZeroed(ctx, 4), // unused (fused into k_moe_gate_up_sgm)
            .buf_moe_sh_act = try allocZeroed(ctx, prefill_cap * cfg.n_ff_shexp * 4),
            .buf_moe_sh_up = try allocZeroed(ctx, prefill_cap * cfg.n_ff_shexp * 4),
            .buf_moe_sh_down = try allocZeroed(ctx, prefill_cap * cfg.n_embd * 4),
            .buf_moe_exp_cnt = try allocZeroed(ctx, 256 * 4),
            .buf_moe_exp_off = try allocZeroed(ctx, 256 * 4),
            .buf_moe_packed = try allocZeroed(ctx, prefill_cap * 8 * 4),
            .buf_moe_slot_down = try allocZeroed(ctx, prefill_cap * 8 * cfg.n_embd * 4),
            .buf_hc_gate = try allocZeroed(ctx, 4), // aliased to buf_moe_slot_down during HC mix!
            .buf_w_f16 = buf_w_f16,
            .buf_x_f16 = buf_x_f16,
            .buf_w_f16_bytes = w_f16_bytes,
            .buf_x_f16_bytes = x_f16_bytes,

            .buf_logits = try allocZeroed(ctx, MAX_BATCH * cfg.n_vocab * 4),
            .buf_argmax_vals = try allocZeroed(ctx, MAX_BATCH * 256 * 4),
            .buf_argmax_idxs = try allocZeroed(ctx, MAX_BATCH * 256 * 4),
            .buf_argmax_out = try allocZeroed(ctx, MAX_BATCH * 4),

            .spec_pipes = .empty,
            .p_hc_norm = try makePipe(ctx, "k_hc_norm"),
            .p_ple_gate_norm = try makePipe(ctx, "k_ple_gate_norm"),
            .p_ple_conv_add = try makePipe(ctx, "k_ple_conv_add"),
            .p_gdn_conv_silu = try makePipe(ctx, "k_gdn_conv_silu"),
            .p_gdn_l2norm_qk = try makePipe(ctx, "k_gdn_l2norm_qk"),
            .p_gdn_rec_norm_gate = try makePipe(ctx, "k_gdn_recurrence_norm_gate"),
            .p_qsa_qk_norm_rope_kv = try makePipe(ctx, "k_qsa_qk_norm_rope_kv"),
            .p_qsa_attn_gate = try makePipe(ctx, "k_qsa_attn_gate"),
            .p_qsa_attn_splitk = try makePipe(ctx, "k_qsa_attn_splitk"),
            .p_qsa_attn_reduce = try makePipe(ctx, "k_qsa_attn_reduce"),
            .p_moe_top8_shgate = try makePipe(ctx, "k_moe_top8_and_shgate"),
            .p_argmax_s1 = try makePipe(ctx, "k_argmax_stage1"),
            .p_argmax_s2 = try makePipe(ctx, "k_argmax_stage2"),

            .p_hc_norm_b = try makePipe(ctx, "k_hc_norm_batch"),
            .p_ple_gate_norm_b = try makePipe(ctx, "k_ple_gate_norm_batch"),
            .p_ple_conv_add_b = try makePipe(ctx, "k_ple_conv_add_batch"),
            .p_gdn_conv_silu_b = try makePipe(ctx, "k_gdn_conv_silu_batch"),
            .p_gdn_l2norm_qk_b = try makePipe(ctx, "k_gdn_l2norm_qk_batch"),
            .p_gdn_rec_b = try makePipe(ctx, "k_gdn_recurrence_batch"),
            .p_gdn_norm_gate_b = try makePipe(ctx, "k_gdn_norm_gate_batch"),
            .p_f32_to_f16 = try makePipe(ctx, "k_f32_to_f16"),
            .p_qsa_qk_norm_rope_kv_b = try makePipe(ctx, "k_qsa_qk_norm_rope_kv_batch"),
            .p_qsa_attn_gate_b = try makePipe(ctx, "k_qsa_attn_gate_batch"),
            .p_qsa_attn_flash = try makePipe(ctx, "k_qsa_attn_gate_flash"),
            .p_qsa_idx_store_raw = try makePipe(ctx, "k_qsa_idx_store_raw"),
            .p_qsa_idx_pool_blocks = try makePipe(ctx, "k_qsa_idx_pool_blocks"),
            .p_qsa_idx_q_prep = try makePipe(ctx, "k_qsa_idx_q_prep"),
            .p_qsa_idx_select_top512 = try makePipe(ctx, "k_qsa_idx_select_top512"),
            .p_qsa_attn_sparse_flash = try makePipe(ctx, "k_qsa_attn_sparse_flash"),
            .p_qsa_attn_sparse_splitk = try makePipe(ctx, "k_qsa_attn_sparse_splitk"),
            .p_moe_top8_b = try makePipe(ctx, "k_moe_top8_batch"),
            .p_argmax_b_s1 = try makePipe(ctx, "k_argmax_batch_s1"),
            .p_argmax_b_s2 = try makePipe(ctx, "k_argmax_batch_s2"),
            .p_moe_group_experts = try makePipe(ctx, "k_moe_group_experts"),
            .p_moe_dedup_m4 = try makePipe(ctx, "k_moe_dedup_m4"),
            .p_moe_dedup_m8 = try makePipe(ctx, "k_moe_dedup_m8"),
            .p_transpose_m8 = try makePipe(ctx, "k_transpose_m8"),
            .p_q8_matmul_m4 = try makePipe(ctx, "k_dflash2_q8_m4"),
            .p_q8_matmul_m8 = try makePipe(ctx, "k_dflash2_q8_m8"),
            .p_moe_shexp_gu_m4 = try makePipe(ctx, "k_moe_shexp_gate_up_m4"),
            .p_hc_norm_trans_m4 = try makePipe(ctx, "k_hc_norm_trans_m4"),
            .p_f16_matmul_m4 = try makePipe(ctx, "k_f16_matmul_m4"),
            .p_moe_gather_x_f16 = try makePipe(ctx, "k_moe_gather_x_f16"),
            .p_moe_reduce_hc_grp = try makePipe(ctx, "k_moe_reduce_hc_grouped"),
            .p_silu_mul_b = try makePipe(ctx, "k_silu_mul_batch"),
            .p_hc_sigmoid_mean_b = try makePipe(ctx, "k_hc_sigmoid_mean_batch"),
            .p_hc_norm_f16_prefill = try makePipe(ctx, "k_hc_norm_f16_prefill"),
            .p_hc_sum4_f16_b = try makePipe(ctx, "k_hc_sum4_f16_batch"),
        };
        eng.precompilePipelines();
        eng.reset();
        return eng;
    }

    fn resolveMatVec(self: *MetalEngine, w: *GpuTensor) void {
        const gt = @intFromEnum(w.ggml_type);
        if (w.rows <= 512) {
            w.pipe = self.getSpecPipe(PipeKind.matvec_1row, gt, 0);
            w.grid_x = if (gt == 0 or gt == 1) (w.rows + 7) / 8 else (w.rows + 3) / 4;
            w.tg_x = 64;
        } else if (gt == 12 or gt == 13 or gt == 14) {
            w.pipe = self.getSpecPipe(PipeKind.matvec_kquant, gt, 0);
            w.grid_x = (w.rows + 3) / 4;
            w.tg_x = 64;
        } else {
            w.pipe = self.getSpecPipe(PipeKind.matvec, gt, 0);
            w.grid_x = (w.rows + 15) / 16;
            w.tg_x = 128;
        }
        if (gt == 12 or gt == 13 or gt == 14) {
            w.pipe_b = self.getSpecPipe(PipeKind.matmul_kquant_b, gt, 4);
        } else {
            w.pipe_b = self.getSpecPipe(PipeKind.matmul_generic_b, gt, 4);
        }
    }

    fn resolveMatVecCombine(self: *MetalEngine, w: *GpuTensor) void {
        const gt = @intFromEnum(w.ggml_type);
        w.pipe = self.getSpecPipe(PipeKind.matvec_hc_combine, gt, 0);
        w.pipe_b = self.getSpecPipe(PipeKind.matmul_hc_combine_b, gt, 4);
        w.grid_x = (w.rows + 7) / 8;
        w.tg_x = 64;
    }

    fn precompilePipelines(self: *MetalEngine) void {
        self.hc_head_down.pipe = self.getSpecPipe(PipeKind.hc_down, @intFromEnum(self.hc_head_down.ggml_type), 0);
        self.hc_head_down.pipe_b = self.getSpecPipe(PipeKind.hc_down_b, @intFromEnum(self.hc_head_down.ggml_type), 4);
        self.hc_head_up.pipe = self.getSpecPipe(PipeKind.hc_up, @intFromEnum(self.hc_head_up.ggml_type), 0);
        self.hc_head_up.pipe_b = self.getSpecPipe(PipeKind.hc_up_b, @intFromEnum(self.hc_head_up.ggml_type), 4);
        self.resolveMatVec(&self.output);
        for (self.layers) |*lg| {
            lg.hc_attn_down_inject.pipe = self.getSpecPipe(PipeKind.hc_down, @intFromEnum(lg.hc_attn_down_inject.ggml_type), 0);
            lg.hc_attn_down_inject.pipe_b = self.getSpecPipe(PipeKind.hc_down_b, @intFromEnum(lg.hc_attn_down_inject.ggml_type), 4);
            lg.hc_attn_up.pipe = self.getSpecPipe(PipeKind.hc_up, @intFromEnum(lg.hc_attn_up.ggml_type), 0);
            lg.hc_attn_up.pipe_b = self.getSpecPipe(PipeKind.hc_up_b, @intFromEnum(lg.hc_attn_up.ggml_type), 4);
            lg.hc_ffn_down_inject.pipe = self.getSpecPipe(PipeKind.hc_down, @intFromEnum(lg.hc_ffn_down_inject.ggml_type), 0);
            lg.hc_ffn_down_inject.pipe_b = self.getSpecPipe(PipeKind.hc_down_b, @intFromEnum(lg.hc_ffn_down_inject.ggml_type), 4);
            lg.hc_ffn_up.pipe = self.getSpecPipe(PipeKind.hc_up, @intFromEnum(lg.hc_ffn_up.ggml_type), 0);
            lg.hc_ffn_up.pipe_b = self.getSpecPipe(PipeKind.hc_up_b, @intFromEnum(lg.hc_ffn_up.ggml_type), 4);
            if (lg.has_ple) {
                self.resolveMatVec(&lg.ple_key);
                self.resolveMatVec(&lg.ple_value);
            }
            if (lg.is_recr) {
                self.resolveMatVec(&lg.gdn_qkv_gate);
                self.resolveMatVec(&lg.gdn_beta_alpha);
                self.resolveMatVecCombine(&lg.gdn_ssm_out);
            } else {
                self.resolveMatVec(&lg.qsa_wq);
                self.resolveMatVec(&lg.qsa_wk);
                self.resolveMatVec(&lg.qsa_wv);
                self.resolveMatVecCombine(&lg.qsa_wo);
                if (lg.has_qsa_idx) {
                    self.resolveMatVec(&lg.qsa_idx_q_proj);
                    self.resolveMatVec(&lg.qsa_idx_k_proj);
                }
            }
            self.resolveMatVec(&lg.moe_gate_inp);
            lg.p_moe_gate_up = self.getSpecPipe(PipeKind.moe_gate_up, @intFromEnum(lg.moe_gate_exps.ggml_type), @intFromEnum(lg.moe_up_exps.ggml_type));
            lg.p_moe_shexp_gate_up = self.getSpecPipe(PipeKind.moe_shexp_gate_up, @intFromEnum(lg.moe_gate_shexp.ggml_type), @intFromEnum(lg.moe_up_shexp.ggml_type));
            lg.p_moe_down = self.getSpecPipe(PipeKind.moe_down, @intFromEnum(lg.moe_down_exps.ggml_type), @intFromEnum(lg.moe_down_shexp.ggml_type));
            lg.p_moe_gate_up_b = self.getSpecPipe(PipeKind.moe_gate_up_b, @intFromEnum(lg.moe_gate_exps.ggml_type), @intFromEnum(lg.moe_up_exps.ggml_type));
            lg.p_moe_shexp_gate_up_b = self.getSpecPipe(PipeKind.moe_shexp_gate_up_b, @intFromEnum(lg.moe_gate_shexp.ggml_type), @intFromEnum(lg.moe_up_shexp.ggml_type));
            lg.p_moe_down_b = self.getSpecPipe(PipeKind.moe_down_b, @intFromEnum(lg.moe_down_exps.ggml_type), @intFromEnum(lg.moe_down_shexp.ggml_type));
            _ = self.getSpecPipe(PipeKind.moe_gate_up_dedup_m4, @intFromEnum(lg.moe_gate_exps.ggml_type), @intFromEnum(lg.moe_up_exps.ggml_type));
            _ = self.getSpecPipe(PipeKind.moe_down_dedup_m4, @intFromEnum(lg.moe_down_exps.ggml_type), @intFromEnum(lg.moe_down_shexp.ggml_type));
            if (self.exp_cache != null) {
                lg.p_moe_gate_up_cached = self.getSpecPipe(PipeKind.moe_gate_up_cached, @intFromEnum(lg.moe_gate_exps.ggml_type), @intFromEnum(lg.moe_up_exps.ggml_type));
                lg.p_moe_down_cached = self.getSpecPipe(PipeKind.moe_down_cached, @intFromEnum(lg.moe_down_exps.ggml_type), @intFromEnum(lg.moe_down_shexp.ggml_type));
                _ = self.getSpecPipe(PipeKind.moe_gate_up_sgm_cached, @intFromEnum(lg.moe_gate_exps.ggml_type), @intFromEnum(lg.moe_up_exps.ggml_type));
                _ = self.getSpecPipe(PipeKind.moe_gemm_sgm_cached, @intFromEnum(lg.moe_down_exps.ggml_type), 1);
                _ = self.getSpecPipe(PipeKind.moe_gate_up_cached_m4, @intFromEnum(lg.moe_gate_exps.ggml_type), @intFromEnum(lg.moe_up_exps.ggml_type));
                _ = self.getSpecPipe(PipeKind.moe_down_cached_m4, @intFromEnum(lg.moe_down_exps.ggml_type), 0);
            }
            // Precompile SGM Prefill pipelines so zero PSO creation happens inside prefill timer!
            _ = self.getSpecPipe(PipeKind.gemm_f16_sgm, 0, 0);
            _ = self.getSpecPipe(PipeKind.gemm_f16_sgm, 0, 1);
            _ = self.getSpecPipe(PipeKind.gemm_f16_sgm, 0, 2);
            _ = self.getSpecPipe(PipeKind.gemm_f16_sgm, 0, 3);
            _ = self.getSpecPipe(PipeKind.dequant_f16, @intFromEnum(lg.hc_attn_down_inject.ggml_type), 0);
            _ = self.getSpecPipe(PipeKind.dequant_f16, @intFromEnum(lg.hc_attn_up.ggml_type), 0);
            _ = self.getSpecPipe(PipeKind.dequant_f16, @intFromEnum(lg.moe_gate_inp.ggml_type), 0);
            _ = self.getSpecPipe(PipeKind.dequant_f16, @intFromEnum(lg.moe_gate_shexp.ggml_type), 0);
            _ = self.getSpecPipe(PipeKind.dequant_f16, @intFromEnum(lg.moe_up_shexp.ggml_type), 0);
            _ = self.getSpecPipe(PipeKind.dequant_f16, @intFromEnum(lg.moe_down_shexp.ggml_type), 0);
            if (lg.has_ple) {
                _ = self.getSpecPipe(PipeKind.dequant_f16, @intFromEnum(lg.ple_key.ggml_type), 0);
                _ = self.getSpecPipe(PipeKind.dequant_f16, @intFromEnum(lg.ple_value.ggml_type), 0);
            }
            if (lg.is_recr) {
                _ = self.getSpecPipe(PipeKind.dequant_f16, @intFromEnum(lg.gdn_qkv_gate.ggml_type), 0);
                _ = self.getSpecPipe(PipeKind.dequant_f16, @intFromEnum(lg.gdn_beta_alpha.ggml_type), 0);
                _ = self.getSpecPipe(PipeKind.dequant_f16, @intFromEnum(lg.gdn_ssm_out.ggml_type), 0);
            } else {
                _ = self.getSpecPipe(PipeKind.dequant_f16, @intFromEnum(lg.qsa_wq.ggml_type), 0);
                _ = self.getSpecPipe(PipeKind.dequant_f16, @intFromEnum(lg.qsa_wk.ggml_type), 0);
                _ = self.getSpecPipe(PipeKind.dequant_f16, @intFromEnum(lg.qsa_wv.ggml_type), 0);
                _ = self.getSpecPipe(PipeKind.dequant_f16, @intFromEnum(lg.qsa_wo.ggml_type), 0);
                if (lg.has_qsa_idx) {
                    _ = self.getSpecPipe(PipeKind.dequant_f16, @intFromEnum(lg.qsa_idx_q_proj.ggml_type), 0);
                    _ = self.getSpecPipe(PipeKind.dequant_f16, @intFromEnum(lg.qsa_idx_k_proj.ggml_type), 0);
                    _ = self.getSpecPipe(PipeKind.gemm_sgm, @intFromEnum(lg.qsa_idx_q_proj.ggml_type), 0);
                    _ = self.getSpecPipe(PipeKind.gemm_sgm, @intFromEnum(lg.qsa_idx_k_proj.ggml_type), 0);
                }
            }
            _ = self.getSpecPipe(PipeKind.gemm_sgm, @intFromEnum(lg.hc_attn_down_inject.ggml_type), 2);
            _ = self.getSpecPipe(PipeKind.gemm_sgm, @intFromEnum(lg.hc_attn_up.ggml_type), 0);
            _ = self.getSpecPipe(PipeKind.gemm_sgm, @intFromEnum(lg.moe_gate_inp.ggml_type), 0);
            _ = self.getSpecPipe(PipeKind.gemm_sgm, @intFromEnum(lg.moe_gate_shexp.ggml_type), 0);
            _ = self.getSpecPipe(PipeKind.moe_gate_up_sgm, @intFromEnum(lg.moe_gate_exps.ggml_type), @intFromEnum(lg.moe_up_exps.ggml_type));
            _ = self.getSpecPipe(PipeKind.moe_gemm_sgm, @intFromEnum(lg.moe_down_exps.ggml_type), 1);
            _ = self.getSpecPipe(PipeKind.moe_gate_up_grp, @intFromEnum(lg.moe_gate_exps.ggml_type), @intFromEnum(lg.moe_up_exps.ggml_type));
            _ = self.getSpecPipe(PipeKind.moe_down_grp, @intFromEnum(lg.moe_down_exps.ggml_type), 0);
            if (lg.has_ple) {
                _ = self.getSpecPipe(PipeKind.gemm_sgm, @intFromEnum(lg.ple_key.ggml_type), 0);
                _ = self.getSpecPipe(PipeKind.gemm_sgm, @intFromEnum(lg.ple_value.ggml_type), 0);
            }
            if (lg.is_recr) {
                _ = self.getSpecPipe(PipeKind.gemm_sgm, @intFromEnum(lg.gdn_qkv_gate.ggml_type), 0);
                _ = self.getSpecPipe(PipeKind.gemm_sgm, @intFromEnum(lg.gdn_beta_alpha.ggml_type), 0);
                _ = self.getSpecPipe(PipeKind.gemm_sgm, @intFromEnum(lg.gdn_ssm_out.ggml_type), 1);
            } else {
                _ = self.getSpecPipe(PipeKind.gemm_sgm, @intFromEnum(lg.qsa_wq.ggml_type), 0);
                _ = self.getSpecPipe(PipeKind.gemm_sgm, @intFromEnum(lg.qsa_wo.ggml_type), 1);
            }
        }
        if (self.mtp) |*m| {
            self.resolveMatVec(&m.eh_proj);
            m.hc_attn_down_inject.pipe = self.getSpecPipe(PipeKind.hc_down, @intFromEnum(m.hc_attn_down_inject.ggml_type), 0);
            m.hc_attn_up.pipe = self.getSpecPipe(PipeKind.hc_up, @intFromEnum(m.hc_attn_up.ggml_type), 0);
            self.resolveMatVec(&m.wq);
            self.resolveMatVec(&m.wk);
            self.resolveMatVec(&m.wv);
            self.resolveMatVecCombine(&m.wo);
            m.hc_ffn_down_inject.pipe = self.getSpecPipe(PipeKind.hc_down, @intFromEnum(m.hc_ffn_down_inject.ggml_type), 0);
            m.hc_ffn_up.pipe = self.getSpecPipe(PipeKind.hc_up, @intFromEnum(m.hc_ffn_up.ggml_type), 0);
            self.resolveMatVec(&m.moe_gate_inp);
            m.p_moe_gate_up = self.getSpecPipe(PipeKind.moe_gate_up, @intFromEnum(m.moe_gate_exps.ggml_type), @intFromEnum(m.moe_up_exps.ggml_type));
            m.p_moe_shexp_gate_up = self.getSpecPipe(PipeKind.moe_shexp_gate_up, @intFromEnum(m.moe_gate_shexp.ggml_type), @intFromEnum(m.moe_up_shexp.ggml_type));
            m.p_moe_down = self.getSpecPipe(PipeKind.moe_down, @intFromEnum(m.moe_down_exps.ggml_type), @intFromEnum(m.moe_down_shexp.ggml_type));
            m.hc_head_down.pipe = self.getSpecPipe(PipeKind.hc_down, @intFromEnum(m.hc_head_down.ggml_type), 0);
            m.hc_head_up.pipe = self.getSpecPipe(PipeKind.hc_up, @intFromEnum(m.hc_head_up.ggml_type), 0);
        }
    }

    fn getSpecPipe(self: *MetalEngine, kind: u8, fc0: u32, fc1: u32) *c.MtlPipe {
        const key = PipeKey{ .kind = kind, .fc0 = fc0, .fc1 = fc1 };
        if (self.spec_pipes.get(key)) |p| return p;
        const name: [*:0]const u8 = switch (kind) {
            PipeKind.matvec => "k_matvec",
            PipeKind.matvec_hc_combine => "k_matvec_hc_combine",
            PipeKind.hc_down => "k_hc_down_inject_silu",
            PipeKind.hc_up => "k_hc_up_sigmoid_mean",
            PipeKind.moe_gate_up => "k_moe_gate_up_silu",
            PipeKind.moe_shexp_gate_up => "k_moe_shexp_gate_up_silu",
            PipeKind.moe_down => "k_moe_down_combine",
            PipeKind.matvec_kquant => "k_matvec_kquant",
            PipeKind.matvec_1row => "k_matvec_1row",
            PipeKind.matmul_kquant_b => "k_matmul_kquant_batch",
            PipeKind.matmul_generic_b => "k_matmul_generic_batch",
            PipeKind.matmul_hc_combine_b => "k_matmul_hc_combine_batch",
            PipeKind.hc_down_b => "k_hc_down_batch",
            PipeKind.hc_up_b => "k_hc_up_batch",
            PipeKind.moe_gate_up_b => "k_moe_gate_up_batch",
            PipeKind.moe_shexp_gate_up_b => "k_moe_shexp_gate_up_batch",
            PipeKind.moe_down_b => "k_moe_down_combine_batch",
            PipeKind.matmul_kquant_m4 => "k_matmul_kquant_m4",
            PipeKind.matmul_hc_combine_m4 => "k_matmul_hc_combine_m4",
            PipeKind.gemm_sgm => "k_gemm_sgm",
            PipeKind.moe_gate_up_grp => "k_moe_gate_up_grouped",
            PipeKind.moe_down_grp => "k_moe_down_grouped",
            PipeKind.moe_gemm_sgm => "k_moe_gemm_sgm",
            PipeKind.moe_gate_up_sgm => "k_moe_gate_up_sgm",
            PipeKind.dequant_f16 => "k_dequant_to_f16",
            PipeKind.gemm_f16_sgm => "k_gemm_f16_sgm",
            PipeKind.moe_gate_up_cached => "k_moe_gate_up_silu_cached",
            PipeKind.moe_down_cached => "k_moe_down_combine_cached",
            PipeKind.moe_gate_up_sgm_cached => "k_moe_gate_up_sgm_cached",
            PipeKind.moe_gemm_sgm_cached => "k_moe_gemm_sgm_cached",
            PipeKind.moe_gate_up_cached_m4 => "k_moe_gate_up_cached_m4",
            PipeKind.moe_down_cached_m4 => "k_moe_down_cached_m4",
            PipeKind.moe_gate_up_dedup_m4 => "k_moe_gate_up_dedup_m4",
            PipeKind.moe_down_dedup_m4 => "k_moe_down_combine_dedup_m4",
            PipeKind.matvec_shortlist => "k_matvec_shortlist",
            PipeKind.matmul_kquant_m8 => "k_matmul_kquant_m8",
            PipeKind.matmul_hc_combine_m8 => "k_matmul_hc_combine_m8",
            PipeKind.moe_gate_up_dedup_m8 => "k_moe_gate_up_dedup_m8",
            PipeKind.moe_down_dedup_m8 => "k_moe_down_combine_dedup_m8",
            PipeKind.hc_down_m4 => "k_hc_down_m4",
            PipeKind.hc_up_m4 => "k_hc_up_m4",
            PipeKind.gemm_q_sgm64 => "k_gemm_q_sgm64",
            else => unreachable,
        };
        const pipe = c.mtl_pipe_create_spec(self.ctx, name, fc0, fc1) orelse @panic("Metal specialized pipeline failed");
        self.spec_pipes.put(self.allocator, key, pipe) catch @panic("OOM spec_pipes");
        return pipe;
    }

    pub fn maxPrefillChunk(self: *const MetalEngine) usize {
        return self.prefill_cap;
    }

    /// Lightweight CPU RAM snapshot of GPU QSA KV + GDN/PLE recurrent state at `pos` tokens.
    /// Allows instant (~2 ms) multi-conversation prefix caching (e.g. `fx` main agent + safety reviewer
    /// never wipe each other's 4,500-token KV/GDN cache!).
    pub const StateSnapshot = struct {
        pos: usize,
        tok_history: []u32,
        ple_conv_hist: []u8,
        gdn_conv_hist: []u8,
        gdn_ssm_state: []u8,
        kv_k: []u8, // compact Q8_0: [n_qsa_layers][pos][kv_row_bytes]
        kv_v: []u8,
        idx_k_raw: []u8 = &.{},    // [n_qsa_layers][pos][idx_head_dim * 2] f16
        idx_k_pooled: []u8 = &.{}, // [n_qsa_layers][n_complete][idx_head_dim * 2] f16
        mtp_kv_k: []u8 = &.{}, // optional blk.40 MTP Q8_0 KV: [pos][kv_row_bytes]
        mtp_kv_v: []u8 = &.{},
        mtp_h: []u8 = &.{}, // optional blk.40 last trunk residual [hc_dim * 4]

        pub fn deinit(self: *StateSnapshot, allocator: Allocator) void {
            allocator.free(self.tok_history);
            allocator.free(self.ple_conv_hist);
            allocator.free(self.gdn_conv_hist);
            allocator.free(self.gdn_ssm_state);
            allocator.free(self.kv_k);
            allocator.free(self.kv_v);
            if (self.idx_k_raw.len > 0) allocator.free(self.idx_k_raw);
            if (self.idx_k_pooled.len > 0) allocator.free(self.idx_k_pooled);
            if (self.mtp_kv_k.len > 0) allocator.free(self.mtp_kv_k);
            if (self.mtp_kv_v.len > 0) allocator.free(self.mtp_kv_v);
            if (self.mtp_h.len > 0) allocator.free(self.mtp_h);
        }

        const DISK_MAGIC = "AMSN0004"; // Q8_0 KV + QSA Indexer keys + optional blk.40 MTP KV/H snapshot format

        pub fn writeToFile(self: *const StateSnapshot, io: std.Io, path: []const u8, fingerprint: u64) !void {
            var file = try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = true });
            defer file.close(io);
            var hdr: [8 + 10 * 8]u8 = undefined;
            @memcpy(hdr[0..8], DISK_MAGIC);
            std.mem.writeInt(u64, hdr[8..16], fingerprint, .little);
            std.mem.writeInt(u64, hdr[16..24], @intCast(self.pos), .little);
            std.mem.writeInt(u64, hdr[24..32], @intCast(self.ple_conv_hist.len), .little);
            std.mem.writeInt(u64, hdr[32..40], @intCast(self.gdn_conv_hist.len), .little);
            std.mem.writeInt(u64, hdr[40..48], @intCast(self.gdn_ssm_state.len), .little);
            std.mem.writeInt(u64, hdr[48..56], @intCast(self.kv_k.len), .little);
            std.mem.writeInt(u64, hdr[56..64], @intCast(self.mtp_kv_k.len), .little);
            std.mem.writeInt(u64, hdr[64..72], @intCast(self.mtp_h.len), .little);
            std.mem.writeInt(u64, hdr[72..80], @intCast(self.idx_k_raw.len), .little);
            std.mem.writeInt(u64, hdr[80..88], @intCast(self.idx_k_pooled.len), .little);
            try file.writeStreamingAll(io, &hdr);
            try file.writeStreamingAll(io, std.mem.sliceAsBytes(self.tok_history));
            try file.writeStreamingAll(io, self.ple_conv_hist);
            try file.writeStreamingAll(io, self.gdn_conv_hist);
            try file.writeStreamingAll(io, self.gdn_ssm_state);
            try file.writeStreamingAll(io, self.kv_k);
            try file.writeStreamingAll(io, self.kv_v);
            if (self.mtp_kv_k.len > 0) {
                try file.writeStreamingAll(io, self.mtp_kv_k);
                try file.writeStreamingAll(io, self.mtp_kv_v);
            }
            if (self.mtp_h.len > 0) {
                try file.writeStreamingAll(io, self.mtp_h);
            }
            if (self.idx_k_raw.len > 0) {
                try file.writeStreamingAll(io, self.idx_k_raw);
            }
            if (self.idx_k_pooled.len > 0) {
                try file.writeStreamingAll(io, self.idx_k_pooled);
            }
        }

        pub fn readFromFile(allocator: Allocator, io: std.Io, path: []const u8, expected_fp: u64, max_ctx: usize) !?StateSnapshot {
            var file = std.Io.Dir.cwd().openFile(io, path, .{}) catch return null;
            defer file.close(io);
            var hdr: [8 + 10 * 8]u8 = undefined;
            const hn = file.readPositionalAll(io, &hdr, 0) catch return null;
            if (hn != hdr.len or !std.mem.eql(u8, hdr[0..8], DISK_MAGIC)) return null;
            const fp = std.mem.readInt(u64, hdr[8..16], .little);
            if (fp != expected_fp) return null;
            const pos: usize = @intCast(std.mem.readInt(u64, hdr[16..24], .little));
            if (pos == 0 or pos >= max_ctx) return null;
            const ple_len: usize = @intCast(std.mem.readInt(u64, hdr[24..32], .little));
            const gdn_conv_len: usize = @intCast(std.mem.readInt(u64, hdr[32..40], .little));
            const gdn_ssm_len: usize = @intCast(std.mem.readInt(u64, hdr[40..48], .little));
            const kv_len: usize = @intCast(std.mem.readInt(u64, hdr[48..56], .little));
            const mtp_kv_len: usize = @intCast(std.mem.readInt(u64, hdr[56..64], .little));
            const mtp_h_len: usize = @intCast(std.mem.readInt(u64, hdr[64..72], .little));
            const idx_raw_len: usize = @intCast(std.mem.readInt(u64, hdr[72..80], .little));
            const idx_pool_len: usize = @intCast(std.mem.readInt(u64, hdr[80..88], .little));

            const tok_hist = try allocator.alloc(u32, pos);
            errdefer allocator.free(tok_hist);
            const ple_buf = try allocator.alloc(u8, ple_len);
            errdefer allocator.free(ple_buf);
            const gdn_conv = try allocator.alloc(u8, gdn_conv_len);
            errdefer allocator.free(gdn_conv);
            const gdn_ssm = try allocator.alloc(u8, gdn_ssm_len);
            errdefer allocator.free(gdn_ssm);
            const kv_k = try allocator.alloc(u8, kv_len);
            errdefer allocator.free(kv_k);
            const kv_v = try allocator.alloc(u8, kv_len);
            errdefer allocator.free(kv_v);
            const mtp_kv_k: []u8 = if (mtp_kv_len > 0) try allocator.alloc(u8, mtp_kv_len) else &.{};
            errdefer if (mtp_kv_k.len > 0) allocator.free(mtp_kv_k);
            const mtp_kv_v: []u8 = if (mtp_kv_len > 0) try allocator.alloc(u8, mtp_kv_len) else &.{};
            errdefer if (mtp_kv_v.len > 0) allocator.free(mtp_kv_v);
            const mtp_h: []u8 = if (mtp_h_len > 0) try allocator.alloc(u8, mtp_h_len) else &.{};
            errdefer if (mtp_h.len > 0) allocator.free(mtp_h);
            const idx_k_raw: []u8 = if (idx_raw_len > 0) try allocator.alloc(u8, idx_raw_len) else &.{};
            errdefer if (idx_k_raw.len > 0) allocator.free(idx_k_raw);
            const idx_k_pooled: []u8 = if (idx_pool_len > 0) try allocator.alloc(u8, idx_pool_len) else &.{};
            errdefer if (idx_k_pooled.len > 0) allocator.free(idx_k_pooled);

            var off: u64 = hdr.len;
            const tok_bytes = std.mem.sliceAsBytes(tok_hist);
            if ((try file.readPositionalAll(io, tok_bytes, off)) != tok_bytes.len) return null;
            off += tok_bytes.len;
            if ((try file.readPositionalAll(io, ple_buf, off)) != ple_buf.len) return null;
            off += ple_buf.len;
            if ((try file.readPositionalAll(io, gdn_conv, off)) != gdn_conv.len) return null;
            off += gdn_conv.len;
            if ((try file.readPositionalAll(io, gdn_ssm, off)) != gdn_ssm.len) return null;
            off += gdn_ssm.len;
            if ((try file.readPositionalAll(io, kv_k, off)) != kv_k.len) return null;
            off += kv_k.len;
            if ((try file.readPositionalAll(io, kv_v, off)) != kv_v.len) return null;
            off += kv_v.len;
            if (mtp_kv_len > 0) {
                if ((try file.readPositionalAll(io, mtp_kv_k, off)) != mtp_kv_len) return null;
                off += mtp_kv_len;
                if ((try file.readPositionalAll(io, mtp_kv_v, off)) != mtp_kv_len) return null;
                off += mtp_kv_len;
            }
            if (mtp_h_len > 0) {
                if ((try file.readPositionalAll(io, mtp_h, off)) != mtp_h_len) return null;
                off += mtp_h_len;
            }
            if (idx_raw_len > 0) {
                if ((try file.readPositionalAll(io, idx_k_raw, off)) != idx_raw_len) return null;
                off += idx_raw_len;
            }
            if (idx_pool_len > 0) {
                if ((try file.readPositionalAll(io, idx_k_pooled, off)) != idx_pool_len) return null;
            }

            return .{
                .pos = pos,
                .tok_history = tok_hist,
                .ple_conv_hist = ple_buf,
                .gdn_conv_hist = gdn_conv,
                .gdn_ssm_state = gdn_ssm,
                .kv_k = kv_k,
                .kv_v = kv_v,
                .idx_k_raw = idx_k_raw,
                .idx_k_pooled = idx_k_pooled,
                .mtp_kv_k = mtp_kv_k,
                .mtp_kv_v = mtp_kv_v,
                .mtp_h = mtp_h,
            };
        }
    };

    pub fn saveSnapshot(self: *const MetalEngine, allocator: Allocator) !StateSnapshot {
        const cfg = &self.cfg;
        const pos = self.pos;
        const hc_dim = cfg.hc_mult * cfg.n_embd;
        const key_dim = cfg.ssm_state_size * cfg.ssm_n_k_heads;
        const val_dim = cfg.ssm_state_size * cfg.ssm_n_v_heads;
        const conv_dim = key_dim * 2 + val_dim;
        const ple_hist_len = if (cfg.ple_layer != null) (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size else 1;

        const ple_bytes = ple_hist_len * hc_dim * 4;
        const gdn_conv_bytes = cfg.n_recr_layers * (cfg.ssm_conv_kernel - 1) * conv_dim * 4;
        const gdn_ssm_bytes = cfg.n_recr_layers * cfg.ssm_n_v_heads * cfg.ssm_state_size * cfg.ssm_state_size * 4;
        const kv_row_bytes = kvTokenBytes(cfg);
        const kv_layer_active_bytes = pos * kv_row_bytes;
        const kv_total_bytes = cfg.n_qsa_layers * kv_layer_active_bytes;

        const tok_hist = try allocator.dupe(u32, self.tok_history[0..pos]);
        errdefer allocator.free(tok_hist);
        const ple_buf = try allocator.alloc(u8, ple_bytes);
        errdefer allocator.free(ple_buf);
        const gdn_conv = try allocator.alloc(u8, gdn_conv_bytes);
        errdefer allocator.free(gdn_conv);
        const gdn_ssm = try allocator.alloc(u8, gdn_ssm_bytes);
        errdefer allocator.free(gdn_ssm);
        const kv_k = try allocator.alloc(u8, kv_total_bytes);
        errdefer allocator.free(kv_k);
        const kv_v = try allocator.alloc(u8, kv_total_bytes);
        errdefer allocator.free(kv_v);

        const has_mtp = (self.mtp != null);
        const mtp_kv_bytes: usize = if (has_mtp) kv_layer_active_bytes else 0;
        const mtp_h_bytes: usize = if (has_mtp) hc_dim * 4 else 0;
        const mtp_kv_k: []u8 = if (mtp_kv_bytes > 0) try allocator.alloc(u8, mtp_kv_bytes) else &.{};
        errdefer if (mtp_kv_k.len > 0) allocator.free(mtp_kv_k);
        const mtp_kv_v: []u8 = if (mtp_kv_bytes > 0) try allocator.alloc(u8, mtp_kv_bytes) else &.{};
        errdefer if (mtp_kv_v.len > 0) allocator.free(mtp_kv_v);
        const mtp_h: []u8 = if (mtp_h_bytes > 0) try allocator.alloc(u8, mtp_h_bytes) else &.{};
        errdefer if (mtp_h.len > 0) allocator.free(mtp_h);

        const idx_row_bytes: usize = cfg.idx_head_dim * 2;
        const idx_raw_layer_bytes: usize = if (self.has_qsa_indexer) pos * idx_row_bytes else 0;
        const idx_n_complete: usize = if (self.has_qsa_indexer) pos / cfg.idx_kpool else 0;
        const idx_pool_layer_bytes: usize = if (self.has_qsa_indexer) idx_n_complete * idx_row_bytes else 0;
        const idx_k_raw: []u8 = if (idx_raw_layer_bytes > 0) try allocator.alloc(u8, cfg.n_qsa_layers * idx_raw_layer_bytes) else &.{};
        errdefer if (idx_k_raw.len > 0) allocator.free(idx_k_raw);
        const idx_k_pooled: []u8 = if (idx_pool_layer_bytes > 0) try allocator.alloc(u8, cfg.n_qsa_layers * idx_pool_layer_bytes) else &.{};
        errdefer if (idx_k_pooled.len > 0) allocator.free(idx_k_pooled);

        const b = self.bank;
        @memcpy(ple_buf, @as([*]const u8, @ptrCast(c.mtl_buf_contents(self.buf_ple_conv_hist[b])))[0..ple_bytes]);
        @memcpy(gdn_conv, @as([*]const u8, @ptrCast(c.mtl_buf_contents(self.buf_gdn_conv_hist[b])))[0..gdn_conv_bytes]);
        @memcpy(gdn_ssm, @as([*]const u8, @ptrCast(c.mtl_buf_contents(self.buf_gdn_ssm_state[b])))[0..gdn_ssm_bytes]);

        if (kv_layer_active_bytes > 0) {
            const src_k: [*]const u8 = @ptrCast(c.mtl_buf_contents(self.buf_kv_k));
            const src_v: [*]const u8 = @ptrCast(c.mtl_buf_contents(self.buf_kv_v));
            const layer_stride = self.max_ctx * kv_row_bytes;
            for (0..cfg.n_qsa_layers) |ql| {
                @memcpy(kv_k[ql * kv_layer_active_bytes ..][0..kv_layer_active_bytes], src_k[ql * layer_stride ..][0..kv_layer_active_bytes]);
                @memcpy(kv_v[ql * kv_layer_active_bytes ..][0..kv_layer_active_bytes], src_v[ql * layer_stride ..][0..kv_layer_active_bytes]);
            }
            if (idx_raw_layer_bytes > 0) {
                const src_ir: [*]const u8 = @ptrCast(c.mtl_buf_contents(self.buf_idx_k_raw));
                const ir_stride = self.max_ctx * idx_row_bytes;
                for (0..cfg.n_qsa_layers) |ql| {
                    @memcpy(idx_k_raw[ql * idx_raw_layer_bytes ..][0..idx_raw_layer_bytes], src_ir[ql * ir_stride ..][0..idx_raw_layer_bytes]);
                }
            }
            if (idx_pool_layer_bytes > 0) {
                const src_ip: [*]const u8 = @ptrCast(c.mtl_buf_contents(self.buf_idx_k_pooled));
                const ip_stride = self.idx_max_blocks * idx_row_bytes;
                for (0..cfg.n_qsa_layers) |ql| {
                    @memcpy(idx_k_pooled[ql * idx_pool_layer_bytes ..][0..idx_pool_layer_bytes], src_ip[ql * ip_stride ..][0..idx_pool_layer_bytes]);
                }
            }
            if (mtp_kv_bytes > 0) {
                @memcpy(mtp_kv_k, @as([*]const u8, @ptrCast(c.mtl_buf_contents(self.buf_mtp_kv_k)))[0..mtp_kv_bytes]);
                @memcpy(mtp_kv_v, @as([*]const u8, @ptrCast(c.mtl_buf_contents(self.buf_mtp_kv_v)))[0..mtp_kv_bytes]);
            }
        }
        if (mtp_h_bytes > 0) {
            @memcpy(mtp_h, @as([*]const u8, @ptrCast(c.mtl_buf_contents(self.buf_mtp_h)))[0..mtp_h_bytes]);
        }

        return .{
            .pos = pos,
            .tok_history = tok_hist,
            .ple_conv_hist = ple_buf,
            .gdn_conv_hist = gdn_conv,
            .gdn_ssm_state = gdn_ssm,
            .kv_k = kv_k,
            .kv_v = kv_v,
            .idx_k_raw = idx_k_raw,
            .idx_k_pooled = idx_k_pooled,
            .mtp_kv_k = mtp_kv_k,
            .mtp_kv_v = mtp_kv_v,
            .mtp_h = mtp_h,
        };
    }

    pub fn restoreSnapshot(self: *MetalEngine, snap: *const StateSnapshot) void {
        const cfg = &self.cfg;
        const pos = snap.pos;
        const kv_row_bytes = kvTokenBytes(cfg);
        const kv_layer_active_bytes = pos * kv_row_bytes;

        self.pos = pos;
        self.bank = 0;
        if (self.dflash2) |*df| df.reset();
        @memcpy(self.tok_history[0..pos], snap.tok_history[0..pos]);
        @memcpy(@as([*]u8, @ptrCast(c.mtl_buf_contents(self.buf_ple_conv_hist[0])))[0..snap.ple_conv_hist.len], snap.ple_conv_hist);
        @memcpy(@as([*]u8, @ptrCast(c.mtl_buf_contents(self.buf_gdn_conv_hist[0])))[0..snap.gdn_conv_hist.len], snap.gdn_conv_hist);
        @memcpy(@as([*]u8, @ptrCast(c.mtl_buf_contents(self.buf_gdn_ssm_state[0])))[0..snap.gdn_ssm_state.len], snap.gdn_ssm_state);

        if (kv_layer_active_bytes > 0) {
            const dst_k: [*]u8 = @ptrCast(c.mtl_buf_contents(self.buf_kv_k));
            const dst_v: [*]u8 = @ptrCast(c.mtl_buf_contents(self.buf_kv_v));
            const layer_stride = self.max_ctx * kv_row_bytes;
            for (0..cfg.n_qsa_layers) |ql| {
                @memcpy(dst_k[ql * layer_stride ..][0..kv_layer_active_bytes], snap.kv_k[ql * kv_layer_active_bytes ..][0..kv_layer_active_bytes]);
                @memcpy(dst_v[ql * layer_stride ..][0..kv_layer_active_bytes], snap.kv_v[ql * kv_layer_active_bytes ..][0..kv_layer_active_bytes]);
            }
            if (self.has_qsa_indexer) {
                const idx_row_bytes: usize = cfg.idx_head_dim * 2;
                const idx_raw_layer_bytes: usize = pos * idx_row_bytes;
                if (snap.idx_k_raw.len == cfg.n_qsa_layers * idx_raw_layer_bytes and idx_raw_layer_bytes > 0) {
                    const dst_ir: [*]u8 = @ptrCast(c.mtl_buf_contents(self.buf_idx_k_raw));
                    const ir_stride = self.max_ctx * idx_row_bytes;
                    for (0..cfg.n_qsa_layers) |ql| {
                        @memcpy(dst_ir[ql * ir_stride ..][0..idx_raw_layer_bytes], snap.idx_k_raw[ql * idx_raw_layer_bytes ..][0..idx_raw_layer_bytes]);
                    }
                }
                const idx_n_complete: usize = pos / cfg.idx_kpool;
                const idx_pool_layer_bytes: usize = idx_n_complete * idx_row_bytes;
                if (snap.idx_k_pooled.len == cfg.n_qsa_layers * idx_pool_layer_bytes and idx_pool_layer_bytes > 0) {
                    const dst_ip: [*]u8 = @ptrCast(c.mtl_buf_contents(self.buf_idx_k_pooled));
                    const ip_stride = self.idx_max_blocks * idx_row_bytes;
                    for (0..cfg.n_qsa_layers) |ql| {
                        @memcpy(dst_ip[ql * ip_stride ..][0..idx_pool_layer_bytes], snap.idx_k_pooled[ql * idx_pool_layer_bytes ..][0..idx_pool_layer_bytes]);
                    }
                }
            }
            if (self.mtp != null and snap.mtp_kv_k.len == kv_layer_active_bytes) {
                @memcpy(@as([*]u8, @ptrCast(c.mtl_buf_contents(self.buf_mtp_kv_k)))[0..kv_layer_active_bytes], snap.mtp_kv_k);
                @memcpy(@as([*]u8, @ptrCast(c.mtl_buf_contents(self.buf_mtp_kv_v)))[0..kv_layer_active_bytes], snap.mtp_kv_v);
            }
        }
        if (self.mtp != null and snap.mtp_h.len > 0) {
            @memcpy(@as([*]u8, @ptrCast(c.mtl_buf_contents(self.buf_mtp_h)))[0..snap.mtp_h.len], snap.mtp_h);
        }
    }

    /// Enables Zero-Amputation Soft-Threshold Cache-Aware `--turbo` mode (instant, 0s warmup!):
    /// Always fetches top-2 & >=12.5% critical experts in TRUE 4-bit; skips only cold tail misses & renormalizes!
    pub fn setTurboMode(self: *MetalEngine, on: bool) void {
        if (self.exp_cache == null) return;
        self.turbo_mode = on;
        if (on) {
            std.debug.print("[airmind-turbo] Zero-Amputation Soft-Threshold 4-bit mode ACTIVE (top-3 + >=11%% exact 4-bit, skips only cold tail misses!)\n", .{});
        }
    }

    pub fn reset(self: *MetalEngine) void {
        self.pos = 0;
        self.bank = 0;
        if (self.dflash2) |*df| df.reset();
        const hc_dim = self.cfg.hc_mult * self.cfg.n_embd;
        const key_dim = self.cfg.ssm_state_size * self.cfg.ssm_n_k_heads;
        const val_dim = self.cfg.ssm_state_size * self.cfg.ssm_n_v_heads;
        const conv_dim = key_dim * 2 + val_dim;
        const ple_hist_len = if (self.cfg.ple_layer != null) (self.cfg.ple_conv_kernel - 1) * self.cfg.ple_ngram_size else 1;

        for (0..2) |b| {
            zeroBuf(self.buf_ple_conv_hist[b], ple_hist_len * hc_dim * 4);
            zeroBuf(self.buf_gdn_conv_hist[b], self.cfg.n_recr_layers * (self.cfg.ssm_conv_kernel - 1) * conv_dim * 4);
            zeroBuf(self.buf_gdn_ssm_state[b], self.cfg.n_recr_layers * self.cfg.ssm_n_v_heads * self.cfg.ssm_state_size * self.cfg.ssm_state_size * 4);
        }
    }

    pub fn deinit(self: *MetalEngine) void {
        var pit = self.spec_pipes.valueIterator();
        while (pit.next()) |p| c.mtl_pipe_free(p.*);
        self.spec_pipes.deinit(self.allocator);

        c.mtl_pipe_free(self.p_hc_norm);
        c.mtl_pipe_free(self.p_ple_gate_norm);
        c.mtl_pipe_free(self.p_ple_conv_add);
        c.mtl_pipe_free(self.p_gdn_conv_silu);
        c.mtl_pipe_free(self.p_gdn_l2norm_qk);
        c.mtl_pipe_free(self.p_gdn_rec_norm_gate);
        c.mtl_pipe_free(self.p_qsa_qk_norm_rope_kv);
        c.mtl_pipe_free(self.p_qsa_attn_gate);
        c.mtl_pipe_free(self.p_qsa_attn_splitk);
        c.mtl_pipe_free(self.p_qsa_attn_reduce);
        c.mtl_pipe_free(self.p_moe_top8_shgate);
        c.mtl_pipe_free(self.p_argmax_s1);
        c.mtl_pipe_free(self.p_argmax_s2);
        c.mtl_pipe_free(self.p_hc_norm_b);
        c.mtl_pipe_free(self.p_ple_gate_norm_b);
        c.mtl_pipe_free(self.p_ple_conv_add_b);
        c.mtl_pipe_free(self.p_gdn_conv_silu_b);
        c.mtl_pipe_free(self.p_gdn_l2norm_qk_b);
        c.mtl_pipe_free(self.p_gdn_rec_b);
        c.mtl_pipe_free(self.p_gdn_norm_gate_b);
        c.mtl_pipe_free(self.p_f32_to_f16);
        c.mtl_pipe_free(self.p_qsa_qk_norm_rope_kv_b);
        c.mtl_pipe_free(self.p_qsa_attn_gate_b);
        c.mtl_pipe_free(self.p_qsa_attn_flash);
        c.mtl_pipe_free(self.p_qsa_idx_store_raw);
        c.mtl_pipe_free(self.p_qsa_idx_pool_blocks);
        c.mtl_pipe_free(self.p_qsa_idx_q_prep);
        c.mtl_pipe_free(self.p_qsa_idx_select_top512);
        c.mtl_pipe_free(self.p_qsa_attn_sparse_flash);
        c.mtl_pipe_free(self.p_qsa_attn_sparse_splitk);
        c.mtl_pipe_free(self.p_moe_top8_b);
        c.mtl_pipe_free(self.p_argmax_b_s1);
        c.mtl_pipe_free(self.p_argmax_b_s2);
        c.mtl_pipe_free(self.p_mtp_prep_eh);
        c.mtl_pipe_free(self.p_mtp_prep_eh_b);
        c.mtl_pipe_free(self.p_transpose_m4);
        c.mtl_pipe_free(self.p_moe_group_experts);
        c.mtl_pipe_free(self.p_moe_dedup_m4);
        c.mtl_pipe_free(self.p_moe_dedup_m8);
        c.mtl_pipe_free(self.p_transpose_m8);
        c.mtl_pipe_free(self.p_q8_matmul_m4);
        c.mtl_pipe_free(self.p_q8_matmul_m8);
        c.mtl_pipe_free(self.p_moe_shexp_gu_m4);
        c.mtl_pipe_free(self.p_hc_norm_trans_m4);
        c.mtl_pipe_free(self.p_f16_matmul_m4);
        c.mtl_pipe_free(self.p_moe_gather_x_f16);
        c.mtl_pipe_free(self.p_moe_reduce_hc_grp);
        c.mtl_pipe_free(self.p_silu_mul_b);
        c.mtl_pipe_free(self.p_hc_sigmoid_mean_b);
        c.mtl_pipe_free(self.p_hc_norm_f16_prefill);
        c.mtl_pipe_free(self.p_hc_sum4_f16_b);

        c.mtl_buf_free(self.buf_mtp_tok_emb);
        c.mtl_buf_free(self.buf_mtp_eh);
        c.mtl_buf_free(self.buf_mtp_h);
        c.mtl_buf_free(self.buf_mtp_kv_k);
        c.mtl_buf_free(self.buf_mtp_kv_v);
        if (self.buf_mtp_shortlist) |b| c.mtl_buf_free(b);
        if (self.mtp_shortlist_ids.len > 0) self.allocator.free(self.mtp_shortlist_ids);
        if (self.dflash2) |*df| df.deinit();
        c.mtl_buf_free(self.buf_x_trans);
        c.mtl_buf_free(self.buf_moe_sh_up);
        c.mtl_buf_free(self.buf_moe_sh_down);
        c.mtl_buf_free(self.buf_moe_exp_cnt);
        c.mtl_buf_free(self.buf_moe_exp_off);
        c.mtl_buf_free(self.buf_moe_packed);
        c.mtl_buf_free(self.buf_moe_slot_down);
        c.mtl_buf_free(self.buf_hc_gate);
        c.mtl_buf_free(self.buf_w_f16);
        c.mtl_buf_free(self.buf_x_f16);

        c.mtl_buf_free(self.buf_ple_emb);
        c.mtl_buf_free(self.buf_res_hc);
        c.mtl_buf_free(self.buf_xn_hc);
        c.mtl_buf_free(self.buf_hc_lo);
        c.mtl_buf_free(self.buf_hc_inject);
        c.mtl_buf_free(self.buf_cur);
        c.mtl_buf_free(self.buf_ple_key);
        c.mtl_buf_free(self.buf_ple_val);
        c.mtl_buf_free(self.buf_ple_gated);
        c.mtl_buf_free(self.buf_ple_normed);
        c.mtl_buf_free(self.buf_ple_conv_hist[0]);
        c.mtl_buf_free(self.buf_ple_conv_hist[1]);
        c.mtl_buf_free(self.buf_gdn_qkvz);
        c.mtl_buf_free(self.buf_gdn_ba);
        c.mtl_buf_free(self.buf_gdn_conv_out);
        c.mtl_buf_free(self.buf_gdn_attn_out);
        c.mtl_buf_free(self.buf_gdn_conv_hist[0]);
        c.mtl_buf_free(self.buf_gdn_conv_hist[1]);
        c.mtl_buf_free(self.buf_gdn_ssm_state[0]);
        c.mtl_buf_free(self.buf_gdn_ssm_state[1]);
        c.mtl_buf_free(self.buf_save_gdn_qkvz);
        c.mtl_buf_free(self.buf_save_gdn_conv_out);
        c.mtl_buf_free(self.buf_save_gdn_ba);
        c.mtl_buf_free(self.buf_qsa_qfull);
        c.mtl_buf_free(self.buf_qsa_q);
        c.mtl_buf_free(self.buf_qsa_gate);
        c.mtl_buf_free(self.buf_qsa_k);
        c.mtl_buf_free(self.buf_qsa_v);
        c.mtl_buf_free(self.buf_qsa_out);
        c.mtl_buf_free(self.buf_qsa_split);
        c.mtl_buf_free(self.buf_kv_k);
        c.mtl_buf_free(self.buf_kv_v);
        c.mtl_buf_free(self.buf_idx_k_raw);
        c.mtl_buf_free(self.buf_idx_k_pooled);
        c.mtl_buf_free(self.buf_idx_k_tmp);
        c.mtl_buf_free(self.buf_idx_q_tmp);
        c.mtl_buf_free(self.buf_idx_q_f16);
        c.mtl_buf_free(self.buf_idx_sel_blks);
        c.mtl_buf_free(self.buf_idx_sel_cnts);
        c.mtl_buf_free(self.buf_moe_router);
        c.mtl_buf_free(self.buf_moe_top_idx);
        c.mtl_buf_free(self.buf_moe_top_w);
        c.mtl_buf_free(self.buf_moe_sh_gate);
        c.mtl_buf_free(self.buf_moe_act);
        c.mtl_buf_free(self.buf_moe_up_act);
        c.mtl_buf_free(self.buf_moe_sh_act);
        c.mtl_buf_free(self.buf_logits);
        c.mtl_buf_free(self.buf_argmax_vals);
        c.mtl_buf_free(self.buf_argmax_idxs);
        c.mtl_buf_free(self.buf_argmax_out);

        c.mtl_buf_free(self.buf_f32);
        if (self.buf_router_f16) |rb| c.mtl_buf_free(rb);
        c.mtl_buf_free(self.buf_tables);
        if (self.exp_cache) |ec| ec.deinit();
        if (self.buf_dense) |b| c.mtl_buf_free(b);
        if (self.buf_cache_0) |b| c.mtl_buf_free(b);
        if (self.buf_cache_1) |b| c.mtl_buf_free(b);
        if (self.buf_moe_slot_ids) |b| c.mtl_buf_free(b);
        if (self.buf_moe_exp_slots) |b| c.mtl_buf_free(b);
        if (self.buf_slot_of) |b| c.mtl_buf_free(b);
        c.mtl_pipe_free(self.p_moe_top8_shgate_turbo);
        c.mtl_pipe_free(self.p_moe_top8_b_turbo);
        for (self.regions[0..self.n_regions]) |mr| {
            if (mr) |r| c.mtl_buf_free(r.buf);
        }
        self.allocator.free(self.layers);
        self.allocator.free(self.tok_history);
        c.mtl_deinit(self.ctx);
    }

    pub const StepResult = struct {
        logits: []const f32,
        argmax_id: u32,
        gpu_seconds: f64,
    };

    pub const ProfileBreakdown = struct {
        hc_ms: f64 = 0,
        gdn_proj_ms: f64 = 0,
        gdn_rec_ms: f64 = 0,
        qsa_proj_ms: f64 = 0,
        qsa_attn_ms: f64 = 0,
        moe_router_ms: f64 = 0,
        moe_gate_up_ms: f64 = 0,
        moe_shexp_ms: f64 = 0,
        moe_down_ms: f64 = 0,
        lm_head_ms: f64 = 0,
        ple_ms: f64 = 0,
    };

    pub fn profilePrefill(self: *MetalEngine, tokens: []const u32) !ProfileBreakdown {
        const M = tokens.len;
        const cfg = &self.cfg;
        var pb = ProfileBreakdown{};
        const M_u: u32 = @intCast(M);
        const n_embd = cfg.n_embd;
        const hc_mult = cfg.hc_mult;
        const hc_dim = n_embd * hc_mult;
        const n_embd_u: u32 = @intCast(n_embd);
        const hc_mult_u: u32 = @intCast(hc_mult);
        const hc_dim_u: u32 = @intCast(hc_dim);
        const key_dim: u32 = @intCast(cfg.ssm_state_size * cfg.ssm_n_k_heads);
        const val_dim: u32 = @intCast(cfg.ssm_state_size * cfg.ssm_n_v_heads);
        const conv_dim: u32 = key_dim * 2 + val_dim;
        const qkvz_stride: u32 = conv_dim + val_dim;
        const src_bank = self.bank;
        const dst_bank = self.bank ^ 1;

        // Populate REAL token embeddings so routing hits real experts!
        const res_ptr: [*]f32 = @ptrCast(@alignCast(c.mtl_buf_contents(self.buf_res_hc)));
        for (0..M) |m| {
            const dst_m = res_ptr + m * hc_dim;
            quant.dequantizeRow(self.tok_embd_cpu.ggml_type, self.tok_embd_cpu.rowBytes(tokens[m]), dst_m[0..n_embd]);
            for (1..hc_mult) |s| @memcpy(dst_m[s * n_embd ..][0..n_embd], dst_m[0..n_embd]);
        }
        _ = hc_dim_u;

        for (self.layers, 0..) |*lg, il| {
            {
                const e = c.mtl_enc_begin(self.ctx);
                self.encodeHcMixSgm(e, lg.hc_attn_norm, lg.hc_attn_down_inject, lg.hc_attn_up, M_u);
                pb.hc_ms += c.mtl_enc_commit_and_wait(e) * 1000.0;
            }
            if (lg.is_recr) {
                const recr_idx: u64 = @intCast(cfg.recr_idx_of_layer[il]);
                const conv_hist_off = recr_idx * (cfg.ssm_conv_kernel - 1) * conv_dim * 4;
                const ssm_state_off = recr_idx * cfg.ssm_n_v_heads * cfg.ssm_state_size * cfg.ssm_state_size * 4;
                {
                    const e = c.mtl_enc_begin(self.ctx);
                    self.encodeSgmGemmOpt(e, lg.gdn_qkv_gate, self.buf_cur, 0, self.buf_gdn_qkvz, 0, self.buf_hc_inject, 0, M_u, 0, 0, 0, true);
                    self.encodeSgmGemmOpt(e, lg.gdn_beta_alpha, self.buf_cur, 0, self.buf_gdn_ba, 0, self.buf_hc_inject, 0, M_u, 0, 0, 0, true);
                    pb.gdn_proj_ms += c.mtl_enc_commit_and_wait(e) * 1000.0;
                }
                {
                    const e = c.mtl_enc_begin(self.ctx);
                    const gcp = BatchGdnConvParams{ .conv_dim = conv_dim, .qkvz_stride = qkvz_stride, .kern = @intCast(cfg.ssm_conv_kernel), .M = M_u, .write_out = 1 };
                    const cbufs = [_]*c.MtlBuf{ self.buf_gdn_qkvz, self.buf_f32, self.buf_gdn_conv_hist[src_bank], self.buf_gdn_conv_hist[dst_bank], self.buf_gdn_conv_out };
                    const coffs = [_]u64{ 0, lg.gdn_conv1d, conv_hist_off, conv_hist_off, 0 };
                    c.mtl_enc_run(e, self.p_gdn_conv_silu_b, &cbufs, &coffs, 5, &gcp, @sizeOf(BatchGdnConvParams), (conv_dim + 255) / 256, 1, 1, 256, 1, 1);
                    const l2p = BatchL2Params{ .head_dim = @intCast(cfg.ssm_state_size), .conv_dim = conv_dim, .eps = cfg.rms_eps };
                    const l2b = [_]*c.MtlBuf{self.buf_gdn_conv_out};
                    const l2o = [_]u64{0};
                    c.mtl_enc_run(e, self.p_gdn_l2norm_qk_b, &l2b, &l2o, 1, &l2p, @sizeOf(BatchL2Params), @intCast(2 * cfg.ssm_n_k_heads), M_u, 1, 128, 1, 1);
                    const grp = BatchGdnRecParams{ .S = @intCast(cfg.ssm_state_size), .H_k = @intCast(cfg.ssm_n_k_heads), .H_v = @intCast(cfg.ssm_n_v_heads), .key_dim = key_dim, .conv_dim = conv_dim, .qkvz_stride = qkvz_stride, .M = M_u, .write_out = 1, .eps = cfg.rms_eps };
                    const rbufs = [_]*c.MtlBuf{ self.buf_gdn_conv_out, self.buf_gdn_qkvz, self.buf_gdn_ba, self.buf_f32, self.buf_f32, self.buf_f32, self.buf_gdn_ssm_state[src_bank], self.buf_gdn_ssm_state[dst_bank], self.buf_gdn_attn_out };
                    const roffs = [_]u64{ 0, 0, 0, lg.gdn_ssm_a, lg.gdn_dt_bias, lg.gdn_ssm_norm, ssm_state_off, ssm_state_off, 0 };
                    c.mtl_enc_run(e, self.p_gdn_rec_b, &rbufs, &roffs, 9, &grp, @sizeOf(BatchGdnRecParams), @intCast(cfg.ssm_n_v_heads), 4, 1, 128, 1, 1);
                    const nbufs = [_]*c.MtlBuf{ self.buf_gdn_attn_out, self.buf_gdn_qkvz, self.buf_f32 };
                    const noffs = [_]u64{ 0, 0, lg.gdn_ssm_norm };
                    c.mtl_enc_run(e, self.p_gdn_norm_gate_b, &nbufs, &noffs, 3, &grp, @sizeOf(BatchGdnRecParams), @intCast(cfg.ssm_n_v_heads), M_u, 1, 128, 1, 1);
                    pb.gdn_rec_ms += c.mtl_enc_commit_and_wait(e) * 1000.0;
                }
                {
                    const e = c.mtl_enc_begin(self.ctx);
                    self.encodeSgmGemm(e, lg.gdn_ssm_out, self.buf_gdn_attn_out, 0, self.buf_res_hc, 0, self.buf_hc_inject, 0, M_u, 1, 0, 0);
                    pb.gdn_proj_ms += c.mtl_enc_commit_and_wait(e) * 1000.0;
                }
            } else {
                const qsa_idx: u64 = @intCast(cfg.qsa_idx_of_layer[il]);
                const kv_layer_off = qsa_idx * self.max_ctx * kvTokenBytes(cfg);
                {
                    const e = c.mtl_enc_begin(self.ctx);
                    self.encodeSgmGemmOpt(e, lg.qsa_wq, self.buf_cur, 0, self.buf_qsa_qfull, 0, self.buf_hc_inject, 0, M_u, 0, 0, 0, true);
                    self.encodeSgmGemmOpt(e, lg.qsa_wk, self.buf_cur, 0, self.buf_qsa_k, 0, self.buf_hc_inject, 0, M_u, 0, 0, 0, true);
                    self.encodeSgmGemmOpt(e, lg.qsa_wv, self.buf_cur, 0, self.buf_qsa_v, 0, self.buf_hc_inject, 0, M_u, 0, 0, 0, true);
                    self.encodeSgmGemm(e, lg.qsa_wo, self.buf_qsa_out, 0, self.buf_res_hc, 0, self.buf_hc_inject, 0, M_u, 1, 0, 0);
                    pb.qsa_proj_ms += c.mtl_enc_commit_and_wait(e) * 1000.0;
                }
                {
                    const e = c.mtl_enc_begin(self.ctx);
                    const qfp = QsaFlashParams{ .n_head = @intCast(cfg.n_head), .n_head_kv = @intCast(cfg.n_head_kv), .head_dim = @intCast(cfg.head_dim), .base_pos = 0, .M = M_u };
                    const abufs = [_]*c.MtlBuf{ self.buf_qsa_q, self.buf_qsa_gate, self.buf_kv_k, self.buf_kv_v, self.buf_qsa_out };
                    const aoffs = [_]u64{ 0, 0, kv_layer_off, kv_layer_off, 0 };
                    c.mtl_enc_run(e, self.p_qsa_attn_flash, &abufs, &aoffs, 5, &qfp, @sizeOf(QsaFlashParams), @intCast(cfg.n_head_kv), (M_u + 3) / 4, 1, 256, 1, 1);
                    pb.qsa_attn_ms += c.mtl_enc_commit_and_wait(e) * 1000.0;
                }
            }
            {
                const e = c.mtl_enc_begin(self.ctx);
                self.encodeHcMixSgm(e, lg.hc_ffn_norm, lg.hc_ffn_down_inject, lg.hc_ffn_up, M_u);
                pb.hc_ms += c.mtl_enc_commit_and_wait(e) * 1000.0;
            }
            {
                const e = c.mtl_enc_begin(self.ctx);
                self.encodeSgmGemmOpt(e, lg.moe_gate_inp, self.buf_cur, 0, self.buf_moe_router, 0, self.buf_hc_inject, 0, M_u, 0, 0, 0, true);
                const mtp = MoeTopkParams{ .n_expert = @intCast(cfg.n_expert), .n_expert_used = @intCast(cfg.n_expert_used), .n_embd = n_embd_u };
                const bufs = [_]*c.MtlBuf{ self.buf_moe_router, self.buf_f32, self.buf_cur, self.buf_moe_top_idx, self.buf_moe_top_w, self.buf_moe_sh_gate };
                const offs = [_]u64{ 0, lg.moe_gate_inp_shexp, 0, 0, 0, 0 };
                c.mtl_enc_run(e, self.p_moe_top8_b, &bufs, &offs, 6, &mtp, @sizeOf(MoeTopkParams), 1, M_u, 1, 256, 1, 1);
                const gp = MoeGroupParams{ .M = M_u, .n_expert = @intCast(cfg.n_expert), .k_used = @intCast(cfg.n_expert_used) };
                const gbufs = [_]*c.MtlBuf{ self.buf_moe_top_idx, self.buf_moe_exp_cnt, self.buf_moe_exp_off, self.buf_moe_packed };
                const goffs = [_]u64{ 0, 0, 0, 0 };
                c.mtl_enc_run(e, self.p_moe_group_experts, &gbufs, &goffs, 4, &gp, @sizeOf(MoeGroupParams), 1, 1, 1, 256, 1, 1);
                pb.moe_router_ms += c.mtl_enc_commit_and_wait(e) * 1000.0;
            }
            {
                const e = c.mtl_enc_begin(self.ctx);
                const gxp = MoeGatherXParams{ .n_embd = n_embd_u, .total_slots = M_u * @as(u32, @intCast(cfg.n_expert_used)) };
                const gxbufs = [_]*c.MtlBuf{ self.buf_cur, self.buf_moe_packed, self.buf_gdn_qkvz };
                const gxoffs = [_]u64{ 0, 0, 0 };
                c.mtl_enc_run(e, self.p_moe_gather_x_f16, &gxbufs, &gxoffs, 3, &gxp, @sizeOf(MoeGatherXParams), (n_embd_u + 511) / 512, gxp.total_slots, 1, 128, 1, 1);

                const mgup = MoeGateUpParams{
                    .n_embd = n_embd_u, .n_ff = @intCast(cfg.n_ff_exp),
                    .row_bytes_g = lg.moe_gate_exps.row_bytes, .row_bytes_u = lg.moe_up_exps.row_bytes,
                    .exp_bytes_g = lg.moe_gate_exps.exp_bytes, .exp_bytes_u = lg.moe_up_exps.exp_bytes,
                    .type_g = @intFromEnum(lg.moe_gate_exps.ggml_type), .type_u = @intFromEnum(lg.moe_up_exps.ggml_type),
                };
                const pipe = self.getSpecPipe(PipeKind.moe_gate_up_sgm, mgup.type_g, mgup.type_u);
                const bufs = [_]*c.MtlBuf{ lg.moe_gate_exps.buf, lg.moe_up_exps.buf, self.buf_gdn_qkvz, self.buf_moe_exp_cnt, self.buf_moe_exp_off, self.buf_moe_packed, self.buf_moe_act, self.buf_tables };
                const offs = [_]u64{ lg.moe_gate_exps.offset, lg.moe_up_exps.offset, 0, 0, 0, 0, 0, 0 };
                c.mtl_enc_run(e, pipe, &bufs, &offs, 8, &mgup, @sizeOf(MoeGateUpParams), (@as(u32, @intCast(cfg.n_ff_exp)) + 31) / 32, @intCast(cfg.n_expert), 1, 128, 1, 1);
                pb.moe_gate_up_ms += c.mtl_enc_commit_and_wait(e) * 1000.0;
            }
            {
                const e = c.mtl_enc_begin(self.ctx);
                const p_d = MoeSgmParams{ .cols = @intCast(cfg.n_ff_exp), .rows = n_embd_u, .row_bytes = lg.moe_down_exps.row_bytes, .exp_bytes = lg.moe_down_exps.exp_bytes };
                const pipe_d = self.getSpecPipe(PipeKind.moe_gemm_sgm, @intFromEnum(lg.moe_down_exps.ggml_type), 1);
                const dbufs = [_]*c.MtlBuf{ lg.moe_down_exps.buf, self.buf_moe_act, self.buf_moe_exp_cnt, self.buf_moe_exp_off, self.buf_moe_packed, self.buf_moe_slot_down, self.buf_tables };
                const doffs = [_]u64{ lg.moe_down_exps.offset, 0, 0, 0, 0, 0, 0 };
                c.mtl_enc_run(e, pipe_d, &dbufs, &doffs, 7, &p_d, @sizeOf(MoeSgmParams), (n_embd_u + 63) / 64, @intCast(cfg.n_expert), 1, 128, 1, 1);
                pb.moe_down_ms += c.mtl_enc_commit_and_wait(e) * 1000.0;
            }
            {
                const e = c.mtl_enc_begin(self.ctx);
                self.encodeSgmGemmOpt(e, lg.moe_gate_shexp, self.buf_cur, 0, self.buf_moe_sh_act, 0, self.buf_hc_inject, 0, M_u, 0, 0, 0, true);
                self.encodeSgmGemmOpt(e, lg.moe_up_shexp, self.buf_cur, 0, self.buf_moe_sh_up, 0, self.buf_hc_inject, 0, M_u, 0, 0, 0, true);
                const smp = SiluMulParams{ .n_ff = @intCast(cfg.n_ff_shexp), .M = M_u };
                const bufs = [_]*c.MtlBuf{ self.buf_moe_sh_act, self.buf_moe_sh_up };
                const offs = [_]u64{ 0, 0 };
                c.mtl_enc_run(e, self.p_silu_mul_b, &bufs, &offs, 2, &smp, @sizeOf(SiluMulParams), (@as(u32, @intCast(cfg.n_ff_shexp)) + 255) / 256, M_u, 1, 256, 1, 1);
                self.encodeSgmGemm(e, lg.moe_down_shexp, self.buf_moe_sh_act, 0, self.buf_moe_sh_down, 0, self.buf_hc_inject, 0, M_u, 0, 0, 0);
                const mrp = MoeReduceParams{ .n_embd = n_embd_u, .M = M_u };
                const rbufs = [_]*c.MtlBuf{ self.buf_moe_slot_down, self.buf_moe_sh_down, self.buf_moe_top_w, self.buf_moe_sh_gate, self.buf_hc_inject, self.buf_res_hc };
                const roffs = [_]u64{ 0, 0, 0, 0, 0, 0 };
                c.mtl_enc_run(e, self.p_moe_reduce_hc_grp, &rbufs, &roffs, 6, &mrp, @sizeOf(MoeReduceParams), (n_embd_u + 255) / 256, M_u, 1, 256, 1, 1);
                pb.moe_shexp_ms += c.mtl_enc_commit_and_wait(e) * 1000.0;
            }
        }
        _ = hc_mult_u;
        return pb;
    }

    pub fn profileBatch4(self: *MetalEngine) !ProfileBreakdown {
        const cfg = &self.cfg;
        var pb = ProfileBreakdown{};
        const M_u: u32 = 4;
        const n_embd_u: u32 = @intCast(cfg.n_embd);
        const hc_mult_u: u32 = @intCast(cfg.hc_mult);
        const hc_dim_u: u32 = n_embd_u * hc_mult_u;
        const key_dim: u32 = @intCast(cfg.ssm_state_size * cfg.ssm_n_k_heads);
        const val_dim: u32 = @intCast(cfg.ssm_state_size * cfg.ssm_n_v_heads);
        const conv_dim: u32 = key_dim * 2 + val_dim;
        const qkvz_stride: u32 = conv_dim + val_dim;
        const src_bank = self.bank;
        const dst_bank = self.bank ^ 1;

        for (self.layers, 0..) |*lg, il| {
            {
                const e = c.mtl_enc_begin(self.ctx);
                self.encodeHcMixBatch(e, lg.hc_attn_norm, lg.hc_attn_down_inject, lg.hc_attn_up, true, M_u);
                pb.hc_ms += c.mtl_enc_commit_and_wait(e) * 1000.0;
            }
            if (lg.is_recr) {
                const recr_idx: u64 = @intCast(cfg.recr_idx_of_layer[il]);
                const conv_hist_off = recr_idx * (cfg.ssm_conv_kernel - 1) * conv_dim * 4;
                const ssm_state_off = recr_idx * cfg.ssm_n_v_heads * cfg.ssm_state_size * cfg.ssm_state_size * 4;
                const save_qkvz_off = recr_idx * MAX_BATCH * qkvz_stride * 4;
                const save_conv_off = recr_idx * MAX_BATCH * conv_dim * 4;
                const save_ba_off = recr_idx * MAX_BATCH * 2 * cfg.ssm_n_v_heads * 4;
                {
                    const e = c.mtl_enc_begin(self.ctx);
                    self.encodeMatMulBatch(e, lg.gdn_qkv_gate, self.buf_cur, 0, self.buf_save_gdn_qkvz, save_qkvz_off, M_u);
                    self.encodeMatMulBatch(e, lg.gdn_beta_alpha, self.buf_cur, 0, self.buf_save_gdn_ba, save_ba_off, M_u);
                    pb.gdn_proj_ms += c.mtl_enc_commit_and_wait(e) * 1000.0;
                }
                {
                    const e = c.mtl_enc_begin(self.ctx);
                    const gcp = BatchGdnConvParams{ .conv_dim = conv_dim, .qkvz_stride = qkvz_stride, .kern = @intCast(cfg.ssm_conv_kernel), .M = M_u, .write_out = 1 };
                    const cbufs = [_]*c.MtlBuf{ self.buf_save_gdn_qkvz, self.buf_f32, self.buf_gdn_conv_hist[src_bank], self.buf_gdn_conv_hist[dst_bank], self.buf_save_gdn_conv_out };
                    const coffs = [_]u64{ save_qkvz_off, lg.gdn_conv1d, conv_hist_off, conv_hist_off, save_conv_off };
                    c.mtl_enc_run(e, self.p_gdn_conv_silu_b, &cbufs, &coffs, 5, &gcp, @sizeOf(BatchGdnConvParams), (conv_dim + 255) / 256, 1, 1, 256, 1, 1);
                    const l2p = BatchL2Params{ .head_dim = @intCast(cfg.ssm_state_size), .conv_dim = conv_dim, .eps = cfg.rms_eps };
                    const l2b = [_]*c.MtlBuf{self.buf_save_gdn_conv_out};
                    const l2o = [_]u64{save_conv_off};
                    c.mtl_enc_run(e, self.p_gdn_l2norm_qk_b, &l2b, &l2o, 1, &l2p, @sizeOf(BatchL2Params), @intCast(2 * cfg.ssm_n_k_heads), M_u, 1, 128, 1, 1);
                    const grp = BatchGdnRecParams{ .S = @intCast(cfg.ssm_state_size), .H_k = @intCast(cfg.ssm_n_k_heads), .H_v = @intCast(cfg.ssm_n_v_heads), .key_dim = key_dim, .conv_dim = conv_dim, .qkvz_stride = qkvz_stride, .M = M_u, .write_out = 1, .eps = cfg.rms_eps };
                    const rbufs = [_]*c.MtlBuf{ self.buf_save_gdn_conv_out, self.buf_save_gdn_qkvz, self.buf_save_gdn_ba, self.buf_f32, self.buf_f32, self.buf_f32, self.buf_gdn_ssm_state[src_bank], self.buf_gdn_ssm_state[dst_bank], self.buf_gdn_attn_out };
                    const roffs = [_]u64{ save_conv_off, save_qkvz_off, save_ba_off, lg.gdn_ssm_a, lg.gdn_dt_bias, lg.gdn_ssm_norm, ssm_state_off, ssm_state_off, 0 };
                    c.mtl_enc_run(e, self.p_gdn_rec_b, &rbufs, &roffs, 9, &grp, @sizeOf(BatchGdnRecParams), @intCast(cfg.ssm_n_v_heads), 4, 1, 128, 1, 1);
                    const nbufs = [_]*c.MtlBuf{ self.buf_gdn_attn_out, self.buf_save_gdn_qkvz, self.buf_f32 };
                    const noffs = [_]u64{ 0, save_qkvz_off, lg.gdn_ssm_norm };
                    c.mtl_enc_run(e, self.p_gdn_norm_gate_b, &nbufs, &noffs, 3, &grp, @sizeOf(BatchGdnRecParams), @intCast(cfg.ssm_n_v_heads), M_u, 1, 128, 1, 1);
                    pb.gdn_rec_ms += c.mtl_enc_commit_and_wait(e) * 1000.0;
                }
                {
                    const e = c.mtl_enc_begin(self.ctx);
                    self.encodeMatMulHcCombineBatch(e, lg.gdn_ssm_out, self.buf_gdn_attn_out, 0, M_u);
                    pb.gdn_proj_ms += c.mtl_enc_commit_and_wait(e) * 1000.0;
                }
            } else {
                const qsa_idx: u64 = @intCast(cfg.qsa_idx_of_layer[il]);
                const kv_layer_off = qsa_idx * self.max_ctx * kvTokenBytes(cfg);
                {
                    const e = c.mtl_enc_begin(self.ctx);
                    self.encodeMatMulBatch(e, lg.qsa_wq, self.buf_cur, 0, self.buf_qsa_qfull, 0, M_u);
                    self.encodeMatMulBatch(e, lg.qsa_wk, self.buf_cur, 0, self.buf_qsa_k, 0, M_u);
                    self.encodeMatMulBatch(e, lg.qsa_wv, self.buf_cur, 0, self.buf_qsa_v, 0, M_u);
                    self.encodeMatMulHcCombineBatch(e, lg.qsa_wo, self.buf_qsa_out, 0, M_u);
                    pb.qsa_proj_ms += c.mtl_enc_commit_and_wait(e) * 1000.0;
                }
                _ = kv_layer_off;
            }
            {
                const e = c.mtl_enc_begin(self.ctx);
                self.encodeHcMixBatch(e, lg.hc_ffn_norm, lg.hc_ffn_down_inject, lg.hc_ffn_up, true, M_u);
                pb.hc_ms += c.mtl_enc_commit_and_wait(e) * 1000.0;
            }
            {
                const e = c.mtl_enc_begin(self.ctx);
                self.encodeMatMulBatch(e, lg.moe_gate_inp, self.buf_cur, 0, self.buf_moe_router, 0, M_u);
                const mtp = MoeTopkParams{ .n_expert = @intCast(cfg.n_expert), .n_expert_used = @intCast(cfg.n_expert_used), .n_embd = n_embd_u };
                const bufs = [_]*c.MtlBuf{ self.buf_moe_router, self.buf_f32, self.buf_cur, self.buf_moe_top_idx, self.buf_moe_top_w, self.buf_moe_sh_gate };
                const offs = [_]u64{ 0, lg.moe_gate_inp_shexp, 0, 0, 0, 0 };
                c.mtl_enc_run(e, self.p_moe_top8_b, &bufs, &offs, 6, &mtp, @sizeOf(MoeTopkParams), 1, M_u, 1, 256, 1, 1);
                pb.moe_router_ms += c.mtl_enc_commit_and_wait(e) * 1000.0;
            }
            {
                const e = c.mtl_enc_begin(self.ctx);
                const mgup = MoeGateUpParams{ .n_embd = n_embd_u, .n_ff = @intCast(cfg.n_ff_exp), .row_bytes_g = lg.moe_gate_exps.row_bytes, .row_bytes_u = lg.moe_up_exps.row_bytes, .exp_bytes_g = lg.moe_gate_exps.exp_bytes, .exp_bytes_u = lg.moe_up_exps.exp_bytes, .type_g = @intFromEnum(lg.moe_gate_exps.ggml_type), .type_u = @intFromEnum(lg.moe_up_exps.ggml_type) };
                const bufs = [_]*c.MtlBuf{ lg.moe_gate_exps.buf, lg.moe_up_exps.buf, self.buf_cur, self.buf_moe_top_idx, self.buf_moe_act, self.buf_tables };
                const offs = [_]u64{ lg.moe_gate_exps.offset, lg.moe_up_exps.offset, 0, 0, 0, 0 };
                c.mtl_enc_run(e, lg.p_moe_gate_up_b.?, &bufs, &offs, 6, &mgup, @sizeOf(MoeGateUpParams), (@as(u32, @intCast(cfg.n_ff_exp)) + 3) / 4, @intCast(cfg.n_expert_used), M_u, 64, 1, 1);
                pb.moe_gate_up_ms += c.mtl_enc_commit_and_wait(e) * 1000.0;
            }
            {
                const e = c.mtl_enc_begin(self.ctx);
                const sbp = BatchShExpParams{ .n_embd = n_embd_u, .n_ff = @intCast(cfg.n_ff_shexp), .row_bytes_g = lg.moe_gate_shexp.row_bytes, .row_bytes_u = lg.moe_up_shexp.row_bytes, .M = M_u };
                const bufs = [_]*c.MtlBuf{ lg.moe_gate_shexp.buf, lg.moe_up_shexp.buf, self.buf_cur, self.buf_moe_sh_act, self.buf_tables };
                const offs = [_]u64{ lg.moe_gate_shexp.offset, lg.moe_up_shexp.offset, 0, 0, 0 };
                c.mtl_enc_run(e, lg.p_moe_shexp_gate_up_b.?, &bufs, &offs, 5, &sbp, @sizeOf(BatchShExpParams), (@as(u32, @intCast(cfg.n_ff_shexp)) + 1) / 2, 1, 1, 64, 1, 1);
                pb.moe_shexp_ms += c.mtl_enc_commit_and_wait(e) * 1000.0;
            }
            {
                const e = c.mtl_enc_begin(self.ctx);
                const mdp = MoeDownParams{ .n_ff = @intCast(cfg.n_ff_exp), .n_embd = n_embd_u, .row_bytes_d = lg.moe_down_exps.row_bytes, .exp_bytes_d = lg.moe_down_exps.exp_bytes, .type_d = @intFromEnum(lg.moe_down_exps.ggml_type), .row_bytes_sh = lg.moe_down_shexp.row_bytes, .type_sh = @intFromEnum(lg.moe_down_shexp.ggml_type) };
                const bufs = [_]*c.MtlBuf{ lg.moe_down_exps.buf, lg.moe_down_shexp.buf, self.buf_moe_act, self.buf_moe_sh_act, self.buf_moe_top_idx, self.buf_moe_top_w, self.buf_moe_sh_gate, self.buf_hc_inject, self.buf_res_hc, self.buf_tables };
                const offs = [_]u64{ lg.moe_down_exps.offset, lg.moe_down_shexp.offset, 0, 0, 0, 0, 0, 0, 0, 0 };
                c.mtl_enc_run(e, lg.p_moe_down_b.?, &bufs, &offs, 10, &mdp, @sizeOf(MoeDownParams), (n_embd_u + 7) / 8, M_u, 1, 64, 1, 1);
                pb.moe_down_ms += c.mtl_enc_commit_and_wait(e) * 1000.0;
            }
        }
        {
            const e = c.mtl_enc_begin(self.ctx);
            self.encodeHcMixBatch(e, self.hc_head_norm, self.hc_head_down, self.hc_head_up, false, M_u);
            pb.hc_ms += c.mtl_enc_commit_and_wait(e) * 1000.0;
        }
        {
            const e = c.mtl_enc_begin(self.ctx);
            self.encodeMatMulBatch(e, self.output, self.buf_cur, 0, self.buf_logits, 0, M_u);
            pb.lm_head_ms += c.mtl_enc_commit_and_wait(e) * 1000.0;
        }
        _ = hc_dim_u;
        return pb;
    }

    pub fn profileOneToken(self: *MetalEngine, token_id: u32) !ProfileBreakdown {
        const cfg = &self.cfg;
        const pos = self.pos;
        self.tok_history[pos] = token_id;
        var pb = ProfileBreakdown{};

        const n_embd: usize = cfg.n_embd;
        const hc_mult: usize = cfg.hc_mult;
        const n_embd_u: u32 = @intCast(n_embd);
        const hc_mult_u: u32 = @intCast(hc_mult);
        const hc_dim: u32 = n_embd_u * hc_mult_u;
        const key_dim: u32 = @intCast(cfg.ssm_state_size * cfg.ssm_n_k_heads);
        const val_dim: u32 = @intCast(cfg.ssm_state_size * cfg.ssm_n_v_heads);
        const conv_dim: u32 = key_dim * 2 + val_dim;

        for (self.layers, 0..) |*lg, il| {
            if (lg.has_ple) {
                const e = c.mtl_enc_begin(self.ctx);
                self.encodeMatVec(e, lg.ple_key, self.buf_ple_emb, 0, self.buf_moe_slot_down, 0);
                self.encodeMatVec(e, lg.ple_value, self.buf_ple_emb, 0, self.buf_ple_val, 0);
                pb.ple_ms += c.mtl_enc_commit_and_wait(e) * 1000.0;
            }
            {
                const e = c.mtl_enc_begin(self.ctx);
                self.encodeHcMix(e, lg.hc_attn_norm, lg.hc_attn_down_inject, lg.hc_attn_up, true);
                pb.hc_ms += c.mtl_enc_commit_and_wait(e) * 1000.0;
            }
            if (lg.is_recr) {
                const recr_idx: u64 = @intCast(cfg.recr_idx_of_layer[il]);
                const conv_hist_off = recr_idx * (cfg.ssm_conv_kernel - 1) * conv_dim * 4;
                const ssm_state_off = recr_idx * cfg.ssm_n_v_heads * cfg.ssm_state_size * cfg.ssm_state_size * 4;

                {
                    const e = c.mtl_enc_begin(self.ctx);
                    self.encodeMatVec(e, lg.gdn_qkv_gate, self.buf_cur, 0, self.buf_gdn_qkvz, 0);
                    self.encodeMatVec(e, lg.gdn_beta_alpha, self.buf_cur, 0, self.buf_gdn_ba, 0);
                    pb.gdn_proj_ms += c.mtl_enc_commit_and_wait(e) * 1000.0;
                }
                {
                    const e = c.mtl_enc_begin(self.ctx);
                    const gcp = GdnConvParams{ .conv_dim = conv_dim, .kern = @intCast(cfg.ssm_conv_kernel) };
                    c.mtl_enc_set_pipe(e, self.p_gdn_conv_silu);
                    c.mtl_enc_set_buf(e, self.buf_gdn_qkvz, 0, 0);
                    c.mtl_enc_set_buf(e, self.buf_f32, lg.gdn_conv1d, 1);
                    c.mtl_enc_set_buf(e, self.buf_gdn_conv_hist[self.bank], conv_hist_off, 2);
                    c.mtl_enc_set_buf(e, self.buf_gdn_conv_out, 0, 3);
                    c.mtl_enc_set_bytes(e, &gcp, @sizeOf(GdnConvParams), 4);
                    c.mtl_enc_dispatch(e, (conv_dim + 255) / 256, 1, 1, 256, 1, 1);

                    const l2p = L2NormParams{ .head_dim = @intCast(cfg.ssm_state_size), .eps = cfg.rms_eps };
                    c.mtl_enc_set_pipe(e, self.p_gdn_l2norm_qk);
                    c.mtl_enc_set_buf(e, self.buf_gdn_conv_out, 0, 0);
                    c.mtl_enc_set_bytes(e, &l2p, @sizeOf(L2NormParams), 1);
                    c.mtl_enc_dispatch(e, @intCast(2 * cfg.ssm_n_k_heads), 1, 1, 128, 1, 1);

                    const grp = GdnRecParams{
                        .S = @intCast(cfg.ssm_state_size),
                        .H_k = @intCast(cfg.ssm_n_k_heads),
                        .H_v = @intCast(cfg.ssm_n_v_heads),
                        .key_dim = key_dim,
                        .eps = cfg.rms_eps,
                    };
                    c.mtl_enc_set_pipe(e, self.p_gdn_rec_norm_gate);
                    c.mtl_enc_set_buf(e, self.buf_gdn_conv_out, 0, 0);
                    c.mtl_enc_set_buf(e, self.buf_gdn_qkvz, conv_dim * 4, 1);
                    c.mtl_enc_set_buf(e, self.buf_gdn_ba, 0, 2);
                    c.mtl_enc_set_buf(e, self.buf_f32, lg.gdn_ssm_a, 3);
                    c.mtl_enc_set_buf(e, self.buf_f32, lg.gdn_dt_bias, 4);
                    c.mtl_enc_set_buf(e, self.buf_f32, lg.gdn_ssm_norm, 5);
                    c.mtl_enc_set_buf(e, self.buf_gdn_ssm_state[self.bank], ssm_state_off, 6);
                    c.mtl_enc_set_buf(e, self.buf_gdn_attn_out, 0, 7);
                    c.mtl_enc_set_bytes(e, &grp, @sizeOf(GdnRecParams), 8);
                    c.mtl_enc_dispatch(e, @intCast(cfg.ssm_n_v_heads), 1, 1, 128, 1, 1);
                    pb.gdn_rec_ms += c.mtl_enc_commit_and_wait(e) * 1000.0;
                }
                {
                    const e = c.mtl_enc_begin(self.ctx);
                    self.encodeMatVecHcCombine(e, lg.gdn_ssm_out, self.buf_gdn_attn_out, 0);
                    pb.gdn_proj_ms += c.mtl_enc_commit_and_wait(e) * 1000.0;
                }
            } else {
                const qsa_idx: u64 = @intCast(cfg.qsa_idx_of_layer[il]);
                const kv_layer_off = qsa_idx * self.max_ctx * kvTokenBytes(cfg);
                {
                    const e = c.mtl_enc_begin(self.ctx);
                    self.encodeMatVec(e, lg.qsa_wq, self.buf_cur, 0, self.buf_qsa_qfull, 0);
                    self.encodeMatVec(e, lg.qsa_wk, self.buf_cur, 0, self.buf_qsa_k, 0);
                    self.encodeMatVec(e, lg.qsa_wv, self.buf_cur, 0, self.buf_qsa_v, 0);
                    pb.qsa_proj_ms += c.mtl_enc_commit_and_wait(e) * 1000.0;
                }
                {
                    const e = c.mtl_enc_begin(self.ctx);
                    self.encodeQsaAttnSingle(e, self.buf_kv_k, self.buf_kv_v, kv_layer_off, pos + 1);
                    pb.qsa_attn_ms += c.mtl_enc_commit_and_wait(e) * 1000.0;
                }
                {
                    const e = c.mtl_enc_begin(self.ctx);
                    self.encodeMatVecHcCombine(e, lg.qsa_wo, self.buf_qsa_out, 0);
                    pb.qsa_proj_ms += c.mtl_enc_commit_and_wait(e) * 1000.0;
                }
            }
            {
                const e = c.mtl_enc_begin(self.ctx);
                self.encodeHcMix(e, lg.hc_ffn_norm, lg.hc_ffn_down_inject, lg.hc_ffn_up, true);
                pb.hc_ms += c.mtl_enc_commit_and_wait(e) * 1000.0;
            }
            {
                const e = c.mtl_enc_begin(self.ctx);
                self.encodeMatVec(e, lg.moe_gate_inp, self.buf_cur, 0, self.buf_moe_router, 0);
                const mtp = MoeTopkParams{ .n_expert = @intCast(cfg.n_expert), .n_expert_used = @intCast(cfg.n_expert_used), .n_embd = n_embd_u };
                c.mtl_enc_set_pipe(e, self.p_moe_top8_shgate);
                c.mtl_enc_set_buf(e, self.buf_moe_router, 0, 0);
                c.mtl_enc_set_buf(e, self.buf_f32, lg.moe_gate_inp_shexp, 1);
                c.mtl_enc_set_buf(e, self.buf_cur, 0, 2);
                c.mtl_enc_set_buf(e, self.buf_moe_top_idx, 0, 3);
                c.mtl_enc_set_buf(e, self.buf_moe_top_w, 0, 4);
                c.mtl_enc_set_buf(e, self.buf_moe_sh_gate, 0, 5);
                c.mtl_enc_set_bytes(e, &mtp, @sizeOf(MoeTopkParams), 6);
                c.mtl_enc_dispatch(e, 1, 1, 1, 256, 1, 1);
                pb.moe_router_ms += c.mtl_enc_commit_and_wait(e) * 1000.0;
            }
            {
                const e = c.mtl_enc_begin(self.ctx);
                const mgup = MoeGateUpParams{
                    .n_embd = n_embd_u, .n_ff = @intCast(cfg.n_ff_exp),
                    .row_bytes_g = lg.moe_gate_exps.row_bytes, .row_bytes_u = lg.moe_up_exps.row_bytes,
                    .exp_bytes_g = lg.moe_gate_exps.exp_bytes, .exp_bytes_u = lg.moe_up_exps.exp_bytes,
                    .type_g = @intFromEnum(lg.moe_gate_exps.ggml_type), .type_u = @intFromEnum(lg.moe_up_exps.ggml_type),
                };
                c.mtl_enc_set_pipe(e, lg.p_moe_gate_up.?);
                c.mtl_enc_set_buf(e, lg.moe_gate_exps.buf, lg.moe_gate_exps.offset, 0);
                c.mtl_enc_set_buf(e, lg.moe_up_exps.buf, lg.moe_up_exps.offset, 1);
                c.mtl_enc_set_buf(e, self.buf_cur, 0, 2);
                c.mtl_enc_set_buf(e, self.buf_moe_top_idx, 0, 3);
                c.mtl_enc_set_buf(e, self.buf_moe_act, 0, 4);
                c.mtl_enc_set_buf(e, self.buf_tables, 0, 5);
                c.mtl_enc_set_bytes(e, &mgup, @sizeOf(MoeGateUpParams), 6);
                c.mtl_enc_dispatch(e, (@as(u32, @intCast(cfg.n_ff_exp)) + 3) / 4, @intCast(cfg.n_expert_used), 1, 64, 1, 1);
                pb.moe_gate_up_ms += c.mtl_enc_commit_and_wait(e) * 1000.0;
            }
            {
                const e = c.mtl_enc_begin(self.ctx);
                const sgup = MoeGateUpParams{
                    .n_embd = n_embd_u, .n_ff = @intCast(cfg.n_ff_shexp),
                    .row_bytes_g = lg.moe_gate_shexp.row_bytes, .row_bytes_u = lg.moe_up_shexp.row_bytes,
                    .exp_bytes_g = 0, .exp_bytes_u = 0,
                    .type_g = @intFromEnum(lg.moe_gate_shexp.ggml_type), .type_u = @intFromEnum(lg.moe_up_shexp.ggml_type),
                };
                c.mtl_enc_set_pipe(e, lg.p_moe_shexp_gate_up.?);
                c.mtl_enc_set_buf(e, lg.moe_gate_shexp.buf, lg.moe_gate_shexp.offset, 0);
                c.mtl_enc_set_buf(e, lg.moe_up_shexp.buf, lg.moe_up_shexp.offset, 1);
                c.mtl_enc_set_buf(e, self.buf_cur, 0, 2);
                c.mtl_enc_set_buf(e, self.buf_moe_sh_act, 0, 3);
                c.mtl_enc_set_buf(e, self.buf_tables, 0, 4);
                c.mtl_enc_set_bytes(e, &sgup, @sizeOf(MoeGateUpParams), 5);
                c.mtl_enc_dispatch(e, (@as(u32, @intCast(cfg.n_ff_shexp)) + 3) / 4, 1, 1, 64, 1, 1);
                pb.moe_shexp_ms += c.mtl_enc_commit_and_wait(e) * 1000.0;
            }
            {
                const e = c.mtl_enc_begin(self.ctx);
                const mdp = MoeDownParams{
                    .n_ff = @intCast(cfg.n_ff_exp), .n_embd = n_embd_u,
                    .row_bytes_d = lg.moe_down_exps.row_bytes, .exp_bytes_d = lg.moe_down_exps.exp_bytes,
                    .type_d = @intFromEnum(lg.moe_down_exps.ggml_type),
                    .row_bytes_sh = lg.moe_down_shexp.row_bytes, .type_sh = @intFromEnum(lg.moe_down_shexp.ggml_type),
                };
                c.mtl_enc_set_pipe(e, lg.p_moe_down.?);
                c.mtl_enc_set_buf(e, lg.moe_down_exps.buf, lg.moe_down_exps.offset, 0);
                c.mtl_enc_set_buf(e, lg.moe_down_shexp.buf, lg.moe_down_shexp.offset, 1);
                c.mtl_enc_set_buf(e, self.buf_moe_act, 0, 2);
                c.mtl_enc_set_buf(e, self.buf_moe_sh_act, 0, 3);
                c.mtl_enc_set_buf(e, self.buf_moe_top_idx, 0, 4);
                c.mtl_enc_set_buf(e, self.buf_moe_top_w, 0, 5);
                c.mtl_enc_set_buf(e, self.buf_moe_sh_gate, 0, 6);
                c.mtl_enc_set_buf(e, self.buf_hc_inject, 0, 7);
                c.mtl_enc_set_buf(e, self.buf_res_hc, 0, 8);
                c.mtl_enc_set_buf(e, self.buf_tables, 0, 9);
                c.mtl_enc_set_bytes(e, &mdp, @sizeOf(MoeDownParams), 10);
                c.mtl_enc_dispatch(e, (n_embd_u + 7) / 8, 1, 1, 64, 1, 1);
                pb.moe_down_ms += c.mtl_enc_commit_and_wait(e) * 1000.0;
            }
        }
        {
            const e = c.mtl_enc_begin(self.ctx);
            self.encodeHcMix(e, self.hc_head_norm, self.hc_head_down, self.hc_head_up, false);
            pb.hc_ms += c.mtl_enc_commit_and_wait(e) * 1000.0;
        }
        {
            const e = c.mtl_enc_begin(self.ctx);
            self.encodeMatVec(e, self.output, self.buf_cur, 0, self.buf_logits, 0);
            pb.lm_head_ms += c.mtl_enc_commit_and_wait(e) * 1000.0;
        }
        _ = hc_dim;
        return pb;
    }

    /// Maintain QSA Lightning Indexer raw + pooled block keys for [base_pos .. base_pos + M - 1].
    fn encodeQsaIdxUpdateKeys(
        self: *MetalEngine,
        enc: *c.MtlEnc,
        lg: *const LayerGpu,
        qsa_idx: u64,
        base_pos: usize,
        M_u: u32,
        is_prefill_sgm: bool,
        x_f16_ready: bool,
    ) void {
        if (!self.has_qsa_indexer or !lg.has_qsa_idx) return;
        const cfg = &self.cfg;
        const idx_dim_u: u32 = @intCast(cfg.idx_head_dim);
        const kpool_u: u32 = @intCast(cfg.idx_kpool);
        const raw_layer_off: u64 = qsa_idx * self.max_ctx * cfg.idx_head_dim * 2;
        const pool_layer_off: u64 = qsa_idx * self.idx_max_blocks * cfg.idx_head_dim * 2;

        // 1. Project idx_k = cur @ idx_k_proj^T -> buf_idx_k_tmp [M][128]
        if (M_u == 1) {
            self.encodeMatVec(enc, lg.qsa_idx_k_proj, self.buf_cur, 0, self.buf_idx_k_tmp, 0);
        } else if (is_prefill_sgm) {
            self.encodeSgmGemmOpt(enc, lg.qsa_idx_k_proj, self.buf_cur, 0, self.buf_idx_k_tmp, 0, self.buf_hc_inject, 0, M_u, 0, 0, 0, x_f16_ready);
        } else {
            self.encodeMatMulBatch(enc, lg.qsa_idx_k_proj, self.buf_cur, 0, self.buf_idx_k_tmp, 0, M_u);
        }

        // 2. Store raw FP16 idx_k into buf_idx_k_raw[qsa_idx][base_pos .. base_pos + M]
        const sp = QsaIdxStoreParams{
            .idx_dim = idx_dim_u,
            .kpool = kpool_u,
            .rope_dim = @intCast(cfg.rope_dim),
            .base_pos = @intCast(base_pos),
            .M = M_u,
            .eps = cfg.rms_eps,
        };
        const sbufs = [_]*c.MtlBuf{ self.buf_idx_k_tmp, self.buf_idx_k_raw };
        const soffs = [_]u64{ 0, raw_layer_off };
        c.mtl_enc_run(enc, self.p_qsa_idx_store_raw, &sbufs, &soffs, 2, &sp, @sizeOf(QsaIdxStoreParams), M_u, 1, 1, idx_dim_u, 1, 1);

        // 3. Pool any newly completed kpool-token blocks!
        const first_blk: usize = base_pos / cfg.idx_kpool;
        const end_blk: usize = (base_pos + @as(usize, M_u)) / cfg.idx_kpool;
        if (end_blk > first_blk) {
            const n_blks: u32 = @intCast(end_blk - first_blk);
            const pp = QsaIdxPoolParams{
                .idx_dim = idx_dim_u,
                .kpool = kpool_u,
                .rope_dim = @intCast(cfg.rope_dim),
                .first_blk = @intCast(first_blk),
                .eps = cfg.rms_eps,
            };
            const pbufs = [_]*c.MtlBuf{ self.buf_idx_k_raw, self.buf_f32, self.buf_f32, self.buf_idx_k_pooled };
            const poffs = [_]u64{ raw_layer_off, lg.qsa_idx_k_norm, self.rope_inv_freq_off, pool_layer_off };
            c.mtl_enc_run(enc, self.p_qsa_idx_pool_blocks, &pbufs, &poffs, 4, &pp, @sizeOf(QsaIdxPoolParams), n_blks, 1, 1, idx_dim_u, 1, 1);
        }
    }

    /// Run QSA Lightning Indexer scoring & Top-512 block selection for [base_pos .. base_pos + M - 1].
    /// Returns true if sparse attention should be used (seq_len > idx_top_k), false for exact dense attention.
    fn encodeQsaIdxSelect(
        self: *MetalEngine,
        enc: *c.MtlEnc,
        lg: *const LayerGpu,
        qsa_idx: u64,
        base_pos: usize,
        M_u: u32,
        group_size: u32,
        is_prefill_sgm: bool,
        x_f16_ready: bool,
    ) bool {
        if (!self.has_qsa_indexer or !lg.has_qsa_idx) return false;
        const cfg = &self.cfg;
        const max_pos: usize = base_pos + @as(usize, M_u);
        const n_complete: usize = max_pos / cfg.idx_kpool;
        if (n_complete <= self.idx_max_sel_blks) return false;

        const idx_heads_u: u32 = @intCast(cfg.idx_n_head);
        const idx_dim_u: u32 = @intCast(cfg.idx_head_dim);
        const pool_layer_off: u64 = qsa_idx * self.idx_max_blocks * cfg.idx_head_dim * 2;

        // 1. Project idx_q = cur @ idx_q_proj^T -> buf_idx_q_tmp [M][4 * 128]
        if (M_u == 1) {
            self.encodeMatVec(enc, lg.qsa_idx_q_proj, self.buf_cur, 0, self.buf_idx_q_tmp, 0);
        } else if (is_prefill_sgm) {
            self.encodeSgmGemmOpt(enc, lg.qsa_idx_q_proj, self.buf_cur, 0, self.buf_idx_q_tmp, 0, self.buf_hc_inject, 0, M_u, 0, 0, 0, x_f16_ready);
        } else {
            self.encodeMatMulBatch(enc, lg.qsa_idx_q_proj, self.buf_cur, 0, self.buf_idx_q_tmp, 0, M_u);
        }

        // 2. RMSNorm + NeoX RoPE + 1/sqrt(128) scale -> FP16 buf_idx_q_f16
        const qp = QsaIdxQPrepParams{
            .idx_heads = idx_heads_u,
            .idx_dim = idx_dim_u,
            .rope_dim = @intCast(cfg.rope_dim),
            .base_pos = @intCast(base_pos),
            .eps = cfg.rms_eps,
        };
        const qbufs = [_]*c.MtlBuf{ self.buf_idx_q_tmp, self.buf_f32, self.buf_f32, self.buf_idx_q_f16 };
        const qoffs = [_]u64{ 0, lg.qsa_idx_q_norm, self.rope_inv_freq_off, 0 };
        c.mtl_enc_run(enc, self.p_qsa_idx_q_prep, &qbufs, &qoffs, 4, &qp, @sizeOf(QsaIdxQPrepParams), idx_heads_u, M_u, 1, idx_dim_u, 1, 1);

        // 3. Fast histogram Top-512 block selector per Q-group
        const n_groups: u32 = (M_u + group_size - 1) / group_size;
        const selp = QsaIdxSelectParams{
            .idx_dim = idx_dim_u,
            .kpool = @intCast(cfg.idx_kpool),
            .base_pos = @intCast(base_pos),
            .M = M_u,
            .group_size = group_size,
            .max_sel_blks = @intCast(self.idx_max_sel_blks),
        };
        const selbufs = [_]*c.MtlBuf{ self.buf_idx_q_f16, self.buf_idx_k_pooled, self.buf_idx_sel_blks, self.buf_idx_sel_cnts };
        const seloffs = [_]u64{ 0, pool_layer_off, 0, 0 };
        c.mtl_enc_run(enc, self.p_qsa_idx_select_top512, &selbufs, &seloffs, 4, &selp, @sizeOf(QsaIdxSelectParams), n_groups, 1, 1, 256, 1, 1);
        return true;
    }

    /// Adaptive single-token Q8_0 QSA Attention + Gate:
    /// - `seq_len < 512`: 1-dispatch zero-barrier warp attention (`k_qsa_attn_gate`)
    /// - `seq_len >= 512`: FlashDecoding Split-K (`k_qsa_attn_splitk` + `k_qsa_attn_reduce`, up to 256 concurrent warps!)
    fn encodeQsaAttnSingle(self: *MetalEngine, enc: *c.MtlEnc, kv_k_buf: *c.MtlBuf, kv_v_buf: *c.MtlBuf, kv_layer_off: u64, seq_len: usize) void {
        const cfg = &self.cfg;
        if (seq_len >= 512) {
            const n_splits: u32 = @intCast(@min(QSA_MAX_SPLITS, (seq_len + 255) / 256));
            const sp = QsaSplitParams{
                .n_head = @intCast(cfg.n_head),
                .n_head_kv = @intCast(cfg.n_head_kv),
                .head_dim = @intCast(cfg.head_dim),
                .seq_len = @intCast(seq_len),
                .n_splits = n_splits,
            };
            const sbufs = [_]*c.MtlBuf{ self.buf_qsa_q, kv_k_buf, kv_v_buf, self.buf_qsa_split };
            const soffs = [_]u64{ 0, kv_layer_off, kv_layer_off, 0 };
            c.mtl_enc_run(enc, self.p_qsa_attn_splitk, &sbufs, &soffs, 4, &sp, @sizeOf(QsaSplitParams), @intCast(cfg.n_head), n_splits, 1, 32, 1, 1);

            const rbufs = [_]*c.MtlBuf{ self.buf_qsa_split, self.buf_qsa_gate, self.buf_qsa_out };
            const roffs = [_]u64{ 0, 0, 0 };
            c.mtl_enc_run(enc, self.p_qsa_attn_reduce, &rbufs, &roffs, 3, &sp, @sizeOf(QsaSplitParams), @intCast(cfg.n_head), 1, 1, 32, 1, 1);
        } else {
            const qap = QsaAttnParams{
                .n_head = @intCast(cfg.n_head),
                .n_head_kv = @intCast(cfg.n_head_kv),
                .head_dim = @intCast(cfg.head_dim),
                .seq_len = @intCast(seq_len),
            };
            const abufs = [_]*c.MtlBuf{ self.buf_qsa_q, self.buf_qsa_gate, kv_k_buf, kv_v_buf, self.buf_qsa_out };
            const aoffs = [_]u64{ 0, 0, kv_layer_off, kv_layer_off, 0 };
            c.mtl_enc_run(enc, self.p_qsa_attn_gate, &abufs, &aoffs, 5, &qap, @sizeOf(QsaAttnParams), @intCast(cfg.n_head), 1, 1, 32, 1, 1);
        }
    }

    fn encodeQsaAttnSingleSparse(self: *MetalEngine, enc: *c.MtlEnc, kv_k_buf: *c.MtlBuf, kv_v_buf: *c.MtlBuf, kv_layer_off: u64, seq_len: usize) void {
        const cfg = &self.cfg;
        const n_splits: u32 = @intCast(@min(QSA_MAX_SPLITS, (cfg.idx_top_k + 255) / 256));
        const ssp = QsaSparseSplitParams{
            .n_head = @intCast(cfg.n_head),
            .n_head_kv = @intCast(cfg.n_head_kv),
            .head_dim = @intCast(cfg.head_dim),
            .seq_len = @intCast(seq_len),
            .n_splits = n_splits,
            .kpool = @intCast(cfg.idx_kpool),
        };
        const sbufs = [_]*c.MtlBuf{ self.buf_qsa_q, kv_k_buf, kv_v_buf, self.buf_idx_sel_blks, self.buf_idx_sel_cnts, self.buf_qsa_split };
        const soffs = [_]u64{ 0, kv_layer_off, kv_layer_off, 0, 0, 0 };
        c.mtl_enc_run(enc, self.p_qsa_attn_sparse_splitk, &sbufs, &soffs, 6, &ssp, @sizeOf(QsaSparseSplitParams), @intCast(cfg.n_head), n_splits, 1, 32, 1, 1);

        const sp = QsaSplitParams{
            .n_head = @intCast(cfg.n_head),
            .n_head_kv = @intCast(cfg.n_head_kv),
            .head_dim = @intCast(cfg.head_dim),
            .seq_len = @intCast(seq_len),
            .n_splits = n_splits,
        };
        const rbufs = [_]*c.MtlBuf{ self.buf_qsa_split, self.buf_qsa_gate, self.buf_qsa_out };
        const roffs = [_]u64{ 0, 0, 0 };
        c.mtl_enc_run(enc, self.p_qsa_attn_reduce, &rbufs, &roffs, 3, &sp, @sizeOf(QsaSplitParams), @intCast(cfg.n_head), 1, 1, 32, 1, 1);
    }

    fn encodeSingleLayerToken(self: *MetalEngine, enc_ptr: **c.MtlEnc, gpu_s_acc: *f64, il: usize, pos: usize) void {
        var enc = enc_ptr.*;
        const cfg = &self.cfg;
        const lg = &self.layers[il];
        const n_embd_u: u32 = @intCast(cfg.n_embd);
        const hc_mult_u: u32 = @intCast(cfg.hc_mult);
        const hc_dim: u32 = n_embd_u * hc_mult_u;
        const key_dim: u32 = @intCast(cfg.ssm_state_size * cfg.ssm_n_k_heads);
        const val_dim: u32 = @intCast(cfg.ssm_state_size * cfg.ssm_n_v_heads);
        const conv_dim: u32 = key_dim * 2 + val_dim;

        if (lg.has_ple) {
            const b_pk = self.buf_moe_slot_down;
            const b_pg = self.buf_gdn_qkvz;
            const b_pn = self.buf_qsa_qfull;
            self.encodeMatVec(enc, lg.ple_key, self.buf_ple_emb, 0, b_pk, 0);
            self.encodeMatVec(enc, lg.ple_value, self.buf_ple_emb, 0, self.buf_ple_val, 0);

            const ple_hist_len: u32 = @intCast((cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size);
            const pp = PleParams{
                .n_embd = n_embd_u,
                .hc_dim = hc_dim,
                .kern = @intCast(cfg.ple_conv_kernel),
                .dil = @intCast(cfg.ple_ngram_size),
                .hist_len = ple_hist_len,
                .eps = cfg.rms_eps,
            };
            c.mtl_enc_set_pipe(enc, self.p_ple_gate_norm);
            c.mtl_enc_set_buf(enc, b_pk, 0, 0);
            c.mtl_enc_set_buf(enc, self.buf_ple_val, 0, 1);
            c.mtl_enc_set_buf(enc, self.buf_res_hc, 0, 2);
            c.mtl_enc_set_buf(enc, self.buf_f32, lg.ple_norm_key, 3);
            c.mtl_enc_set_buf(enc, self.buf_f32, lg.ple_norm_query, 4);
            c.mtl_enc_set_buf(enc, self.buf_f32, lg.ple_norm_conv, 5);
            c.mtl_enc_set_buf(enc, b_pg, 0, 6);
            c.mtl_enc_set_buf(enc, b_pn, 0, 7);
            c.mtl_enc_set_bytes(enc, &pp, @sizeOf(PleParams), 8);
            c.mtl_enc_dispatch(enc, hc_mult_u, 1, 1, 256, 1, 1);

            c.mtl_enc_set_pipe(enc, self.p_ple_conv_add);
            c.mtl_enc_set_buf(enc, b_pg, 0, 0);
            c.mtl_enc_set_buf(enc, b_pn, 0, 1);
            c.mtl_enc_set_buf(enc, self.buf_f32, lg.ple_conv1d, 2);
            c.mtl_enc_set_buf(enc, self.buf_ple_conv_hist[self.bank], 0, 3);
            c.mtl_enc_set_buf(enc, self.buf_res_hc, 0, 4);
            c.mtl_enc_set_bytes(enc, &pp, @sizeOf(PleParams), 5);
            c.mtl_enc_dispatch(enc, (hc_dim + 255) / 256, 1, 1, 256, 1, 1);
        }

        self.encodeHcMix(enc, lg.hc_attn_norm, lg.hc_attn_down_inject, lg.hc_attn_up, true);
        if (self.dflash2) |*df| {
            if (df.tapIndexForLayer(il)) |ti| {
                df.encodeCaptureTap(@ptrCast(enc), ti, @ptrCast(self.buf_cur), 1);
            }
        }

        if (lg.is_recr) {
            const recr_idx: u64 = @intCast(cfg.recr_idx_of_layer[il]);
            const conv_buf = self.buf_gdn_conv_hist[self.bank];
            const ssm_buf = self.buf_gdn_ssm_state[self.bank];
            const conv_hist_off = recr_idx * (cfg.ssm_conv_kernel - 1) * conv_dim * 4;
            const ssm_state_off = recr_idx * cfg.ssm_n_v_heads * cfg.ssm_state_size * cfg.ssm_state_size * 4;

            self.encodeMatVec(enc, lg.gdn_qkv_gate, self.buf_cur, 0, self.buf_gdn_qkvz, 0);
            self.encodeMatVec(enc, lg.gdn_beta_alpha, self.buf_cur, 0, self.buf_gdn_ba, 0);

            const gcp = GdnConvParams{ .conv_dim = conv_dim, .kern = @intCast(cfg.ssm_conv_kernel) };
            c.mtl_enc_set_pipe(enc, self.p_gdn_conv_silu);
            c.mtl_enc_set_buf(enc, self.buf_gdn_qkvz, 0, 0);
            c.mtl_enc_set_buf(enc, self.buf_f32, lg.gdn_conv1d, 1);
            c.mtl_enc_set_buf(enc, conv_buf, conv_hist_off, 2);
            c.mtl_enc_set_buf(enc, self.buf_gdn_conv_out, 0, 3);
            c.mtl_enc_set_bytes(enc, &gcp, @sizeOf(GdnConvParams), 4);
            c.mtl_enc_dispatch(enc, (conv_dim + 255) / 256, 1, 1, 256, 1, 1);

            const l2p = L2NormParams{ .head_dim = @intCast(cfg.ssm_state_size), .eps = cfg.rms_eps };
            c.mtl_enc_set_pipe(enc, self.p_gdn_l2norm_qk);
            c.mtl_enc_set_buf(enc, self.buf_gdn_conv_out, 0, 0);
            c.mtl_enc_set_bytes(enc, &l2p, @sizeOf(L2NormParams), 1);
            c.mtl_enc_dispatch(enc, @intCast(2 * cfg.ssm_n_k_heads), 1, 1, 128, 1, 1);

            const grp = GdnRecParams{
                .S = @intCast(cfg.ssm_state_size),
                .H_k = @intCast(cfg.ssm_n_k_heads),
                .H_v = @intCast(cfg.ssm_n_v_heads),
                .key_dim = key_dim,
                .eps = cfg.rms_eps,
            };
            c.mtl_enc_set_pipe(enc, self.p_gdn_rec_norm_gate);
            c.mtl_enc_set_buf(enc, self.buf_gdn_conv_out, 0, 0);
            c.mtl_enc_set_buf(enc, self.buf_gdn_qkvz, conv_dim * 4, 1);
            c.mtl_enc_set_buf(enc, self.buf_gdn_ba, 0, 2);
            c.mtl_enc_set_buf(enc, self.buf_f32, lg.gdn_ssm_a, 3);
            c.mtl_enc_set_buf(enc, self.buf_f32, lg.gdn_dt_bias, 4);
            c.mtl_enc_set_buf(enc, self.buf_f32, lg.gdn_ssm_norm, 5);
            c.mtl_enc_set_buf(enc, ssm_buf, ssm_state_off, 6);
            c.mtl_enc_set_buf(enc, self.buf_gdn_attn_out, 0, 7);
            c.mtl_enc_set_bytes(enc, &grp, @sizeOf(GdnRecParams), 8);
            c.mtl_enc_dispatch(enc, @intCast(cfg.ssm_n_v_heads), 1, 1, 128, 1, 1);

            self.encodeMatVecHcCombine(enc, lg.gdn_ssm_out, self.buf_gdn_attn_out, 0);
        } else {
            const qsa_idx: u64 = @intCast(cfg.qsa_idx_of_layer[il]);
            const kv_k_buf = self.buf_kv_k;
            const kv_v_buf = self.buf_kv_v;
            const kv_layer_off = qsa_idx * self.max_ctx * kvTokenBytes(cfg);

            self.encodeQsaIdxUpdateKeys(enc, lg, qsa_idx, pos, 1, false, false);
            const use_sparse = self.encodeQsaIdxSelect(enc, lg, qsa_idx, pos, 1, 1, false, false);

            self.encodeMatVec(enc, lg.qsa_wq, self.buf_cur, 0, self.buf_qsa_qfull, 0);
            self.encodeMatVec(enc, lg.qsa_wk, self.buf_cur, 0, self.buf_qsa_k, 0);
            self.encodeMatVec(enc, lg.qsa_wv, self.buf_cur, 0, self.buf_qsa_v, 0);

            const qpp = QsaPrepParams{
                .n_head = @intCast(cfg.n_head),
                .n_head_kv = @intCast(cfg.n_head_kv),
                .head_dim = @intCast(cfg.head_dim),
                .rope_dim = @intCast(cfg.rope_dim),
                .pos = @intCast(pos),
                .max_ctx = @intCast(self.max_ctx),
                .eps = cfg.rms_eps,
            };
            c.mtl_enc_set_pipe(enc, self.p_qsa_qk_norm_rope_kv);
            c.mtl_enc_set_buf(enc, self.buf_qsa_qfull, 0, 0);
            c.mtl_enc_set_buf(enc, self.buf_qsa_k, 0, 1);
            c.mtl_enc_set_buf(enc, self.buf_qsa_v, 0, 2);
            c.mtl_enc_set_buf(enc, self.buf_f32, lg.qsa_q_norm, 3);
            c.mtl_enc_set_buf(enc, self.buf_f32, lg.qsa_k_norm, 4);
            c.mtl_enc_set_buf(enc, self.buf_f32, self.rope_inv_freq_off, 5);
            c.mtl_enc_set_buf(enc, self.buf_qsa_q, 0, 6);
            c.mtl_enc_set_buf(enc, self.buf_qsa_gate, 0, 7);
            c.mtl_enc_set_buf(enc, kv_k_buf, kv_layer_off, 8);
            c.mtl_enc_set_buf(enc, kv_v_buf, kv_layer_off, 9);
            c.mtl_enc_set_bytes(enc, &qpp, @sizeOf(QsaPrepParams), 10);
            c.mtl_enc_dispatch(enc, @intCast(cfg.n_head + cfg.n_head_kv), 1, 1, 256, 1, 1);

            if (use_sparse) {
                self.encodeQsaAttnSingleSparse(enc, kv_k_buf, kv_v_buf, kv_layer_off, pos + 1);
            } else {
                self.encodeQsaAttnSingle(enc, kv_k_buf, kv_v_buf, kv_layer_off, pos + 1);
            }

            self.encodeMatVecHcCombine(enc, lg.qsa_wo, self.buf_qsa_out, 0);
        }

        self.encodeHcMix(enc, lg.hc_ffn_norm, lg.hc_ffn_down_inject, lg.hc_ffn_up, true);

        // MoE
        self.encodeMatVec(enc, lg.moe_gate_inp, self.buf_cur, 0, self.buf_moe_router, 0);

        {
            const mtp = MoeTopkParams{
                .n_expert = @intCast(cfg.n_expert),
                .n_expert_used = @intCast(cfg.n_expert_used),
                .n_embd = n_embd_u,
            };
            c.mtl_enc_set_pipe(enc, self.p_moe_top8_shgate);
            c.mtl_enc_set_buf(enc, self.buf_moe_router, 0, 0);
            c.mtl_enc_set_buf(enc, self.buf_f32, lg.moe_gate_inp_shexp, 1);
            c.mtl_enc_set_buf(enc, self.buf_cur, 0, 2);
            c.mtl_enc_set_buf(enc, self.buf_moe_top_idx, 0, 3);
            c.mtl_enc_set_buf(enc, self.buf_moe_top_w, 0, 4);
            c.mtl_enc_set_buf(enc, self.buf_moe_sh_gate, 0, 5);
            c.mtl_enc_set_bytes(enc, &mtp, @sizeOf(MoeTopkParams), 6);
            c.mtl_enc_dispatch(enc, 1, 1, 1, 256, 1, 1);
        }

        if (self.exp_cache) |ec| {
            // Trick #1: GPU / NVMe Hit-Miss Async Pipeline Overlap!
            // Wait for router top-8 -> plan O(1) hits vs misses -> launch Shared Expert + HIT experts on GPU ASYNC
            // -> concurrently 8 CPU threads pread MISS experts from NVMe -> launch MISS experts + Down!
            gpu_s_acc.* += c.mtl_enc_commit_and_wait(enc);
            const top_idx: [*]const u32 = @ptrCast(@alignCast(c.mtl_buf_contents(self.buf_moe_top_idx)));
            const top_w: [*]f32 = @ptrCast(@alignCast(c.mtl_buf_contents(self.buf_moe_top_w)));
            const slots_all_ptr: [*]u32 = @ptrCast(@alignCast(c.mtl_buf_contents(self.buf_moe_slot_ids.?)));
            const hit_slots = slots_all_ptr[0..cfg.n_expert_used];
            const miss_slots = slots_all_ptr[16 .. 16 + cfg.n_expert_used];
            const all_slots = slots_all_ptr[32 .. 32 + cfg.n_expert_used];
            const plan = if (self.turbo_mode)
                ec.planExpertsListSoft(il, top_idx[0..cfg.n_expert_used], top_w[0..cfg.n_expert_used], hit_slots, miss_slots, all_slots, 3, 0.11)
            else
                ec.planExpertsList(il, top_idx[0..cfg.n_expert_used], hit_slots, miss_slots, all_slots);

            const slab0 = self.buf_cache_0.?;
            const slab1 = self.buf_cache_1 orelse slab0;
            const sgup = MoeGateUpParams{
                .n_embd = n_embd_u,
                .n_ff = @intCast(cfg.n_ff_shexp),
                .row_bytes_g = lg.moe_gate_shexp.row_bytes,
                .row_bytes_u = lg.moe_up_shexp.row_bytes,
                .exp_bytes_g = 0,
                .exp_bytes_u = 0,
                .type_g = @intFromEnum(lg.moe_gate_shexp.ggml_type),
                .type_u = @intFromEnum(lg.moe_up_shexp.ggml_type),
            };
            const sbufs = [_]*c.MtlBuf{ lg.moe_gate_shexp.buf, lg.moe_up_shexp.buf, self.buf_cur, self.buf_moe_sh_act, self.buf_tables };
            const soffs = [_]u64{ lg.moe_gate_shexp.offset, lg.moe_up_shexp.offset, 0, 0, 0 };

            const mgup = MoeGateUpCachedParams{
                .n_embd = n_embd_u,
                .n_ff = @intCast(cfg.n_ff_exp),
                .row_bytes_g = lg.moe_gate_exps.row_bytes,
                .row_bytes_u = lg.moe_up_exps.row_bytes,
                .off_u = ec.off_u,
                .slot_stride = ec.slot_stride,
                .slots_per_slab = ec.slots_per_slab,
            };
            const mbufs = [_]*c.MtlBuf{ slab0, slab1, self.buf_cur, self.buf_moe_slot_ids.?, self.buf_moe_act, self.buf_tables };

            if (plan.n_misses > 0) {
                // Phase 1 (ASYNC GPU): run Shared Expert + all HIT experts WHILE CPU threads pread MISS experts!
                const enc_hit = c.mtl_enc_begin(self.ctx);
                c.mtl_enc_run(enc_hit, lg.p_moe_shexp_gate_up.?, &sbufs, &soffs, 5, &sgup, @sizeOf(MoeGateUpParams), (@as(u32, @intCast(cfg.n_ff_shexp)) + 3) / 4, 1, 1, 64, 1, 1);
                if (plan.n_hits > 0) {
                    const hoffs = [_]u64{ 0, 0, 0, 0, 0, 0 }; // hit_slots at offset 0
                    c.mtl_enc_run(enc_hit, lg.p_moe_gate_up_cached.?, &mbufs, &hoffs, 6, &mgup, @sizeOf(MoeGateUpCachedParams), (@as(u32, @intCast(cfg.n_ff_exp)) + 3) / 4, @intCast(cfg.n_expert_used), 1, 64, 1, 1);
                }
                c.mtl_enc_commit_async(enc_hit);

                // Concurrent 8-thread F_NOCACHE NVMe reads for MISS experts into disjoint LRU slots!
                ec.runIoJobs(plan.n_io_jobs);

                // Phase 2 (GPU serial queue automatically waits for enc_hit): run MISS experts + Down!
                enc = c.mtl_enc_begin(self.ctx);
                enc_ptr.* = enc;
                const moffs = [_]u64{ 0, 0, 0, 16 * 4, 0, 0 }; // miss_slots at byte offset 64
                c.mtl_enc_run(enc, lg.p_moe_gate_up_cached.?, &mbufs, &moffs, 6, &mgup, @sizeOf(MoeGateUpCachedParams), (@as(u32, @intCast(cfg.n_ff_exp)) + 3) / 4, @intCast(cfg.n_expert_used), 1, 64, 1, 1);
            } else {
                // 100% cache hit -> ZERO NVMe I/O!
                enc = c.mtl_enc_begin(self.ctx);
                enc_ptr.* = enc;
                c.mtl_enc_run(enc, lg.p_moe_shexp_gate_up.?, &sbufs, &soffs, 5, &sgup, @sizeOf(MoeGateUpParams), (@as(u32, @intCast(cfg.n_ff_shexp)) + 3) / 4, 1, 1, 64, 1, 1);
                const aoffs = [_]u64{ 0, 0, 0, 32 * 4, 0, 0 }; // all_slots at byte offset 128
                c.mtl_enc_run(enc, lg.p_moe_gate_up_cached.?, &mbufs, &aoffs, 6, &mgup, @sizeOf(MoeGateUpCachedParams), (@as(u32, @intCast(cfg.n_ff_exp)) + 3) / 4, @intCast(cfg.n_expert_used), 1, 64, 1, 1);
            }

            {
                const mdp = MoeDownCachedParams{
                    .n_ff = @intCast(cfg.n_ff_exp),
                    .n_embd = n_embd_u,
                    .row_bytes_d = lg.moe_down_exps.row_bytes,
                    .row_bytes_sh = lg.moe_down_shexp.row_bytes,
                    .off_d = ec.off_d,
                    .slot_stride = ec.slot_stride,
                    .slots_per_slab = ec.slots_per_slab,
                };
                const dbufs = [_]*c.MtlBuf{ slab0, slab1, lg.moe_down_shexp.buf, self.buf_moe_act, self.buf_moe_sh_act, self.buf_moe_slot_ids.?, self.buf_moe_top_w, self.buf_moe_sh_gate, self.buf_hc_inject, self.buf_res_hc, self.buf_tables };
                const doffs = [_]u64{ 0, 0, lg.moe_down_shexp.offset, 0, 0, 32 * 4, 0, 0, 0, 0, 0 }; // all_slots at byte offset 128
                c.mtl_enc_run(enc, lg.p_moe_down_cached.?, &dbufs, &doffs, 11, &mdp, @sizeOf(MoeDownCachedParams), (n_embd_u + 7) / 8, 1, 1, 64, 1, 1);
            }
        } else {
            {
                const sgup = MoeGateUpParams{
                    .n_embd = n_embd_u,
                    .n_ff = @intCast(cfg.n_ff_shexp),
                    .row_bytes_g = lg.moe_gate_shexp.row_bytes,
                    .row_bytes_u = lg.moe_up_shexp.row_bytes,
                    .exp_bytes_g = 0,
                    .exp_bytes_u = 0,
                    .type_g = @intFromEnum(lg.moe_gate_shexp.ggml_type),
                    .type_u = @intFromEnum(lg.moe_up_shexp.ggml_type),
                };
                const bufs = [_]*c.MtlBuf{ lg.moe_gate_shexp.buf, lg.moe_up_shexp.buf, self.buf_cur, self.buf_moe_sh_act, self.buf_tables };
                const offs = [_]u64{ lg.moe_gate_shexp.offset, lg.moe_up_shexp.offset, 0, 0, 0 };
                c.mtl_enc_run(enc, lg.p_moe_shexp_gate_up.?, &bufs, &offs, 5, &sgup, @sizeOf(MoeGateUpParams), (@as(u32, @intCast(cfg.n_ff_shexp)) + 3) / 4, 1, 1, 64, 1, 1);
            }
            {
                const mgup = MoeGateUpParams{
                    .n_embd = n_embd_u,
                    .n_ff = @intCast(cfg.n_ff_exp),
                    .row_bytes_g = lg.moe_gate_exps.row_bytes,
                    .row_bytes_u = lg.moe_up_exps.row_bytes,
                    .exp_bytes_g = lg.moe_gate_exps.exp_bytes,
                    .exp_bytes_u = lg.moe_up_exps.exp_bytes,
                    .type_g = @intFromEnum(lg.moe_gate_exps.ggml_type),
                    .type_u = @intFromEnum(lg.moe_up_exps.ggml_type),
                };
                const bufs = [_]*c.MtlBuf{ lg.moe_gate_exps.buf, lg.moe_up_exps.buf, self.buf_cur, self.buf_moe_top_idx, self.buf_moe_act, self.buf_tables };
                const offs = [_]u64{ lg.moe_gate_exps.offset, lg.moe_up_exps.offset, 0, 0, 0, 0 };
                c.mtl_enc_run(enc, lg.p_moe_gate_up.?, &bufs, &offs, 6, &mgup, @sizeOf(MoeGateUpParams), (@as(u32, @intCast(cfg.n_ff_exp)) + 3) / 4, @intCast(cfg.n_expert_used), 1, 64, 1, 1);
            }

            {
                const mdp = MoeDownParams{
                    .n_ff = @intCast(cfg.n_ff_exp),
                    .n_embd = n_embd_u,
                    .row_bytes_d = lg.moe_down_exps.row_bytes,
                    .exp_bytes_d = lg.moe_down_exps.exp_bytes,
                    .type_d = @intFromEnum(lg.moe_down_exps.ggml_type),
                    .row_bytes_sh = lg.moe_down_shexp.row_bytes,
                    .type_sh = @intFromEnum(lg.moe_down_shexp.ggml_type),
                };
                const bufs = [_]*c.MtlBuf{ lg.moe_down_exps.buf, lg.moe_down_shexp.buf, self.buf_moe_act, self.buf_moe_sh_act, self.buf_moe_top_idx, self.buf_moe_top_w, self.buf_moe_sh_gate, self.buf_hc_inject, self.buf_res_hc, self.buf_tables };
                const offs = [_]u64{ lg.moe_down_exps.offset, lg.moe_down_shexp.offset, 0, 0, 0, 0, 0, 0, 0, 0 };
                c.mtl_enc_run(enc, lg.p_moe_down.?, &bufs, &offs, 10, &mdp, @sizeOf(MoeDownParams), (n_embd_u + 7) / 8, 1, 1, 64, 1, 1);
            }
        }
    }

    pub fn forwardToken(self: *MetalEngine, token_id: u32, compute_logits: bool, run_argmax: bool) !StepResult {
        const cfg = &self.cfg;
        if (self.pos >= self.max_ctx) return error.ContextFull;
        const pos = self.pos;
        self.tok_history[pos] = token_id;

        const n_embd: usize = cfg.n_embd;
        const hc_mult: usize = cfg.hc_mult;

        // 0a. CPU lazy token_embd lookup (1 row = 1,152 bytes -> replicate across 4 HC streams in shared buf_res_hc!)
        {
            const res_ptr: [*]f32 = @ptrCast(@alignCast(c.mtl_buf_contents(self.buf_res_hc)));
            var used_ov = false;
            if (self.embed_override) |ov| {
                if (pos >= ov.start_pos and pos < ov.start_pos + ov.n_tokens) {
                    const oi = pos - ov.start_pos;
                    @memcpy(res_ptr[0..n_embd], ov.data[oi * n_embd ..][0..n_embd]);
                    used_ov = true;
                }
            }
            if (!used_ov) {
                quant.dequantizeRow(self.tok_embd_cpu.ggml_type, self.tok_embd_cpu.rowBytes(token_id), res_ptr[0..n_embd]);
            }
            for (1..hc_mult) |s| {
                @memcpy(res_ptr[s * n_embd ..][0..n_embd], res_ptr[0..n_embd]);
            }
        }

        // 0b. CPU lazy SSD PLE lookup (16 rows = 1,152 bytes from Shard 2 -> shared buf_ple_emb)
        if (self.ple_tok_embd) |ple_tbl| {
            var rows: [32]u64 = @splat(0);
            qwen4.computePleRows(cfg, self.tok_history, pos, rows[0..cfg.ple_n_heads]);
            // Issue async kernel prefetch for all 16 random PLE pages BEFORE reading to turn 16 sequential SSD faults into 1 parallel burst!
            for (0..cfg.ple_n_heads) |h| {
                const rb = ple_tbl.rowBytes(@intCast(rows[h]));
                const page_addr = @intFromPtr(rb.ptr) & ~@as(usize, 16383);
                const page_end = (@intFromPtr(rb.ptr) + rb.len + 16383) & ~@as(usize, 16383);
                _ = madvise(@ptrFromInt(page_addr), page_end - page_addr, MADV_WILLNEED_MACOS);
            }
            const dst_all: [*]f32 = @ptrCast(@alignCast(c.mtl_buf_contents(self.buf_ple_emb)));
            for (0..cfg.ple_n_heads) |h| {
                const row_idx: usize = @intCast(rows[h]);
                const dst = dst_all[h * cfg.ple_head_dim ..][0..cfg.ple_head_dim];
                quant.dequantizeRow(ple_tbl.ggml_type, ple_tbl.rowBytes(row_idx), dst);
            }
            if (self.ple_tok_embd_scale != 1.0) {
                for (0..cfg.ple_n_heads * cfg.ple_head_dim) |i| dst_all[i] *= self.ple_tok_embd_scale;
            }
        }

        var enc = c.mtl_enc_begin(self.ctx);
        var gpu_s: f64 = 0.0;
        for (0..self.layers.len) |il| self.encodeSingleLayerToken(&enc, &gpu_s, il, pos);

        if (compute_logits) {
            self.encodeHcMix(enc, self.hc_head_norm, self.hc_head_down, self.hc_head_up, false);
            self.encodeMatVec(enc, self.output, self.buf_cur, 0, self.buf_logits, 0);

            if (run_argmax) {
                const ap = ArgmaxParams{ .n = @intCast(cfg.n_vocab) };
                c.mtl_enc_set_pipe(enc, self.p_argmax_s1);
                c.mtl_enc_set_buf(enc, self.buf_logits, 0, 0);
                c.mtl_enc_set_buf(enc, self.buf_argmax_vals, 0, 1);
                c.mtl_enc_set_buf(enc, self.buf_argmax_idxs, 0, 2);
                c.mtl_enc_set_bytes(enc, &ap, @sizeOf(ArgmaxParams), 3);
                c.mtl_enc_dispatch(enc, 256, 1, 1, 256, 1, 1);

                c.mtl_enc_set_pipe(enc, self.p_argmax_s2);
                c.mtl_enc_set_buf(enc, self.buf_argmax_vals, 0, 0);
                c.mtl_enc_set_buf(enc, self.buf_argmax_idxs, 0, 1);
                c.mtl_enc_set_buf(enc, self.buf_argmax_out, 0, 2);
                c.mtl_enc_dispatch(enc, 1, 1, 1, 256, 1, 1);
            }
        }

        if (self.dflash2) |*df| {
            df.encodeIngestTaps(@ptrCast(enc), 1, pos);
        }
        gpu_s += c.mtl_enc_commit_and_wait(enc);
        self.pos = pos + 1;

        const logits_ptr: [*]const f32 = @ptrCast(@alignCast(c.mtl_buf_contents(self.buf_logits)));
        const argmax_ptr: *const u32 = @ptrCast(@alignCast(c.mtl_buf_contents(self.buf_argmax_out)));
        return .{
            .logits = logits_ptr[0..cfg.n_vocab],
            .argmax_id = argmax_ptr.*,
            .gpu_seconds = gpu_s,
        };
    }

    pub const BatchResult = struct {
        argmax_ids: [MAX_BATCH]u32,
        M: usize,
        gpu_seconds: f64,
    };

    /// Runs M tokens (1 <= M <= MAX_BATCH) in ONE single Metal CommandBuffer!
    /// Reads all weights ONCE across M tokens, writes updated recurrent state to `bank ^ 1`
    /// (leaving `bank` untouched for instant zero-copy rollback!).
    /// Caller MUST call either `commitBatch(M)` (0 ms) or `rollbackBatch(n_accept)` (~0.5 ms)!
    /// High-throughput Apple M4 `simdgroup_matrix` Prefill chunk (1 <= M <= PREFILL_CHUNK = 64)!
    /// Uses hardware 8x8 matrix multiply units for ALL dense layers + Expert-Grouped MoE
    /// (reading each active MoE expert ONCE per chunk instead of per token!).
    /// Automatically commits recurrent state (`bank ^= 1; pos += M`).
    /// Zero-Sync 1-CommandBuffer GPU Cache-Aware Grouped MoE for BOTH Prefill (M>4) and Speculative Verify (M<=4)!
    fn encodeTurboGroupedMoe(self: *MetalEngine, enc: *c.MtlEnc, il: usize, M_u: u32) void {
        const cfg = &self.cfg;
        const lg = &self.layers[il];
        const ec = self.exp_cache.?;
        const n_embd_u: u32 = @intCast(cfg.n_embd);
        const slot_of_off: u64 = @intCast(il * cfg.n_expert * 4);
        const slab0 = self.buf_cache_0.?;
        const slab1 = self.buf_cache_1 orelse slab0;
        const use_m4 = (M_u <= 4);

        // 1. Masked Top-8 strictly over resident 4-bit experts!
        {
            const mtp = MoeTopkParams{ .n_expert = @intCast(cfg.n_expert), .n_expert_used = @intCast(cfg.n_expert_used), .n_embd = n_embd_u };
            const tbufs = [_]*c.MtlBuf{ self.buf_moe_router, self.buf_f32, self.buf_cur, self.buf_slot_of.?, self.buf_moe_top_idx, self.buf_moe_top_w, self.buf_moe_sh_gate };
            const toffs = [_]u64{ 0, lg.moe_gate_inp_shexp, 0, slot_of_off, 0, 0, 0 };
            c.mtl_enc_run(enc, self.p_moe_top8_b_turbo, &tbufs, &toffs, 7, &mtp, @sizeOf(MoeTopkParams), 1, M_u, 1, 256, 1, 1);
        }
        // 2. Group M*8 assignments by unique resident expert_id
        {
            const gp = MoeGroupParams{ .M = M_u, .n_expert = @intCast(cfg.n_expert), .k_used = @intCast(cfg.n_expert_used) };
            const bufs = [_]*c.MtlBuf{ self.buf_moe_top_idx, self.buf_moe_exp_cnt, self.buf_moe_exp_off, self.buf_moe_packed };
            const offs = [_]u64{ 0, 0, 0, 0 };
            c.mtl_enc_run(enc, self.p_moe_group_experts, &bufs, &offs, 4, &gp, @sizeOf(MoeGroupParams), 1, 1, 1, 256, 1, 1);
        }
        // 3. Shared Expert
        if (use_m4) {
            const sbp = BatchShExpParams{
                .n_embd = n_embd_u, .n_ff = @intCast(cfg.n_ff_shexp),
                .row_bytes_g = lg.moe_gate_shexp.row_bytes, .row_bytes_u = lg.moe_up_shexp.row_bytes, .M = M_u,
            };
            const sbufs = [_]*c.MtlBuf{ lg.moe_gate_shexp.buf, lg.moe_up_shexp.buf, self.buf_cur, self.buf_moe_sh_act, self.buf_tables };
            const soffs = [_]u64{ lg.moe_gate_shexp.offset, lg.moe_up_shexp.offset, 0, 0, 0 };
            c.mtl_enc_run(enc, lg.p_moe_shexp_gate_up_b.?, &sbufs, &soffs, 5, &sbp, @sizeOf(BatchShExpParams), (@as(u32, @intCast(cfg.n_ff_shexp)) + 1) / 2, 1, 1, 64, 1, 1);
            self.encodeMatMulBatch(enc, lg.moe_down_shexp, self.buf_moe_sh_act, 0, self.buf_moe_sh_down, 0, M_u);
        } else {
            self.encodeSgmGemm(enc, lg.moe_gate_shexp, self.buf_cur, 0, self.buf_moe_sh_act, 0, self.buf_hc_inject, 0, M_u, 0, 0, 0);
            self.encodeSgmGemm(enc, lg.moe_up_shexp, self.buf_cur, 0, self.buf_moe_sh_up, 0, self.buf_hc_inject, 0, M_u, 0, 0, 0);
            const smp = SiluMulParams{ .n_ff = @intCast(cfg.n_ff_shexp), .M = M_u };
            const sbufs = [_]*c.MtlBuf{ self.buf_moe_sh_act, self.buf_moe_sh_up };
            const soffs = [_]u64{ 0, 0 };
            c.mtl_enc_run(enc, self.p_silu_mul_b, &sbufs, &soffs, 2, &smp, @sizeOf(SiluMulParams), (@as(u32, @intCast(cfg.n_ff_shexp)) + 255) / 256, M_u, 1, 256, 1, 1);
            self.encodeSgmGemm(enc, lg.moe_down_shexp, self.buf_moe_sh_act, 0, self.buf_moe_sh_down, 0, self.buf_hc_inject, 0, M_u, 0, 0, 0);
        }
        // 4. Grouped Routed Experts reading slot_of_layer directly (ZERO CPU involvement!)
        {
            const mgup = MoeGateUpCachedParams{
                .n_embd = n_embd_u, .n_ff = @intCast(cfg.n_ff_exp),
                .row_bytes_g = lg.moe_gate_exps.row_bytes, .row_bytes_u = lg.moe_up_exps.row_bytes,
                .off_u = ec.off_u, .slot_stride = ec.slot_stride, .slots_per_slab = ec.slots_per_slab,
            };
            const pipe_gu = if (use_m4)
                self.getSpecPipe(PipeKind.moe_gate_up_cached_m4, @intFromEnum(lg.moe_gate_exps.ggml_type), @intFromEnum(lg.moe_up_exps.ggml_type))
            else
                self.getSpecPipe(PipeKind.moe_gate_up_sgm_cached, @intFromEnum(lg.moe_gate_exps.ggml_type), @intFromEnum(lg.moe_up_exps.ggml_type));
            const gu_gx: u32 = if (use_m4) (@as(u32, @intCast(cfg.n_ff_exp)) + 3) / 4 else (@as(u32, @intCast(cfg.n_ff_exp)) + 63) / 64;
            const gu_tx: u32 = if (use_m4) 64 else 128;
            const gubufs = [_]*c.MtlBuf{ slab0, slab1, self.buf_cur, self.buf_moe_exp_cnt, self.buf_moe_exp_off, self.buf_moe_packed, self.buf_slot_of.?, self.buf_moe_act, self.buf_tables };
            const guoffs = [_]u64{ 0, 0, 0, 0, 0, 0, slot_of_off, 0, 0 };
            c.mtl_enc_run(enc, pipe_gu, &gubufs, &guoffs, 9, &mgup, @sizeOf(MoeGateUpCachedParams), gu_gx, @intCast(cfg.n_expert), 1, gu_tx, 1, 1);

            const p_d = MoeSgmCachedParams{
                .cols = @intCast(cfg.n_ff_exp), .rows = n_embd_u,
                .row_bytes = lg.moe_down_exps.row_bytes, .off_d = ec.off_d,
                .slot_stride = ec.slot_stride, .slots_per_slab = ec.slots_per_slab,
            };
            const pipe_d = if (use_m4)
                self.getSpecPipe(PipeKind.moe_down_cached_m4, @intFromEnum(lg.moe_down_exps.ggml_type), 0)
            else
                self.getSpecPipe(PipeKind.moe_gemm_sgm_cached, @intFromEnum(lg.moe_down_exps.ggml_type), 1);
            const d_gx: u32 = if (use_m4) (n_embd_u + 7) / 8 else (n_embd_u + 63) / 64;
            const d_tx: u32 = if (use_m4) 64 else 128;
            const dbufs = [_]*c.MtlBuf{ slab0, slab1, self.buf_moe_act, self.buf_moe_exp_cnt, self.buf_moe_exp_off, self.buf_moe_packed, self.buf_slot_of.?, self.buf_moe_slot_down, self.buf_tables };
            const doffs = [_]u64{ 0, 0, 0, 0, 0, 0, slot_of_off, 0, 0 };
            c.mtl_enc_run(enc, pipe_d, &dbufs, &doffs, 9, &p_d, @sizeOf(MoeSgmCachedParams), d_gx, @intCast(cfg.n_expert), 1, d_tx, 1, 1);
        }
        // 5. Reduce 8 routed slots + shared expert + 4-stream HC combine
        {
            const mrp = MoeReduceParams{ .n_embd = n_embd_u, .M = M_u };
            const rbufs = [_]*c.MtlBuf{ self.buf_moe_slot_down, self.buf_moe_sh_down, self.buf_moe_top_w, self.buf_moe_sh_gate, self.buf_hc_inject, self.buf_res_hc };
            const roffs = [_]u64{ 0, 0, 0, 0, 0, 0 };
            c.mtl_enc_run(enc, self.p_moe_reduce_hc_grp, &rbufs, &roffs, 6, &mrp, @sizeOf(MoeReduceParams), (n_embd_u + 255) / 256, M_u, 1, 256, 1, 1);
        }
    }

    /// Shared Trick #1 + #2 Helper: Deduplicated Expert-Grouped MoE with GPU/NVMe Hit-Miss Async Overlap!
    /// Used by BOTH Prefill (`M = 1..512`) and Speculative Verify (`forwardBatch`, `M = 2..4`)!
    fn encodeStreamedGroupedMoe(
        self: *MetalEngine,
        enc_ptr: **c.MtlEnc,
        gpu_s_acc: *f64,
        il: usize,
        M_u: u32,
    ) void {
        const cfg = &self.cfg;
        const lg = &self.layers[il];
        const ec = self.exp_cache.?;
        const n_embd_u: u32 = @intCast(cfg.n_embd);
        var enc = enc_ptr.*;

        // Group M*8 assignments by unique expert_id (0..255) -> reads each active expert ONCE across all M tokens!
        {
            const gp = MoeGroupParams{ .M = M_u, .n_expert = @intCast(cfg.n_expert), .k_used = @intCast(cfg.n_expert_used) };
            const bufs = [_]*c.MtlBuf{ self.buf_moe_top_idx, self.buf_moe_exp_cnt, self.buf_moe_exp_off, self.buf_moe_packed };
            const offs = [_]u64{ 0, 0, 0, 0 };
            c.mtl_enc_run(enc, self.p_moe_group_experts, &bufs, &offs, 4, &gp, @sizeOf(MoeGroupParams), 1, 1, 1, 256, 1, 1);
        }

        // Wait for grouped counts -> O(1) hit/miss LRU plan (~2 us)
        gpu_s_acc.* += c.mtl_enc_commit_and_wait(enc);
        const exp_cnt: [*]u32 = @ptrCast(@alignCast(c.mtl_buf_contents(self.buf_moe_exp_cnt)));
        const slots_all_ptr: [*]u32 = @ptrCast(@alignCast(c.mtl_buf_contents(self.buf_moe_exp_slots.?)));
        const hit_slots = slots_all_ptr[0..cfg.n_expert];
        const miss_slots = slots_all_ptr[256 .. 256 + cfg.n_expert];
        const all_slots = slots_all_ptr[512 .. 512 + cfg.n_expert];
        const plan = if (self.turbo_mode) blk: {
            const top_idx: [*]const u32 = @ptrCast(@alignCast(c.mtl_buf_contents(self.buf_moe_top_idx)));
            const top_w: [*]f32 = @ptrCast(@alignCast(c.mtl_buf_contents(self.buf_moe_top_w)));
            const m_sz: usize = @intCast(M_u);
            break :blk ec.planActivePrefillSoft(
                il,
                m_sz,
                cfg.n_expert_used,
                top_idx[0 .. m_sz * cfg.n_expert_used],
                top_w[0 .. m_sz * cfg.n_expert_used],
                exp_cnt[0..cfg.n_expert],
                hit_slots,
                miss_slots,
                all_slots,
            );
        } else ec.planActivePrefill(il, exp_cnt[0..cfg.n_expert], hit_slots, miss_slots, all_slots);

        const slab0 = self.buf_cache_0.?;
        const slab1 = self.buf_cache_1 orelse slab0;

        const mgup = MoeGateUpCachedParams{
            .n_embd = n_embd_u,
            .n_ff = @intCast(cfg.n_ff_exp),
            .row_bytes_g = lg.moe_gate_exps.row_bytes,
            .row_bytes_u = lg.moe_up_exps.row_bytes,
            .off_u = ec.off_u,
            .slot_stride = ec.slot_stride,
            .slots_per_slab = ec.slots_per_slab,
        };
        const use_m4 = (M_u <= 4);
        const pipe_gu = if (use_m4)
            self.getSpecPipe(PipeKind.moe_gate_up_cached_m4, @intFromEnum(lg.moe_gate_exps.ggml_type), @intFromEnum(lg.moe_up_exps.ggml_type))
        else
            self.getSpecPipe(PipeKind.moe_gate_up_sgm_cached, @intFromEnum(lg.moe_gate_exps.ggml_type), @intFromEnum(lg.moe_up_exps.ggml_type));
        const gu_gx: u32 = if (use_m4) (@as(u32, @intCast(cfg.n_ff_exp)) + 3) / 4 else (@as(u32, @intCast(cfg.n_ff_exp)) + 63) / 64;
        const gu_tx: u32 = if (use_m4) 64 else 128;
        const gubufs = [_]*c.MtlBuf{ slab0, slab1, self.buf_cur, self.buf_moe_exp_cnt, self.buf_moe_exp_off, self.buf_moe_packed, self.buf_moe_exp_slots.?, self.buf_moe_act, self.buf_tables };

        const p_d = MoeSgmCachedParams{
            .cols = @intCast(cfg.n_ff_exp),
            .rows = n_embd_u,
            .row_bytes = lg.moe_down_exps.row_bytes,
            .off_d = ec.off_d,
            .slot_stride = ec.slot_stride,
            .slots_per_slab = ec.slots_per_slab,
        };
        const pipe_d = if (use_m4)
            self.getSpecPipe(PipeKind.moe_down_cached_m4, @intFromEnum(lg.moe_down_exps.ggml_type), 0)
        else
            self.getSpecPipe(PipeKind.moe_gemm_sgm_cached, @intFromEnum(lg.moe_down_exps.ggml_type), 1);
        const d_gx: u32 = if (use_m4) (n_embd_u + 7) / 8 else (n_embd_u + 63) / 64;
        const d_tx: u32 = if (use_m4) 64 else 128;
        const dbufs = [_]*c.MtlBuf{ slab0, slab1, self.buf_moe_act, self.buf_moe_exp_cnt, self.buf_moe_exp_off, self.buf_moe_packed, self.buf_moe_exp_slots.?, self.buf_moe_slot_down, self.buf_tables };

        if (use_m4 and plan.n_misses > 0) {
            // For small speculative verify batches (M <= 4): overlap Shared Expert + HIT experts with small NVMe miss I/O!
            const enc_hit = c.mtl_enc_begin(self.ctx);
            const sbp = BatchShExpParams{
                .n_embd = n_embd_u, .n_ff = @intCast(cfg.n_ff_shexp),
                .row_bytes_g = lg.moe_gate_shexp.row_bytes, .row_bytes_u = lg.moe_up_shexp.row_bytes, .M = M_u,
            };
            const sbufs = [_]*c.MtlBuf{ lg.moe_gate_shexp.buf, lg.moe_up_shexp.buf, self.buf_cur, self.buf_moe_sh_act, self.buf_tables };
            const soffs = [_]u64{ lg.moe_gate_shexp.offset, lg.moe_up_shexp.offset, 0, 0, 0 };
            c.mtl_enc_run(enc_hit, lg.p_moe_shexp_gate_up_b.?, &sbufs, &soffs, 5, &sbp, @sizeOf(BatchShExpParams), (@as(u32, @intCast(cfg.n_ff_shexp)) + 1) / 2, 1, 1, 64, 1, 1);
            self.encodeMatMulBatch(enc_hit, lg.moe_down_shexp, self.buf_moe_sh_act, 0, self.buf_moe_sh_down, 0, M_u);
            if (plan.n_hits > 0) {
                const hoffs = [_]u64{ 0, 0, 0, 0, 0, 0, 0, 0, 0 };
                c.mtl_enc_run(enc_hit, pipe_gu, &gubufs, &hoffs, 9, &mgup, @sizeOf(MoeGateUpCachedParams), gu_gx, @intCast(cfg.n_expert), 1, gu_tx, 1, 1);
                c.mtl_enc_run(enc_hit, pipe_d, &dbufs, &hoffs, 9, &p_d, @sizeOf(MoeSgmCachedParams), d_gx, @intCast(cfg.n_expert), 1, d_tx, 1, 1);
            }
            c.mtl_enc_commit_async(enc_hit);
            ec.runIoJobs(plan.n_io_jobs);

            enc = c.mtl_enc_begin(self.ctx);
            enc_ptr.* = enc;
            const moffs = [_]u64{ 0, 0, 0, 0, 0, 0, 256 * 4, 0, 0 };
            c.mtl_enc_run(enc, pipe_gu, &gubufs, &moffs, 9, &mgup, @sizeOf(MoeGateUpCachedParams), gu_gx, @intCast(cfg.n_expert), 1, gu_tx, 1, 1);
            c.mtl_enc_run(enc, pipe_d, &dbufs, &moffs, 9, &p_d, @sizeOf(MoeSgmCachedParams), d_gx, @intCast(cfg.n_expert), 1, d_tx, 1, 1);
        } else {
            // Prefill (M > 4) or 100% cache hit: finish 3-way parallel NVMe reads with ZERO unified-bus contention,
            // then run ONE clean single-pass SGM dispatch across all active experts!
            if (plan.n_io_jobs > 0) ec.runIoJobs(plan.n_io_jobs);

            enc = c.mtl_enc_begin(self.ctx);
            enc_ptr.* = enc;
            if (use_m4) {
                const sbp = BatchShExpParams{
                    .n_embd = n_embd_u, .n_ff = @intCast(cfg.n_ff_shexp),
                    .row_bytes_g = lg.moe_gate_shexp.row_bytes, .row_bytes_u = lg.moe_up_shexp.row_bytes, .M = M_u,
                };
                const sbufs = [_]*c.MtlBuf{ lg.moe_gate_shexp.buf, lg.moe_up_shexp.buf, self.buf_cur, self.buf_moe_sh_act, self.buf_tables };
                const soffs = [_]u64{ lg.moe_gate_shexp.offset, lg.moe_up_shexp.offset, 0, 0, 0 };
                c.mtl_enc_run(enc, lg.p_moe_shexp_gate_up_b.?, &sbufs, &soffs, 5, &sbp, @sizeOf(BatchShExpParams), (@as(u32, @intCast(cfg.n_ff_shexp)) + 1) / 2, 1, 1, 64, 1, 1);
                self.encodeMatMulBatch(enc, lg.moe_down_shexp, self.buf_moe_sh_act, 0, self.buf_moe_sh_down, 0, M_u);
            } else {
                self.encodeSgmGemm(enc, lg.moe_gate_shexp, self.buf_cur, 0, self.buf_moe_sh_act, 0, self.buf_hc_inject, 0, M_u, 0, 0, 0);
                self.encodeSgmGemm(enc, lg.moe_up_shexp, self.buf_cur, 0, self.buf_moe_sh_up, 0, self.buf_hc_inject, 0, M_u, 0, 0, 0);
                const smp = SiluMulParams{ .n_ff = @intCast(cfg.n_ff_shexp), .M = M_u };
                const sbufs = [_]*c.MtlBuf{ self.buf_moe_sh_act, self.buf_moe_sh_up };
                const soffs = [_]u64{ 0, 0 };
                c.mtl_enc_run(enc, self.p_silu_mul_b, &sbufs, &soffs, 2, &smp, @sizeOf(SiluMulParams), (@as(u32, @intCast(cfg.n_ff_shexp)) + 255) / 256, M_u, 1, 256, 1, 1);
                self.encodeSgmGemm(enc, lg.moe_down_shexp, self.buf_moe_sh_act, 0, self.buf_moe_sh_down, 0, self.buf_hc_inject, 0, M_u, 0, 0, 0);
            }
            const aoffs = [_]u64{ 0, 0, 0, 0, 0, 0, 512 * 4, 0, 0 }; // all_slots at offset 2048
            c.mtl_enc_run(enc, pipe_gu, &gubufs, &aoffs, 9, &mgup, @sizeOf(MoeGateUpCachedParams), gu_gx, @intCast(cfg.n_expert), 1, gu_tx, 1, 1);
            c.mtl_enc_run(enc, pipe_d, &dbufs, &aoffs, 9, &p_d, @sizeOf(MoeSgmCachedParams), d_gx, @intCast(cfg.n_expert), 1, d_tx, 1, 1);
        }

        // Reduce 8 routed slots + shared expert + 4-stream HC combine!
        {
            const mrp = MoeReduceParams{ .n_embd = n_embd_u, .M = M_u };
            const rbufs = [_]*c.MtlBuf{ self.buf_moe_slot_down, self.buf_moe_sh_down, self.buf_moe_top_w, self.buf_moe_sh_gate, self.buf_hc_inject, self.buf_res_hc };
            const roffs = [_]u64{ 0, 0, 0, 0, 0, 0 };
            c.mtl_enc_run(enc, self.p_moe_reduce_hc_grp, &rbufs, &roffs, 6, &mrp, @sizeOf(MoeReduceParams), (n_embd_u + 255) / 256, M_u, 1, 256, 1, 1);
        }
    }

    fn encodeSingleLayerPrefill(
        self: *MetalEngine,
        enc_ptr: **c.MtlEnc,
        gpu_s_acc: *f64,
        il: usize,
        base_pos: usize,
        M_u: u32,
        src_bank: u1,
        dst_bank: u1,
    ) void {
        const enc = enc_ptr.*;
        const cfg = &self.cfg;
        const lg = &self.layers[il];
        const n_embd_u: u32 = @intCast(cfg.n_embd);
        const hc_mult_u: u32 = @intCast(cfg.hc_mult);
        const hc_dim_u: u32 = n_embd_u * hc_mult_u;
        const key_dim: u32 = @intCast(cfg.ssm_state_size * cfg.ssm_n_k_heads);
        const val_dim: u32 = @intCast(cfg.ssm_state_size * cfg.ssm_n_v_heads);
        const conv_dim: u32 = key_dim * 2 + val_dim;
        const qkvz_stride: u32 = conv_dim + val_dim;

        if (lg.has_ple) {
            const b_pk = self.buf_moe_slot_down;
            const b_pg = self.buf_gdn_qkvz;
            const b_pn = self.buf_qsa_qfull;
            self.encodeSgmGemm(enc, lg.ple_key, self.buf_ple_emb, 0, b_pk, 0, self.buf_hc_inject, 0, M_u, 0, 0, 0);
            self.encodeSgmGemm(enc, lg.ple_value, self.buf_ple_emb, 0, self.buf_ple_val, 0, self.buf_hc_inject, 0, M_u, 0, 0, 0);

            const ple_hist_len: u32 = @intCast((cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size);
            const pp = PleParams{ .n_embd = n_embd_u, .hc_dim = hc_dim_u, .kern = @intCast(cfg.ple_conv_kernel), .dil = @intCast(cfg.ple_ngram_size), .hist_len = ple_hist_len, .eps = cfg.rms_eps };
            const gbufs = [_]*c.MtlBuf{ b_pk, self.buf_ple_val, self.buf_res_hc, self.buf_f32, self.buf_f32, self.buf_f32, b_pg, b_pn };
            const goffs = [_]u64{ 0, 0, 0, lg.ple_norm_key, lg.ple_norm_query, lg.ple_norm_conv, 0, 0 };
            c.mtl_enc_run(enc, self.p_ple_gate_norm_b, &gbufs, &goffs, 8, &pp, @sizeOf(PleParams), hc_mult_u, M_u, 1, 256, 1, 1);

            const pcp = BatchPleConvParams{ .hc_dim = hc_dim_u, .kern = @intCast(cfg.ple_conv_kernel), .dil = @intCast(cfg.ple_ngram_size), .hist_len = ple_hist_len, .M = M_u, .update_res = 1 };
            const cbufs = [_]*c.MtlBuf{ b_pg, b_pn, self.buf_f32, self.buf_ple_conv_hist[src_bank], self.buf_ple_conv_hist[dst_bank], self.buf_res_hc };
            const coffs = [_]u64{ 0, 0, lg.ple_conv1d, 0, 0, 0 };
            c.mtl_enc_run(enc, self.p_ple_conv_add_b, &cbufs, &coffs, 6, &pcp, @sizeOf(BatchPleConvParams), (hc_dim_u + 255) / 256, 1, 1, 256, 1, 1);
        }

        // Attention HC mix via hardware simdgroup_matrix!
        self.encodeHcMixSgm(enc, lg.hc_attn_norm, lg.hc_attn_down_inject, lg.hc_attn_up, M_u);
        if (self.dflash2) |*df| {
            if (df.tapIndexForLayer(il)) |ti| {
                df.encodeCaptureTap(@ptrCast(enc), ti, @ptrCast(self.buf_cur), M_u);
            }
        }

        if (lg.is_recr) {
            const recr_idx: u64 = @intCast(cfg.recr_idx_of_layer[il]);
            const conv_src = self.buf_gdn_conv_hist[src_bank];
            const conv_dst = self.buf_gdn_conv_hist[dst_bank];
            const ssm_src = self.buf_gdn_ssm_state[src_bank];
            const ssm_dst = self.buf_gdn_ssm_state[dst_bank];
            const conv_hist_off = recr_idx * (cfg.ssm_conv_kernel - 1) * conv_dim * 4;
            const ssm_state_off = recr_idx * cfg.ssm_n_v_heads * cfg.ssm_state_size * cfg.ssm_state_size * 4;

            self.encodeSgmGemmOpt(enc, lg.gdn_qkv_gate, self.buf_cur, 0, self.buf_gdn_qkvz, 0, self.buf_hc_inject, 0, M_u, 0, 0, 0, true);
            self.encodeSgmGemmOpt(enc, lg.gdn_beta_alpha, self.buf_cur, 0, self.buf_gdn_ba, 0, self.buf_hc_inject, 0, M_u, 0, 0, 0, true);

            const gcp = BatchGdnConvParams{ .conv_dim = conv_dim, .qkvz_stride = qkvz_stride, .kern = @intCast(cfg.ssm_conv_kernel), .M = M_u, .write_out = 1 };
            const cbufs = [_]*c.MtlBuf{ self.buf_gdn_qkvz, self.buf_f32, conv_src, conv_dst, self.buf_gdn_conv_out };
            const coffs = [_]u64{ 0, lg.gdn_conv1d, conv_hist_off, conv_hist_off, 0 };
            c.mtl_enc_run(enc, self.p_gdn_conv_silu_b, &cbufs, &coffs, 5, &gcp, @sizeOf(BatchGdnConvParams), (conv_dim + 255) / 256, 1, 1, 256, 1, 1);

            const l2p = BatchL2Params{ .head_dim = @intCast(cfg.ssm_state_size), .conv_dim = conv_dim, .eps = cfg.rms_eps };
            const l2b = [_]*c.MtlBuf{self.buf_gdn_conv_out};
            const l2o = [_]u64{0};
            c.mtl_enc_run(enc, self.p_gdn_l2norm_qk_b, &l2b, &l2o, 1, &l2p, @sizeOf(BatchL2Params), @intCast(2 * cfg.ssm_n_k_heads), M_u, 1, 128, 1, 1);

            const grp = BatchGdnRecParams{ .S = @intCast(cfg.ssm_state_size), .H_k = @intCast(cfg.ssm_n_k_heads), .H_v = @intCast(cfg.ssm_n_v_heads), .key_dim = key_dim, .conv_dim = conv_dim, .qkvz_stride = qkvz_stride, .M = M_u, .write_out = 1, .eps = cfg.rms_eps };
            const rbufs = [_]*c.MtlBuf{ self.buf_gdn_conv_out, self.buf_gdn_qkvz, self.buf_gdn_ba, self.buf_f32, self.buf_f32, self.buf_f32, ssm_src, ssm_dst, self.buf_gdn_attn_out };
            const roffs = [_]u64{ 0, 0, 0, lg.gdn_ssm_a, lg.gdn_dt_bias, lg.gdn_ssm_norm, ssm_state_off, ssm_state_off, 0 };
            c.mtl_enc_run(enc, self.p_gdn_rec_b, &rbufs, &roffs, 9, &grp, @sizeOf(BatchGdnRecParams), @intCast(cfg.ssm_n_v_heads), 4, 1, 128, 1, 1);
            const nbufs = [_]*c.MtlBuf{ self.buf_gdn_attn_out, self.buf_gdn_qkvz, self.buf_f32 };
            const noffs = [_]u64{ 0, 0, lg.gdn_ssm_norm };
            c.mtl_enc_run(enc, self.p_gdn_norm_gate_b, &nbufs, &noffs, 3, &grp, @sizeOf(BatchGdnRecParams), @intCast(cfg.ssm_n_v_heads), M_u, 1, 128, 1, 1);

            self.encodeSgmGemm(enc, lg.gdn_ssm_out, self.buf_gdn_attn_out, 0, self.buf_res_hc, 0, self.buf_hc_inject, 0, M_u, 1, 0, 0);
        } else {
            const qsa_idx: u64 = @intCast(cfg.qsa_idx_of_layer[il]);
            const kv_k_buf = self.buf_kv_k;
            const kv_v_buf = self.buf_kv_v;
            const kv_layer_off = qsa_idx * self.max_ctx * kvTokenBytes(cfg);

            self.encodeQsaIdxUpdateKeys(enc, lg, qsa_idx, base_pos, M_u, true, true);
            const use_sparse = self.encodeQsaIdxSelect(enc, lg, qsa_idx, base_pos, M_u, 4, true, true);

            self.encodeSgmGemmOpt(enc, lg.qsa_wq, self.buf_cur, 0, self.buf_qsa_qfull, 0, self.buf_hc_inject, 0, M_u, 0, 0, 0, true);
            self.encodeSgmGemmOpt(enc, lg.qsa_wk, self.buf_cur, 0, self.buf_qsa_k, 0, self.buf_hc_inject, 0, M_u, 0, 0, 0, true);
            self.encodeSgmGemmOpt(enc, lg.qsa_wv, self.buf_cur, 0, self.buf_qsa_v, 0, self.buf_hc_inject, 0, M_u, 0, 0, 0, true);

            const qpp = QsaPrepParams{ .n_head = @intCast(cfg.n_head), .n_head_kv = @intCast(cfg.n_head_kv), .head_dim = @intCast(cfg.head_dim), .rope_dim = @intCast(cfg.rope_dim), .pos = @intCast(base_pos), .max_ctx = @intCast(self.max_ctx), .eps = cfg.rms_eps };
            const qbufs = [_]*c.MtlBuf{ self.buf_qsa_qfull, self.buf_qsa_k, self.buf_qsa_v, self.buf_f32, self.buf_f32, self.buf_f32, self.buf_qsa_q, self.buf_qsa_gate, kv_k_buf, kv_v_buf };
            const qoffs = [_]u64{ 0, 0, 0, lg.qsa_q_norm, lg.qsa_k_norm, self.rope_inv_freq_off, 0, 0, kv_layer_off, kv_layer_off };
            c.mtl_enc_run(enc, self.p_qsa_qk_norm_rope_kv_b, &qbufs, &qoffs, 10, &qpp, @sizeOf(QsaPrepParams), @intCast(cfg.n_head + cfg.n_head_kv), M_u, 1, 256, 1, 1);

            if (use_sparse) {
                const sfp = QsaSparseFlashParams{
                    .n_head = @intCast(cfg.n_head),
                    .n_head_kv = @intCast(cfg.n_head_kv),
                    .head_dim = @intCast(cfg.head_dim),
                    .base_pos = @intCast(base_pos),
                    .M = M_u,
                    .kpool = @intCast(cfg.idx_kpool),
                    .max_sel_blks = @intCast(self.idx_max_sel_blks),
                };
                const abufs = [_]*c.MtlBuf{ self.buf_qsa_q, self.buf_qsa_gate, kv_k_buf, kv_v_buf, self.buf_idx_sel_blks, self.buf_idx_sel_cnts, self.buf_qsa_out };
                const aoffs = [_]u64{ 0, 0, kv_layer_off, kv_layer_off, 0, 0, 0 };
                c.mtl_enc_run(enc, self.p_qsa_attn_sparse_flash, &abufs, &aoffs, 7, &sfp, @sizeOf(QsaSparseFlashParams), @intCast(cfg.n_head_kv), (M_u + 3) / 4, 1, 256, 1, 1);
            } else {
                const qfp = QsaFlashParams{ .n_head = @intCast(cfg.n_head), .n_head_kv = @intCast(cfg.n_head_kv), .head_dim = @intCast(cfg.head_dim), .base_pos = @intCast(base_pos), .M = M_u };
                const abufs = [_]*c.MtlBuf{ self.buf_qsa_q, self.buf_qsa_gate, kv_k_buf, kv_v_buf, self.buf_qsa_out };
                const aoffs = [_]u64{ 0, 0, kv_layer_off, kv_layer_off, 0 };
                c.mtl_enc_run(enc, self.p_qsa_attn_flash, &abufs, &aoffs, 5, &qfp, @sizeOf(QsaFlashParams), @intCast(cfg.n_head_kv), (M_u + 3) / 4, 1, 256, 1, 1);
            }

            self.encodeSgmGemm(enc, lg.qsa_wo, self.buf_qsa_out, 0, self.buf_res_hc, 0, self.buf_hc_inject, 0, M_u, 1, 0, 0);
        }

        // FFN HC mix via hardware simdgroup_matrix!
        self.encodeHcMixSgm(enc, lg.hc_ffn_norm, lg.hc_ffn_down_inject, lg.hc_ffn_up, M_u);

        // MoE Router via hardware simdgroup_matrix!
        self.encodeSgmGemmOpt(enc, lg.moe_gate_inp, self.buf_cur, 0, self.buf_moe_router, 0, self.buf_hc_inject, 0, M_u, 0, 0, 0, true);

        {
            const mtp = MoeTopkParams{ .n_expert = @intCast(cfg.n_expert), .n_expert_used = @intCast(cfg.n_expert_used), .n_embd = n_embd_u };
            const bufs = [_]*c.MtlBuf{ self.buf_moe_router, self.buf_f32, self.buf_cur, self.buf_moe_top_idx, self.buf_moe_top_w, self.buf_moe_sh_gate };
            const offs = [_]u64{ 0, lg.moe_gate_inp_shexp, 0, 0, 0, 0 };
            c.mtl_enc_run(enc, self.p_moe_top8_b, &bufs, &offs, 6, &mtp, @sizeOf(MoeTopkParams), 1, M_u, 1, 256, 1, 1);
        }

        if (self.exp_cache != null) {
            self.encodeStreamedGroupedMoe(enc_ptr, gpu_s_acc, il, M_u);
        } else {
            {
                const gp = MoeGroupParams{ .M = M_u, .n_expert = @intCast(cfg.n_expert), .k_used = @intCast(cfg.n_expert_used) };
                const bufs = [_]*c.MtlBuf{ self.buf_moe_top_idx, self.buf_moe_exp_cnt, self.buf_moe_exp_off, self.buf_moe_packed };
                const offs = [_]u64{ 0, 0, 0, 0 };
                c.mtl_enc_run(enc, self.p_moe_group_experts, &bufs, &offs, 4, &gp, @sizeOf(MoeGroupParams), 1, 1, 1, 256, 1, 1);
            }
            self.encodeSgmGemmOpt(enc, lg.moe_gate_shexp, self.buf_cur, 0, self.buf_moe_sh_act, 0, self.buf_hc_inject, 0, M_u, 0, 0, 0, true);
            self.encodeSgmGemmOpt(enc, lg.moe_up_shexp, self.buf_cur, 0, self.buf_moe_sh_up, 0, self.buf_hc_inject, 0, M_u, 0, 0, 0, true);
            {
                const smp = SiluMulParams{ .n_ff = @intCast(cfg.n_ff_shexp), .M = M_u };
                const bufs = [_]*c.MtlBuf{ self.buf_moe_sh_act, self.buf_moe_sh_up };
                const offs = [_]u64{ 0, 0 };
                c.mtl_enc_run(enc, self.p_silu_mul_b, &bufs, &offs, 2, &smp, @sizeOf(SiluMulParams), (@as(u32, @intCast(cfg.n_ff_shexp)) + 255) / 256, M_u, 1, 256, 1, 1);
            }
            self.encodeSgmGemm(enc, lg.moe_down_shexp, self.buf_moe_sh_act, 0, self.buf_moe_sh_down, 0, self.buf_hc_inject, 0, M_u, 0, 0, 0);

            {
                const gxp = MoeGatherXParams{ .n_embd = n_embd_u, .total_slots = M_u * @as(u32, @intCast(cfg.n_expert_used)) };
                const gxbufs = [_]*c.MtlBuf{ self.buf_cur, self.buf_moe_packed, self.buf_gdn_qkvz };
                const gxoffs = [_]u64{ 0, 0, 0 };
                c.mtl_enc_run(enc, self.p_moe_gather_x_f16, &gxbufs, &gxoffs, 3, &gxp, @sizeOf(MoeGatherXParams), (n_embd_u + 511) / 512, gxp.total_slots, 1, 128, 1, 1);

                const mgup = MoeGateUpParams{
                    .n_embd = n_embd_u, .n_ff = @intCast(cfg.n_ff_exp),
                    .row_bytes_g = lg.moe_gate_exps.row_bytes, .row_bytes_u = lg.moe_up_exps.row_bytes,
                    .exp_bytes_g = lg.moe_gate_exps.exp_bytes, .exp_bytes_u = lg.moe_up_exps.exp_bytes,
                    .type_g = @intFromEnum(lg.moe_gate_exps.ggml_type), .type_u = @intFromEnum(lg.moe_up_exps.ggml_type),
                };
                const pipe = self.getSpecPipe(PipeKind.moe_gate_up_sgm, mgup.type_g, mgup.type_u);
                const bufs = [_]*c.MtlBuf{ lg.moe_gate_exps.buf, lg.moe_up_exps.buf, self.buf_gdn_qkvz, self.buf_moe_exp_cnt, self.buf_moe_exp_off, self.buf_moe_packed, self.buf_moe_act, self.buf_tables };
                const offs = [_]u64{ lg.moe_gate_exps.offset, lg.moe_up_exps.offset, 0, 0, 0, 0, 0, 0 };
                c.mtl_enc_run(enc, pipe, &bufs, &offs, 8, &mgup, @sizeOf(MoeGateUpParams), (@as(u32, @intCast(cfg.n_ff_exp)) + 31) / 32, @intCast(cfg.n_expert), 1, 128, 1, 1);
            }

            {
                const p_d = MoeSgmParams{ .cols = @intCast(cfg.n_ff_exp), .rows = n_embd_u, .row_bytes = lg.moe_down_exps.row_bytes, .exp_bytes = lg.moe_down_exps.exp_bytes };
                const pipe_d = self.getSpecPipe(PipeKind.moe_gemm_sgm, @intFromEnum(lg.moe_down_exps.ggml_type), 1);
                const dbufs = [_]*c.MtlBuf{ lg.moe_down_exps.buf, self.buf_moe_act, self.buf_moe_exp_cnt, self.buf_moe_exp_off, self.buf_moe_packed, self.buf_moe_slot_down, self.buf_tables };
                const doffs = [_]u64{ lg.moe_down_exps.offset, 0, 0, 0, 0, 0, 0 };
                c.mtl_enc_run(enc, pipe_d, &dbufs, &doffs, 7, &p_d, @sizeOf(MoeSgmParams), (n_embd_u + 63) / 64, @intCast(cfg.n_expert), 1, 128, 1, 1);
            }

            {
                const mrp = MoeReduceParams{ .n_embd = n_embd_u, .M = M_u };
                const bufs = [_]*c.MtlBuf{ self.buf_moe_slot_down, self.buf_moe_sh_down, self.buf_moe_top_w, self.buf_moe_sh_gate, self.buf_hc_inject, self.buf_res_hc };
                const offs = [_]u64{ 0, 0, 0, 0, 0, 0 };
                c.mtl_enc_run(enc, self.p_moe_reduce_hc_grp, &bufs, &offs, 6, &mrp, @sizeOf(MoeReduceParams), (n_embd_u + 255) / 256, M_u, 1, 256, 1, 1);
            }
        }
    }

    pub fn setEmbeddingOverride(self: *MetalEngine, start_pos: usize, n_tokens: usize, data: []const f32) void {
        self.embed_override = .{ .start_pos = start_pos, .n_tokens = n_tokens, .data = data };
    }

    pub fn clearEmbeddingOverride(self: *MetalEngine) void {
        self.embed_override = null;
    }

    pub fn forwardPrefillChunk(self: *MetalEngine, tokens: []const u32, compute_last_logits: bool) !struct { argmax_id: u32, gpu_seconds: f64 } {
        return self.forwardPrefillChunkOpt(tokens, compute_last_logits, true);
    }

    pub fn forwardPrefillChunkOpt(self: *MetalEngine, tokens: []const u32, compute_last_logits: bool, ingest_dflash: bool) !struct { argmax_id: u32, gpu_seconds: f64 } {
        const M = tokens.len;
        std.debug.assert(M >= 1 and M <= self.maxPrefillChunk());
        const cfg = &self.cfg;
        if (self.pos + M > self.max_ctx) return error.ContextFull;

        const base_pos = self.pos;
        const n_embd = cfg.n_embd;
        const hc_mult = cfg.hc_mult;
        const hc_dim = n_embd * hc_mult;
        const src_bank = self.bank;
        const dst_bank = self.bank ^ 1;

        // 0. 8-thread parallel CPU lazy lookup for all M tokens' embeddings & SSD PLE n-gram rows!
        {
            const res_ptr: [*]f32 = @ptrCast(@alignCast(c.mtl_buf_contents(self.buf_res_hc)));
            const ple_dst_all: [*]f32 = @ptrCast(@alignCast(c.mtl_buf_contents(self.buf_ple_emb)));
            const ple_dim = cfg.ple_n_heads * cfg.ple_head_dim;

            for (0..M) |m| self.tok_history[base_pos + m] = tokens[m];

            const PleTask = struct {
                eng: *const MetalEngine,
                tokens: []const u32,
                base_pos: usize,
                res_ptr: [*]f32,
                ple_dst_all: [*]f32,
                ple_dim: usize,
                hc_dim: usize,
                start_m: usize,
                end_m: usize,

                fn run(task: @This()) void {
                    const c_cfg = &task.eng.cfg;
                    const ne = c_cfg.n_embd;
                    const hm = c_cfg.hc_mult;
                    // Async kernel page prefetch for PLE rows to saturate NVMe random-read queue depth!
                    if (task.eng.ple_tok_embd) |ple_tbl| {
                        var pm = task.start_m;
                        while (pm < task.end_m) : (pm += 1) {
                            var rows: [32]u64 = @splat(0);
                            qwen4.computePleRows(c_cfg, task.eng.tok_history, task.base_pos + pm, rows[0..c_cfg.ple_n_heads]);
                            for (0..c_cfg.ple_n_heads) |h| {
                                const rb = ple_tbl.rowBytes(@intCast(rows[h]));
                                const page_addr = @intFromPtr(rb.ptr) & ~@as(usize, 16383);
                                const page_end = (@intFromPtr(rb.ptr) + rb.len + 16383) & ~@as(usize, 16383);
                                _ = madvise(@ptrFromInt(page_addr), page_end - page_addr, MADV_WILLNEED_MACOS);
                            }
                        }
                    }
                    var m = task.start_m;
                    while (m < task.end_m) : (m += 1) {
                        const tok_id = task.tokens[m];
                        const dst_m = task.res_ptr + m * task.hc_dim;
                        const abs_pos = task.base_pos + m;
                        var used_ov = false;
                        if (task.eng.embed_override) |ov| {
                            if (abs_pos >= ov.start_pos and abs_pos < ov.start_pos + ov.n_tokens) {
                                const oi = abs_pos - ov.start_pos;
                                @memcpy(dst_m[0..ne], ov.data[oi * ne ..][0..ne]);
                                used_ov = true;
                            }
                        }
                        if (!used_ov) {
                            quant.dequantizeRow(task.eng.tok_embd_cpu.ggml_type, task.eng.tok_embd_cpu.rowBytes(tok_id), dst_m[0..ne]);
                        }
                        for (1..hm) |s| @memcpy(dst_m[s * ne ..][0..ne], dst_m[0..ne]);
                        if (task.eng.ple_tok_embd) |ple_tbl| {
                            var rows: [32]u64 = @splat(0);
                            qwen4.computePleRows(c_cfg, task.eng.tok_history, task.base_pos + m, rows[0..c_cfg.ple_n_heads]);
                            const pd = task.ple_dst_all + m * task.ple_dim;
                            for (0..c_cfg.ple_n_heads) |h| {
                                const row_idx: usize = @intCast(rows[h]);
                                quant.dequantizeRow(ple_tbl.ggml_type, ple_tbl.rowBytes(row_idx), pd[h * c_cfg.ple_head_dim ..][0..c_cfg.ple_head_dim]);
                            }
                            if (task.eng.ple_tok_embd_scale != 1.0) {
                                for (0..task.ple_dim) |i| pd[i] *= task.eng.ple_tok_embd_scale;
                            }
                        }
                    }
                }
            };

            const n_threads: usize = @min(16, M);
            var handles: [16]?std.Thread = @splat(null);
            const chunk_m = (M + n_threads - 1) / n_threads;
            for (1..n_threads) |ti| {
                const s = ti * chunk_m;
                if (s >= M) break;
                const e = @min(M, s + chunk_m);
                const task = PleTask{
                    .eng = self, .tokens = tokens, .base_pos = base_pos,
                    .res_ptr = res_ptr, .ple_dst_all = ple_dst_all,
                    .ple_dim = ple_dim, .hc_dim = hc_dim, .start_m = s, .end_m = e,
                };
                handles[ti] = std.Thread.spawn(.{}, PleTask.run, .{task}) catch null;
                if (handles[ti] == null) PleTask.run(task);
            }
            PleTask.run(.{
                .eng = self, .tokens = tokens, .base_pos = base_pos,
                .res_ptr = res_ptr, .ple_dst_all = ple_dst_all,
                .ple_dim = ple_dim, .hc_dim = hc_dim, .start_m = 0, .end_m = @min(M, chunk_m),
            });
            for (1..n_threads) |ti| {
                if (handles[ti]) |h| h.join();
            }
        }

        var enc = c.mtl_enc_begin(self.ctx);
        var gpu_s: f64 = 0.0;
        const M_u: u32 = @intCast(M);
        const n_embd_u: u32 = @intCast(n_embd);
        const hc_mult_u: u32 = @intCast(hc_mult);
        const hc_dim_u: u32 = @intCast(hc_dim);

        for (0..self.layers.len) |il| self.encodeSingleLayerPrefill(&enc, &gpu_s, il, base_pos, M_u, src_bank, dst_bank);

        // Only compute LM Head + Argmax on the LAST token (index M-1) of the final chunk!
        if (compute_last_logits) {
            const last_res_off = (M - 1) * hc_dim * 4;
            const np = HcNormParams{ .n_embd = n_embd_u, .eps = cfg.rms_eps };
            const nbufs = [_]*c.MtlBuf{ self.buf_res_hc, self.buf_f32, self.buf_xn_hc };
            const noffs = [_]u64{ last_res_off, self.hc_head_norm, 0 };
            c.mtl_enc_run(enc, self.p_hc_norm, &nbufs, &noffs, 3, &np, @sizeOf(HcNormParams), hc_mult_u, 1, 1, 256, 1, 1);

            const dp = HcDownParams{ .hc_dim = hc_dim_u, .hc_lr = @intCast(cfg.hc_low_rank), .hc_mult = hc_mult_u, .row_bytes = self.hc_head_down.row_bytes, .ggml_type = @intFromEnum(self.hc_head_down.ggml_type), .has_inject = 0 };
            const dbufs = [_]*c.MtlBuf{ self.hc_head_down.buf, self.buf_xn_hc, self.buf_hc_lo, self.buf_hc_inject, self.buf_tables };
            const doffs = [_]u64{ self.hc_head_down.offset, 0, 0, 0, 0 };
            c.mtl_enc_run(enc, self.hc_head_down.pipe.?, &dbufs, &doffs, 5, &dp, @sizeOf(HcDownParams), (@as(u32, @intCast(cfg.hc_low_rank)) + 1) / 2, 1, 1, 64, 1, 1);

            const up = HcUpParams{ .n_embd = n_embd_u, .hc_lr = @intCast(cfg.hc_low_rank), .hc_mult = hc_mult_u, .row_bytes = self.hc_head_up.row_bytes, .ggml_type = @intFromEnum(self.hc_head_up.ggml_type) };
            const ubufs = [_]*c.MtlBuf{ self.hc_head_up.buf, self.buf_hc_lo, self.buf_xn_hc, self.buf_cur, self.buf_tables };
            const uoffs = [_]u64{ self.hc_head_up.offset, 0, 0, 0, 0 };
            c.mtl_enc_run(enc, self.hc_head_up.pipe.?, &ubufs, &uoffs, 5, &up, @sizeOf(HcUpParams), (n_embd_u + 7) / 8, 1, 1, 128, 1, 1);

            self.encodeMatVec(enc, self.output, self.buf_cur, 0, self.buf_logits, 0);

            const ap = ArgmaxParams{ .n = @intCast(cfg.n_vocab) };
            const a1b = [_]*c.MtlBuf{ self.buf_logits, self.buf_argmax_vals, self.buf_argmax_idxs };
            const a1o = [_]u64{ 0, 0, 0 };
            c.mtl_enc_run(enc, self.p_argmax_s1, &a1b, &a1o, 3, &ap, @sizeOf(ArgmaxParams), 256, 1, 1, 256, 1, 1);
            const a2b = [_]*c.MtlBuf{ self.buf_argmax_vals, self.buf_argmax_idxs, self.buf_argmax_out };
            const a2o = [_]u64{ 0, 0, 0 };
            c.mtl_enc_run(enc, self.p_argmax_s2, &a2b, &a2o, 3, null, 0, 1, 1, 1, 256, 1, 1);
        }

        if (ingest_dflash) {
            if (self.dflash2) |*df| {
                df.encodeIngestTaps(@ptrCast(enc), M, base_pos);
            }
        }
        gpu_s += c.mtl_enc_commit_and_wait(enc);
        self.bank = dst_bank;
        self.pos = base_pos + M;

        const argmax_ptr: *const u32 = @ptrCast(@alignCast(c.mtl_buf_contents(self.buf_argmax_out)));
        return .{ .argmax_id = if (compute_last_logits) argmax_ptr.* else 0, .gpu_seconds = gpu_s };
    }

    fn encodeSgmGemmOpt(
        self: *MetalEngine,
        enc: *c.MtlEnc,
        w: GpuTensor,
        x_buf: *c.MtlBuf,
        x_off: u64,
        y_buf: *c.MtlBuf,
        y_off: u64,
        aux_buf: *c.MtlBuf,
        aux_off: u64,
        M: u32,
        epilogue: u32,
        extra0: u32,
        extra1: u32,
        x_f16_ready: bool,
    ) void {
        const gt = @intFromEnum(w.ggml_type);
        const p = SgmGemmParams{
            .cols = w.cols,
            .rows = w.rows,
            .row_bytes = w.row_bytes,
            .M = M,
            .extra0 = extra0,
            .extra1 = extra1,
        };
        const w_f16_need: usize = @as(usize, w.rows) * @as(usize, w.cols) * 2;
        const x_f16_need: usize = @as(usize, M) * @as(usize, w.cols) * 2;
        // Fused on-the-fly dequant BM=64xBN=64 SGM GEMM for Q8_0 when buf_w_f16 is too small (e.g., 16 GiB Macs):
        if (M >= 128 and gt == 8 and w_f16_need > self.buf_w_f16_bytes and x_f16_need <= self.buf_x_f16_bytes and (w.cols & 31) == 0) {
            if (!x_f16_ready) {
                const cnt4: u32 = (M * w.cols) >> 2;
                const cp = F32ToF16Params{ .count4 = cnt4 };
                const cbufs = [_]*c.MtlBuf{ x_buf, self.buf_x_f16 };
                const coffs = [_]u64{ x_off, 0 };
                c.mtl_enc_run(enc, self.p_f32_to_f16, &cbufs, &coffs, 2, &cp, @sizeOf(F32ToF16Params), (cnt4 + 255) / 256, 1, 1, 256, 1, 1);
            }
            const pipe = self.getSpecPipe(PipeKind.gemm_q_sgm64, gt, epilogue);
            const bufs = [_]*c.MtlBuf{ w.buf, self.buf_x_f16, y_buf, aux_buf, self.buf_tables };
            const offs = [_]u64{ w.offset, 0, y_off, aux_off, 0 };
            c.mtl_enc_run(enc, pipe, &bufs, &offs, 5, &p, @sizeOf(SgmGemmParams), (M + 63) / 64, (w.rows + 63) / 64, 1, 128, 1, 1);
            return;
        }
        if (M >= 128 and (gt == 1 or w_f16_need <= self.buf_w_f16_bytes) and x_f16_need <= self.buf_x_f16_bytes and (w.cols & 31) == 0) {
            // 1. Dequantize W ONCE into private FP16 buffer (SKIPPED if W is already native FP16, e.g. repacked MoE routers!)
            var w_src_buf = self.buf_w_f16;
            var w_src_off: u64 = 0;
            if (gt == 1) {
                w_src_buf = w.buf;
                w_src_off = w.offset;
            } else {
                const dp = DequantF16Params{ .cols = w.cols, .rows = w.rows, .row_bytes = w.row_bytes };
                const dpipe = self.getSpecPipe(PipeKind.dequant_f16, gt, 0);
                const dbufs = [_]*c.MtlBuf{ w.buf, self.buf_w_f16, self.buf_tables };
                const doffs = [_]u64{ w.offset, 0, 0 };
                const n_h16: u32 = w.cols >> 4;
                if (n_h16 >= 128) {
                    c.mtl_enc_run(enc, dpipe, &dbufs, &doffs, 3, &dp, @sizeOf(DequantF16Params), (n_h16 + 127) / 128, w.rows, 1, 128, 1, 1);
                } else {
                    const rows_per_tg: u32 = 128 / n_h16;
                    c.mtl_enc_run(enc, dpipe, &dbufs, &doffs, 3, &dp, @sizeOf(DequantF16Params), 1, (w.rows + rows_per_tg - 1) / rows_per_tg, 1, 128, 1, 1);
                }
            }

            // 2. Convert X[M, K] FP32 -> FP16 once (skipped if buf_x_f16 already holds X!)
            if (!x_f16_ready) {
                const count4: u32 = (M * w.cols) >> 2;
                const fp = F32ToF16Params{ .count4 = count4 };
                const fbufs = [_]*c.MtlBuf{ x_buf, self.buf_x_f16 };
                const foffs = [_]u64{ x_off, 0 };
                c.mtl_enc_run(enc, self.p_f32_to_f16, &fbufs, &foffs, 2, &fp, @sizeOf(F32ToF16Params), (count4 + 255) / 256, 1, 1, 256, 1, 1);
            }

            // 3. Padded 4-SG BM=64xBN=64 FP16 simdgroup_matrix GEMM (stride=36, 9 KiB shmem)!
            const gpipe = self.getSpecPipe(PipeKind.gemm_f16_sgm, 0, epilogue);
            const gbufs = [_]*c.MtlBuf{ w_src_buf, self.buf_x_f16, y_buf, aux_buf };
            const goffs = [_]u64{ w_src_off, 0, y_off, aux_off };
            c.mtl_enc_run(enc, gpipe, &gbufs, &goffs, 4, &p, @sizeOf(SgmGemmParams), (M + 63) / 64, (w.rows + 63) / 64, 1, 128, 1, 1);
            return;
        }
        const pipe = self.getSpecPipe(PipeKind.gemm_sgm, gt, epilogue);
        const bufs = [_]*c.MtlBuf{ w.buf, x_buf, y_buf, aux_buf, self.buf_tables };
        const offs = [_]u64{ w.offset, x_off, y_off, aux_off, 0 };
        // M on grid.x, N (weights) on grid.y -> 100% L2 weight reuse across all 10 M4 GPU cores!
        c.mtl_enc_run(enc, pipe, &bufs, &offs, 5, &p, @sizeOf(SgmGemmParams), (M + 31) / 32, (w.rows + 63) / 64, 1, 128, 1, 1);
    }

    fn encodeSgmGemm(
        self: *MetalEngine,
        enc: *c.MtlEnc,
        w: GpuTensor,
        x_buf: *c.MtlBuf,
        x_off: u64,
        y_buf: *c.MtlBuf,
        y_off: u64,
        aux_buf: *c.MtlBuf,
        aux_off: u64,
        M: u32,
        epilogue: u32,
        extra0: u32,
        extra1: u32,
    ) void {
        self.encodeSgmGemmOpt(enc, w, x_buf, x_off, y_buf, y_off, aux_buf, aux_off, M, epilogue, extra0, extra1, false);
    }

    fn encodeHcMixSgm(self: *MetalEngine, enc: *c.MtlEnc, norm_off: u64, down_w: GpuTensor, up_w: GpuTensor, M: u32) void {
        const n_embd: u32 = @intCast(self.cfg.n_embd);
        const hc_mult: u32 = @intCast(self.cfg.hc_mult);
        const hc_lr: u32 = @intCast(self.cfg.hc_low_rank);
        const down_w_bytes: usize = @as(usize, down_w.rows) * @as(usize, down_w.cols) * 2;
        const up_w_bytes: usize = @as(usize, up_w.rows) * @as(usize, up_w.cols) * 2;
        const hc_x_need: usize = @as(usize, M) * @as(usize, n_embd * hc_mult) * 2;
        if (M >= 128 and down_w_bytes <= self.buf_w_f16_bytes and up_w_bytes <= self.buf_w_f16_bytes and hc_x_need <= self.buf_x_f16_bytes and (down_w.cols & 31) == 0 and (up_w.cols & 31) == 0) {
            // Fast FP32-exact fused HC Mix: single-pass res_hc read -> FP32 xn_hc + FP16 buf_x_f16 (zero k_f32_to_f16!)
            // 1. Single-pass res_hc -> FP32 buf_xn_hc (exact!) + FP16 buf_x_f16 (ready for hc_down!)
            const np = HcNormParams{ .n_embd = n_embd, .eps = self.cfg.rms_eps };
            const nbufs = [_]*c.MtlBuf{ self.buf_res_hc, self.buf_f32, self.buf_xn_hc, self.buf_x_f16 };
            const noffs = [_]u64{ 0, norm_off, 0, 0 };
            c.mtl_enc_run(enc, self.p_hc_norm_f16_prefill, &nbufs, &noffs, 4, &np, @sizeOf(HcNormParams), hc_mult, M, 1, 256, 1, 1);

            // 2. HC down: reads buf_x_f16 directly (already populated by k_hc_norm_f16_prefill!)
            self.encodeSgmGemmOpt(enc, down_w, self.buf_xn_hc, 0, self.buf_hc_lo, 0, self.buf_hc_inject, 0, M, 2, hc_lr, hc_mult, true);

            // 3. HC up with fused epilogue 3: writes FP32 (0.25 * xn_hc * sigmoid(val)) into buf_moe_slot_down!
            self.encodeSgmGemmOpt(enc, up_w, self.buf_hc_lo, 0, self.buf_moe_slot_down, 0, self.buf_xn_hc, 0, M, 3, 0, 0, false);

            // 4. Sum 4 FP32 streams -> buf_cur (FP32) AND buf_x_f16 (FP16 pre-cached for downstream GDN/QSA/MoE!)
            const mp = HcMeanParams{ .n_embd = n_embd, .M = M };
            const mbufs = [_]*c.MtlBuf{ self.buf_moe_slot_down, self.buf_cur, self.buf_x_f16 };
            const moffs = [_]u64{ 0, 0, 0 };
            c.mtl_enc_run(enc, self.p_hc_sum4_f16_b, &mbufs, &moffs, 3, &mp, @sizeOf(HcMeanParams), (n_embd + 255) / 256, M, 1, 256, 1, 1);
            return;
        }

        const np = HcNormParams{ .n_embd = n_embd, .eps = self.cfg.rms_eps };
        const nbufs = [_]*c.MtlBuf{ self.buf_res_hc, self.buf_f32, self.buf_xn_hc };
        const noffs = [_]u64{ 0, norm_off, 0 };
        c.mtl_enc_run(enc, self.p_hc_norm_b, &nbufs, &noffs, 3, &np, @sizeOf(HcNormParams), hc_mult, M, 1, 256, 1, 1);

        // HC down + inject + silu via hardware simdgroup_matrix (epilogue = 2)!
        self.encodeSgmGemm(enc, down_w, self.buf_xn_hc, 0, self.buf_hc_lo, 0, self.buf_hc_inject, 0, M, 2, hc_lr, hc_mult);

        // HC up via hardware simdgroup_matrix (epilogue = 0) -> alias buf_moe_slot_down -> sigmoid + mean!
        self.encodeSgmGemm(enc, up_w, self.buf_hc_lo, 0, self.buf_moe_slot_down, 0, self.buf_hc_inject, 0, M, 0, 0, 0);
        const mp = HcMeanParams{ .n_embd = n_embd, .M = M };
        const mbufs = [_]*c.MtlBuf{ self.buf_moe_slot_down, self.buf_xn_hc, self.buf_cur };
        const moffs = [_]u64{ 0, 0, 0 };
        c.mtl_enc_run(enc, self.p_hc_sigmoid_mean_b, &mbufs, &moffs, 3, &mp, @sizeOf(HcMeanParams), (n_embd + 255) / 256, M, 1, 256, 1, 1);
    }

    pub fn forwardBatch(
        self: *MetalEngine,
        tokens: []const u32,
        logits_mode: enum { none, last_only, all },
    ) !BatchResult {
        const M = tokens.len;
        std.debug.assert(M >= 1 and M <= MAX_BATCH);
        const cfg = &self.cfg;
        if (self.pos + M > self.max_ctx) return error.ContextFull;

        const base_pos = self.pos;
        const n_embd = cfg.n_embd;
        const hc_mult = cfg.hc_mult;
        const hc_dim = n_embd * hc_mult;
        const src_bank = self.bank;
        const dst_bank = self.bank ^ 1;

        // 0. CPU lazy lookup for all M tokens' embeddings & PLE n-gram rows
        {
            const res_ptr: [*]f32 = @ptrCast(@alignCast(c.mtl_buf_contents(self.buf_res_hc)));
            const ple_dst_all: [*]f32 = @ptrCast(@alignCast(c.mtl_buf_contents(self.buf_ple_emb)));
            const ple_dim = cfg.ple_n_heads * cfg.ple_head_dim;

            for (0..M) |m| self.tok_history[base_pos + m] = tokens[m];
            // Fire async kernel page prefetch for all M * 16 PLE rows up-front to hide NVMe random-read latency!
            if (self.ple_tok_embd) |ple_tbl| {
                for (0..M) |m| {
                    var rows: [32]u64 = @splat(0);
                    qwen4.computePleRows(cfg, self.tok_history, base_pos + m, rows[0..cfg.ple_n_heads]);
                    for (0..cfg.ple_n_heads) |h| {
                        const rb = ple_tbl.rowBytes(@intCast(rows[h]));
                        const page_addr = @intFromPtr(rb.ptr) & ~@as(usize, 16383);
                        const page_end = (@intFromPtr(rb.ptr) + rb.len + 16383) & ~@as(usize, 16383);
                        _ = madvise(@ptrFromInt(page_addr), page_end - page_addr, MADV_WILLNEED_MACOS);
                    }
                }
            }
            for (0..M) |m| {
                const tok_id = tokens[m];
                const dst_m = res_ptr + m * hc_dim;
                const abs_pos = base_pos + m;
                var used_ov = false;
                if (self.embed_override) |ov| {
                    if (abs_pos >= ov.start_pos and abs_pos < ov.start_pos + ov.n_tokens) {
                        const oi = abs_pos - ov.start_pos;
                        @memcpy(dst_m[0..n_embd], ov.data[oi * n_embd ..][0..n_embd]);
                        used_ov = true;
                    }
                }
                if (!used_ov) {
                    quant.dequantizeRow(self.tok_embd_cpu.ggml_type, self.tok_embd_cpu.rowBytes(tok_id), dst_m[0..n_embd]);
                }
                for (1..hc_mult) |s| {
                    @memcpy(dst_m[s * n_embd ..][0..n_embd], dst_m[0..n_embd]);
                }

                if (self.ple_tok_embd) |ple_tbl| {
                    var rows: [32]u64 = @splat(0);
                    qwen4.computePleRows(cfg, self.tok_history, base_pos + m, rows[0..cfg.ple_n_heads]);
                    const pd = ple_dst_all + m * ple_dim;
                    for (0..cfg.ple_n_heads) |h| {
                        const row_idx: usize = @intCast(rows[h]);
                        quant.dequantizeRow(ple_tbl.ggml_type, ple_tbl.rowBytes(row_idx), pd[h * cfg.ple_head_dim ..][0..cfg.ple_head_dim]);
                    }
                    if (self.ple_tok_embd_scale != 1.0) {
                        for (0..ple_dim) |i| pd[i] *= self.ple_tok_embd_scale;
                    }
                }
            }
        }

        var enc = c.mtl_enc_begin(self.ctx);
        var gpu_s: f64 = 0.0;
        const M_u: u32 = @intCast(M);
        const n_embd_u: u32 = @intCast(n_embd);
        const hc_mult_u: u32 = @intCast(hc_mult);
        const hc_dim_u: u32 = @intCast(hc_dim);
        const key_dim: u32 = @intCast(cfg.ssm_state_size * cfg.ssm_n_k_heads);
        const val_dim: u32 = @intCast(cfg.ssm_state_size * cfg.ssm_n_v_heads);
        const conv_dim: u32 = key_dim * 2 + val_dim;
        const qkvz_stride: u32 = conv_dim + val_dim;

        for (self.layers, 0..) |*lg, il| {
            if (lg.has_ple) {
                const b_pk = self.buf_moe_slot_down;
                const b_pg = self.buf_ple_gated;
                const b_pn = self.buf_ple_normed;
                self.encodeMatMulBatch(enc, lg.ple_key, self.buf_ple_emb, 0, b_pk, 0, M_u);
                self.encodeMatMulBatch(enc, lg.ple_value, self.buf_ple_emb, 0, self.buf_ple_val, 0, M_u);

                const ple_hist_len: u32 = @intCast((cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size);
                const pp = PleParams{
                    .n_embd = n_embd_u,
                    .hc_dim = hc_dim_u,
                    .kern = @intCast(cfg.ple_conv_kernel),
                    .dil = @intCast(cfg.ple_ngram_size),
                    .hist_len = ple_hist_len,
                    .eps = cfg.rms_eps,
                };
                const gbufs = [_]*c.MtlBuf{ b_pk, self.buf_ple_val, self.buf_res_hc, self.buf_f32, self.buf_f32, self.buf_f32, b_pg, b_pn };
                const goffs = [_]u64{ 0, 0, 0, lg.ple_norm_key, lg.ple_norm_query, lg.ple_norm_conv, 0, 0 };
                c.mtl_enc_run(enc, self.p_ple_gate_norm_b, &gbufs, &goffs, 8, &pp, @sizeOf(PleParams), hc_mult_u, M_u, 1, 256, 1, 1);

                const pcp = BatchPleConvParams{
                    .hc_dim = hc_dim_u,
                    .kern = @intCast(cfg.ple_conv_kernel),
                    .dil = @intCast(cfg.ple_ngram_size),
                    .hist_len = ple_hist_len,
                    .M = M_u,
                    .update_res = 1,
                };
                const cbufs = [_]*c.MtlBuf{ b_pg, b_pn, self.buf_f32, self.buf_ple_conv_hist[src_bank], self.buf_ple_conv_hist[dst_bank], self.buf_res_hc };
                const coffs = [_]u64{ 0, 0, lg.ple_conv1d, 0, 0, 0 };
                c.mtl_enc_run(enc, self.p_ple_conv_add_b, &cbufs, &coffs, 6, &pcp, @sizeOf(BatchPleConvParams), (hc_dim_u + 255) / 256, 1, 1, 256, 1, 1);
            }

            self.encodeHcMixBatch(enc, lg.hc_attn_norm, lg.hc_attn_down_inject, lg.hc_attn_up, true, M_u);
            if (self.dflash2) |*df| {
                if (df.tapIndexForLayer(il)) |ti| {
                    df.encodeCaptureTap(@ptrCast(enc), ti, @ptrCast(self.buf_cur), M_u);
                }
            }

            if (lg.is_recr) {
                const recr_idx: u64 = @intCast(cfg.recr_idx_of_layer[il]);
                const conv_hist_off = recr_idx * (cfg.ssm_conv_kernel - 1) * conv_dim * 4;
                const ssm_state_off = recr_idx * cfg.ssm_n_v_heads * cfg.ssm_state_size * cfg.ssm_state_size * 4;
                // Write directly into per-layer saved buffers so rollbackBatch has all inputs ready!
                const save_qkvz_off = recr_idx * MAX_BATCH * qkvz_stride * 4;
                const save_conv_off = recr_idx * MAX_BATCH * conv_dim * 4;
                const save_ba_off = recr_idx * MAX_BATCH * 2 * cfg.ssm_n_v_heads * 4;

                self.encodeMatMulBatch(enc, lg.gdn_qkv_gate, self.buf_cur, 0, self.buf_save_gdn_qkvz, save_qkvz_off, M_u);
                const gdn_t_ok = (M_u <= 4 and (@intFromEnum(lg.gdn_qkv_gate.ggml_type) == 13 or @intFromEnum(lg.gdn_qkv_gate.ggml_type) == 12 or @intFromEnum(lg.gdn_qkv_gate.ggml_type) == 8));
                self.encodeMatMulBatchOpt(enc, lg.gdn_beta_alpha, self.buf_cur, 0, self.buf_save_gdn_ba, save_ba_off, M_u, gdn_t_ok);

                const gcp = BatchGdnConvParams{
                    .conv_dim = conv_dim,
                    .qkvz_stride = qkvz_stride,
                    .kern = @intCast(cfg.ssm_conv_kernel),
                    .M = M_u,
                    .write_out = 1,
                };
                const cbufs = [_]*c.MtlBuf{ self.buf_save_gdn_qkvz, self.buf_f32, self.buf_gdn_conv_hist[src_bank], self.buf_gdn_conv_hist[dst_bank], self.buf_save_gdn_conv_out };
                const coffs = [_]u64{ save_qkvz_off, lg.gdn_conv1d, conv_hist_off, conv_hist_off, save_conv_off };
                c.mtl_enc_run(enc, self.p_gdn_conv_silu_b, &cbufs, &coffs, 5, &gcp, @sizeOf(BatchGdnConvParams), (conv_dim + 255) / 256, 1, 1, 256, 1, 1);

                const l2p = BatchL2Params{ .head_dim = @intCast(cfg.ssm_state_size), .conv_dim = conv_dim, .eps = cfg.rms_eps };
                const l2bufs = [_]*c.MtlBuf{self.buf_save_gdn_conv_out};
                const l2offs = [_]u64{save_conv_off};
                c.mtl_enc_run(enc, self.p_gdn_l2norm_qk_b, &l2bufs, &l2offs, 1, &l2p, @sizeOf(BatchL2Params), @intCast(2 * cfg.ssm_n_k_heads), M_u, 1, 128, 1, 1);

                const grp = BatchGdnRecParams{
                    .S = @intCast(cfg.ssm_state_size),
                    .H_k = @intCast(cfg.ssm_n_k_heads),
                    .H_v = @intCast(cfg.ssm_n_v_heads),
                    .key_dim = key_dim,
                    .conv_dim = conv_dim,
                    .qkvz_stride = qkvz_stride,
                    .M = M_u,
                    .write_out = 1,
                    .eps = cfg.rms_eps,
                };
                const rbufs = [_]*c.MtlBuf{ self.buf_save_gdn_conv_out, self.buf_save_gdn_qkvz, self.buf_save_gdn_ba, self.buf_f32, self.buf_f32, self.buf_f32, self.buf_gdn_ssm_state[src_bank], self.buf_gdn_ssm_state[dst_bank], self.buf_gdn_attn_out };
                const roffs = [_]u64{ save_conv_off, save_qkvz_off, save_ba_off, lg.gdn_ssm_a, lg.gdn_dt_bias, lg.gdn_ssm_norm, ssm_state_off, ssm_state_off, 0 };
                c.mtl_enc_run(enc, self.p_gdn_rec_b, &rbufs, &roffs, 9, &grp, @sizeOf(BatchGdnRecParams), @intCast(cfg.ssm_n_v_heads), 4, 1, 128, 1, 1);
                const nbufs = [_]*c.MtlBuf{ self.buf_gdn_attn_out, self.buf_save_gdn_qkvz, self.buf_f32 };
                const noffs = [_]u64{ 0, save_qkvz_off, lg.gdn_ssm_norm };
                c.mtl_enc_run(enc, self.p_gdn_norm_gate_b, &nbufs, &noffs, 3, &grp, @sizeOf(BatchGdnRecParams), @intCast(cfg.ssm_n_v_heads), M_u, 1, 128, 1, 1);

                self.encodeMatMulHcCombineBatch(enc, lg.gdn_ssm_out, self.buf_gdn_attn_out, 0, M_u);
            } else {
                const qsa_idx: u64 = @intCast(cfg.qsa_idx_of_layer[il]);
                const kv_layer_off = qsa_idx * self.max_ctx * kvTokenBytes(cfg);

                self.encodeQsaIdxUpdateKeys(enc, lg, qsa_idx, base_pos, M_u, false, false);
                // group_size=1 so each speculative token m=0..M-1 selects its OWN strictly causal Top-512 blocks
                // (never leaking future draft tokens into earlier tokens' block selection!)
                const use_sparse = self.encodeQsaIdxSelect(enc, lg, qsa_idx, base_pos, M_u, 1, false, false);

                self.encodeMatMulBatch(enc, lg.qsa_wq, self.buf_cur, 0, self.buf_qsa_qfull, 0, M_u);
                const qsa_t_ok = (M_u <= 8 and @intFromEnum(lg.qsa_wq.ggml_type) == 8);
                self.encodeMatMulBatchOpt(enc, lg.qsa_wk, self.buf_cur, 0, self.buf_qsa_k, 0, M_u, qsa_t_ok);
                self.encodeMatMulBatchOpt(enc, lg.qsa_wv, self.buf_cur, 0, self.buf_qsa_v, 0, M_u, qsa_t_ok);

                const qpp = QsaPrepParams{
                    .n_head = @intCast(cfg.n_head),
                    .n_head_kv = @intCast(cfg.n_head_kv),
                    .head_dim = @intCast(cfg.head_dim),
                    .rope_dim = @intCast(cfg.rope_dim),
                    .pos = @intCast(base_pos),
                    .max_ctx = @intCast(self.max_ctx),
                    .eps = cfg.rms_eps,
                };
                const qbufs = [_]*c.MtlBuf{ self.buf_qsa_qfull, self.buf_qsa_k, self.buf_qsa_v, self.buf_f32, self.buf_f32, self.buf_f32, self.buf_qsa_q, self.buf_qsa_gate, self.buf_kv_k, self.buf_kv_v };
                const qoffs = [_]u64{ 0, 0, 0, lg.qsa_q_norm, lg.qsa_k_norm, self.rope_inv_freq_off, 0, 0, kv_layer_off, kv_layer_off };
                c.mtl_enc_run(enc, self.p_qsa_qk_norm_rope_kv_b, &qbufs, &qoffs, 10, &qpp, @sizeOf(QsaPrepParams), @intCast(cfg.n_head + cfg.n_head_kv), M_u, 1, 256, 1, 1);

                if (use_sparse) {
                    const q_stride: u64 = @intCast(cfg.n_head * cfg.head_dim * 4);
                    const n_splits: u32 = @intCast(@min(QSA_MAX_SPLITS, (cfg.idx_top_k + 255) / 256));
                    for (0..M) |m| {
                        const q_off = @as(u64, @intCast(m)) * q_stride;
                        const grp: u64 = @intCast(m);
                        const sel_off = grp * @as(u64, @intCast(self.idx_max_sel_blks)) * 4;
                        const cnt_off = grp * 4;
                        const seq_len_m: u32 = @intCast(base_pos + m + 1);
                        const ssp = QsaSparseSplitParams{
                            .n_head = @intCast(cfg.n_head),
                            .n_head_kv = @intCast(cfg.n_head_kv),
                            .head_dim = @intCast(cfg.head_dim),
                            .seq_len = seq_len_m,
                            .n_splits = n_splits,
                            .kpool = @intCast(cfg.idx_kpool),
                        };
                        const sbufs = [_]*c.MtlBuf{ self.buf_qsa_q, self.buf_kv_k, self.buf_kv_v, self.buf_idx_sel_blks, self.buf_idx_sel_cnts, self.buf_qsa_split };
                        const soffs = [_]u64{ q_off, kv_layer_off, kv_layer_off, sel_off, cnt_off, 0 };
                        c.mtl_enc_run(enc, self.p_qsa_attn_sparse_splitk, &sbufs, &soffs, 6, &ssp, @sizeOf(QsaSparseSplitParams), @intCast(cfg.n_head), n_splits, 1, 32, 1, 1);

                        const sp = QsaSplitParams{
                            .n_head = @intCast(cfg.n_head),
                            .n_head_kv = @intCast(cfg.n_head_kv),
                            .head_dim = @intCast(cfg.head_dim),
                            .seq_len = seq_len_m,
                            .n_splits = n_splits,
                        };
                        const rbufs = [_]*c.MtlBuf{ self.buf_qsa_split, self.buf_qsa_gate, self.buf_qsa_out };
                        const roffs = [_]u64{ 0, q_off, q_off };
                        c.mtl_enc_run(enc, self.p_qsa_attn_reduce, &rbufs, &roffs, 3, &sp, @sizeOf(QsaSplitParams), @intCast(cfg.n_head), 1, 1, 32, 1, 1);
                    }
                } else if (base_pos >= 256) {
                    // FlashDecoding Split-K for M<=8 verify at ctx>=256: launches 128-256 concurrent warps instead of 2 TGs!
                    const q_stride: u64 = @intCast(cfg.n_head * cfg.head_dim * 4);
                    for (0..M) |m| {
                        const q_off = @as(u64, @intCast(m)) * q_stride;
                        const seq_len_m = base_pos + m + 1;
                        const n_splits: u32 = @intCast(@min(QSA_MAX_SPLITS, (seq_len_m + 255) / 256));
                        const sp = QsaSplitParams{
                            .n_head = @intCast(cfg.n_head),
                            .n_head_kv = @intCast(cfg.n_head_kv),
                            .head_dim = @intCast(cfg.head_dim),
                            .seq_len = @intCast(seq_len_m),
                            .n_splits = n_splits,
                        };
                        const sbufs = [_]*c.MtlBuf{ self.buf_qsa_q, self.buf_kv_k, self.buf_kv_v, self.buf_qsa_split };
                        const soffs = [_]u64{ q_off, kv_layer_off, kv_layer_off, 0 };
                        c.mtl_enc_run(enc, self.p_qsa_attn_splitk, &sbufs, &soffs, 4, &sp, @sizeOf(QsaSplitParams), @intCast(cfg.n_head), n_splits, 1, 32, 1, 1);

                        const rbufs = [_]*c.MtlBuf{ self.buf_qsa_split, self.buf_qsa_gate, self.buf_qsa_out };
                        const roffs = [_]u64{ 0, q_off, q_off };
                        c.mtl_enc_run(enc, self.p_qsa_attn_reduce, &rbufs, &roffs, 3, &sp, @sizeOf(QsaSplitParams), @intCast(cfg.n_head), 1, 1, 32, 1, 1);
                    }
                } else {
                    const qfp = QsaFlashParams{
                        .n_head = @intCast(cfg.n_head),
                        .n_head_kv = @intCast(cfg.n_head_kv),
                        .head_dim = @intCast(cfg.head_dim),
                        .base_pos = @intCast(base_pos),
                        .M = M_u,
                    };
                    const abufs = [_]*c.MtlBuf{ self.buf_qsa_q, self.buf_qsa_gate, self.buf_kv_k, self.buf_kv_v, self.buf_qsa_out };
                    const aoffs = [_]u64{ 0, 0, kv_layer_off, kv_layer_off, 0 };
                    c.mtl_enc_run(enc, self.p_qsa_attn_flash, &abufs, &aoffs, 5, &qfp, @sizeOf(QsaFlashParams), @intCast(cfg.n_head_kv), (M_u + 3) / 4, 1, 256, 1, 1);
                }

                self.encodeMatMulHcCombineBatch(enc, lg.qsa_wo, self.buf_qsa_out, 0, M_u);
            }

            self.encodeHcMixBatch(enc, lg.hc_ffn_norm, lg.hc_ffn_down_inject, lg.hc_ffn_up, true, M_u);

            // Batched MoE: for M <= 4 F16 router + dedup MoE + ShExp share ONE buf_x_trans!
            const router_trans_m4 = (M_u <= 4 and @intFromEnum(lg.moe_gate_inp.ggml_type) == 1);
            self.encodeMatMulBatch(enc, lg.moe_gate_inp, self.buf_cur, 0, self.buf_moe_router, 0, M_u);

            {
                const mtp = MoeTopkParams{ .n_expert = @intCast(cfg.n_expert), .n_expert_used = @intCast(cfg.n_expert_used), .n_embd = n_embd_u };
                const tbufs = [_]*c.MtlBuf{ self.buf_moe_router, self.buf_f32, self.buf_cur, self.buf_moe_top_idx, self.buf_moe_top_w, self.buf_moe_sh_gate };
                const toffs = [_]u64{ 0, lg.moe_gate_inp_shexp, 0, 0, 0, 0 };
                c.mtl_enc_run(enc, self.p_moe_top8_b, &tbufs, &toffs, 6, &mtp, @sizeOf(MoeTopkParams), 1, M_u, 1, 256, 1, 1);

                if (self.exp_cache != null) {
                    self.encodeStreamedGroupedMoe(&enc, &gpu_s, il, M_u);
                } else if (M_u <= 8 and @intFromEnum(lg.moe_gate_exps.ggml_type) == 23 and @intFromEnum(lg.moe_up_exps.ggml_type) == 23) {
                    // Ultra-fast Deduplicated Small-M MoE (M <= 4 uses half4 X_T, M = 5..8 uses interleaved half4[2] X_T + uint2 masks):
                    const is_m8 = (M_u > 4);
                    {
                        if (is_m8 or !router_trans_m4) {
                            const tp = TransParams{ .cols = n_embd_u, .M = M_u };
                            const tbufs_tr = [_]*c.MtlBuf{ self.buf_cur, self.buf_x_trans };
                            const toffs_tr = [_]u64{ 0, 0 };
                            c.mtl_enc_run(enc, if (is_m8) self.p_transpose_m8 else self.p_transpose_m4, &tbufs_tr, &toffs_tr, 2, &tp, @sizeOf(TransParams), (n_embd_u + 255) / 256, 1, 1, 256, 1, 1);
                        }

                        const dp = MoeDedupM4Params{ .M = M_u, .k_used = @intCast(cfg.n_expert_used) };
                        const dbufs = [_]*c.MtlBuf{ self.buf_moe_top_idx, self.buf_moe_exp_cnt, self.buf_moe_exp_off, self.buf_moe_packed };
                        const doffs = [_]u64{ 0, 0, 0, 0 };
                        c.mtl_enc_run(enc, if (is_m8) self.p_moe_dedup_m8 else self.p_moe_dedup_m4, &dbufs, &doffs, 4, &dp, @sizeOf(MoeDedupM4Params), 1, 1, 1, 32, 1, 1);
                    }
                    {
                        const pipe_gu = self.getSpecPipe(if (is_m8) PipeKind.moe_gate_up_dedup_m8 else PipeKind.moe_gate_up_dedup_m4, @intFromEnum(lg.moe_gate_exps.ggml_type), @intFromEnum(lg.moe_up_exps.ggml_type));
                        const gup = MoeGateUpDedupM4Params{
                            .n_embd = n_embd_u,
                            .n_ff = @intCast(cfg.n_ff_exp),
                            .row_bytes_g = lg.moe_gate_exps.row_bytes,
                            .row_bytes_u = lg.moe_up_exps.row_bytes,
                            .exp_bytes_g = lg.moe_gate_exps.exp_bytes,
                            .exp_bytes_u = lg.moe_up_exps.exp_bytes,
                            .M = M_u,
                        };
                        if (is_m8) {
                            const bufs = [_]*c.MtlBuf{ lg.moe_gate_exps.buf, lg.moe_up_exps.buf, self.buf_x_trans, self.buf_moe_exp_off, self.buf_moe_packed, self.buf_moe_act, self.buf_tables };
                            const offs = [_]u64{ lg.moe_gate_exps.offset, lg.moe_up_exps.offset, 0, 0, 0, 0, 0 };
                            c.mtl_enc_run(enc, pipe_gu, &bufs, &offs, 7, &gup, @sizeOf(MoeGateUpDedupM4Params), (@as(u32, @intCast(cfg.n_ff_exp)) + 1) / 2, M_u * @as(u32, @intCast(cfg.n_expert_used)), 1, 64, 1, 1);
                        } else {
                            // 2-row/SG (halves cur_T loads) + pre-weighted half4 moe_act_u[u][512]
                            const bufs = [_]*c.MtlBuf{ lg.moe_gate_exps.buf, lg.moe_up_exps.buf, self.buf_x_trans, self.buf_moe_exp_off, self.buf_moe_packed, self.buf_moe_act, self.buf_moe_top_w, self.buf_tables };
                            const offs = [_]u64{ lg.moe_gate_exps.offset, lg.moe_up_exps.offset, 0, 0, 0, 0, 0, 0 };
                            c.mtl_enc_run(enc, pipe_gu, &bufs, &offs, 8, &gup, @sizeOf(MoeGateUpDedupM4Params), (@as(u32, @intCast(cfg.n_ff_exp)) + 3) / 4, M_u * @as(u32, @intCast(cfg.n_expert_used)), 1, 64, 1, 1);
                        }
                    }
                    {
                        const sbp = BatchShExpParams{
                            .n_embd = n_embd_u,
                            .n_ff = @intCast(cfg.n_ff_shexp),
                            .row_bytes_g = lg.moe_gate_shexp.row_bytes,
                            .row_bytes_u = lg.moe_up_shexp.row_bytes,
                            .M = M_u,
                        };
                        if (!is_m8 and @intFromEnum(lg.moe_gate_shexp.ggml_type) == 8 and @intFromEnum(lg.moe_up_shexp.ggml_type) == 8) {
                            // Reuse ALREADY-TRANSPOSED half4 `buf_x_trans` from dedup MoE right above!
                            const sbufs = [_]*c.MtlBuf{ lg.moe_gate_shexp.buf, lg.moe_up_shexp.buf, self.buf_x_trans, self.buf_moe_sh_act };
                            const soffs = [_]u64{ lg.moe_gate_shexp.offset, lg.moe_up_shexp.offset, 0, 0 };
                            c.mtl_enc_run(enc, self.p_moe_shexp_gu_m4, &sbufs, &soffs, 4, &sbp, @sizeOf(BatchShExpParams), (@as(u32, @intCast(cfg.n_ff_shexp)) + 3) / 4, 1, 1, 64, 1, 1);
                        } else {
                            const sbufs = [_]*c.MtlBuf{ lg.moe_gate_shexp.buf, lg.moe_up_shexp.buf, self.buf_cur, self.buf_moe_sh_act, self.buf_tables };
                            const soffs = [_]u64{ lg.moe_gate_shexp.offset, lg.moe_up_shexp.offset, 0, 0, 0 };
                            c.mtl_enc_run(enc, lg.p_moe_shexp_gate_up_b.?, &sbufs, &soffs, 5, &sbp, @sizeOf(BatchShExpParams), (@as(u32, @intCast(cfg.n_ff_shexp)) + 1) / 2, 1, 1, 64, 1, 1);
                        }
                    }
                    {
                        const pipe_dn = self.getSpecPipe(if (is_m8) PipeKind.moe_down_dedup_m8 else PipeKind.moe_down_dedup_m4, @intFromEnum(lg.moe_down_exps.ggml_type), @intFromEnum(lg.moe_down_shexp.ggml_type));
                        const dnp = MoeDownDedupM4Params{
                            .n_ff = @intCast(cfg.n_ff_exp),
                            .n_embd = n_embd_u,
                            .row_bytes_d = lg.moe_down_exps.row_bytes,
                            .exp_bytes_d = lg.moe_down_exps.exp_bytes,
                            .row_bytes_sh = lg.moe_down_shexp.row_bytes,
                            .M = M_u,
                        };
                        const dbufs = [_]*c.MtlBuf{ lg.moe_down_exps.buf, lg.moe_down_shexp.buf, self.buf_moe_act, self.buf_moe_sh_act, self.buf_moe_exp_cnt, self.buf_moe_exp_off, self.buf_moe_packed, self.buf_moe_top_w, self.buf_moe_sh_gate, self.buf_hc_inject, self.buf_res_hc, self.buf_tables };
                        const doffs = [_]u64{ lg.moe_down_exps.offset, lg.moe_down_shexp.offset, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
                        const dn_grid_x: u32 = if (is_m8) (n_embd_u + 3) / 4 else (n_embd_u + 7) / 8;
                        c.mtl_enc_run(enc, pipe_dn, &dbufs, &doffs, 12, &dnp, @sizeOf(MoeDownDedupM4Params), dn_grid_x, 1, 1, 64, 1, 1);
                    }
                } else {
                    const mgup = MoeGateUpParams{
                        .n_embd = n_embd_u,
                        .n_ff = @intCast(cfg.n_ff_exp),
                        .row_bytes_g = lg.moe_gate_exps.row_bytes,
                        .row_bytes_u = lg.moe_up_exps.row_bytes,
                        .exp_bytes_g = lg.moe_gate_exps.exp_bytes,
                        .exp_bytes_u = lg.moe_up_exps.exp_bytes,
                        .type_g = @intFromEnum(lg.moe_gate_exps.ggml_type),
                        .type_u = @intFromEnum(lg.moe_up_exps.ggml_type),
                    };
                    const bufs = [_]*c.MtlBuf{ lg.moe_gate_exps.buf, lg.moe_up_exps.buf, self.buf_cur, self.buf_moe_top_idx, self.buf_moe_act, self.buf_tables };
                    const offs = [_]u64{ lg.moe_gate_exps.offset, lg.moe_up_exps.offset, 0, 0, 0, 0 };
                    c.mtl_enc_run(enc, lg.p_moe_gate_up_b.?, &bufs, &offs, 6, &mgup, @sizeOf(MoeGateUpParams), (@as(u32, @intCast(cfg.n_ff_exp)) + 3) / 4, @intCast(cfg.n_expert_used), M_u, 64, 1, 1);

                    const sbp = BatchShExpParams{
                        .n_embd = n_embd_u,
                        .n_ff = @intCast(cfg.n_ff_shexp),
                        .row_bytes_g = lg.moe_gate_shexp.row_bytes,
                        .row_bytes_u = lg.moe_up_shexp.row_bytes,
                        .M = M_u,
                    };
                    if (router_trans_m4 and @intFromEnum(lg.moe_gate_shexp.ggml_type) == 8 and @intFromEnum(lg.moe_up_shexp.ggml_type) == 8) {
                        // Reuse ALREADY-TRANSPOSED half4 `buf_x_trans` from F16 MoE Router!
                        const sbufs = [_]*c.MtlBuf{ lg.moe_gate_shexp.buf, lg.moe_up_shexp.buf, self.buf_x_trans, self.buf_moe_sh_act };
                        const soffs = [_]u64{ lg.moe_gate_shexp.offset, lg.moe_up_shexp.offset, 0, 0 };
                        c.mtl_enc_run(enc, self.p_moe_shexp_gu_m4, &sbufs, &soffs, 4, &sbp, @sizeOf(BatchShExpParams), (@as(u32, @intCast(cfg.n_ff_shexp)) + 3) / 4, 1, 1, 64, 1, 1);
                    } else {
                        const sbufs = [_]*c.MtlBuf{ lg.moe_gate_shexp.buf, lg.moe_up_shexp.buf, self.buf_cur, self.buf_moe_sh_act, self.buf_tables };
                        const soffs = [_]u64{ lg.moe_gate_shexp.offset, lg.moe_up_shexp.offset, 0, 0, 0 };
                        c.mtl_enc_run(enc, lg.p_moe_shexp_gate_up_b.?, &sbufs, &soffs, 5, &sbp, @sizeOf(BatchShExpParams), (@as(u32, @intCast(cfg.n_ff_shexp)) + 1) / 2, 1, 1, 64, 1, 1);
                    }

                    const mdp = MoeDownParams{
                        .n_ff = @intCast(cfg.n_ff_exp),
                        .n_embd = n_embd_u,
                        .row_bytes_d = lg.moe_down_exps.row_bytes,
                        .exp_bytes_d = lg.moe_down_exps.exp_bytes,
                        .type_d = @intFromEnum(lg.moe_down_exps.ggml_type),
                        .row_bytes_sh = lg.moe_down_shexp.row_bytes,
                        .type_sh = @intFromEnum(lg.moe_down_shexp.ggml_type),
                    };
                    const dbufs = [_]*c.MtlBuf{ lg.moe_down_exps.buf, lg.moe_down_shexp.buf, self.buf_moe_act, self.buf_moe_sh_act, self.buf_moe_top_idx, self.buf_moe_top_w, self.buf_moe_sh_gate, self.buf_hc_inject, self.buf_res_hc, self.buf_tables };
                    const doffs = [_]u64{ lg.moe_down_exps.offset, lg.moe_down_shexp.offset, 0, 0, 0, 0, 0, 0, 0, 0 };
                    c.mtl_enc_run(enc, lg.p_moe_down_b.?, &dbufs, &doffs, 10, &mdp, @sizeOf(MoeDownParams), (n_embd_u + 7) / 8, M_u, 1, 64, 1, 1);
                }
            }
        }

        // Final HC head + LM Head + Argmax
        if (logits_mode == .last_only) {
            // Only compute logits for the last token in batch (index M-1) — ultra fast for Batched Prefill!
            const last_res_off = (M - 1) * hc_dim * 4;
            const np = HcNormParams{ .n_embd = n_embd_u, .eps = cfg.rms_eps };
            const nbufs = [_]*c.MtlBuf{ self.buf_res_hc, self.buf_f32, self.buf_xn_hc };
            const noffs = [_]u64{ last_res_off, self.hc_head_norm, 0 };
            c.mtl_enc_run(enc, self.p_hc_norm, &nbufs, &noffs, 3, &np, @sizeOf(HcNormParams), hc_mult_u, 1, 1, 256, 1, 1);

            const dp = HcDownParams{
                .hc_dim = hc_dim_u, .hc_lr = @intCast(cfg.hc_low_rank), .hc_mult = hc_mult_u,
                .row_bytes = self.hc_head_down.row_bytes, .ggml_type = @intFromEnum(self.hc_head_down.ggml_type), .has_inject = 0,
            };
            const dbufs = [_]*c.MtlBuf{ self.hc_head_down.buf, self.buf_xn_hc, self.buf_hc_lo, self.buf_hc_inject, self.buf_tables };
            const doffs = [_]u64{ self.hc_head_down.offset, 0, 0, 0, 0 };
            c.mtl_enc_run(enc, self.hc_head_down.pipe.?, &dbufs, &doffs, 5, &dp, @sizeOf(HcDownParams), (@as(u32, @intCast(cfg.hc_low_rank)) + 1) / 2, 1, 1, 64, 1, 1);

            const up = HcUpParams{
                .n_embd = n_embd_u, .hc_lr = @intCast(cfg.hc_low_rank), .hc_mult = hc_mult_u,
                .row_bytes = self.hc_head_up.row_bytes, .ggml_type = @intFromEnum(self.hc_head_up.ggml_type),
            };
            const ubufs = [_]*c.MtlBuf{ self.hc_head_up.buf, self.buf_hc_lo, self.buf_xn_hc, self.buf_cur, self.buf_tables };
            const uoffs = [_]u64{ self.hc_head_up.offset, 0, 0, 0, 0 };
            c.mtl_enc_run(enc, self.hc_head_up.pipe.?, &ubufs, &uoffs, 5, &up, @sizeOf(HcUpParams), (n_embd_u + 7) / 8, 1, 1, 128, 1, 1);

            self.encodeMatVec(enc, self.output, self.buf_cur, 0, self.buf_logits, 0);

            const ap = ArgmaxParams{ .n = @intCast(cfg.n_vocab) };
            const a1b = [_]*c.MtlBuf{ self.buf_logits, self.buf_argmax_vals, self.buf_argmax_idxs };
            const a1o = [_]u64{ 0, 0, 0 };
            c.mtl_enc_run(enc, self.p_argmax_s1, &a1b, &a1o, 3, &ap, @sizeOf(ArgmaxParams), 256, 1, 1, 256, 1, 1);
            const a2b = [_]*c.MtlBuf{ self.buf_argmax_vals, self.buf_argmax_idxs, self.buf_argmax_out };
            const a2o = [_]u64{ 0, 0, 0 };
            c.mtl_enc_run(enc, self.p_argmax_s2, &a2b, &a2o, 3, null, 0, 1, 1, 1, 256, 1, 1);
        } else if (logits_mode == .all) {
            self.encodeHcMixBatch(enc, self.hc_head_norm, self.hc_head_down, self.hc_head_up, false, M_u);
            self.encodeMatMulBatch(enc, self.output, self.buf_cur, 0, self.buf_logits, 0, M_u);

            const ap = ArgmaxParams{ .n = @intCast(cfg.n_vocab) };
            const a1b = [_]*c.MtlBuf{ self.buf_logits, self.buf_argmax_vals, self.buf_argmax_idxs };
            const a1o = [_]u64{ 0, 0, 0 };
            c.mtl_enc_run(enc, self.p_argmax_b_s1, &a1b, &a1o, 3, &ap, @sizeOf(ArgmaxParams), 256, M_u, 1, 256, 1, 1);
            const a2b = [_]*c.MtlBuf{ self.buf_argmax_vals, self.buf_argmax_idxs, self.buf_argmax_out };
            const a2o = [_]u64{ 0, 0, 0 };
            c.mtl_enc_run(enc, self.p_argmax_b_s2, &a2b, &a2o, 3, null, 0, 1, M_u, 1, 256, 1, 1);
        }

        gpu_s += c.mtl_enc_commit_and_wait(enc);
        var out_ids: [MAX_BATCH]u32 = @splat(0);
        const argmax_ptr: [*]const u32 = @ptrCast(@alignCast(c.mtl_buf_contents(self.buf_argmax_out)));
        if (logits_mode == .last_only) {
            out_ids[M - 1] = argmax_ptr[0];
        } else if (logits_mode == .all) {
            for (0..M) |m| out_ids[m] = argmax_ptr[m];
        }
        return .{ .argmax_ids = out_ids, .M = M, .gpu_seconds = gpu_s };
    }

    /// Zero-copy O(1) commit when all M tokens in the last forwardBatch are accepted!
    pub fn logitsPtr(self: *const MetalEngine) *anyopaque {
        return c.mtl_buf_contents(self.buf_logits);
    }

    pub fn commitBatch(self: *MetalEngine, M: usize) void {
        self.bank ^= 1;
        self.pos += M;
    }

    /// Ultra-fast (~0.5ms) exact rollback replay when only `n_accept` (< M) tokens were accepted!
    /// Replays ONLY the lightweight PLE & GDN conv/recurrence from untouched `bank` -> `bank ^ 1`!
    pub fn rollbackBatch(self: *MetalEngine, n_accept: usize) f64 {
        const cfg = &self.cfg;
        const src_bank = self.bank;
        const dst_bank = self.bank ^ 1;
        const enc = c.mtl_enc_begin(self.ctx);
        const M_u: u32 = @intCast(n_accept);
        const hc_dim_u: u32 = @intCast(cfg.hc_mult * cfg.n_embd);
        const key_dim: u32 = @intCast(cfg.ssm_state_size * cfg.ssm_n_k_heads);
        const val_dim: u32 = @intCast(cfg.ssm_state_size * cfg.ssm_n_v_heads);
        const conv_dim: u32 = key_dim * 2 + val_dim;
        const qkvz_stride: u32 = conv_dim + val_dim;

        for (self.layers, 0..) |*lg, il| {
            if (lg.has_ple) {
                const ple_hist_len: u32 = @intCast((cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size);
                const pcp = BatchPleConvParams{
                    .hc_dim = hc_dim_u,
                    .kern = @intCast(cfg.ple_conv_kernel),
                    .dil = @intCast(cfg.ple_ngram_size),
                    .hist_len = ple_hist_len,
                    .M = M_u,
                    .update_res = 0,
                };
                const cbufs = [_]*c.MtlBuf{ self.buf_ple_gated, self.buf_ple_normed, self.buf_f32, self.buf_ple_conv_hist[src_bank], self.buf_ple_conv_hist[dst_bank], self.buf_res_hc };
                const coffs = [_]u64{ 0, 0, lg.ple_conv1d, 0, 0, 0 };
                c.mtl_enc_run(enc, self.p_ple_conv_add_b, &cbufs, &coffs, 6, &pcp, @sizeOf(BatchPleConvParams), (hc_dim_u + 255) / 256, 1, 1, 256, 1, 1);
            }
            if (lg.is_recr) {
                const recr_idx: u64 = @intCast(cfg.recr_idx_of_layer[il]);
                const conv_hist_off = recr_idx * (cfg.ssm_conv_kernel - 1) * conv_dim * 4;
                const ssm_state_off = recr_idx * cfg.ssm_n_v_heads * cfg.ssm_state_size * cfg.ssm_state_size * 4;
                const save_qkvz_off = recr_idx * MAX_BATCH * qkvz_stride * 4;
                const save_conv_off = recr_idx * MAX_BATCH * conv_dim * 4;
                const save_ba_off = recr_idx * MAX_BATCH * 2 * cfg.ssm_n_v_heads * 4;

                const gcp = BatchGdnConvParams{
                    .conv_dim = conv_dim,
                    .qkvz_stride = qkvz_stride,
                    .kern = @intCast(cfg.ssm_conv_kernel),
                    .M = M_u,
                    .write_out = 0,
                };
                const cbufs = [_]*c.MtlBuf{ self.buf_save_gdn_qkvz, self.buf_f32, self.buf_gdn_conv_hist[src_bank], self.buf_gdn_conv_hist[dst_bank], self.buf_save_gdn_conv_out };
                const coffs = [_]u64{ save_qkvz_off, lg.gdn_conv1d, conv_hist_off, conv_hist_off, save_conv_off };
                c.mtl_enc_run(enc, self.p_gdn_conv_silu_b, &cbufs, &coffs, 5, &gcp, @sizeOf(BatchGdnConvParams), (conv_dim + 255) / 256, 1, 1, 256, 1, 1);

                const grp = BatchGdnRecParams{
                    .S = @intCast(cfg.ssm_state_size),
                    .H_k = @intCast(cfg.ssm_n_k_heads),
                    .H_v = @intCast(cfg.ssm_n_v_heads),
                    .key_dim = key_dim,
                    .conv_dim = conv_dim,
                    .qkvz_stride = qkvz_stride,
                    .M = M_u,
                    .write_out = 0,
                    .eps = cfg.rms_eps,
                };
                const rbufs = [_]*c.MtlBuf{ self.buf_save_gdn_conv_out, self.buf_save_gdn_qkvz, self.buf_save_gdn_ba, self.buf_f32, self.buf_f32, self.buf_f32, self.buf_gdn_ssm_state[src_bank], self.buf_gdn_ssm_state[dst_bank], self.buf_gdn_attn_out };
                const roffs = [_]u64{ save_conv_off, save_qkvz_off, save_ba_off, lg.gdn_ssm_a, lg.gdn_dt_bias, lg.gdn_ssm_norm, ssm_state_off, ssm_state_off, 0 };
                c.mtl_enc_run(enc, self.p_gdn_rec_b, &rbufs, &roffs, 9, &grp, @sizeOf(BatchGdnRecParams), @intCast(cfg.ssm_n_v_heads), 4, 1, 128, 1, 1);
            }
        }
        const dt = c.mtl_enc_commit_and_wait(enc);
        self.bank = dst_bank;
        self.pos += n_accept;
        return dt;
    }

    /// Zero-cost CPU N-gram self-speculative drafter (0.005 ms):
    /// Given history `tok_history[0..pos]` plus newly sampled `next_tok`, looks for the most recent
    /// matching 4/3/2-gram in history and proposes up to `max_draft` continuation tokens!
    pub fn draftNgram(self: *const MetalEngine, next_tok: u32, out_draft: []u32) usize {
        return self.draftNgramMin(next_tok, out_draft, 2);
    }

    /// Search history for longest matching `4..min_ng`-gram ending with `next_tok` and propose continuation tokens.
    pub fn draftNgramMin(self: *const MetalEngine, next_tok: u32, out_draft: []u32, min_ng: usize) usize {
        const n_hist = self.pos;
        if (n_hist < min_ng or out_draft.len == 0) return 0;
        const hist = self.tok_history[0..n_hist];

        // Try longest ngram first (4..min_ng) ending with `next_tok`
        var ng: usize = 4;
        while (ng >= min_ng) : (ng -= 1) {
            if (n_hist < ng) continue;
            const prefix_len = ng - 1;
            var i: usize = n_hist - ng;
            while (true) {
                if (hist[i + prefix_len] == next_tok) {
                    var ok = true;
                    for (0..prefix_len) |j| {
                        if (hist[i + j] != hist[n_hist - prefix_len + j]) {
                            ok = false;
                            break;
                        }
                    }
                    if (ok) {
                        const match_end = i + ng;
                        const avail = n_hist - match_end;
                        if (avail > 0) {
                            const take = @min(avail, out_draft.len);
                            @memcpy(out_draft[0..take], hist[match_end .. match_end + take]);
                            return take;
                        }
                    }
                }
                if (i == 0) break;
                i -= 1;
            }
        }
        return 0;
    }

    /// Builds a zero-extra-weight-RAM sorted frequency shortlist for `blk.40` MTP drafting (~35% of 248K vocab):
    /// covers top ~48K English/Code/ASCII + top ~36K Chinese/CJK + all special control tokens (~2.9x faster draft LM Head,
    /// while trunk verification STILL runs the full 248,320 vocabulary -> 100% mathematically lossless!).
    pub fn initMtpShortlist(self: *MetalEngine, tok: *const tokenizer.Tokenizer) !void {
        if (self.mtp == null) return;
        const n_vocab = self.cfg.n_vocab;
        if (n_vocab <= 96000) return;

        var ids: std.ArrayList(u32) = .empty;
        errdefer ids.deinit(self.allocator);
        try ids.ensureTotalCapacity(self.allocator, 92000);

        var dec_buf: std.ArrayList(u8) = .empty;
        defer dec_buf.deinit(self.allocator);

        var cjk_added: usize = 0;
        var ascii_mid_added: usize = 0;
        const base_cutoff: usize = @min(n_vocab, 40960);
        const max_ascii_mid: usize = 12288;
        const max_cjk: usize = 36864;

        for (0..n_vocab) |tid_u| {
            const tid: u32 = @intCast(tid_u);
            if (tid_u < base_cutoff) {
                try ids.append(self.allocator, tid);
                continue;
            }
            // Always keep special/control tokens (e.g. <|im_end|>, <tool_call>, </think>, EOS)
            if (tid_u >= 248000 or tid == tok.eos_id or (tok.im_end_id != null and tid == tok.im_end_id.?)) {
                try ids.append(self.allocator, tid);
                continue;
            }
            if (tid_u >= 152000) continue;

            dec_buf.clearRetainingCapacity();
            tok.decodeToken(tid, &dec_buf, self.allocator) catch continue;
            const s = dec_buf.items;
            if (s.len == 0) continue;

            // Classify decoded UTF-8 bytes without allocations
            var all_ascii = true;
            var has_cjk = false;
            var only_cjk_or_punct = true;
            var bi: usize = 0;
            while (bi < s.len) {
                const b0 = s[bi];
                if (b0 < 0x80) {
                    if (b0 != ' ' and b0 != '\n' and b0 != '\t') only_cjk_or_punct = false;
                    bi += 1;
                } else {
                    all_ascii = false;
                    const seq = std.unicode.utf8ByteSequenceLength(b0) catch {
                        only_cjk_or_punct = false;
                        break;
                    };
                    if (bi + seq > s.len) {
                        only_cjk_or_punct = false;
                        break;
                    }
                    const cp = std.unicode.utf8Decode(s[bi .. bi + seq]) catch {
                        only_cjk_or_punct = false;
                        break;
                    };
                    if (cp >= 0x4E00 and cp <= 0x9FFF) {
                        has_cjk = true;
                    } else if ((cp >= 0x3000 and cp <= 0x303F) or (cp >= 0xFF00 and cp <= 0xFFEF) or (cp >= 0x2000 and cp <= 0x27FF)) {
                        // CJK punctuation, dashes, arrows, math, box-drawing (e.g. `───`), bullets
                        if (cp >= 0x2500 and cp <= 0x27FF) has_cjk = true;
                    } else {
                        only_cjk_or_punct = false;
                    }
                    bi += seq;
                }
            }
            if (has_cjk and only_cjk_or_punct and cjk_added < max_cjk) {
                try ids.append(self.allocator, tid);
                cjk_added += 1;
            } else if (all_ascii and tid_u < 85000 and ascii_mid_added < max_ascii_mid) {
                try ids.append(self.allocator, tid);
                ascii_mid_added += 1;
            }
        }

        if (ids.items.len == 0 or ids.items.len >= n_vocab) {
            ids.deinit(self.allocator);
            return;
        }
        // `ids` is already strictly ascending (visited 0..n_vocab in order) -> optimal L2/DRAM page locality!
        const owned = try ids.toOwnedSlice(self.allocator);
        errdefer self.allocator.free(owned);
        const bytes = owned.len * @sizeOf(u32);
        const mbuf = c.mtl_buf_alloc_shared(self.ctx, bytes) orelse return error.OutOfMemory;
        @memcpy(@as([*]u8, @ptrCast(c.mtl_buf_contents(mbuf)))[0..bytes], std.mem.sliceAsBytes(owned));

        if (self.buf_mtp_shortlist) |old_b| c.mtl_buf_free(old_b);
        if (self.mtp_shortlist_ids.len > 0) self.allocator.free(self.mtp_shortlist_ids);
        self.buf_mtp_shortlist = mbuf;
        self.mtp_shortlist_ids = owned;
        self.p_mtp_shortlist = self.getSpecPipe(PipeKind.matvec_shortlist, @intFromEnum(self.output.ggml_type), 0);
    }

    pub fn loadDFlash2(self: *MetalEngine, io: std.Io, gguf_path: []const u8) !void {
        if (self.dflash2) |*old| old.deinit();
        self.dflash2 = try dflash2_mod.DFlash2Drafter.init(self.allocator, io, @ptrCast(self.ctx), gguf_path, self.cfg.n_vocab, self.maxPrefillChunk());
    }

    pub inline fn hasDFlash2(self: *const MetalEngine) bool {
        return self.dflash2 != null;
    }

    pub fn deviceName(self: *const MetalEngine) []const u8 {
        return std.mem.span(c.mtl_device_name(self.ctx));
    }

    pub fn commitDFlash2Taps(self: *MetalEngine, n_commit: usize, base_pos: usize) void {
        if (self.dflash2) |*df| {
            df.queueCommit(n_commit, base_pos);
        }
    }

    /// Draft 7 speculative tokens in parallel using DFlash2 (block_size=8, anchor=id_last).
    pub fn draftDFlash2(self: *MetalEngine, id_last: u32, out_tokens: []u32) !f64 {
        const df = &(self.dflash2 orelse return error.NoDFlash2);
        return df.draftBlock(
            id_last,
            self.pos,
            self.tok_embd_cpu.ggml_type,
            self.tok_embd_cpu.bytes,
            self.tok_embd_cpu.rowBytes(0).len,
            @ptrCast(self.output.buf),
            self.output.offset,
            @intFromEnum(self.output.ggml_type),
            self.output.row_bytes,
            @intCast(self.cfg.n_vocab),
            if (self.buf_mtp_shortlist) |b| @ptrCast(b) else null,
            @intCast(self.mtp_shortlist_ids.len),
            @ptrCast(self.buf_tables),
            out_tokens,
        );
    }

    /// Copies trunk residual `buf_res_hc[slot]` (right after layer 39) into `buf_mtp_h` for MTP drafting!
    pub fn saveTrunkH(self: *MetalEngine, slot: usize) void {
        if (self.mtp == null) return;
        const hc_dim = self.cfg.hc_mult * self.cfg.n_embd;
        const src: [*]const f32 = @ptrCast(@alignCast(c.mtl_buf_contents(self.buf_res_hc)));
        const dst: [*]f32 = @ptrCast(@alignCast(c.mtl_buf_contents(self.buf_mtp_h)));
        @memcpy(dst[0..hc_dim], src[slot * hc_dim ..][0..hc_dim]);
    }

    pub const MtpDraftResult = struct {
        n_draft: usize,
        gpu_seconds: f64,
    };

    /// Runs Qwen4 native `blk.40` MTP layer up to `max_k` times with confidence-gated early-stop / extension!
    /// Reads Top1-Top2 logit gap from `buf_argmax_vals[0..255]` (already in shared memory, 0.3 us CPU):
    /// - Low confidence on step 0 (`gap < 1.1`) -> stop at k=1 (don't waste draft+verify on a coin flip!)
    /// - High confidence on step 1 (`gap >= 1.8`, e.g. code syntax/boilerplate) -> extend to k=3 (4 tok/verify!)
    pub fn draftMtpAdaptive(self: *MetalEngine, first_tok: u32, out_draft: []u32, max_k: usize, adaptive: bool) MtpDraftResult {
        const mtp = &(self.mtp orelse return .{ .n_draft = 0, .gpu_seconds = 0.0 });
        const limit_k = @min(out_draft.len, max_k);
        if (limit_k == 0) return .{ .n_draft = 0, .gpu_seconds = 0.0 };
        const cfg = &self.cfg;
        const n_embd = cfg.n_embd;
        const n_embd_u: u32 = @intCast(n_embd);
        const hc_mult_u: u32 = @intCast(cfg.hc_mult);
        const hc_dim_u: u32 = n_embd_u * hc_mult_u;
        var total_gpu: f64 = 0.0;
        var cur_tok = first_tok;
        var drafted: usize = 0;

        for (0..limit_k) |k| {
            const mtp_pos = (self.pos - 1) + k;
            if (mtp_pos >= self.max_ctx) break;

            // 1. CPU lookup token embedding for cur_tok -> buf_mtp_tok_emb (1,152 bytes)
            const emb_ptr: [*]f32 = @ptrCast(@alignCast(c.mtl_buf_contents(self.buf_mtp_tok_emb)));
            quant.dequantizeRow(self.tok_embd_cpu.ggml_type, self.tok_embd_cpu.rowBytes(cur_tok), emb_ptr[0..n_embd]);

            const enc = c.mtl_enc_begin(self.ctx);

            // 2. k_mtp_prep_eh: [enorm(e) ; hnorm(h)_s] -> buf_mtp_eh [4][4096]
            const prep_p = MtpPrepParams{ .n_embd = n_embd_u, .hc_dim = hc_dim_u, .eps = cfg.rms_eps };
            const pbufs = [_]*c.MtlBuf{ self.buf_mtp_tok_emb, self.buf_mtp_h, self.buf_f32, self.buf_f32, self.buf_mtp_eh };
            const poffs = [_]u64{ 0, 0, mtp.enorm, mtp.hnorm, 0 };
            c.mtl_enc_run(enc, self.p_mtp_prep_eh, &pbufs, &poffs, 5, &prep_p, @sizeOf(MtpPrepParams), 1, 1, 1, 256, 1, 1);

            // 3. eh_proj across all 4 streams (M=4 batched matmul: [4][4096] -> buf_res_hc [4][2048]!)
            self.encodeMatMulBatch(enc, mtp.eh_proj, self.buf_mtp_eh, 0, self.buf_res_hc, 0, 4);

            // 4. blk.40 QSA attention block
            self.encodeHcMix(enc, mtp.hc_attn_norm, mtp.hc_attn_down_inject, mtp.hc_attn_up, true);
            self.encodeMatVec(enc, mtp.wq, self.buf_cur, 0, self.buf_qsa_qfull, 0);
            self.encodeMatVec(enc, mtp.wk, self.buf_cur, 0, self.buf_qsa_k, 0);
            self.encodeMatVec(enc, mtp.wv, self.buf_cur, 0, self.buf_qsa_v, 0);

            const qpp = QsaPrepParams{
                .n_head = @intCast(cfg.n_head),
                .n_head_kv = @intCast(cfg.n_head_kv),
                .head_dim = @intCast(cfg.head_dim),
                .rope_dim = @intCast(cfg.rope_dim),
                .pos = @intCast(mtp_pos),
                .max_ctx = @intCast(self.max_ctx),
                .eps = cfg.rms_eps,
            };
            const qbufs = [_]*c.MtlBuf{ self.buf_qsa_qfull, self.buf_qsa_k, self.buf_qsa_v, self.buf_f32, self.buf_f32, self.buf_f32, self.buf_qsa_q, self.buf_qsa_gate, self.buf_mtp_kv_k, self.buf_mtp_kv_v };
            const qoffs = [_]u64{ 0, 0, 0, mtp.q_norm, mtp.k_norm, self.rope_inv_freq_off, 0, 0, 0, 0 };
            c.mtl_enc_run(enc, self.p_qsa_qk_norm_rope_kv, &qbufs, &qoffs, 10, &qpp, @sizeOf(QsaPrepParams), @intCast(cfg.n_head + cfg.n_head_kv), 1, 1, 256, 1, 1);

            // Attend over MTP KV positions with adaptive FlashDecoding Split-K!
            self.encodeQsaAttnSingle(enc, self.buf_mtp_kv_k, self.buf_mtp_kv_v, 0, mtp_pos + 1);

            self.encodeMatVecHcCombine(enc, mtp.wo, self.buf_qsa_out, 0);

            // 5. blk.40 MoE FFN block
            self.encodeHcMix(enc, mtp.hc_ffn_norm, mtp.hc_ffn_down_inject, mtp.hc_ffn_up, true);
            self.encodeMatVec(enc, mtp.moe_gate_inp, self.buf_cur, 0, self.buf_moe_router, 0);

            const mtp_tk = MoeTopkParams{ .n_expert = @intCast(cfg.n_expert), .n_expert_used = @intCast(cfg.n_expert_used), .n_embd = n_embd_u };
            const tkbufs = [_]*c.MtlBuf{ self.buf_moe_router, self.buf_f32, self.buf_cur, self.buf_moe_top_idx, self.buf_moe_top_w, self.buf_moe_sh_gate };
            const tkoffs = [_]u64{ 0, mtp.moe_gate_inp_shexp, 0, 0, 0, 0 };
            c.mtl_enc_run(enc, self.p_moe_top8_shgate, &tkbufs, &tkoffs, 6, &mtp_tk, @sizeOf(MoeTopkParams), 1, 1, 1, 256, 1, 1);

            const mgup = MoeGateUpParams{
                .n_embd = n_embd_u, .n_ff = @intCast(cfg.n_ff_exp),
                .row_bytes_g = mtp.moe_gate_exps.row_bytes, .row_bytes_u = mtp.moe_up_exps.row_bytes,
                .exp_bytes_g = mtp.moe_gate_exps.exp_bytes, .exp_bytes_u = mtp.moe_up_exps.exp_bytes,
                .type_g = @intFromEnum(mtp.moe_gate_exps.ggml_type), .type_u = @intFromEnum(mtp.moe_up_exps.ggml_type),
            };
            const gubufs = [_]*c.MtlBuf{ mtp.moe_gate_exps.buf, mtp.moe_up_exps.buf, self.buf_cur, self.buf_moe_top_idx, self.buf_moe_act, self.buf_tables };
            const guoffs = [_]u64{ mtp.moe_gate_exps.offset, mtp.moe_up_exps.offset, 0, 0, 0, 0 };
            c.mtl_enc_run(enc, mtp.p_moe_gate_up.?, &gubufs, &guoffs, 6, &mgup, @sizeOf(MoeGateUpParams), (@as(u32, @intCast(cfg.n_ff_exp)) + 3) / 4, @intCast(cfg.n_expert_used), 1, 64, 1, 1);

            const sgup = MoeGateUpParams{
                .n_embd = n_embd_u, .n_ff = @intCast(cfg.n_ff_shexp),
                .row_bytes_g = mtp.moe_gate_shexp.row_bytes, .row_bytes_u = mtp.moe_up_shexp.row_bytes,
                .exp_bytes_g = 0, .exp_bytes_u = 0,
                .type_g = @intFromEnum(mtp.moe_gate_shexp.ggml_type), .type_u = @intFromEnum(mtp.moe_up_shexp.ggml_type),
            };
            const sgbufs = [_]*c.MtlBuf{ mtp.moe_gate_shexp.buf, mtp.moe_up_shexp.buf, self.buf_cur, self.buf_moe_sh_act, self.buf_tables };
            const sgoffs = [_]u64{ mtp.moe_gate_shexp.offset, mtp.moe_up_shexp.offset, 0, 0, 0 };
            c.mtl_enc_run(enc, mtp.p_moe_shexp_gate_up.?, &sgbufs, &sgoffs, 5, &sgup, @sizeOf(MoeGateUpParams), (@as(u32, @intCast(cfg.n_ff_shexp)) + 3) / 4, 1, 1, 64, 1, 1);

            const mdp = MoeDownParams{
                .n_ff = @intCast(cfg.n_ff_exp), .n_embd = n_embd_u,
                .row_bytes_d = mtp.moe_down_exps.row_bytes, .exp_bytes_d = mtp.moe_down_exps.exp_bytes,
                .type_d = @intFromEnum(mtp.moe_down_exps.ggml_type),
                .row_bytes_sh = mtp.moe_down_shexp.row_bytes, .type_sh = @intFromEnum(mtp.moe_down_shexp.ggml_type),
            };
            const mdbufs = [_]*c.MtlBuf{ mtp.moe_down_exps.buf, mtp.moe_down_shexp.buf, self.buf_moe_act, self.buf_moe_sh_act, self.buf_moe_top_idx, self.buf_moe_top_w, self.buf_moe_sh_gate, self.buf_hc_inject, self.buf_res_hc, self.buf_tables };
            const mdoffs = [_]u64{ mtp.moe_down_exps.offset, mtp.moe_down_shexp.offset, 0, 0, 0, 0, 0, 0, 0, 0 };
            c.mtl_enc_run(enc, mtp.p_moe_down.?, &mdbufs, &mdoffs, 10, &mdp, @sizeOf(MoeDownParams), (n_embd_u + 7) / 8, 1, 1, 64, 1, 1);

            // 6. blk.40 HC Head + Shared LM Head (zero-RAM frequency shortlist when installed!) + GPU Argmax
            self.encodeHcMix(enc, mtp.hc_head_norm, mtp.hc_head_down, mtp.hc_head_up, false);
            const use_short = (self.buf_mtp_shortlist != null and self.p_mtp_shortlist != null and self.mtp_shortlist_ids.len > 0);
            const n_logits_u: u32 = if (use_short) @intCast(self.mtp_shortlist_ids.len) else @intCast(cfg.n_vocab);
            if (use_short) {
                const sp = MatVecParams{
                    .cols = self.output.cols,
                    .rows = n_logits_u,
                    .row_bytes = self.output.row_bytes,
                    .ggml_type = @intFromEnum(self.output.ggml_type),
                };
                const sbufs = [_]*c.MtlBuf{ self.output.buf, self.buf_cur, self.buf_logits, self.buf_mtp_shortlist.?, self.buf_tables };
                const soffs = [_]u64{ self.output.offset, 0, 0, 0, 0 };
                c.mtl_enc_run(enc, self.p_mtp_shortlist.?, &sbufs, &soffs, 5, &sp, @sizeOf(MatVecParams), (n_logits_u + 3) / 4, 1, 1, 64, 1, 1);
            } else {
                self.encodeMatVec(enc, self.output, self.buf_cur, 0, self.buf_logits, 0);
            }

            const ap = ArgmaxParams{ .n = n_logits_u };
            const a1b = [_]*c.MtlBuf{ self.buf_logits, self.buf_argmax_vals, self.buf_argmax_idxs };
            const a1o = [_]u64{ 0, 0, 0 };
            c.mtl_enc_run(enc, self.p_argmax_s1, &a1b, &a1o, 3, &ap, @sizeOf(ArgmaxParams), 256, 1, 1, 256, 1, 1);
            const a2b = [_]*c.MtlBuf{ self.buf_argmax_vals, self.buf_argmax_idxs, self.buf_argmax_out };
            const a2o = [_]u64{ 0, 0, 0 };
            c.mtl_enc_run(enc, self.p_argmax_s2, &a2b, &a2o, 3, null, 0, 1, 1, 1, 256, 1, 1);

            total_gpu += c.mtl_enc_commit_and_wait(enc);

            const argmax_ptr: *const u32 = @ptrCast(@alignCast(c.mtl_buf_contents(self.buf_argmax_out)));
            const raw_idx = argmax_ptr.*;
            cur_tok = if (use_short and raw_idx < self.mtp_shortlist_ids.len) self.mtp_shortlist_ids[raw_idx] else raw_idx;
            out_draft[k] = cur_tok;
            drafted += 1;

            // Chain: this step's MTP residual becomes next step's h!
            self.saveTrunkH(0);

            if (adaptive and k + 1 < limit_k) {
                // Compute Top1 - Top2 logit confidence margin from the 256 slice maxes (0.3 us CPU!)
                const bvals: [*]const f32 = @ptrCast(@alignCast(c.mtl_buf_contents(self.buf_argmax_vals)));
                var top1: f32 = -std.math.inf(f32);
                var top2: f32 = -std.math.inf(f32);
                for (0..256) |bi| {
                    const v = bvals[bi];
                    if (v > top1) {
                        top2 = top1;
                        top1 = v;
                    } else if (v > top2) {
                        top2 = v;
                    }
                }
                const gap = top1 - top2;
                // Stop early on low-confidence tokens; extend to k=3 only on very confident continuations
                const min_gap: f32 = if (k == 0) 1.0 else 1.8;
                if (gap < min_gap) break;
            }
        }
        return .{ .n_draft = drafted, .gpu_seconds = total_gpu };
    }

    /// Runs Qwen4 native `blk.40` MTP layer K times to draft `out_draft.len` tokens!
    pub fn draftMtp(self: *MetalEngine, first_tok: u32, out_draft: []u32) f64 {
        return self.draftMtpAdaptive(first_tok, out_draft, out_draft.len, false).gpu_seconds;
    }

    /// Batched MTP KV cache fill for a whole prefill chunk in ONE ~3ms SGM GPU submission!
    /// Must be called right after `forwardPrefillChunk` / `forwardBatch` (while `buf_res_hc` still holds
    /// trunk hidden states `h[0..chunk-1]` and `buf_mtp_h` holds `h_{p_off - 1}` when `p_off > 0`).
    /// Also saves `h[chunk - 1]` into `buf_mtp_h` at the end for the next chunk / decode!
    pub fn mtpFeedKvBatch(self: *MetalEngine, chunk_tokens: []const u32, p_off: usize) f64 {
        const mtp = &(self.mtp orelse return 0.0);
        const cfg = &self.cfg;
        const n_embd = cfg.n_embd;
        const hc_dim = n_embd * cfg.hc_mult;
        const n_embd_u: u32 = @intCast(n_embd);
        const hc_dim_u: u32 = @intCast(hc_dim);

        const chunk = chunk_tokens.len;
        const start_m: usize = if (p_off == 0) 1 else 0;
        const K = chunk - start_m;
        if (K == 0) {
            self.saveTrunkH(chunk - 1);
            return 0.0;
        }

        // 1. Gather K token embeddings into buf_cur[0..K] and K predecessor trunk hidden states into buf_xn_hc[0..K]
        const cur_ptr: [*]f32 = @ptrCast(@alignCast(c.mtl_buf_contents(self.buf_cur)));
        const h_dst: [*]f32 = @ptrCast(@alignCast(c.mtl_buf_contents(self.buf_xn_hc)));
        const res_src: [*]const f32 = @ptrCast(@alignCast(c.mtl_buf_contents(self.buf_res_hc)));
        const prev_h: [*]const f32 = @ptrCast(@alignCast(c.mtl_buf_contents(self.buf_mtp_h)));

        for (0..K) |ki| {
            const m = start_m + ki;
            quant.dequantizeRow(self.tok_embd_cpu.ggml_type, self.tok_embd_cpu.rowBytes(chunk_tokens[m]), cur_ptr[ki * n_embd ..][0..n_embd]);
            if (m == 0) {
                @memcpy(h_dst[ki * hc_dim ..][0..hc_dim], prev_h[0..hc_dim]);
            } else {
                @memcpy(h_dst[ki * hc_dim ..][0..hc_dim], res_src[(m - 1) * hc_dim ..][0..hc_dim]);
            }
        }
        // Save last token's trunk hidden state before buf_res_hc is reused below!
        self.saveTrunkH(chunk - 1);

        const K_u: u32 = @intCast(K);
        const base_mtp_pos: u32 = @intCast(p_off + start_m - 1);

        const enc = c.mtl_enc_begin(self.ctx);
        const prep_p = MtpPrepParams{ .n_embd = n_embd_u, .hc_dim = hc_dim_u, .eps = cfg.rms_eps };
        const pbufs = [_]*c.MtlBuf{ self.buf_cur, self.buf_xn_hc, self.buf_f32, self.buf_f32, self.buf_moe_slot_down };
        const poffs = [_]u64{ 0, 0, mtp.enorm, mtp.hnorm, 0 };
        c.mtl_enc_run(enc, self.p_mtp_prep_eh_b, &pbufs, &poffs, 5, &prep_p, @sizeOf(MtpPrepParams), K_u, 1, 1, 256, 1, 1);

        // eh_proj: [K*4][4096] -> buf_res_hc [K][8192]
        self.encodeSgmGemm(enc, mtp.eh_proj, self.buf_moe_slot_down, 0, self.buf_res_hc, 0, self.buf_hc_inject, 0, K_u * 4, 0, 0, 0);
        // HC mix -> buf_cur [K][2048]
        self.encodeHcMixSgm(enc, mtp.hc_attn_norm, mtp.hc_attn_down_inject, mtp.hc_attn_up, K_u);
        // Only need wk and wv to fill MTP KV cache!
        self.encodeSgmGemm(enc, mtp.wk, self.buf_cur, 0, self.buf_qsa_k, 0, self.buf_hc_inject, 0, K_u, 0, 0, 0);
        self.encodeSgmGemm(enc, mtp.wv, self.buf_cur, 0, self.buf_qsa_v, 0, self.buf_hc_inject, 0, K_u, 0, 0, 0);

        const qpp = QsaPrepParams{
            .n_head = @intCast(cfg.n_head),
            .n_head_kv = @intCast(cfg.n_head_kv),
            .head_dim = @intCast(cfg.head_dim),
            .rope_dim = @intCast(cfg.rope_dim),
            .pos = base_mtp_pos,
            .max_ctx = @intCast(self.max_ctx),
            .eps = cfg.rms_eps,
        };
        const qbufs = [_]*c.MtlBuf{ self.buf_qsa_qfull, self.buf_qsa_k, self.buf_qsa_v, self.buf_f32, self.buf_f32, self.buf_f32, self.buf_qsa_q, self.buf_qsa_gate, self.buf_mtp_kv_k, self.buf_mtp_kv_v };
        const qoffs = [_]u64{ 0, 0, 0, mtp.q_norm, mtp.k_norm, self.rope_inv_freq_off, 0, 0, 0, 0 };
        c.mtl_enc_run(enc, self.p_qsa_qk_norm_rope_kv_b, &qbufs, &qoffs, 10, &qpp, @sizeOf(QsaPrepParams), @intCast(cfg.n_head + cfg.n_head_kv), K_u, 1, 256, 1, 1);

        return c.mtl_enc_commit_and_wait(enc);
    }

    /// Feeds MTP KV cache for one prefill token `(tok_at_p, h_from_prev)` at position `p` (without LM head).
    pub fn mtpFeedKv(self: *MetalEngine, tok_id: u32, h_slot: usize, mtp_pos: usize) f64 {
        const mtp = &(self.mtp orelse return 0.0);
        const cfg = &self.cfg;
        const n_embd = cfg.n_embd;
        const n_embd_u: u32 = @intCast(n_embd);
        const hc_mult_u: u32 = @intCast(cfg.hc_mult);
        const hc_dim_u: u32 = n_embd_u * hc_mult_u;

        self.saveTrunkH(h_slot);
        const emb_ptr: [*]f32 = @ptrCast(@alignCast(c.mtl_buf_contents(self.buf_mtp_tok_emb)));
        quant.dequantizeRow(self.tok_embd_cpu.ggml_type, self.tok_embd_cpu.rowBytes(tok_id), emb_ptr[0..n_embd]);

        const enc = c.mtl_enc_begin(self.ctx);
        const prep_p = MtpPrepParams{ .n_embd = n_embd_u, .hc_dim = hc_dim_u, .eps = cfg.rms_eps };
        const pbufs = [_]*c.MtlBuf{ self.buf_mtp_tok_emb, self.buf_mtp_h, self.buf_f32, self.buf_f32, self.buf_mtp_eh };
        const poffs = [_]u64{ 0, 0, mtp.enorm, mtp.hnorm, 0 };
        c.mtl_enc_run(enc, self.p_mtp_prep_eh, &pbufs, &poffs, 5, &prep_p, @sizeOf(MtpPrepParams), 1, 1, 1, 256, 1, 1);

        self.encodeMatMulBatch(enc, mtp.eh_proj, self.buf_mtp_eh, 0, self.buf_res_hc, 0, 4);
        self.encodeHcMix(enc, mtp.hc_attn_norm, mtp.hc_attn_down_inject, mtp.hc_attn_up, true);
        self.encodeMatVec(enc, mtp.wq, self.buf_cur, 0, self.buf_qsa_qfull, 0);
        self.encodeMatVec(enc, mtp.wk, self.buf_cur, 0, self.buf_qsa_k, 0);
        self.encodeMatVec(enc, mtp.wv, self.buf_cur, 0, self.buf_qsa_v, 0);

        const qpp = QsaPrepParams{
            .n_head = @intCast(cfg.n_head),
            .n_head_kv = @intCast(cfg.n_head_kv),
            .head_dim = @intCast(cfg.head_dim),
            .rope_dim = @intCast(cfg.rope_dim),
            .pos = @intCast(mtp_pos),
            .max_ctx = @intCast(self.max_ctx),
            .eps = cfg.rms_eps,
        };
        const qbufs = [_]*c.MtlBuf{ self.buf_qsa_qfull, self.buf_qsa_k, self.buf_qsa_v, self.buf_f32, self.buf_f32, self.buf_f32, self.buf_qsa_q, self.buf_qsa_gate, self.buf_mtp_kv_k, self.buf_mtp_kv_v };
        const qoffs = [_]u64{ 0, 0, 0, mtp.q_norm, mtp.k_norm, self.rope_inv_freq_off, 0, 0, 0, 0 };
        c.mtl_enc_run(enc, self.p_qsa_qk_norm_rope_kv, &qbufs, &qoffs, 10, &qpp, @sizeOf(QsaPrepParams), @intCast(cfg.n_head + cfg.n_head_kv), 1, 1, 256, 1, 1);
        return c.mtl_enc_commit_and_wait(enc);
    }

    fn encodeMatMulBatch(self: *MetalEngine, enc: *c.MtlEnc, w: GpuTensor, x_buf: *c.MtlBuf, x_off: u64, y_buf: *c.MtlBuf, y_off: u64, M: u32) void {
        self.encodeMatMulBatchOpt(enc, w, x_buf, x_off, y_buf, y_off, M, false);
    }

    fn encodeMatMulBatchOpt(self: *MetalEngine, enc: *c.MtlEnc, w: GpuTensor, x_buf: *c.MtlBuf, x_off: u64, y_buf: *c.MtlBuf, y_off: u64, M: u32, x_trans_ready: bool) void {
        const gt = @intFromEnum(w.ggml_type);
        const is_kq = (gt == 12 or gt == 13 or gt == 14);
        const p = BatchMatParams{
            .cols = w.cols,
            .rows = w.rows,
            .row_bytes = w.row_bytes,
            .ggml_type = gt,
            .M = M,
        };
        if (gt == 1 and M <= 4 and w.cols <= 8192 and (w.cols & 3) == 0) {
            if (!x_trans_ready) {
                const tp = TransParams{ .cols = w.cols, .M = M };
                const tbufs = [_]*c.MtlBuf{ x_buf, self.buf_x_trans };
                const toffs = [_]u64{ x_off, 0 };
                c.mtl_enc_run(enc, self.p_transpose_m4, &tbufs, &toffs, 2, &tp, @sizeOf(TransParams), (w.cols + 255) / 256, 1, 1, 256, 1, 1);
            }
            const bufs = [_]*c.MtlBuf{ w.buf, self.buf_x_trans, y_buf };
            const offs = [_]u64{ w.offset, 0, y_off };
            c.mtl_enc_run(enc, self.p_f16_matmul_m4, &bufs, &offs, 3, &p, @sizeOf(BatchMatParams), (w.rows + 1) / 2, 1, 1, 64, 1, 1);
            return;
        }
        if (gt == 8 and M <= 8 and w.cols <= 8192) {
            const is_m8 = (M > 4);
            if (!x_trans_ready) {
                const tp = TransParams{ .cols = w.cols, .M = M };
                const tbufs = [_]*c.MtlBuf{ x_buf, self.buf_x_trans };
                const toffs = [_]u64{ x_off, 0 };
                c.mtl_enc_run(enc, if (is_m8) self.p_transpose_m8 else self.p_transpose_m4, &tbufs, &toffs, 2, &tp, @sizeOf(TransParams), (w.cols + 255) / 256, 1, 1, 256, 1, 1);
            }

            const q8p = extern struct { cols: u32, rows: u32, row_bytes: u32, M: u32 }{
                .cols = w.cols,
                .rows = w.rows,
                .row_bytes = w.row_bytes,
                .M = M,
            };
            const bufs = [_]*c.MtlBuf{ w.buf, self.buf_x_trans, y_buf };
            const offs = [_]u64{ w.offset, 0, y_off };
            c.mtl_enc_run(enc, if (is_m8) self.p_q8_matmul_m8 else self.p_q8_matmul_m4, &bufs, &offs, 3, &q8p, @sizeOf(@TypeOf(q8p)), (w.rows + 3) / 4, 1, 1, 64, 1, 1);
            return;
        }
        if (is_kq and M <= 8 and w.cols <= 8192) {
            const is_m8 = (M > 4);
            if (!x_trans_ready) {
                const tp = TransParams{ .cols = w.cols, .M = M };
                const tbufs = [_]*c.MtlBuf{ x_buf, self.buf_x_trans };
                const toffs = [_]u64{ x_off, 0 };
                c.mtl_enc_run(enc, if (is_m8) self.p_transpose_m8 else self.p_transpose_m4, &tbufs, &toffs, 2, &tp, @sizeOf(TransParams), (w.cols + 255) / 256, 1, 1, 256, 1, 1);
            }

            const pipe = self.getSpecPipe(if (is_m8) PipeKind.matmul_kquant_m8 else PipeKind.matmul_kquant_m4, gt, 0);
            const bufs = [_]*c.MtlBuf{ w.buf, self.buf_x_trans, y_buf, self.buf_tables };
            const offs = [_]u64{ w.offset, 0, y_off, 0 };
            c.mtl_enc_run(enc, pipe, &bufs, &offs, 4, &p, @sizeOf(BatchMatParams), (w.rows + 3) / 4, 1, 1, 64, 1, 1);
            return;
        }
        const kind: u8 = if (is_kq) PipeKind.matmul_kquant_b else PipeKind.matmul_generic_b;
        const pipe = self.getSpecPipe(kind, gt, M);
        const bufs = [_]*c.MtlBuf{ w.buf, x_buf, y_buf, self.buf_tables };
        const offs = [_]u64{ w.offset, x_off, y_off, 0 };
        if (is_kq) {
            c.mtl_enc_run(enc, pipe, &bufs, &offs, 4, &p, @sizeOf(BatchMatParams), (w.rows + 3) / 4, 1, 1, 128, 1, 1);
        } else {
            c.mtl_enc_run(enc, pipe, &bufs, &offs, 4, &p, @sizeOf(BatchMatParams), (w.rows + 1) / 2, 1, 1, 64, 1, 1);
        }
    }

    fn encodeMatMulHcCombineBatch(self: *MetalEngine, enc: *c.MtlEnc, w: GpuTensor, x_buf: *c.MtlBuf, x_off: u64, M: u32) void {
        const gt = @intFromEnum(w.ggml_type);
        const p = BatchMatParams{
            .cols = w.cols,
            .rows = w.rows,
            .row_bytes = w.row_bytes,
            .ggml_type = gt,
            .M = M,
        };
        if ((gt == 14 or gt == 8) and M <= 8 and w.cols <= 8192) {
            const is_m8 = (M > 4);
            const tp = TransParams{ .cols = w.cols, .M = M };
            const tbufs = [_]*c.MtlBuf{ x_buf, self.buf_x_trans };
            const toffs = [_]u64{ x_off, 0 };
            c.mtl_enc_run(enc, if (is_m8) self.p_transpose_m8 else self.p_transpose_m4, &tbufs, &toffs, 2, &tp, @sizeOf(TransParams), (w.cols + 255) / 256, 1, 1, 256, 1, 1);

            const pipe = self.getSpecPipe(if (is_m8) PipeKind.matmul_hc_combine_m8 else PipeKind.matmul_hc_combine_m4, gt, 0);
            const bufs = [_]*c.MtlBuf{ w.buf, self.buf_x_trans, self.buf_res_hc, self.buf_hc_inject, self.buf_tables };
            const offs = [_]u64{ w.offset, 0, 0, 0, 0 };
            c.mtl_enc_run(enc, pipe, &bufs, &offs, 5, &p, @sizeOf(BatchMatParams), (w.rows + 3) / 4, 1, 1, 64, 1, 1);
            return;
        }
        const pipe = self.getSpecPipe(PipeKind.matmul_hc_combine_b, gt, M);
        const bufs = [_]*c.MtlBuf{ w.buf, x_buf, self.buf_res_hc, self.buf_hc_inject, self.buf_tables };
        const offs = [_]u64{ w.offset, x_off, 0, 0, 0 };
        c.mtl_enc_run(enc, pipe, &bufs, &offs, 5, &p, @sizeOf(BatchMatParams), (w.rows + 3) / 4, 1, 1, 128, 1, 1);
    }

    fn encodeHcMixBatch(self: *MetalEngine, enc: *c.MtlEnc, norm_off: u64, down_w: GpuTensor, up_w: GpuTensor, has_inject: bool, M: u32) void {
        const n_embd: u32 = @intCast(self.cfg.n_embd);
        const hc_mult: u32 = @intCast(self.cfg.hc_mult);
        const hc_dim: u32 = n_embd * hc_mult;
        const hc_lr: u32 = @intCast(self.cfg.hc_low_rank);

        const np = HcNormParams{ .n_embd = n_embd, .eps = self.cfg.rms_eps };
        const dp = BatchHcDownParams{
            .hc_dim = hc_dim,
            .hc_lr = hc_lr,
            .hc_mult = hc_mult,
            .row_bytes = down_w.row_bytes,
            .ggml_type = @intFromEnum(down_w.ggml_type),
            .has_inject = if (has_inject) 1 else 0,
            .M = M,
        };
        const up = BatchHcUpParams{
            .n_embd = n_embd,
            .hc_lr = hc_lr,
            .hc_mult = hc_mult,
            .row_bytes = up_w.row_bytes,
            .ggml_type = @intFromEnum(up_w.ggml_type),
            .M = M,
        };
        const down_rows = hc_lr + (if (has_inject) hc_mult else 0);
        const fast_hc_m4 = (M <= 4 and (dp.ggml_type == 8 or dp.ggml_type == 12) and (up.ggml_type == 14 or up.ggml_type == 12) and hc_dim <= 8192);
        if (fast_hc_m4) {
            // Zero-xn_hc fused M<=4 HC Mix: norm writes ONLY half4 buf_x_trans -> down & up both read half4 buf_x_trans!
            const nbufs = [_]*c.MtlBuf{ self.buf_res_hc, self.buf_f32, self.buf_xn_hc, self.buf_x_trans };
            const noffs = [_]u64{ 0, norm_off, 0, 0 };
            c.mtl_enc_run(enc, self.p_hc_norm_trans_m4, &nbufs, &noffs, 4, &np, @sizeOf(HcNormParams), hc_mult, M, 1, 256, 1, 1);

            const dbufs = [_]*c.MtlBuf{ down_w.buf, self.buf_x_trans, self.buf_hc_lo, self.buf_hc_inject, self.buf_tables };
            const doffs = [_]u64{ down_w.offset, 0, 0, 0, 0 };
            c.mtl_enc_run(enc, self.getSpecPipe(PipeKind.hc_down_m4, dp.ggml_type, 0), &dbufs, &doffs, 5, &dp, @sizeOf(BatchHcDownParams), (down_rows + 1) / 2, 1, 1, 64, 1, 1);

            const ubufs = [_]*c.MtlBuf{ up_w.buf, self.buf_hc_lo, self.buf_x_trans, self.buf_cur, self.buf_tables };
            const uoffs = [_]u64{ up_w.offset, 0, 0, 0, 0 };
            c.mtl_enc_run(enc, self.getSpecPipe(PipeKind.hc_up_m4, up.ggml_type, 0), &ubufs, &uoffs, 5, &up, @sizeOf(BatchHcUpParams), (n_embd + 3) / 4, 1, 1, 128, 1, 1);
        } else {
            const nbufs = [_]*c.MtlBuf{ self.buf_res_hc, self.buf_f32, self.buf_xn_hc };
            const noffs = [_]u64{ 0, norm_off, 0 };
            c.mtl_enc_run(enc, self.p_hc_norm_b, &nbufs, &noffs, 3, &np, @sizeOf(HcNormParams), hc_mult, M, 1, 256, 1, 1);

            const dbufs = [_]*c.MtlBuf{ down_w.buf, self.buf_xn_hc, self.buf_hc_lo, self.buf_hc_inject, self.buf_tables };
            const doffs = [_]u64{ down_w.offset, 0, 0, 0, 0 };
            c.mtl_enc_run(enc, self.getSpecPipe(PipeKind.hc_down_b, dp.ggml_type, M), &dbufs, &doffs, 5, &dp, @sizeOf(BatchHcDownParams), (down_rows + 1) / 2, 1, 1, 64, 1, 1);

            const ubufs = [_]*c.MtlBuf{ up_w.buf, self.buf_hc_lo, self.buf_xn_hc, self.buf_cur, self.buf_tables };
            const uoffs = [_]u64{ up_w.offset, 0, 0, 0, 0 };
            c.mtl_enc_run(enc, self.getSpecPipe(PipeKind.hc_up_b, up.ggml_type, M), &ubufs, &uoffs, 5, &up, @sizeOf(BatchHcUpParams), (n_embd + 3) / 4, 1, 1, 128, 1, 1);
        }
    }

    fn encodeMatVec(self: *MetalEngine, enc: *c.MtlEnc, w: GpuTensor, x_buf: *c.MtlBuf, x_off: u64, y_buf: *c.MtlBuf, y_off: u64) void {
        const p = MatVecParams{
            .cols = w.cols,
            .rows = w.rows,
            .row_bytes = w.row_bytes,
            .ggml_type = @intFromEnum(w.ggml_type),
        };
        const bufs = [_]*c.MtlBuf{ w.buf, x_buf, y_buf, self.buf_tables };
        const offs = [_]u64{ w.offset, x_off, y_off, 0 };
        c.mtl_enc_run(enc, w.pipe.?, &bufs, &offs, 4, &p, @sizeOf(MatVecParams), w.grid_x, 1, 1, w.tg_x, 1, 1);
    }

    fn encodeMatVecHcCombine(self: *MetalEngine, enc: *c.MtlEnc, w: GpuTensor, x_buf: *c.MtlBuf, x_off: u64) void {
        const p = MatVecParams{
            .cols = w.cols,
            .rows = w.rows,
            .row_bytes = w.row_bytes,
            .ggml_type = @intFromEnum(w.ggml_type),
        };
        const bufs = [_]*c.MtlBuf{ w.buf, x_buf, self.buf_res_hc, self.buf_hc_inject, self.buf_tables };
        const offs = [_]u64{ w.offset, x_off, 0, 0, 0 };
        c.mtl_enc_run(enc, w.pipe.?, &bufs, &offs, 5, &p, @sizeOf(MatVecParams), w.grid_x, 1, 1, w.tg_x, 1, 1);
    }

    fn encodeHcMix(self: *MetalEngine, enc: *c.MtlEnc, norm_off: u64, down_w: GpuTensor, up_w: GpuTensor, has_inject: bool) void {
        const n_embd: u32 = @intCast(self.cfg.n_embd);
        const hc_mult: u32 = @intCast(self.cfg.hc_mult);
        const hc_dim: u32 = n_embd * hc_mult;
        const hc_lr: u32 = @intCast(self.cfg.hc_low_rank);

        const np = HcNormParams{ .n_embd = n_embd, .eps = self.cfg.rms_eps };
        const nbufs = [_]*c.MtlBuf{ self.buf_res_hc, self.buf_f32, self.buf_xn_hc };
        const noffs = [_]u64{ 0, norm_off, 0 };
        c.mtl_enc_run(enc, self.p_hc_norm, &nbufs, &noffs, 3, &np, @sizeOf(HcNormParams), hc_mult, 1, 1, 256, 1, 1);

        const dp = HcDownParams{
            .hc_dim = hc_dim,
            .hc_lr = hc_lr,
            .hc_mult = hc_mult,
            .row_bytes = down_w.row_bytes,
            .ggml_type = @intFromEnum(down_w.ggml_type),
            .has_inject = if (has_inject) 1 else 0,
        };
        const down_rows = hc_lr + (if (has_inject) hc_mult else 0);
        const dbufs = [_]*c.MtlBuf{ down_w.buf, self.buf_xn_hc, self.buf_hc_lo, self.buf_hc_inject, self.buf_tables };
        const doffs = [_]u64{ down_w.offset, 0, 0, 0, 0 };
        c.mtl_enc_run(enc, down_w.pipe.?, &dbufs, &doffs, 5, &dp, @sizeOf(HcDownParams), (down_rows + 1) / 2, 1, 1, 64, 1, 1);

        const up = HcUpParams{
            .n_embd = n_embd,
            .hc_lr = hc_lr,
            .hc_mult = hc_mult,
            .row_bytes = up_w.row_bytes,
            .ggml_type = @intFromEnum(up_w.ggml_type),
        };
        const ubufs = [_]*c.MtlBuf{ up_w.buf, self.buf_hc_lo, self.buf_xn_hc, self.buf_cur, self.buf_tables };
        const uoffs = [_]u64{ up_w.offset, 0, 0, 0, 0 };
        c.mtl_enc_run(enc, up_w.pipe.?, &ubufs, &uoffs, 5, &up, @sizeOf(HcUpParams), (n_embd + 7) / 8, 1, 1, 128, 1, 1);
    }
};

fn alignPageUp(n: usize) usize {
    return (n + PAGE_SIZE - 1) & ~(PAGE_SIZE - 1);
}

fn alignPageDown(n: usize) usize {
    return n & ~(PAGE_SIZE - 1);
}

fn fmt(buf: []u8, comptime f: []const u8, il: usize) []const u8 {
    return std.fmt.bufPrint(buf, f, .{il}) catch unreachable;
}

fn allocZeroed(ctx: *c.MtlCtx, len: usize) !*c.MtlBuf {
    const b = c.mtl_buf_alloc_shared(ctx, len) orelse return error.OutOfMemory;
    zeroBuf(b, len);
    return b;
}

fn zeroBuf(b: *c.MtlBuf, len: usize) void {
    const ptr: [*]u8 = @ptrCast(c.mtl_buf_contents(b));
    @memset(ptr[0..len], 0);
}

fn makePipe(ctx: *c.MtlCtx, name: [:0]const u8) !*c.MtlPipe {
    return c.mtl_pipe_create(ctx, name.ptr) orelse return error.MetalPipelineFailed;
}

fn appendF32Tensor(pack: *std.ArrayList(f32), allocator: Allocator, model: *const gguf.GgufModel, name: []const u8) !u64 {
    const info = model.getTensor(name) orelse return error.MissingTensor;
    const raw = try model.tensorBytes(info);
    const n: usize = @intCast(info.numElements());
    const byte_off: u64 = pack.items.len * 4;
    const dst = try pack.addManyAsSlice(allocator, n);
    quant.dequantizeRow(info.ggml_type, raw, dst);
    return byte_off;
}

const TensorLoader = struct {
    stream_mode: bool,
    regions: []const ?GpuRegion,
    fd_nocache: c_int,
    buf_dense: ?*c.MtlBuf,
    dense_ptr: ?[*]u8,
    dense_cursor: *usize,
};

pub fn isSupportedGpuQuant(gt: gguf.GgmlType) bool {
    return switch (gt) {
        .f32, .f16, .bf16, .q4_0, .q4_1, .q8_0, .q4_k, .q5_k, .q6_k, .iq2_xxs, .iq2_xs, .iq3_xxs, .iq4_nl, .iq2_s, .iq4_xs, .iq1_s, .iq1_m, .iq3_s => true,
        else => false,
    };
}

fn mapRegionTensor(model: *const gguf.GgufModel, name: []const u8, loader: *TensorLoader) !GpuTensor {
    const info = model.getTensor(name) orelse return error.MissingTensor;
    if (!isSupportedGpuQuant(info.ggml_type)) {
        std.log.err("Unsupported Metal GPU quant format '{s}' (type {d}) on tensor '{s}'.", .{
            @tagName(info.ggml_type),
            @intFromEnum(info.ggml_type),
            name,
        });
        return error.UnsupportedQuantType;
    }
    if (info.shard_index != 0) return error.TensorNotInShard0;
    const shard = model.shards.items[0];
    const abs_start: usize = @intCast(shard.data_offset + info.rel_offset);
    const nbytes: usize = @intCast(info.byteSize());
    const cols: u32 = @intCast(info.dims[0]);
    const rows: u32 = @intCast(info.dims[1]);
    const row_bytes: u32 = @intCast(info.ggml_type.byteSize(cols));
    const exp_bytes: u32 = row_bytes * rows;

    if (loader.stream_mode) {
        const is_moe_exp = !std.mem.startsWith(u8, name, "blk.40.") and
            (std.mem.endsWith(u8, name, ".ffn_gate_exps.weight") or
            std.mem.endsWith(u8, name, ".ffn_up_exps.weight") or
            std.mem.endsWith(u8, name, ".ffn_down_exps.weight"));
        if (is_moe_exp) {
            return .{
                .buf = loader.buf_dense.?,
                .offset = 0,
                .ggml_type = info.ggml_type,
                .cols = cols,
                .rows = rows,
                .row_bytes = row_bytes,
                .exp_bytes = exp_bytes,
            };
        }
        const off = (loader.dense_cursor.* + 63) & ~@as(usize, 63);
        try expert_cache.preadExact(loader.fd_nocache, loader.dense_ptr.? + off, nbytes, abs_start);
        loader.dense_cursor.* = off + nbytes;
        return .{
            .buf = loader.buf_dense.?,
            .offset = @intCast(off),
            .ggml_type = info.ggml_type,
            .cols = cols,
            .rows = rows,
            .row_bytes = row_bytes,
            .exp_bytes = exp_bytes,
        };
    }

    const abs_end: usize = abs_start + nbytes;
    for (loader.regions) |mr| {
        if (mr) |r| {
            if (abs_start >= r.abs_start and abs_end <= r.abs_end) {
                return .{
                    .buf = r.buf,
                    .offset = @intCast(abs_start - r.abs_start),
                    .ggml_type = info.ggml_type,
                    .cols = cols,
                    .rows = rows,
                    .row_bytes = row_bytes,
                    .exp_bytes = exp_bytes,
                };
            }
        }
    }
    std.log.err("Tensor {s} [{d}..{d}] not covered by any GPU region", .{ name, abs_start, abs_end });
    return error.OutOfBounds;
}

test "computeSafeResidentLimit strictly respects GPU working_set (safe on 16 GiB VMs and physical Macs)" {
    const gib: usize = 1024 * 1024 * 1024;
    const mib: usize = 1024 * 1024;
    const iq2_trunk: usize = 10579 * mib;
    const iq4_trunk: usize = 18656 * mib;
    const kv24k: usize = 330 * mib;
    const kv128k: usize = 1800 * mib;

    // 16 GiB macOS VM (Paravirtual GPU hard ceiling 10.67 GiB = 10922 MiB): MUST stream to avoid OOM!
    const vm16_lim = computeSafeResidentLimit(10922 * mib, kv24k, 512);
    try std.testing.expect(iq2_trunk > vm16_lim);
    try std.testing.expect(iq4_trunk > vm16_lim);

    // 16 GiB physical M4 Mac (~12.0 GiB working_set): IQ2_XXS stays full-resident, IQ4_XS streams!
    const phys16_lim = computeSafeResidentLimit(12 * gib, kv24k, 512);
    try std.testing.expect(iq2_trunk <= phys16_lim);
    try std.testing.expect(iq4_trunk > phys16_lim);

    // 24 GiB Mac (~16 GiB working_set): IQ2 resident, IQ4 streaming
    const mac24_lim = computeSafeResidentLimit(16 * gib, kv24k, 1024);
    try std.testing.expect(iq2_trunk <= mac24_lim);
    try std.testing.expect(iq4_trunk > mac24_lim);

    // 48 GiB M4 Pro (38338 MiB working_set): IQ4 resident even at 128K ctx
    const mac48_lim = computeSafeResidentLimit(38338 * mib, kv128k, 1024);
    try std.testing.expect(iq4_trunk <= mac48_lim);
}

test "isSupportedGpuQuant covers all 15 GGML formats and rejects unsupported ones" {
    const supported = [_]gguf.GgmlType{
        .f32,     .f16,    .bf16,   .q4_0,
        .q4_1,    .q8_0,   .q4_k,   .q5_k,
        .q6_k,    .iq2_xxs, .iq2_xs, .iq3_xxs,
        .iq4_nl,  .iq2_s,  .iq4_xs,
    };
    for (supported) |gt| try std.testing.expect(isSupportedGpuQuant(gt));
    try std.testing.expect(!isSupportedGpuQuant(.q5_0));
    try std.testing.expect(!isSupportedGpuQuant(.q2_k));
    try std.testing.expect(!isSupportedGpuQuant(.q3_k));
    try std.testing.expect(!isSupportedGpuQuant(.iq1_s));
}
