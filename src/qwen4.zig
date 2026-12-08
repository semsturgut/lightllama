const std = @import("std");
const Allocator = std.mem.Allocator;
const gguf = @import("gguf.zig");
const quant = @import("quant.zig");
const GgmlType = gguf.GgmlType;

const Vec8 = @Vector(8, f32);

pub const WeightView = struct {
    bytes: []const u8,
    ggml_type: GgmlType,
    cols: usize,
    rows: usize,
    slices: usize = 1, // e.g., n_expert = 256 for 3D MoE weights

    pub fn expertBytes(self: WeightView, expert_idx: usize) []const u8 {
        const stride: usize = @intCast(self.ggml_type.byteSize(@intCast(self.cols * self.rows)));
        return self.bytes[expert_idx * stride ..][0..stride];
    }

    pub fn rowBytes(self: WeightView, row_idx: usize) []const u8 {
        const stride: usize = @intCast(self.ggml_type.byteSize(@intCast(self.cols)));
        return self.bytes[row_idx * stride ..][0..stride];
    }
};

pub const Config = struct {
    n_vocab: usize,
    n_layer: usize, // trunk layers only (40 for Qwen4-35B-A3B; skips MTP layer 40)
    n_embd: usize, // 2048
    n_head: usize, // 16
    n_head_kv: usize, // 2
    head_dim: usize, // 256
    rope_dim: usize, // 64
    rope_freq_base: f32, // 10_000_000
    rms_eps: f32, // 1e-6

    // Hyper-Connections (4 residual streams)
    hc_mult: usize, // 4
    hc_low_rank: usize, // 256

    // Gated DeltaNet (linear attention)
    ssm_conv_kernel: usize, // 4
    ssm_state_size: usize, // 128
    ssm_n_k_heads: usize, // 16 (ssm.group_count)
    ssm_n_v_heads: usize, // 32 (ssm.time_step_rank)
    ssm_inner_size: usize, // 4096

    // Qwen Sparse Attention (QSA) indexer
    idx_n_head: usize, // 4
    idx_head_dim: usize, // 128
    idx_top_k: usize, // 2048
    idx_kpool: usize, // 4

    // MoE
    n_expert: usize, // 256
    n_expert_used: usize, // 8
    n_ff_exp: usize, // 512
    n_ff_shexp: usize, // 512

    // Per-Layer N-gram Embeddings (Engram / PLE)
    ple_layer: ?usize, // 1
    ple_ngram_size: usize, // 3
    ple_heads_per_ngram: usize, // 8
    ple_n_heads: usize, // 16
    ple_head_dim: usize, // 128
    ple_conv_kernel: usize, // 4
    ple_eos_token_id: u32, // 248044
    ple_layer_multipliers: [4]u64,
    ple_head_offsets: [32]u64,
    ple_head_vocab_sizes: [32]u64,

    // Per-layer flags (for trunk layers 0..n_layer)
    is_recr: [64]bool,
    qsa_idx_of_layer: [64]i16, // maps layer -> 0..n_qsa-1, or -1
    recr_idx_of_layer: [64]i16, // maps layer -> 0..n_recr-1, or -1
    n_recr_layers: usize,
    n_qsa_layers: usize,

    pub fn fromGguf(model: *const gguf.GgufModel) !Config {
        const block_count: usize = @intCast(try reqMetaU64(model, "qwen4exp.block_count"));
        const nextn: usize = if (model.getMeta("qwen4exp.nextn_predict_layers")) |v| @intCast(v.asU64() orelse 0) else 0;
        const n_layer = block_count - nextn;
        if (n_layer == 0 or n_layer > 64) return error.UnsupportedLayerCount;

        const tok_embd_info = model.getTensor("token_embd.weight") orelse return error.MissingTokenEmbd;
        const n_vocab: usize = @intCast(tok_embd_info.dims[1]);

        var cfg: Config = .{
            .n_vocab = n_vocab,
            .n_layer = n_layer,
            .n_embd = @intCast(try reqMetaU64(model, "qwen4exp.embedding_length")),
            .n_head = @intCast(try reqMetaU64(model, "qwen4exp.attention.head_count")),
            .n_head_kv = @intCast(try reqMetaU64(model, "qwen4exp.attention.head_count_kv")),
            .head_dim = @intCast(try reqMetaU64(model, "qwen4exp.attention.key_length")),
            .rope_dim = @intCast(try reqMetaU64(model, "qwen4exp.rope.dimension_count")),
            .rope_freq_base = reqMetaF32(model, "qwen4exp.rope.freq_base") orelse 10_000_000.0,
            .rms_eps = reqMetaF32(model, "qwen4exp.attention.layer_norm_rms_epsilon") orelse 1e-6,
            .hc_mult = @intCast(try reqMetaU64(model, "qwen4exp.hyper_connection.count")),
            .hc_low_rank = @intCast(try reqMetaU64(model, "qwen4exp.hyper_connection.low_rank")),
            .ssm_conv_kernel = @intCast(try reqMetaU64(model, "qwen4exp.ssm.conv_kernel")),
            .ssm_state_size = @intCast(try reqMetaU64(model, "qwen4exp.ssm.state_size")),
            .ssm_n_k_heads = @intCast(try reqMetaU64(model, "qwen4exp.ssm.group_count")),
            .ssm_n_v_heads = @intCast(try reqMetaU64(model, "qwen4exp.ssm.time_step_rank")),
            .ssm_inner_size = @intCast(try reqMetaU64(model, "qwen4exp.ssm.inner_size")),
            .idx_n_head = @intCast(try reqMetaU64(model, "qwen4exp.attention.indexer.head_count")),
            .idx_head_dim = @intCast(try reqMetaU64(model, "qwen4exp.attention.indexer.key_length")),
            .idx_top_k = @intCast(try reqMetaU64(model, "qwen4exp.attention.indexer.top_k")),
            .idx_kpool = 4,
            .n_expert = @intCast(try reqMetaU64(model, "qwen4exp.expert_count")),
            .n_expert_used = @intCast(try reqMetaU64(model, "qwen4exp.expert_used_count")),
            .n_ff_exp = @intCast(try reqMetaU64(model, "qwen4exp.expert_feed_forward_length")),
            .n_ff_shexp = @intCast(try reqMetaU64(model, "qwen4exp.expert_shared_feed_forward_length")),
            .ple_layer = null,
            .ple_ngram_size = 0,
            .ple_heads_per_ngram = 0,
            .ple_n_heads = 0,
            .ple_head_dim = 0,
            .ple_conv_kernel = 0,
            .ple_eos_token_id = 248044,
            .ple_layer_multipliers = @splat(0),
            .ple_head_offsets = @splat(0),
            .ple_head_vocab_sizes = @splat(0),
            .is_recr = @splat(false),
            .qsa_idx_of_layer = @splat(-1),
            .recr_idx_of_layer = @splat(-1),
            .n_recr_layers = 0,
            .n_qsa_layers = 0,
        };

        // Read compress_ratios to determine kpool
        if (model.getMeta("qwen4exp.attention.compress_ratios")) |m| {
            if (m == .array) {
                const raw = m.array.raw;
                for (0..@min(@as(usize, @intCast(m.array.len)), n_layer)) |il| {
                    const r = std.mem.readInt(i32, raw[il * 4 ..][0..4], .little);
                    if (r > 1) {
                        cfg.idx_kpool = @intCast(r);
                        break;
                    }
                }
            }
        }

        // Read recurrent layer mask
        if (model.getMeta("qwen4exp.attention.recurrent_layers")) |m| {
            if (m == .array) {
                for (0..n_layer) |il| {
                    cfg.is_recr[il] = m.array.raw[il] != 0;
                }
            }
        } else {
            const interval: usize = if (model.getMeta("qwen4exp.full_attention_interval")) |v| @intCast(v.asU64() orelse 4) else 4;
            for (0..n_layer) |il| {
                cfg.is_recr[il] = ((il + 1) % interval) != 0;
            }
        }

        var ri: i16 = 0;
        var qi: i16 = 0;
        for (0..n_layer) |il| {
            if (cfg.is_recr[il]) {
                cfg.recr_idx_of_layer[il] = ri;
                ri += 1;
            } else {
                cfg.qsa_idx_of_layer[il] = qi;
                qi += 1;
            }
        }
        cfg.n_recr_layers = @intCast(ri);
        cfg.n_qsa_layers = @intCast(qi);

        // Read PLE metadata
        if (model.getMeta("qwen4exp.ple.layers")) |m| {
            if (m == .array and m.array.len > 0) {
                const ple_l = std.mem.readInt(i32, m.array.raw[0..4], .little);
                cfg.ple_layer = @intCast(ple_l);
                cfg.ple_ngram_size = @intCast(try reqMetaU64(model, "qwen4exp.ple.ngram_size"));
                cfg.ple_heads_per_ngram = @intCast(try reqMetaU64(model, "qwen4exp.ple.heads_per_ngram"));
                cfg.ple_n_heads = (cfg.ple_ngram_size - 1) * cfg.ple_heads_per_ngram;
                cfg.ple_head_dim = @intCast(try reqMetaU64(model, "qwen4exp.embedding_length_per_layer_input"));
                cfg.ple_conv_kernel = @intCast(try reqMetaU64(model, "qwen4exp.ple.conv_kernel"));
                cfg.ple_eos_token_id = @intCast(try reqMetaU64(model, "qwen4exp.ple.eos_token_id"));

                if (model.getMeta("qwen4exp.ple.layer_multipliers")) |arr_m| {
                    for (0..cfg.ple_ngram_size) |i| {
                        cfg.ple_layer_multipliers[i] = std.mem.readInt(u64, arr_m.array.raw[i * 8 ..][0..8], .little);
                    }
                }
                if (model.getMeta("qwen4exp.ple.head_offsets")) |arr_m| {
                    for (0..cfg.ple_n_heads) |i| {
                        cfg.ple_head_offsets[i] = std.mem.readInt(u64, arr_m.array.raw[i * 8 ..][0..8], .little);
                    }
                }
                if (model.getMeta("qwen4exp.ple.head_vocab_sizes")) |arr_m| {
                    for (0..cfg.ple_n_heads) |i| {
                        cfg.ple_head_vocab_sizes[i] = std.mem.readInt(u64, arr_m.array.raw[i * 8 ..][0..8], .little);
                    }
                }
            }
        }

        return cfg;
    }
};

fn reqMetaU64(model: *const gguf.GgufModel, key: []const u8) !u64 {
    const v = model.getMeta(key) orelse return error.MissingMetadata;
    return v.asU64() orelse error.InvalidMetadataType;
}

fn reqMetaF32(model: *const gguf.GgufModel, key: []const u8) ?f32 {
    const v = model.getMeta(key) orelse return null;
    return v.asF32();
}

pub const HcWeights = struct {
    norm: []f32, // [hc * n_embd]
    down_inject: WeightView, // [hc_dim, hc_lr + hc]
    up: WeightView, // [hc_lr, hc_dim]
};

pub const PleWeights = struct {
    key: WeightView, // [n_embd, hc_dim]
    value: WeightView, // [n_embd, n_embd]
    norm_key: []f32, // [hc_dim]
    norm_query: []f32, // [hc_dim]
    norm_conv: []f32, // [hc_dim]
    conv1d: []f32, // [ple_conv_kernel * hc_dim]
};

pub const GdnWeights = struct {
    qkv_gate: WeightView, // [n_embd, conv_dim + val_dim]
    beta_alpha: WeightView, // [n_embd, 2 * n_v_heads]
    conv1d: []f32, // [ssm_conv_kernel * conv_dim]
    dt_bias: []f32, // [n_v_heads]
    ssm_a: []f32, // [n_v_heads]
    ssm_norm: []f32, // [ssm_state_size]
    ssm_out: WeightView, // [val_dim, n_embd]
};

pub const QsaWeights = struct {
    wq: WeightView, // [n_embd, 2 * n_head * head_dim] (interleaved q | gate per head)
    wk: WeightView, // [n_embd, n_head_kv * head_dim]
    wv: WeightView, // [n_embd, n_head_kv * head_dim]
    wo: WeightView, // [n_head * head_dim, n_embd]
    q_norm: []f32, // [head_dim]
    k_norm: []f32, // [head_dim]
    idx_q_proj: WeightView, // [n_embd, idx_n_head * idx_head_dim]
    idx_k_proj: WeightView, // [n_embd, idx_head_dim]
    idx_q_norm: []f32, // [idx_head_dim]
    idx_k_norm: []f32, // [idx_head_dim]
};

pub const MoeWeights = struct {
    gate_inp: WeightView, // [n_embd, n_expert]
    gate_exps: WeightView, // [n_embd, n_ff_exp, n_expert]
    up_exps: WeightView, // [n_embd, n_ff_exp, n_expert]
    down_exps: WeightView, // [n_ff_exp, n_embd, n_expert]
    gate_inp_shexp: []f32, // [n_embd]
    gate_shexp: WeightView, // [n_embd, n_ff_shexp]
    up_shexp: WeightView, // [n_embd, n_ff_shexp]
    down_shexp: WeightView, // [n_ff_shexp, n_embd]
};

pub const LayerWeights = struct {
    hc_attn: HcWeights,
    hc_ffn: HcWeights,
    ple: ?PleWeights,
    gdn: ?GdnWeights,
    qsa: ?QsaWeights,
    moe: MoeWeights,
};

pub const Weights = struct {
    allocator: Allocator,
    tok_embd: WeightView,
    ple_tok_embd: ?WeightView, // lazy mmap'd in shard 2!
    ple_tok_embd_scale: f32,
    hc_head_norm: []f32,
    hc_head_down: WeightView,
    hc_head_up: WeightView,
    output: WeightView,
    layers: []LayerWeights,
    /// Arena holding all small dequantized f32 tensors (norms, conv kernels, biases).
    f32_arena: std.heap.ArenaAllocator,

    pub fn load(allocator: Allocator, model: *const gguf.GgufModel, cfg: *const Config) !Weights {
        var f32_arena = std.heap.ArenaAllocator.init(allocator);
        errdefer f32_arena.deinit();
        const aa = f32_arena.allocator();

        const tok_embd = try getView2D(model, "token_embd.weight");
        const output = getView2D(model, "output.weight") catch tok_embd;

        const ple_tok_embd: ?WeightView = if (cfg.ple_layer != null)
            try getView2D(model, "per_layer_token_embd.weight")
        else
            null;

        var ple_scale: f32 = 1.0;
        if (model.getTensor("per_layer_token_embd.scale")) |s_info| {
            const sb = try model.tensorBytes(s_info);
            var tmp: [1]f32 = undefined;
            quant.dequantizeRow(s_info.ggml_type, sb, &tmp);
            ple_scale = tmp[0];
        }

        const hc_head_norm = try loadF32(aa, model, "output_hc_norm.weight");
        const hc_head_down = try getView2D(model, "output_hc_down.weight");
        const hc_head_up = try getView2D(model, "output_hc_up.weight");

        const layers = try allocator.alloc(LayerWeights, cfg.n_layer);
        errdefer allocator.free(layers);

        var name_buf: [128]u8 = undefined;
        for (0..cfg.n_layer) |il| {
            const hc_attn: HcWeights = .{
                .norm = try loadF32(aa, model, fmtName(&name_buf, "blk.{d}.hc_attn_norm.weight", il)),
                .down_inject = try getView2D(model, fmtName(&name_buf, "blk.{d}.hc_attn_down_inject.weight", il)),
                .up = try getView2D(model, fmtName(&name_buf, "blk.{d}.hc_attn_up.weight", il)),
            };
            const hc_ffn: HcWeights = .{
                .norm = try loadF32(aa, model, fmtName(&name_buf, "blk.{d}.hc_ffn_norm.weight", il)),
                .down_inject = try getView2D(model, fmtName(&name_buf, "blk.{d}.hc_ffn_down_inject.weight", il)),
                .up = try getView2D(model, fmtName(&name_buf, "blk.{d}.hc_ffn_up.weight", il)),
            };

            const ple: ?PleWeights = if (cfg.ple_layer != null and cfg.ple_layer.? == il) .{
                .key = try getView2D(model, fmtName(&name_buf, "blk.{d}.ple_key.weight", il)),
                .value = try getView2D(model, fmtName(&name_buf, "blk.{d}.ple_value.weight", il)),
                .norm_key = try loadF32(aa, model, fmtName(&name_buf, "blk.{d}.ple_norm_key.weight", il)),
                .norm_query = try loadF32(aa, model, fmtName(&name_buf, "blk.{d}.ple_norm_query.weight", il)),
                .norm_conv = try loadF32(aa, model, fmtName(&name_buf, "blk.{d}.ple_norm_conv.weight", il)),
                .conv1d = try loadF32(aa, model, fmtName(&name_buf, "blk.{d}.ple_conv1d.weight", il)),
            } else null;

            const gdn: ?GdnWeights = if (cfg.is_recr[il]) .{
                .qkv_gate = try getView2D(model, fmtName(&name_buf, "blk.{d}.attn_qkv_gate.weight", il)),
                .beta_alpha = try getView2D(model, fmtName(&name_buf, "blk.{d}.ssm_beta_alpha.weight", il)),
                .conv1d = try loadF32(aa, model, fmtName(&name_buf, "blk.{d}.ssm_conv1d.weight", il)),
                .dt_bias = try loadF32(aa, model, fmtName(&name_buf, "blk.{d}.ssm_dt.bias", il)),
                .ssm_a = try loadF32(aa, model, fmtName(&name_buf, "blk.{d}.ssm_a", il)),
                .ssm_norm = try loadF32(aa, model, fmtName(&name_buf, "blk.{d}.ssm_norm.weight", il)),
                .ssm_out = try getView2D(model, fmtName(&name_buf, "blk.{d}.ssm_out.weight", il)),
            } else null;

            const qsa: ?QsaWeights = if (!cfg.is_recr[il]) .{
                .wq = try getView2D(model, fmtName(&name_buf, "blk.{d}.attn_q.weight", il)),
                .wk = try getView2D(model, fmtName(&name_buf, "blk.{d}.attn_k.weight", il)),
                .wv = try getView2D(model, fmtName(&name_buf, "blk.{d}.attn_v.weight", il)),
                .wo = try getView2D(model, fmtName(&name_buf, "blk.{d}.attn_output.weight", il)),
                .q_norm = try loadF32(aa, model, fmtName(&name_buf, "blk.{d}.attn_q_norm.weight", il)),
                .k_norm = try loadF32(aa, model, fmtName(&name_buf, "blk.{d}.attn_k_norm.weight", il)),
                .idx_q_proj = try getView2D(model, fmtName(&name_buf, "blk.{d}.indexer.q_proj.weight", il)),
                .idx_k_proj = try getView2D(model, fmtName(&name_buf, "blk.{d}.indexer.k_proj.weight", il)),
                .idx_q_norm = try loadF32(aa, model, fmtName(&name_buf, "blk.{d}.indexer.q_norm.weight", il)),
                .idx_k_norm = try loadF32(aa, model, fmtName(&name_buf, "blk.{d}.indexer.k_norm.weight", il)),
            } else null;

            const moe: MoeWeights = .{
                .gate_inp = try getView2D(model, fmtName(&name_buf, "blk.{d}.ffn_gate_inp.weight", il)),
                .gate_exps = try getView3D(model, fmtName(&name_buf, "blk.{d}.ffn_gate_exps.weight", il)),
                .up_exps = try getView3D(model, fmtName(&name_buf, "blk.{d}.ffn_up_exps.weight", il)),
                .down_exps = try getView3D(model, fmtName(&name_buf, "blk.{d}.ffn_down_exps.weight", il)),
                .gate_inp_shexp = try loadF32(aa, model, fmtName(&name_buf, "blk.{d}.ffn_gate_inp_shexp.weight", il)),
                .gate_shexp = try getView2D(model, fmtName(&name_buf, "blk.{d}.ffn_gate_shexp.weight", il)),
                .up_shexp = try getView2D(model, fmtName(&name_buf, "blk.{d}.ffn_up_shexp.weight", il)),
                .down_shexp = try getView2D(model, fmtName(&name_buf, "blk.{d}.ffn_down_shexp.weight", il)),
            };

            layers[il] = .{
                .hc_attn = hc_attn,
                .hc_ffn = hc_ffn,
                .ple = ple,
                .gdn = gdn,
                .qsa = qsa,
                .moe = moe,
            };
        }

        return .{
            .allocator = allocator,
            .tok_embd = tok_embd,
            .ple_tok_embd = ple_tok_embd,
            .ple_tok_embd_scale = ple_scale,
            .hc_head_norm = hc_head_norm,
            .hc_head_down = hc_head_down,
            .hc_head_up = hc_head_up,
            .output = output,
            .layers = layers,
            .f32_arena = f32_arena,
        };
    }

    pub fn deinit(self: *Weights) void {
        self.allocator.free(self.layers);
        self.f32_arena.deinit();
    }
};

fn fmtName(buf: []u8, comptime fmt: []const u8, il: usize) []const u8 {
    return std.fmt.bufPrint(buf, fmt, .{il}) catch unreachable;
}

fn getView2D(model: *const gguf.GgufModel, name: []const u8) !WeightView {
    const info = model.getTensor(name) orelse {
        std.log.err("Missing tensor: {s}", .{name});
        return error.MissingTensor;
    };
    const bytes = try model.tensorBytes(info);
    return .{
        .bytes = bytes,
        .ggml_type = info.ggml_type,
        .cols = @intCast(info.dims[0]),
        .rows = @intCast(info.dims[1]),
        .slices = 1,
    };
}

fn getView3D(model: *const gguf.GgufModel, name: []const u8) !WeightView {
    const info = model.getTensor(name) orelse {
        std.log.err("Missing tensor: {s}", .{name});
        return error.MissingTensor;
    };
    const bytes = try model.tensorBytes(info);
    return .{
        .bytes = bytes,
        .ggml_type = info.ggml_type,
        .cols = @intCast(info.dims[0]),
        .rows = @intCast(info.dims[1]),
        .slices = @intCast(info.dims[2]),
    };
}

fn loadF32(aa: Allocator, model: *const gguf.GgufModel, name: []const u8) ![]f32 {
    const info = model.getTensor(name) orelse {
        std.log.err("Missing tensor: {s}", .{name});
        return error.MissingTensor;
    };
    const bytes = try model.tensorBytes(info);
    const n: usize = @intCast(info.numElements());
    const dst = try aa.alloc(f32, n);
    quant.dequantizeRow(info.ggml_type, bytes, dst);
    return dst;
}

// ---------- Runtime Inference State & Scratch Buffers ----------

pub const RunState = struct {
    allocator: Allocator,
    cfg: Config,
    max_ctx: usize,
    pos: usize = 0,
    tok_history: []u32,

    // Persistent recurrent states (30 GDN layers)
    // gdn_conv_hist: [n_recr_layers][conv_kernel - 1][conv_dim]
    gdn_conv_hist: []f32,
    // gdn_ssm_state: [n_recr_layers][n_v_heads][state_size * state_size]
    gdn_ssm_state: []f32,

    // PLE dilated conv history: [(ple_conv_kernel - 1) * ple_ngram_size][hc_dim]
    ple_conv_hist: []f32,
    ple_hist_len: usize,

    // Persistent QSA KV caches (10 QSA layers, stored in f16 for 2x RAM savings)
    // kv_k / kv_v: [n_qsa_layers][max_ctx][n_head_kv * head_dim]
    kv_k: []f16,
    kv_v: []f16,
    // QSA indexer raw keys & pooled block keys (stored in f16)
    // idx_k_raw: [n_qsa_layers][max_ctx][idx_head_dim]
    idx_k_raw: []f16,
    // idx_k_pooled: [n_qsa_layers][max_ctx / kpool][idx_head_dim]
    idx_k_pooled: []f16,

    // Scratch buffers (reused every token & layer)
    res_hc: []f32, // [hc_dim] = 8192
    xn_hc: []f32, // [hc_dim]
    hc_lo_inj: []f32, // [hc_low_rank + hc_mult]
    hc_gate: []f32, // [hc_dim]
    cur: []f32, // [n_embd]
    block_out: []f32, // [n_embd]

    // PLE scratch
    ple_emb: []f32, // [ple_n_heads * ple_head_dim] = 2048
    ple_key: []f32, // [hc_dim]
    ple_val: []f32, // [n_embd]
    ple_qry: []f32, // [hc_dim]
    ple_gated: []f32, // [hc_dim]
    ple_normed: []f32, // [hc_dim]

    // GDN scratch
    gdn_qkvz: []f32, // [conv_dim + val_dim] = 12288
    gdn_ba: []f32, // [2 * n_v_heads] = 64
    gdn_conv_out: []f32, // [conv_dim] = 8192
    gdn_attn_out: []f32, // [val_dim] = 4096

    // QSA scratch
    qsa_qfull: []f32, // [2 * n_head * head_dim] = 8192
    qsa_q: []f32, // [n_head * head_dim] = 4096
    qsa_gate: []f32, // [n_head * head_dim] = 4096
    qsa_k: []f32, // [n_head_kv * head_dim] = 512
    qsa_v: []f32, // [n_head_kv * head_dim] = 512
    qsa_out: []f32, // [n_head * head_dim] = 4096
    qsa_idx_q: []f32, // [idx_n_head * idx_head_dim] = 512
    qsa_idx_k: []f32, // [idx_head_dim] = 128
    qsa_scores: []f32, // [max_ctx]
    qsa_sel_pos: []u32, // [max_ctx]
    qsa_block_scores: []BlockScore, // [max_ctx / kpool]

    // MoE scratch
    moe_router: []f32, // [n_expert] = 256
    moe_gate: []f32, // [n_ff_exp] = 512
    moe_up: []f32, // [n_ff_exp] = 512
    moe_down: []f32, // [n_embd] = 2048
    moe_sh_gate: []f32, // [n_ff_shexp] = 512
    moe_sh_up: []f32, // [n_ff_shexp] = 512
    moe_sh_down: []f32, // [n_embd] = 2048

    // Output logits
    logits: []f32, // [n_vocab] = 248320

    // Precomputed RoPE inv_freq for first rope_dim/2 pairs
    rope_inv_freq: []f32,

    pub fn init(allocator: Allocator, cfg: Config, max_ctx: usize) !RunState {
        const hc_dim = cfg.hc_mult * cfg.n_embd;
        const key_dim = cfg.ssm_state_size * cfg.ssm_n_k_heads;
        const val_dim = cfg.ssm_state_size * cfg.ssm_n_v_heads;
        const conv_dim = key_dim * 2 + val_dim;
        const kv_dim = cfg.n_head_kv * cfg.head_dim;
        const ple_hist_len = if (cfg.ple_layer != null) (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size else 0;
        const max_blocks = (max_ctx + cfg.idx_kpool - 1) / cfg.idx_kpool;

        var st: RunState = .{
            .allocator = allocator,
            .cfg = cfg,
            .max_ctx = max_ctx,
            .tok_history = try allocator.alloc(u32, max_ctx),
            .gdn_conv_hist = try allocator.alloc(f32, cfg.n_recr_layers * (cfg.ssm_conv_kernel - 1) * conv_dim),
            .gdn_ssm_state = try allocator.alloc(f32, cfg.n_recr_layers * cfg.ssm_n_v_heads * cfg.ssm_state_size * cfg.ssm_state_size),
            .ple_conv_hist = try allocator.alloc(f32, ple_hist_len * hc_dim),
            .ple_hist_len = ple_hist_len,
            .kv_k = try allocator.alloc(f16, cfg.n_qsa_layers * max_ctx * kv_dim),
            .kv_v = try allocator.alloc(f16, cfg.n_qsa_layers * max_ctx * kv_dim),
            .idx_k_raw = try allocator.alloc(f16, cfg.n_qsa_layers * max_ctx * cfg.idx_head_dim),
            .idx_k_pooled = try allocator.alloc(f16, cfg.n_qsa_layers * max_blocks * cfg.idx_head_dim),
            .res_hc = try allocator.alloc(f32, hc_dim),
            .xn_hc = try allocator.alloc(f32, hc_dim),
            .hc_lo_inj = try allocator.alloc(f32, cfg.hc_low_rank + cfg.hc_mult),
            .hc_gate = try allocator.alloc(f32, hc_dim),
            .cur = try allocator.alloc(f32, cfg.n_embd),
            .block_out = try allocator.alloc(f32, cfg.n_embd),
            .ple_emb = try allocator.alloc(f32, @max(1, cfg.ple_n_heads * cfg.ple_head_dim)),
            .ple_key = try allocator.alloc(f32, hc_dim),
            .ple_val = try allocator.alloc(f32, cfg.n_embd),
            .ple_qry = try allocator.alloc(f32, hc_dim),
            .ple_gated = try allocator.alloc(f32, hc_dim),
            .ple_normed = try allocator.alloc(f32, hc_dim),
            .gdn_qkvz = try allocator.alloc(f32, conv_dim + val_dim),
            .gdn_ba = try allocator.alloc(f32, 2 * cfg.ssm_n_v_heads),
            .gdn_conv_out = try allocator.alloc(f32, conv_dim),
            .gdn_attn_out = try allocator.alloc(f32, val_dim),
            .qsa_qfull = try allocator.alloc(f32, 2 * cfg.n_head * cfg.head_dim),
            .qsa_q = try allocator.alloc(f32, cfg.n_head * cfg.head_dim),
            .qsa_gate = try allocator.alloc(f32, cfg.n_head * cfg.head_dim),
            .qsa_k = try allocator.alloc(f32, kv_dim),
            .qsa_v = try allocator.alloc(f32, kv_dim),
            .qsa_out = try allocator.alloc(f32, cfg.n_head * cfg.head_dim),
            .qsa_idx_q = try allocator.alloc(f32, cfg.idx_n_head * cfg.idx_head_dim),
            .qsa_idx_k = try allocator.alloc(f32, cfg.idx_head_dim),
            .qsa_scores = try allocator.alloc(f32, max_ctx),
            .qsa_sel_pos = try allocator.alloc(u32, max_ctx),
            .qsa_block_scores = try allocator.alloc(BlockScore, @max(1, max_blocks)),
            .moe_router = try allocator.alloc(f32, cfg.n_expert),
            .moe_gate = try allocator.alloc(f32, cfg.n_ff_exp),
            .moe_up = try allocator.alloc(f32, cfg.n_ff_exp),
            .moe_down = try allocator.alloc(f32, cfg.n_embd),
            .moe_sh_gate = try allocator.alloc(f32, cfg.n_ff_shexp),
            .moe_sh_up = try allocator.alloc(f32, cfg.n_ff_shexp),
            .moe_sh_down = try allocator.alloc(f32, cfg.n_embd),
            .logits = try allocator.alloc(f32, cfg.n_vocab),
            .rope_inv_freq = try allocator.alloc(f32, cfg.rope_dim / 2),
        };

        st.reset();

        const half = cfg.rope_dim / 2;
        for (0..half) |i| {
            const exp_val = @as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(cfg.rope_dim));
            st.rope_inv_freq[i] = @floatCast(1.0 / std.math.pow(f64, @as(f64, cfg.rope_freq_base), exp_val));
        }

        return st;
    }

    pub fn reset(self: *RunState) void {
        self.pos = 0;
        @memset(self.gdn_conv_hist, 0.0);
        @memset(self.gdn_ssm_state, 0.0);
        @memset(self.ple_conv_hist, 0.0);
    }

    pub fn deinit(self: *RunState) void {
        const a = self.allocator;
        a.free(self.tok_history);
        a.free(self.gdn_conv_hist);
        a.free(self.gdn_ssm_state);
        a.free(self.ple_conv_hist);
        a.free(self.kv_k);
        a.free(self.kv_v);
        a.free(self.idx_k_raw);
        a.free(self.idx_k_pooled);
        a.free(self.res_hc);
        a.free(self.xn_hc);
        a.free(self.hc_lo_inj);
        a.free(self.hc_gate);
        a.free(self.cur);
        a.free(self.block_out);
        a.free(self.ple_emb);
        a.free(self.ple_key);
        a.free(self.ple_val);
        a.free(self.ple_qry);
        a.free(self.ple_gated);
        a.free(self.ple_normed);
        a.free(self.gdn_qkvz);
        a.free(self.gdn_ba);
        a.free(self.gdn_conv_out);
        a.free(self.gdn_attn_out);
        a.free(self.qsa_qfull);
        a.free(self.qsa_q);
        a.free(self.qsa_gate);
        a.free(self.qsa_k);
        a.free(self.qsa_v);
        a.free(self.qsa_out);
        a.free(self.qsa_idx_q);
        a.free(self.qsa_idx_k);
        a.free(self.qsa_scores);
        a.free(self.qsa_sel_pos);
        a.free(self.qsa_block_scores);
        a.free(self.moe_router);
        a.free(self.moe_gate);
        a.free(self.moe_up);
        a.free(self.moe_down);
        a.free(self.moe_sh_gate);
        a.free(self.moe_sh_up);
        a.free(self.moe_sh_down);
        a.free(self.logits);
        a.free(self.rope_inv_freq);
    }
};

const BlockScore = struct {
    block_idx: u32,
    score: f32,
};

// ---------- Math Primitives ----------

inline fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

inline fn silu(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

inline fn softplus(x: f32) f32 {
    return if (x > 20.0) x else @log(1.0 + @exp(x));
}

pub fn rmsNorm(dst: []f32, src: []const f32, weight: []const f32, eps: f32) void {
    var acc: Vec8 = @splat(0.0);
    var i: usize = 0;
    while (i + 8 <= src.len) : (i += 8) {
        const v: Vec8 = src[i..][0..8].*;
        acc = @mulAdd(Vec8, v, v, acc);
    }
    var ss: f32 = @reduce(.Add, acc);
    while (i < src.len) : (i += 1) ss += src[i] * src[i];
    const scale: f32 = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(src.len)) + eps);
    const sv: Vec8 = @splat(scale);
    i = 0;
    while (i + 8 <= src.len) : (i += 8) {
        const x: Vec8 = src[i..][0..8].*;
        const w: Vec8 = weight[i..][0..8].*;
        dst[i..][0..8].* = x * sv * w;
    }
    while (i < src.len) : (i += 1) {
        dst[i] = src[i] * scale * weight[i];
    }
}

pub fn l2NormInPlace(x: []f32, eps: f32) void {
    var acc: Vec8 = @splat(0.0);
    var i: usize = 0;
    while (i + 8 <= x.len) : (i += 8) {
        const v: Vec8 = x[i..][0..8].*;
        acc = @mulAdd(Vec8, v, v, acc);
    }
    var ss: f32 = @reduce(.Add, acc);
    while (i < x.len) : (i += 1) ss += x[i] * x[i];
    const scale: f32 = 1.0 / @sqrt(ss + eps);
    const sv: Vec8 = @splat(scale);
    i = 0;
    while (i + 8 <= x.len) : (i += 8) {
        const v: Vec8 = x[i..][0..8].*;
        x[i..][0..8].* = v * sv;
    }
    while (i < x.len) : (i += 1) x[i] *= scale;
}

inline fn dotF32Slice(a: []const f32, b: []const f32) f32 {
    var acc: Vec8 = @splat(0.0);
    var i: usize = 0;
    while (i + 8 <= a.len) : (i += 8) {
        acc = @mulAdd(Vec8, a[i..][0..8].*, b[i..][0..8].*, acc);
    }
    var s: f32 = @reduce(.Add, acc);
    while (i < a.len) : (i += 1) s += a[i] * b[i];
    return s;
}

inline fn dotF32F16(a: []const f32, b: []const f16) f32 {
    var acc: Vec8 = @splat(0.0);
    var i: usize = 0;
    while (i + 8 <= a.len) : (i += 8) {
        const bh: @Vector(8, f16) = b[i..][0..8].*;
        const bf: Vec8 = @floatCast(bh);
        acc = @mulAdd(Vec8, a[i..][0..8].*, bf, acc);
    }
    var s: f32 = @reduce(.Add, acc);
    while (i < a.len) : (i += 1) s += a[i] * @as(f32, @floatCast(b[i]));
    return s;
}

/// Partial NEOX RoPE (IMRoPE for pure text where pos_t == pos_h == pos_w == pos).
pub fn applyRopeNeox(vec: []f32, inv_freq: []const f32, pos: usize) void {
    const half = inv_freq.len;
    const p: f32 = @floatFromInt(pos);
    for (0..half) |i| {
        const theta = p * inv_freq[i];
        const c = @cos(theta);
        const s = @sin(theta);
        const x0 = vec[i];
        const x1 = vec[i + half];
        vec[i] = x0 * c - x1 * s;
        vec[i + half] = x0 * s + x1 * c;
    }
}

pub fn softmaxInPlace(x: []f32) void {
    var max_v: f32 = -std.math.inf(f32);
    for (x) |v| {
        if (v > max_v) max_v = v;
    }
    var sum: f32 = 0.0;
    for (x) |*v| {
        v.* = @exp(v.* - max_v);
        sum += v.*;
    }
    const inv = 1.0 / sum;
    for (x) |*v| v.* *= inv;
}

/// Exact Qwen4 PLE n-gram hash rows for a single token at `pos`.
pub fn computePleRows(cfg: *const Config, tok_history: []const u32, pos: usize, out_rows: []u64) void {
    const n_gram = cfg.ple_ngram_size;
    const per_gram = cfg.ple_heads_per_ngram;
    const eos: u64 = cfg.ple_eos_token_id;

    var ctx: [4]u64 = @splat(eos);
    ctx[0] = tok_history[pos];
    var cut = false;
    var s: usize = 1;
    while (s < n_gram) : (s += 1) {
        if (cut or pos < s) {
            cut = true;
            ctx[s] = eos;
        } else {
            const t = tok_history[pos - s];
            if (t == cfg.ple_eos_token_id) {
                cut = true;
                ctx[s] = eos;
            } else {
                ctx[s] = t;
            }
        }
    }

    var n: usize = 2;
    while (n <= n_gram) : (n += 1) {
        var mixed: u64 = ctx[0] *% cfg.ple_layer_multipliers[0];
        var j: usize = 1;
        while (j < n) : (j += 1) {
            mixed ^= ctx[j] *% cfg.ple_layer_multipliers[j];
        }
        const base = (n - 2) * per_gram;
        for (0..per_gram) |g| {
            const h_i = base + g;
            out_rows[h_i] = (mixed % cfg.ple_head_vocab_sizes[h_i]) + cfg.ple_head_offsets[h_i];
        }
    }
}

// ---------- Core Forward Pass ----------

pub fn forwardToken(
    w: *const Weights,
    st: *RunState,
    pool: *quant.ThreadPool,
    token_id: u32,
    compute_logits: bool,
) ![]const f32 {
    const cfg = &st.cfg;
    if (st.pos >= st.max_ctx) return error.ContextFull;

    const pos = st.pos;
    st.tok_history[pos] = token_id;

    const n_embd = cfg.n_embd;
    const hc = cfg.hc_mult;
    const hc_dim = hc * n_embd;

    // 1. Token embedding lookup -> replicate across 4 HC streams
    quant.dequantizeRow(w.tok_embd.ggml_type, w.tok_embd.rowBytes(token_id), st.cur);
    for (0..hc) |s| {
        @memcpy(st.res_hc[s * n_embd ..][0..n_embd], st.cur);
    }

    // 2. Run 40 trunk layers
    for (0..cfg.n_layer) |il| {
        const layer = &w.layers[il];

        // 2a. Layer 1 PLE / Engram injection (before attention HC mix)
        if (layer.ple) |*ple| {
            runPle(cfg, w, ple, st, pool, pos);
        }

        // 2b. Attention HC mix -> produces st.cur[n_embd] and inject[hc]
        var attn_inject: [8]f32 = @splat(0.0);
        runHcMix(cfg, &layer.hc_attn, st, pool, attn_inject[0..hc]);

        // 2c. Token mixer: Gated DeltaNet or Qwen Sparse Attention
        if (layer.gdn) |*gdn| {
            const recr_idx: usize = @intCast(cfg.recr_idx_of_layer[il]);
            runGdn(cfg, gdn, st, pool, recr_idx);
        } else if (layer.qsa) |*qsa| {
            const qsa_idx: usize = @intCast(cfg.qsa_idx_of_layer[il]);
            runQsa(cfg, qsa, st, pool, qsa_idx, pos);
        }

        // 2d. Attention HC combine back into 4 residual streams
        runHcCombine(st.res_hc, st.block_out, attn_inject[0..hc], n_embd);

        // 2e. FFN HC mix
        var ffn_inject: [8]f32 = @splat(0.0);
        runHcMix(cfg, &layer.hc_ffn, st, pool, ffn_inject[0..hc]);

        // 2f. MoE FFN (256 experts top-8 + gated shared expert)
        runMoe(cfg, &layer.moe, st, pool);

        // 2g. FFN HC combine
        runHcCombine(st.res_hc, st.block_out, ffn_inject[0..hc], n_embd);
    }

    st.pos = pos + 1;

    if (!compute_logits) {
        return st.logits;
    }

    // 3. Final HC head mixer (no inject)
    const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(hc));
    for (0..hc) |s| {
        const off = s * n_embd;
        rmsNorm(st.xn_hc[off..][0..n_embd], st.res_hc[off..][0..n_embd], w.hc_head_norm[off..][0..n_embd], cfg.rms_eps);
    }
    const lo = st.hc_lo_inj[0..cfg.hc_low_rank];
    pool.matVec(w.hc_head_down.bytes, w.hc_head_down.ggml_type, hc_dim, cfg.hc_low_rank, st.xn_hc, lo);
    for (lo) |*v| v.* = silu(v.* * inv_hc);
    pool.matVec(w.hc_head_up.bytes, w.hc_head_up.ggml_type, cfg.hc_low_rank, hc_dim, lo, st.hc_gate);

    @memset(st.cur, 0.0);
    for (0..hc) |s| {
        const off = s * n_embd;
        for (0..n_embd) |d| {
            st.cur[d] += st.xn_hc[off + d] * sigmoid(st.hc_gate[off + d]);
        }
    }
    for (st.cur) |*v| v.* *= inv_hc;

    // 4. LM Head logits [2048, 248320]
    pool.matVec(w.output.bytes, w.output.ggml_type, n_embd, cfg.n_vocab, st.cur, st.logits);
    return st.logits;
}

fn runHcMix(
    cfg: *const Config,
    hcw: *const HcWeights,
    st: *RunState,
    pool: *quant.ThreadPool,
    out_inject: []f32,
) void {
    const n_embd = cfg.n_embd;
    const hc = cfg.hc_mult;
    const hc_dim = hc * n_embd;
    const hc_lr = cfg.hc_low_rank;
    const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(hc));

    // Grouped RMSNorm over each stream independently
    for (0..hc) |s| {
        const off = s * n_embd;
        rmsNorm(st.xn_hc[off..][0..n_embd], st.res_hc[off..][0..n_embd], hcw.norm[off..][0..n_embd], cfg.rms_eps);
    }

    // Combined down + inject projection
    pool.matVec(hcw.down_inject.bytes, hcw.down_inject.ggml_type, hc_dim, hc_lr + hc, st.xn_hc, st.hc_lo_inj);
    for (st.hc_lo_inj[0..hc_lr]) |*v| v.* = silu(v.* * inv_hc);
    for (0..hc) |s| out_inject[s] = st.hc_lo_inj[hc_lr + s] * inv_hc;

    // Up projection -> gate
    pool.matVec(hcw.up.bytes, hcw.up.ggml_type, hc_lr, hc_dim, st.hc_lo_inj[0..hc_lr], st.hc_gate);

    // Gated mean across streams
    @memset(st.cur, 0.0);
    for (0..hc) |s| {
        const off = s * n_embd;
        for (0..n_embd) |d| {
            st.cur[d] += st.xn_hc[off + d] * sigmoid(st.hc_gate[off + d]);
        }
    }
    for (st.cur) |*v| v.* *= inv_hc;
}

fn runHcCombine(res_hc: []f32, block_out: []const f32, inject: []const f32, n_embd: usize) void {
    for (inject, 0..) |inj, s| {
        const scale: f32 = 2.0 * sigmoid(inj);
        const sv: Vec8 = @splat(scale);
        const dst = res_hc[s * n_embd ..][0..n_embd];
        var d: usize = 0;
        while (d + 8 <= n_embd) : (d += 8) {
            const r: Vec8 = dst[d..][0..8].*;
            const b: Vec8 = block_out[d..][0..8].*;
            dst[d..][0..8].* = @mulAdd(Vec8, b, sv, r);
        }
        while (d < n_embd) : (d += 1) {
            dst[d] += scale * block_out[d];
        }
    }
}

fn runPle(
    cfg: *const Config,
    w: *const Weights,
    ple: *const PleWeights,
    st: *RunState,
    pool: *quant.ThreadPool,
    pos: usize,
) void {
    const n_embd = cfg.n_embd;
    const hc = cfg.hc_mult;
    const hc_dim = hc * n_embd;
    const ple_table = w.ple_tok_embd.?;

    // 1. Lazy SSD mmap lookup of 16 rows (128 dims each) -> 2048 dims
    var rows: [32]u64 = @splat(0);
    computePleRows(cfg, st.tok_history, pos, rows[0..cfg.ple_n_heads]);
    for (0..cfg.ple_n_heads) |h| {
        const row_idx: usize = @intCast(rows[h]);
        const dst = st.ple_emb[h * cfg.ple_head_dim ..][0..cfg.ple_head_dim];
        quant.dequantizeRow(ple_table.ggml_type, ple_table.rowBytes(row_idx), dst);
    }
    if (w.ple_tok_embd_scale != 1.0) {
        for (st.ple_emb) |*v| v.* *= w.ple_tok_embd_scale;
    }

    // 2. Key & value projections
    pool.matVec(ple.key.bytes, ple.key.ggml_type, n_embd, hc_dim, st.ple_emb, st.ple_key);
    pool.matVec(ple.value.bytes, ple.value.ggml_type, n_embd, n_embd, st.ple_emb, st.ple_val);

    // 3. Grouped RMSNorm on key and query (res_hc), signed-sqrt sigmoid gate
    const inv_sqrt_d: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(n_embd)));
    for (0..hc) |s| {
        const off = s * n_embd;
        const ks = st.ple_key[off..][0..n_embd];
        const qs = st.ple_qry[off..][0..n_embd];
        rmsNorm(ks, ks, ple.norm_key[off..][0..n_embd], cfg.rms_eps);
        rmsNorm(qs, st.res_hc[off..][0..n_embd], ple.norm_query[off..][0..n_embd], cfg.rms_eps);

        const dot_s = dotF32Slice(ks, qs) * inv_sqrt_d;
        const mag = @sqrt(@max(@abs(dot_s), 1e-6));
        const signed_mag: f32 = if (dot_s > 0.0) mag else if (dot_s < 0.0) -mag else 0.0;
        const gate_s = sigmoid(signed_mag);

        const gdst = st.ple_gated[off..][0..n_embd];
        for (0..n_embd) |d| {
            gdst[d] = st.ple_val[d] * gate_s;
        }
        rmsNorm(st.ple_normed[off..][0..n_embd], gdst, ple.norm_conv[off..][0..n_embd], cfg.rms_eps);
    }

    // 4. Dilated depthwise causal conv1d (kernel=4, dilation=ple_ngram_size=3, history=9)
    // out[c] = silu(sum_{k=0..K-1} w[c*K + k] * x[t - (K-1-k)*dil])
    const kern = cfg.ple_conv_kernel;
    const dil = cfg.ple_ngram_size;
    const hist_len = st.ple_hist_len; // (kern - 1) * dil = 9

    for (0..hc_dim) |c| {
        const cw = ple.conv1d[c * kern ..][0..kern];
        var acc: f32 = cw[kern - 1] * st.ple_normed[c];
        for (0..kern - 1) |k| {
            // Frame index in hist (0 = oldest = t - hist_len, hist_len-1 = t - 1)
            const frame = k * dil;
            acc += cw[k] * st.ple_conv_hist[frame * hc_dim + c];
        }
        const conv_val = silu(acc);
        st.res_hc[c] += st.ple_gated[c] + conv_val;
    }

    // Shift PLE conv history left by 1 frame and append st.ple_normed
    if (hist_len > 1) {
        std.mem.copyForwards(
            f32,
            st.ple_conv_hist[0 .. (hist_len - 1) * hc_dim],
            st.ple_conv_hist[hc_dim .. hist_len * hc_dim],
        );
    }
    if (hist_len > 0) {
        @memcpy(st.ple_conv_hist[(hist_len - 1) * hc_dim .. hist_len * hc_dim], st.ple_normed);
    }
}

fn runGdn(
    cfg: *const Config,
    gdn: *const GdnWeights,
    st: *RunState,
    pool: *quant.ThreadPool,
    recr_idx: usize,
) void {
    const n_embd = cfg.n_embd;
    const S = cfg.ssm_state_size; // 128
    const H_k = cfg.ssm_n_k_heads; // 16
    const H_v = cfg.ssm_n_v_heads; // 32
    const key_dim = S * H_k; // 2048
    const val_dim = S * H_v; // 4096
    const conv_dim = key_dim * 2 + val_dim; // 8192
    const K = cfg.ssm_conv_kernel; // 4

    // 1. Project QKV + Z (output gate) and beta + alpha
    pool.matVec(gdn.qkv_gate.bytes, gdn.qkv_gate.ggml_type, n_embd, conv_dim + val_dim, st.cur, st.gdn_qkvz);
    quant.matVec(gdn.beta_alpha.bytes, gdn.beta_alpha.ggml_type, n_embd, 2 * H_v, st.cur, st.gdn_ba);

    const qkv_raw = st.gdn_qkvz[0..conv_dim];
    const z_raw = st.gdn_qkvz[conv_dim .. conv_dim + val_dim];

    // 2. Causal depthwise conv1d (kernel=4, history=3 frames) + SiLU
    const hist_frames = K - 1;
    const hist_base = recr_idx * hist_frames * conv_dim;
    const hist = st.gdn_conv_hist[hist_base .. hist_base + hist_frames * conv_dim];

    for (0..conv_dim) |c| {
        const cw = gdn.conv1d[c * K ..][0..K];
        var sum: f32 = cw[K - 1] * qkv_raw[c];
        for (0..hist_frames) |k| {
            sum += cw[k] * hist[k * conv_dim + c];
        }
        st.gdn_conv_out[c] = silu(sum);
    }

    // Update conv history
    if (hist_frames > 1) {
        std.mem.copyForwards(f32, hist[0 .. (hist_frames - 1) * conv_dim], hist[conv_dim .. hist_frames * conv_dim]);
    }
    @memcpy(hist[(hist_frames - 1) * conv_dim .. hist_frames * conv_dim], qkv_raw);

    // 3. Split Q, K, V and L2-normalize Q and K per head
    const q_all = st.gdn_conv_out[0..key_dim];
    const k_all = st.gdn_conv_out[key_dim .. 2 * key_dim];
    const v_all = st.gdn_conv_out[2 * key_dim .. conv_dim];

    for (0..H_k) |hk| {
        l2NormInPlace(q_all[hk * S ..][0..S], cfg.rms_eps);
        l2NormInPlace(k_all[hk * S ..][0..S], cfg.rms_eps);
    }

    // 4. Gated Delta Rule recurrence across 32 V-heads (each head state M is [S][S])
    const state_layer_stride = H_v * S * S;
    const state_base = recr_idx * state_layer_stride;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(S)));

    for (0..H_v) |hv| {
        const beta = sigmoid(st.gdn_ba[hv]);
        const alpha = st.gdn_ba[H_v + hv];
        const g = gdn.ssm_a[hv] * softplus(alpha + gdn.dt_bias[hv]);
        const decay = @exp(g);

        const hk = hv % H_k;
        const q = q_all[hk * S ..][0..S];
        const k = k_all[hk * S ..][0..S];
        const v = v_all[hv * S ..][0..S];
        const M = st.gdn_ssm_state[state_base + hv * S * S ..][0 .. S * S];
        const out_h = st.gdn_attn_out[hv * S ..][0..S];

        const decay_v: Vec8 = @splat(decay);
        for (0..S) |j| {
            const row = M[j * S ..][0..S];
            // Decay row & compute dot(row, k) simultaneously
            var dot_k_acc: Vec8 = @splat(0.0);
            var i: usize = 0;
            while (i + 8 <= S) : (i += 8) {
                const rv: Vec8 = row[i..][0..8].* * decay_v;
                row[i..][0..8].* = rv;
                dot_k_acc = @mulAdd(Vec8, rv, k[i..][0..8].*, dot_k_acc);
            }
            const dot_k: f32 = @reduce(.Add, dot_k_acc);
            const delta_j = (v[j] - dot_k) * beta;
            const dv: Vec8 = @splat(delta_j);

            // Outer product update M[j] += delta_j * k & compute dot(M[j], q) simultaneously
            var dot_q_acc: Vec8 = @splat(0.0);
            i = 0;
            while (i + 8 <= S) : (i += 8) {
                const kv: Vec8 = k[i..][0..8].*;
                const rv_new: Vec8 = @mulAdd(Vec8, kv, dv, row[i..][0..8].*);
                row[i..][0..8].* = rv_new;
                dot_q_acc = @mulAdd(Vec8, rv_new, q[i..][0..8].*, dot_q_acc);
            }
            out_h[j] = @reduce(.Add, dot_q_acc) * scale;
        }

        // 5. Gated RMSNorm with sigmoid(z) (Qwen4 difference from Qwen3.5!)
        rmsNorm(out_h, out_h, gdn.ssm_norm, cfg.rms_eps);
        const zh = z_raw[hv * S ..][0..S];
        for (0..S) |j| {
            out_h[j] *= sigmoid(zh[j]);
        }
    }

    // 6. Output projection [4096, 2048]
    pool.matVec(gdn.ssm_out.bytes, gdn.ssm_out.ggml_type, val_dim, n_embd, st.gdn_attn_out, st.block_out);
}

fn runQsa(
    cfg: *const Config,
    qsa: *const QsaWeights,
    st: *RunState,
    pool: *quant.ThreadPool,
    qsa_idx: usize,
    pos: usize,
) void {
    const n_embd = cfg.n_embd;
    const n_head = cfg.n_head; // 16
    const n_head_kv = cfg.n_head_kv; // 2
    const head_dim = cfg.head_dim; // 256
    const kv_dim = n_head_kv * head_dim; // 512
    const idx_dim = cfg.idx_head_dim; // 128
    const idx_heads = cfg.idx_n_head; // 4
    const kpool = cfg.idx_kpool; // 4
    const max_blocks = (st.max_ctx + kpool - 1) / kpool;

    // 1. QSA Indexer key update (always maintain raw + pooled keys for future long contexts)
    quant.matVec(qsa.idx_k_proj.bytes, qsa.idx_k_proj.ggml_type, n_embd, idx_dim, st.cur, st.qsa_idx_k);
    const raw_k_base = (qsa_idx * st.max_ctx + pos) * idx_dim;
    for (0..idx_dim) |d| {
        st.idx_k_raw[raw_k_base + d] = @floatCast(st.qsa_idx_k[d]);
    }

    if ((pos + 1) % kpool == 0) {
        const block_idx = pos / kpool;
        const first_pos = block_idx * kpool;
        var mean_k: [256]f32 = @splat(0.0);
        const mk = mean_k[0..idx_dim];
        for (0..kpool) |m| {
            const p_base = (qsa_idx * st.max_ctx + first_pos + m) * idx_dim;
            for (0..idx_dim) |d| {
                mk[d] += @floatCast(st.idx_k_raw[p_base + d]);
            }
        }
        const inv_kp: f32 = 1.0 / @as(f32, @floatFromInt(kpool));
        for (mk) |*v| v.* *= inv_kp;
        rmsNorm(mk, mk, qsa.idx_k_norm, cfg.rms_eps);
        applyRopeNeox(mk, st.rope_inv_freq, first_pos);

        const pool_base = (qsa_idx * max_blocks + block_idx) * idx_dim;
        for (0..idx_dim) |d| {
            st.idx_k_pooled[pool_base + d] = @floatCast(mk[d]);
        }
    }

    // 2. Select visible positions (all positions if <= top_k, else Top-512 blocks + tail)
    const n_complete = (pos + 1) / kpool;
    const max_sel_blocks = cfg.idx_top_k / kpool; // 512
    var n_sel: usize = 0;

    if (n_complete <= max_sel_blocks) {
        for (0..pos + 1) |p| {
            st.qsa_sel_pos[p] = @intCast(p);
        }
        n_sel = pos + 1;
    } else {
        // Score all complete blocks using lightning indexer
        quant.matVec(qsa.idx_q_proj.bytes, qsa.idx_q_proj.ggml_type, n_embd, idx_heads * idx_dim, st.cur, st.qsa_idx_q);
        for (0..idx_heads) |h| {
            const qh = st.qsa_idx_q[h * idx_dim ..][0..idx_dim];
            rmsNorm(qh, qh, qsa.idx_q_norm, cfg.rms_eps);
            applyRopeNeox(qh, st.rope_inv_freq, pos);
        }

        const idx_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(idx_dim)));
        for (0..n_complete) |b| {
            const pk = st.idx_k_pooled[(qsa_idx * max_blocks + b) * idx_dim ..][0..idx_dim];
            var s_sum: f32 = 0.0;
            for (0..idx_heads) |h| {
                const qh = st.qsa_idx_q[h * idx_dim ..][0..idx_dim];
                const d = dotF32F16(qh, pk);
                if (d > 0.0) s_sum += d;
            }
            st.qsa_block_scores[b] = .{ .block_idx = @intCast(b), .score = s_sum * idx_scale };
        }

        std.mem.sort(BlockScore, st.qsa_block_scores[0..n_complete], {}, struct {
            fn desc(_: void, a: BlockScore, b: BlockScore) bool {
                return a.score > b.score;
            }
        }.desc);

        for (0..max_sel_blocks) |bi| {
            const b = st.qsa_block_scores[bi].block_idx;
            for (0..kpool) |m| {
                st.qsa_sel_pos[n_sel] = b * @as(u32, @intCast(kpool)) + @as(u32, @intCast(m));
                n_sel += 1;
            }
        }
        // Incomplete tail
        var tail_p = n_complete * kpool;
        while (tail_p <= pos) : (tail_p += 1) {
            st.qsa_sel_pos[n_sel] = @intCast(tail_p);
            n_sel += 1;
        }
    }

    // 3. Q (+ interleaved output gate), K, V projections
    pool.matVec(qsa.wq.bytes, qsa.wq.ggml_type, n_embd, 2 * n_head * head_dim, st.cur, st.qsa_qfull);
    pool.matVec(qsa.wk.bytes, qsa.wk.ggml_type, n_embd, kv_dim, st.cur, st.qsa_k);
    pool.matVec(qsa.wv.bytes, qsa.wv.ggml_type, n_embd, kv_dim, st.cur, st.qsa_v);

    // De-interleave Q and gate per head, RMSNorm + RoPE Q
    for (0..n_head) |h| {
        const src_q = st.qsa_qfull[h * 2 * head_dim ..][0..head_dim];
        const src_g = st.qsa_qfull[h * 2 * head_dim + head_dim ..][0..head_dim];
        const dst_q = st.qsa_q[h * head_dim ..][0..head_dim];
        const dst_g = st.qsa_gate[h * head_dim ..][0..head_dim];
        rmsNorm(dst_q, src_q, qsa.q_norm, cfg.rms_eps);
        applyRopeNeox(dst_q, st.rope_inv_freq, pos);
        @memcpy(dst_g, src_g);
    }

    // RMSNorm + RoPE K, store K & V in f16 KV cache
    const kv_layer_base = qsa_idx * st.max_ctx * kv_dim;
    const dst_k_cache = st.kv_k[kv_layer_base + pos * kv_dim ..][0..kv_dim];
    const dst_v_cache = st.kv_v[kv_layer_base + pos * kv_dim ..][0..kv_dim];

    for (0..n_head_kv) |kh| {
        const k_slice = st.qsa_k[kh * head_dim ..][0..head_dim];
        rmsNorm(k_slice, k_slice, qsa.k_norm, cfg.rms_eps);
        applyRopeNeox(k_slice, st.rope_inv_freq, pos);
        for (0..head_dim) |d| {
            dst_k_cache[kh * head_dim + d] = @floatCast(k_slice[d]);
            dst_v_cache[kh * head_dim + d] = @floatCast(st.qsa_v[kh * head_dim + d]);
        }
    }

    // 4. GQA Attention over selected positions
    const kq_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    const group_size = n_head / n_head_kv; // 8

    for (0..n_head) |h| {
        const kh = h / group_size;
        const qh = st.qsa_q[h * head_dim ..][0..head_dim];
        const scores = st.qsa_scores[0..n_sel];

        var max_s: f32 = -std.math.inf(f32);
        for (0..n_sel) |si| {
            const p: usize = st.qsa_sel_pos[si];
            const k_row = st.kv_k[kv_layer_base + p * kv_dim + kh * head_dim ..][0..head_dim];
            const sc = dotF32F16(qh, k_row) * kq_scale;
            scores[si] = sc;
            if (sc > max_s) max_s = sc;
        }

        var sum_exp: f32 = 0.0;
        for (scores) |*sc| {
            sc.* = @exp(sc.* - max_s);
            sum_exp += sc.*;
        }
        const inv_sum = 1.0 / sum_exp;

        const out_h = st.qsa_out[h * head_dim ..][0..head_dim];
        @memset(out_h, 0.0);
        for (0..n_sel) |si| {
            const prob = scores[si] * inv_sum;
            const pv: Vec8 = @splat(prob);
            const p: usize = st.qsa_sel_pos[si];
            const v_row = st.kv_v[kv_layer_base + p * kv_dim + kh * head_dim ..][0..head_dim];
            var d: usize = 0;
            while (d + 8 <= head_dim) : (d += 8) {
                const vh: @Vector(8, f16) = v_row[d..][0..8].*;
                const vf: Vec8 = @floatCast(vh);
                out_h[d..][0..8].* = @mulAdd(Vec8, vf, pv, out_h[d..][0..8].*);
            }
        }

        // Apply sigmoid output gate
        const gh = st.qsa_gate[h * head_dim ..][0..head_dim];
        for (0..head_dim) |d| {
            out_h[d] *= sigmoid(gh[d]);
        }
    }

    // 5. Output projection [4096, 2048]
    pool.matVec(qsa.wo.bytes, qsa.wo.ggml_type, n_head * head_dim, n_embd, st.qsa_out, st.block_out);
}

fn runMoe(
    cfg: *const Config,
    moe: *const MoeWeights,
    st: *RunState,
    pool: *quant.ThreadPool,
) void {
    const n_embd = cfg.n_embd;
    const n_exp = cfg.n_expert;
    const k_used = cfg.n_expert_used; // 8
    const n_ff = cfg.n_ff_exp; // 512

    // 1. Router logits + Softmax + Top-8 + Renormalize
    quant.matVec(moe.gate_inp.bytes, moe.gate_inp.ggml_type, n_embd, n_exp, st.cur, st.moe_router);
    softmaxInPlace(st.moe_router);

    var top_idx: [16]usize = @splat(0);
    var top_w: [16]f32 = @splat(-1.0);
    for (st.moe_router, 0..) |prob, e| {
        if (prob > top_w[k_used - 1]) {
            var pos = k_used - 1;
            while (pos > 0 and prob > top_w[pos - 1]) : (pos -= 1) {
                top_w[pos] = top_w[pos - 1];
                top_idx[pos] = top_idx[pos - 1];
            }
            top_w[pos] = prob;
            top_idx[pos] = e;
        }
    }
    var w_sum: f32 = 0.0;
    for (0..k_used) |i| w_sum += top_w[i];
    const inv_w = 1.0 / w_sum;
    for (0..k_used) |i| top_w[i] *= inv_w;

    // 2. Accumulate 8 active routed experts
    @memset(st.block_out, 0.0);
    for (0..k_used) |i| {
        const e = top_idx[i];
        const ew = top_w[i];
        pool.matVec(moe.gate_exps.expertBytes(e), moe.gate_exps.ggml_type, n_embd, n_ff, st.cur, st.moe_gate);
        pool.matVec(moe.up_exps.expertBytes(e), moe.up_exps.ggml_type, n_embd, n_ff, st.cur, st.moe_up);
        for (0..n_ff) |j| {
            st.moe_gate[j] = silu(st.moe_gate[j]) * st.moe_up[j];
        }
        pool.matVec(moe.down_exps.expertBytes(e), moe.down_exps.ggml_type, n_ff, n_embd, st.moe_gate, st.moe_down);

        const wv: Vec8 = @splat(ew);
        var d: usize = 0;
        while (d + 8 <= n_embd) : (d += 8) {
            st.block_out[d..][0..8].* = @mulAdd(Vec8, st.moe_down[d..][0..8].*, wv, st.block_out[d..][0..8].*);
        }
    }

    // 3. Gated shared expert
    const sh_ff = cfg.n_ff_shexp;
    pool.matVec(moe.gate_shexp.bytes, moe.gate_shexp.ggml_type, n_embd, sh_ff, st.cur, st.moe_sh_gate);
    pool.matVec(moe.up_shexp.bytes, moe.up_shexp.ggml_type, n_embd, sh_ff, st.cur, st.moe_sh_up);
    for (0..sh_ff) |j| {
        st.moe_sh_gate[j] = silu(st.moe_sh_gate[j]) * st.moe_sh_up[j];
    }
    pool.matVec(moe.down_shexp.bytes, moe.down_shexp.ggml_type, sh_ff, n_embd, st.moe_sh_gate, st.moe_sh_down);

    const sh_gate = sigmoid(dotF32Slice(moe.gate_inp_shexp, st.cur));
    const sv: Vec8 = @splat(sh_gate);
    var d: usize = 0;
    while (d + 8 <= n_embd) : (d += 8) {
        st.block_out[d..][0..8].* = @mulAdd(Vec8, st.moe_sh_down[d..][0..8].*, sv, st.block_out[d..][0..8].*);
    }
}

// ---------- Unit Tests ----------

test "math primitives: rmsNorm, l2Norm, ropeNeox, pleHash" {
    // RMSNorm
    const x = [_]f32{ 3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    const w = [_]f32{ 1.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
    var out: [8]f32 = undefined;
    rmsNorm(&out, &x, &w, 0.0);
    // rms = sqrt(25 / 8) = 5 / sqrt(8)
    const rms = @sqrt(25.0 / 8.0);
    try std.testing.expectApproxEqAbs(3.0 / rms, out[0], 1e-5);
    try std.testing.expectApproxEqAbs(4.0 / rms * 2.0, out[1], 1e-5);

    // L2Norm
    var lx = [_]f32{ 3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    l2NormInPlace(&lx, 0.0);
    try std.testing.expectApproxEqAbs(@as(f32, 0.6), lx[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8), lx[1], 1e-6);

    // NEOX RoPE preserves norm
    var rv = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const inv_f = [_]f32{ 1.0, 0.1 };
    const norm_before = dotF32Slice(&rv, &rv);
    applyRopeNeox(&rv, &inv_f, 7);
    const norm_after = dotF32Slice(&rv, &rv);
    try std.testing.expectApproxEqAbs(norm_before, norm_after, 1e-5);

    // PLE hash EOS cutoff behavior
    var cfg: Config = undefined;
    cfg.ple_ngram_size = 3;
    cfg.ple_heads_per_ngram = 2;
    cfg.ple_n_heads = 4;
    cfg.ple_eos_token_id = 999;
    cfg.ple_layer_multipliers = .{ 3, 5, 7, 0 };
    cfg.ple_head_offsets = @splat(0);
    cfg.ple_head_offsets[0..4].* = .{ 0, 100, 200, 300 };
    cfg.ple_head_vocab_sizes = @splat(1);
    cfg.ple_head_vocab_sizes[0..4].* = .{ 97, 89, 83, 79 };

    const hist = [_]u32{ 10, 999, 20 };
    var rows: [4]u64 = undefined;
    computePleRows(&cfg, &hist, 2, &rows);
    // At pos 2: ctx = [20, 999, 999] because hist[1] == eos cuts hist[0]
    const m2 = (20 *% @as(u64, 3)) ^ (999 *% @as(u64, 5));
    const m3 = m2 ^ (999 *% @as(u64, 7));
    try std.testing.expectEqual(m2 % 97 + 0, rows[0]);
    try std.testing.expectEqual(m2 % 89 + 100, rows[1]);
    try std.testing.expectEqual(m3 % 83 + 200, rows[2]);
    try std.testing.expectEqual(m3 % 79 + 300, rows[3]);
}

test "synthetic 4-layer mini Qwen4 end-to-end forward pass (GDN + PLE + QSA sparse + MoE)" {
    const gpa = std.testing.allocator;
    var arena_impl = std.heap.ArenaAllocator.init(gpa);
    defer arena_impl.deinit();
    const aa = arena_impl.allocator();

    var prng = std.Random.DefaultPrng.init(0x900d_f00d);
    const rng = prng.random();

    const makeF32 = struct {
        fn f(a: Allocator, r: std.Random, n: usize, scale: f32) ![]f32 {
            const s = try a.alloc(f32, n);
            for (s) |*v| v.* = (r.float(f32) - 0.5) * 2.0 * scale;
            return s;
        }
        fn wv(a: Allocator, r: std.Random, cols: usize, rows: usize, slices: usize, scale: f32) !WeightView {
            const s = try f(a, r, cols * rows * slices, scale);
            return .{
                .bytes = std.mem.sliceAsBytes(s),
                .ggml_type = .f32,
                .cols = cols,
                .rows = rows,
                .slices = slices,
            };
        }
    };

    var cfg: Config = .{
        .n_vocab = 64,
        .n_layer = 4, // layers 0,1,2 = GDN (layer 1 has PLE), layer 3 = QSA
        .n_embd = 32,
        .n_head = 4,
        .n_head_kv = 2,
        .head_dim = 16,
        .rope_dim = 8,
        .rope_freq_base = 10000.0,
        .rms_eps = 1e-6,
        .hc_mult = 4,
        .hc_low_rank = 16,
        .ssm_conv_kernel = 4,
        .ssm_state_size = 8,
        .ssm_n_k_heads = 2,
        .ssm_n_v_heads = 4,
        .ssm_inner_size = 32,
        .idx_n_head = 2,
        .idx_head_dim = 16,
        .idx_top_k = 8, // 2 blocks of 4 -> triggers sparse top-k selection by step 10!
        .idx_kpool = 4,
        .n_expert = 4,
        .n_expert_used = 2,
        .n_ff_exp = 16,
        .n_ff_shexp = 16,
        .ple_layer = 1,
        .ple_ngram_size = 3,
        .ple_heads_per_ngram = 2,
        .ple_n_heads = 4,
        .ple_head_dim = 8,
        .ple_conv_kernel = 4,
        .ple_eos_token_id = 63,
        .ple_layer_multipliers = .{ 3, 5, 7, 0 },
        .ple_head_offsets = @splat(0),
        .ple_head_vocab_sizes = @splat(16),
        .is_recr = @splat(false),
        .qsa_idx_of_layer = @splat(-1),
        .recr_idx_of_layer = @splat(-1),
        .n_recr_layers = 3,
        .n_qsa_layers = 1,
    };
    cfg.ple_head_offsets[0..4].* = .{ 0, 16, 32, 48 };
    cfg.is_recr[0] = true;
    cfg.is_recr[1] = true;
    cfg.is_recr[2] = true;
    cfg.recr_idx_of_layer[0] = 0;
    cfg.recr_idx_of_layer[1] = 1;
    cfg.recr_idx_of_layer[2] = 2;
    cfg.qsa_idx_of_layer[3] = 0;

    const hc_dim = cfg.hc_mult * cfg.n_embd; // 128
    const key_dim = cfg.ssm_state_size * cfg.ssm_n_k_heads; // 16
    const val_dim = cfg.ssm_state_size * cfg.ssm_n_v_heads; // 32
    const conv_dim = key_dim * 2 + val_dim; // 64

    const layers = try gpa.alloc(LayerWeights, cfg.n_layer);
    for (0..cfg.n_layer) |il| {
        layers[il] = .{
            .hc_attn = .{
                .norm = try makeF32.f(aa, rng, hc_dim, 0.5),
                .down_inject = try makeF32.wv(aa, rng, hc_dim, cfg.hc_low_rank + cfg.hc_mult, 1, 0.1),
                .up = try makeF32.wv(aa, rng, cfg.hc_low_rank, hc_dim, 1, 0.1),
            },
            .hc_ffn = .{
                .norm = try makeF32.f(aa, rng, hc_dim, 0.5),
                .down_inject = try makeF32.wv(aa, rng, hc_dim, cfg.hc_low_rank + cfg.hc_mult, 1, 0.1),
                .up = try makeF32.wv(aa, rng, cfg.hc_low_rank, hc_dim, 1, 0.1),
            },
            .ple = if (il == 1) .{
                .key = try makeF32.wv(aa, rng, cfg.n_embd, hc_dim, 1, 0.1),
                .value = try makeF32.wv(aa, rng, cfg.n_embd, cfg.n_embd, 1, 0.1),
                .norm_key = try makeF32.f(aa, rng, hc_dim, 0.5),
                .norm_query = try makeF32.f(aa, rng, hc_dim, 0.5),
                .norm_conv = try makeF32.f(aa, rng, hc_dim, 0.5),
                .conv1d = try makeF32.f(aa, rng, cfg.ple_conv_kernel * hc_dim, 0.1),
            } else null,
            .gdn = if (cfg.is_recr[il]) .{
                .qkv_gate = try makeF32.wv(aa, rng, cfg.n_embd, conv_dim + val_dim, 1, 0.1),
                .beta_alpha = try makeF32.wv(aa, rng, cfg.n_embd, 2 * cfg.ssm_n_v_heads, 1, 0.1),
                .conv1d = try makeF32.f(aa, rng, cfg.ssm_conv_kernel * conv_dim, 0.1),
                .dt_bias = try makeF32.f(aa, rng, cfg.ssm_n_v_heads, 0.1),
                .ssm_a = try makeF32.f(aa, rng, cfg.ssm_n_v_heads, -0.2),
                .ssm_norm = try makeF32.f(aa, rng, cfg.ssm_state_size, 0.5),
                .ssm_out = try makeF32.wv(aa, rng, val_dim, cfg.n_embd, 1, 0.1),
            } else null,
            .qsa = if (!cfg.is_recr[il]) .{
                .wq = try makeF32.wv(aa, rng, cfg.n_embd, 2 * cfg.n_head * cfg.head_dim, 1, 0.1),
                .wk = try makeF32.wv(aa, rng, cfg.n_embd, cfg.n_head_kv * cfg.head_dim, 1, 0.1),
                .wv = try makeF32.wv(aa, rng, cfg.n_embd, cfg.n_head_kv * cfg.head_dim, 1, 0.1),
                .wo = try makeF32.wv(aa, rng, cfg.n_head * cfg.head_dim, cfg.n_embd, 1, 0.1),
                .q_norm = try makeF32.f(aa, rng, cfg.head_dim, 0.5),
                .k_norm = try makeF32.f(aa, rng, cfg.head_dim, 0.5),
                .idx_q_proj = try makeF32.wv(aa, rng, cfg.n_embd, cfg.idx_n_head * cfg.idx_head_dim, 1, 0.1),
                .idx_k_proj = try makeF32.wv(aa, rng, cfg.n_embd, cfg.idx_head_dim, 1, 0.1),
                .idx_q_norm = try makeF32.f(aa, rng, cfg.idx_head_dim, 0.5),
                .idx_k_norm = try makeF32.f(aa, rng, cfg.idx_head_dim, 0.5),
            } else null,
            .moe = .{
                .gate_inp = try makeF32.wv(aa, rng, cfg.n_embd, cfg.n_expert, 1, 0.1),
                .gate_exps = try makeF32.wv(aa, rng, cfg.n_embd, cfg.n_ff_exp, cfg.n_expert, 0.1),
                .up_exps = try makeF32.wv(aa, rng, cfg.n_embd, cfg.n_ff_exp, cfg.n_expert, 0.1),
                .down_exps = try makeF32.wv(aa, rng, cfg.n_ff_exp, cfg.n_embd, cfg.n_expert, 0.1),
                .gate_inp_shexp = try makeF32.f(aa, rng, cfg.n_embd, 0.1),
                .gate_shexp = try makeF32.wv(aa, rng, cfg.n_embd, cfg.n_ff_shexp, 1, 0.1),
                .up_shexp = try makeF32.wv(aa, rng, cfg.n_embd, cfg.n_ff_shexp, 1, 0.1),
                .down_shexp = try makeF32.wv(aa, rng, cfg.n_ff_shexp, cfg.n_embd, 1, 0.1),
            },
        };
    }

    var weights: Weights = .{
        .allocator = gpa,
        .tok_embd = try makeF32.wv(aa, rng, cfg.n_embd, cfg.n_vocab, 1, 0.2),
        .ple_tok_embd = try makeF32.wv(aa, rng, cfg.ple_head_dim, 64, 1, 0.2),
        .ple_tok_embd_scale = 1.0,
        .hc_head_norm = try makeF32.f(aa, rng, hc_dim, 0.5),
        .hc_head_down = try makeF32.wv(aa, rng, hc_dim, cfg.hc_low_rank, 1, 0.1),
        .hc_head_up = try makeF32.wv(aa, rng, cfg.hc_low_rank, hc_dim, 1, 0.1),
        .output = try makeF32.wv(aa, rng, cfg.n_embd, cfg.n_vocab, 1, 0.1),
        .layers = layers,
        .f32_arena = std.heap.ArenaAllocator.init(gpa),
    };
    defer weights.deinit();

    var state = try RunState.init(gpa, cfg, 32);
    defer state.deinit();

    const pool = try quant.ThreadPool.init(gpa, 2);
    defer pool.deinit();

    // Run 12 tokens so QSA passes 2 complete blocks (8 tokens) and enters sparse top-k selection!
    const tokens = [_]u32{ 1, 5, 12, 63, 7, 8, 9, 10, 11, 12, 13, 14 };
    for (tokens) |t| {
        const logits = try forwardToken(&weights, &state, pool, t, true);
        try std.testing.expectEqual(@as(usize, 64), logits.len);
        for (logits) |v| {
            try std.testing.expect(std.math.isFinite(v));
        }
    }
    try std.testing.expectEqual(@as(usize, 12), state.pos);
}
