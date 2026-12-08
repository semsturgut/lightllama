//! Native Qwen4 / Qwen3-VL Vision Encoder on Apple Silicon Metal GPU.
//! - Zero external dependencies: uses macOS ImageIO/CoreGraphics/AppKit via `metal_bridge.m`
//!   for PNG/JPEG/WebP/GIF/HEIC decoding and NSPasteboard clipboard image capture.
//! - Zero-copy mmap loading of `mmproj-F16.gguf` (~858 MiB, 27-layer FP16 ViT + 2D RoPE + 2x2 Merger).
//! - On-demand execution + automatic `madvise(MADV_DONTNEED)` release on <=18 GiB Macs so pure-text
//!   chats pay 0 MiB resident RAM overhead!

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const gguf = @import("gguf.zig");
const metal = @import("metal.zig");

const c = struct {
    pub const MtlCtx = opaque {};
    pub const MtlBuf = opaque {};
    pub const MtlPipe = opaque {};
    pub const MtlEnc = opaque {};

    pub extern fn mtl_recommended_working_set(ctx: *MtlCtx) u64;
    pub extern fn mtl_buf_alloc_shared(ctx: *MtlCtx, len: usize) ?*MtlBuf;
    pub extern fn mtl_buf_alloc_private(ctx: *MtlCtx, len: usize) ?*MtlBuf;
    pub extern fn mtl_buf_wrap_nocopy(ctx: *MtlCtx, page_aligned_ptr: *anyopaque, page_aligned_len: usize) ?*MtlBuf;
    pub extern fn mtl_buf_contents(buf: *MtlBuf) *anyopaque;
    pub extern fn mtl_buf_free(buf: *MtlBuf) void;

    pub extern fn mtl_pipe_create(ctx: *MtlCtx, fn_name: [*:0]const u8) ?*MtlPipe;
    pub extern fn mtl_pipe_free(pipe: *MtlPipe) void;

    pub extern fn mtl_enc_begin(ctx: *MtlCtx) *MtlEnc;
    pub extern fn mtl_enc_run(
        enc: *MtlEnc,
        pipe: *MtlPipe,
        bufs: [*]const *MtlBuf,
        offsets: [*]const u64,
        n_bufs: u32,
        bytes_data: ?*const anyopaque,
        bytes_len: usize,
        gx: u32,
        gy: u32,
        gz: u32,
        tx: u32,
        ty: u32,
        tz: u32,
    ) void;
    pub extern fn mtl_enc_commit_and_wait(enc: *MtlEnc) f64;

    pub extern fn mtl_image_decode_file(path: [*:0]const u8, align_px: u32, max_pixels: u32, out_w: *u32, out_h: *u32) ?[*]u8;
    pub extern fn mtl_image_decode_bytes(data: [*]const u8, len: usize, align_px: u32, max_pixels: u32, out_w: *u32, out_h: *u32) ?[*]u8;
    pub extern fn mtl_image_decode_clipboard(align_px: u32, max_pixels: u32, out_w: *u32, out_h: *u32) ?[*]u8;
    pub extern fn mtl_image_free(rgb: [*]u8) void;
};

extern "c" fn madvise(addr: *anyopaque, len: usize, advice: c_int) c_int;
const MADV_DONTNEED_MACOS: c_int = 4;

const VitPatchParams = extern struct {
    img_w: u32,
    img_h: u32,
    grid_w: u32,
    grid_h: u32,
    d_model: u32,
    pos_side: u32,
};

const VitLnParams = extern struct {
    N: u32,
    D: u32,
    eps: f32,
};

const VitGemmParams = extern struct {
    M: u32,
    N: u32,
    K: u32,
    mode: u32, // 0: out_f32 = Y+b; 1: out_f16 = GELU_tanh(Y+b); 2: out_f32 += Y+b
};

const VitRopeParams = extern struct {
    N: u32,
    grid_w: u32,
    n_head: u32,
    head_dim: u32,
};

pub const VisionEmbedding = struct {
    /// Flattened FP32 embeddings `[n_tokens * proj_dim]` (proj_dim = 2048 for Qwen4-35B-A3B).
    data: []f32,
    n_tokens: usize,
    proj_dim: usize,
    grid_h: u32,
    grid_w: u32,
    img_w: u32,
    img_h: u32,
    encode_ms: f64,

    pub fn deinit(self: *VisionEmbedding, allocator: Allocator) void {
        allocator.free(self.data);
        self.* = undefined;
    }
};

const VitLayerOffs = struct {
    ln1_w: u64,
    ln1_b: u64,
    qkv_w: u64,
    qkv_b: u64,
    out_w: u64,
    out_b: u64,
    ln2_w: u64,
    ln2_b: u64,
    ffn_up_w: u64,
    ffn_up_b: u64,
    ffn_down_w: u64,
    ffn_down_b: u64,
};

pub const VisionEncoder = struct {
    allocator: Allocator,
    io: Io,
    ctx: *c.MtlCtx,
    model: gguf.GgufModel,
    w_buf: *c.MtlBuf,
    is_nocopy: bool,
    low_ram_mode: bool,

    // Architecture metadata read from mmproj GGUF
    n_layers: usize,
    d_model: u32,
    d_ff: u32,
    n_head: u32,
    head_dim: u32,
    patch_size: u32,
    spatial_merge: u32,
    proj_dim: u32,
    pos_side: u32,
    ln_eps: f32,

    // Tensor byte offsets inside `w_buf`
    off_patch_w0: u64,
    off_patch_w1: u64,
    off_patch_b: u64,
    off_pos_emb: u64,
    off_post_ln_w: u64,
    off_post_ln_b: u64,
    off_mm0_w: u64,
    off_mm0_b: u64,
    off_mm2_w: u64,
    off_mm2_b: u64,
    layers: []VitLayerOffs,

    // Compiled Metal compute pipelines
    p_patch_pos: *c.MtlPipe,
    p_ln_f16: *c.MtlPipe,
    p_gemm_f16: *c.MtlPipe,
    p_qkv_rope: *c.MtlPipe,
    p_attn_full: *c.MtlPipe,

    pub fn init(allocator: Allocator, io: Io, eng: *metal.MetalEngine, mmproj_path: []const u8) !VisionEncoder {
        var model = gguf.GgufModel.init(allocator);
        errdefer model.deinit(io);
        try model.addFile(io, mmproj_path);
        if (model.shards.items.len == 0) return error.InvalidMmproj;

        const shard = &model.shards.items[0];
        const data_base = shard.data_offset;
        const n_layers: usize = @intCast((model.getMeta("clip.vision.block_count") orelse return error.MissingMeta).asU64() orelse 27);
        const d_model: u32 = @intCast((model.getMeta("clip.vision.embedding_length") orelse return error.MissingMeta).asU64() orelse 1152);
        const d_ff: u32 = @intCast((model.getMeta("clip.vision.feed_forward_length") orelse return error.MissingMeta).asU64() orelse 4304);
        const n_head: u32 = @intCast((model.getMeta("clip.vision.attention.head_count") orelse return error.MissingMeta).asU64() orelse 16);
        const patch_size: u32 = @intCast((model.getMeta("clip.vision.patch_size") orelse return error.MissingMeta).asU64() orelse 16);
        const spatial_merge: u32 = @intCast(if (model.getMeta("clip.vision.spatial_merge_size")) |mv| (mv.asU64() orelse 2) else 2);
        const proj_dim: u32 = @intCast((model.getMeta("clip.vision.projection_dim") orelse return error.MissingMeta).asU64() orelse 2048);
        const ln_eps: f32 = if (model.getMeta("clip.vision.attention.layer_norm_epsilon")) |mv| (mv.asF32() orelse 1e-6) else 1e-6;

        const pos_info = model.getTensor("v.position_embd.weight") orelse return error.MissingTensor;
        const pos_count: u64 = if (pos_info.n_dims >= 2) pos_info.dims[1] else 2304;
        const pos_side: u32 = @intFromFloat(@round(@sqrt(@as(f64, @floatFromInt(pos_count)))));

        const tensorOff = struct {
            fn get(m: *const gguf.GgufModel, base: u64, name: []const u8) !u64 {
                const ti = m.getTensor(name) orelse return error.MissingTensor;
                return base + ti.rel_offset;
            }
        }.get;

        const layers = try allocator.alloc(VitLayerOffs, n_layers);
        errdefer allocator.free(layers);

        var nb: [96]u8 = undefined;
        for (0..n_layers) |il| {
            layers[il] = .{
                .ln1_w = try tensorOff(&model, data_base, std.fmt.bufPrint(&nb, "v.blk.{d}.ln1.weight", .{il}) catch unreachable),
                .ln1_b = try tensorOff(&model, data_base, std.fmt.bufPrint(&nb, "v.blk.{d}.ln1.bias", .{il}) catch unreachable),
                .qkv_w = try tensorOff(&model, data_base, std.fmt.bufPrint(&nb, "v.blk.{d}.attn_qkv.weight", .{il}) catch unreachable),
                .qkv_b = try tensorOff(&model, data_base, std.fmt.bufPrint(&nb, "v.blk.{d}.attn_qkv.bias", .{il}) catch unreachable),
                .out_w = try tensorOff(&model, data_base, std.fmt.bufPrint(&nb, "v.blk.{d}.attn_out.weight", .{il}) catch unreachable),
                .out_b = try tensorOff(&model, data_base, std.fmt.bufPrint(&nb, "v.blk.{d}.attn_out.bias", .{il}) catch unreachable),
                .ln2_w = try tensorOff(&model, data_base, std.fmt.bufPrint(&nb, "v.blk.{d}.ln2.weight", .{il}) catch unreachable),
                .ln2_b = try tensorOff(&model, data_base, std.fmt.bufPrint(&nb, "v.blk.{d}.ln2.bias", .{il}) catch unreachable),
                .ffn_up_w = try tensorOff(&model, data_base, std.fmt.bufPrint(&nb, "v.blk.{d}.ffn_up.weight", .{il}) catch unreachable),
                .ffn_up_b = try tensorOff(&model, data_base, std.fmt.bufPrint(&nb, "v.blk.{d}.ffn_up.bias", .{il}) catch unreachable),
                .ffn_down_w = try tensorOff(&model, data_base, std.fmt.bufPrint(&nb, "v.blk.{d}.ffn_down.weight", .{il}) catch unreachable),
                .ffn_down_b = try tensorOff(&model, data_base, std.fmt.bufPrint(&nb, "v.blk.{d}.ffn_down.bias", .{il}) catch unreachable),
            };
        }

        const ctx: *c.MtlCtx = @ptrCast(eng.ctx);
        const page_size: usize = 16384;
        const aligned_len = std.mem.alignForward(usize, shard.bytes.len, page_size);
        var is_nocopy = false;
        const w_buf: *c.MtlBuf = blk: {
            if (c.mtl_buf_wrap_nocopy(ctx, @constCast(@ptrCast(shard.bytes.ptr)), aligned_len)) |b| {
                is_nocopy = true;
                break :blk b;
            }
            const b = c.mtl_buf_alloc_shared(ctx, shard.bytes.len) orelse return error.OutOfMemory;
            const dst: [*]u8 = @ptrCast(c.mtl_buf_contents(b));
            @memcpy(dst[0..shard.bytes.len], shard.bytes);
            break :blk b;
        };
        errdefer c.mtl_buf_free(w_buf);

        const p_patch_pos = c.mtl_pipe_create(ctx, "k_vit_patch_pos_embed") orelse return error.MetalPipelineFailed;
        errdefer c.mtl_pipe_free(p_patch_pos);
        const p_ln_f16 = c.mtl_pipe_create(ctx, "k_vit_layernorm_f16") orelse return error.MetalPipelineFailed;
        errdefer c.mtl_pipe_free(p_ln_f16);
        const p_gemm_f16 = c.mtl_pipe_create(ctx, "k_vit_gemm_f16") orelse return error.MetalPipelineFailed;
        errdefer c.mtl_pipe_free(p_gemm_f16);
        const p_qkv_rope = c.mtl_pipe_create(ctx, "k_vit_qkv_rope") orelse return error.MetalPipelineFailed;
        errdefer c.mtl_pipe_free(p_qkv_rope);
        const p_attn_full = c.mtl_pipe_create(ctx, "k_vit_attn_full") orelse return error.MetalPipelineFailed;
        errdefer c.mtl_pipe_free(p_attn_full);

        const ws_bytes = c.mtl_recommended_working_set(ctx);
        const low_ram_mode = ws_bytes < (@as(u64, 16) * 1024 * 1024 * 1024);

        return .{
            .allocator = allocator,
            .io = io,
            .ctx = ctx,
            .model = model,
            .w_buf = w_buf,
            .is_nocopy = is_nocopy,
            .low_ram_mode = low_ram_mode,
            .n_layers = n_layers,
            .d_model = d_model,
            .d_ff = d_ff,
            .n_head = n_head,
            .head_dim = d_model / n_head,
            .patch_size = patch_size,
            .spatial_merge = spatial_merge,
            .proj_dim = proj_dim,
            .pos_side = pos_side,
            .ln_eps = ln_eps,
            .off_patch_w0 = try tensorOff(&model, data_base, "v.patch_embd.weight"),
            .off_patch_w1 = try tensorOff(&model, data_base, "v.patch_embd.weight.1"),
            .off_patch_b = try tensorOff(&model, data_base, "v.patch_embd.bias"),
            .off_pos_emb = data_base + pos_info.rel_offset,
            .off_post_ln_w = try tensorOff(&model, data_base, "v.post_ln.weight"),
            .off_post_ln_b = try tensorOff(&model, data_base, "v.post_ln.bias"),
            .off_mm0_w = try tensorOff(&model, data_base, "mm.0.weight"),
            .off_mm0_b = try tensorOff(&model, data_base, "mm.0.bias"),
            .off_mm2_w = try tensorOff(&model, data_base, "mm.2.weight"),
            .off_mm2_b = try tensorOff(&model, data_base, "mm.2.bias"),
            .layers = layers,
            .p_patch_pos = p_patch_pos,
            .p_ln_f16 = p_ln_f16,
            .p_gemm_f16 = p_gemm_f16,
            .p_qkv_rope = p_qkv_rope,
            .p_attn_full = p_attn_full,
        };
    }

    pub fn deinit(self: *VisionEncoder) void {
        c.mtl_pipe_free(self.p_patch_pos);
        c.mtl_pipe_free(self.p_ln_f16);
        c.mtl_pipe_free(self.p_gemm_f16);
        c.mtl_pipe_free(self.p_qkv_rope);
        c.mtl_pipe_free(self.p_attn_full);
        c.mtl_buf_free(self.w_buf);
        self.allocator.free(self.layers);
        self.model.deinit(self.io);
    }

    /// Release mmproj mmap pages back to OS on <=18 GiB Macs after encoding an image.
    fn releasePagesIfLowRam(self: *VisionEncoder) void {
        if (self.low_ram_mode and self.is_nocopy and self.model.shards.items.len > 0) {
            const mapped = self.model.shards.items[0].bytes;
            _ = madvise(@constCast(@ptrCast(mapped.ptr)), mapped.len, MADV_DONTNEED_MACOS);
        }
    }

    pub fn encodeImageFile(self: *VisionEncoder, path: []const u8, max_pixels: u32) !VisionEmbedding {
        const path_z = try self.allocator.allocSentinel(u8, path.len, 0);
        defer self.allocator.free(path_z);
        @memcpy(path_z, path);
        var w: u32 = 0;
        var h: u32 = 0;
        const align_px = self.patch_size * self.spatial_merge;
        const rgb_ptr = c.mtl_image_decode_file(path_z.ptr, align_px, max_pixels, &w, &h) orelse return error.ImageDecodeFailed;
        defer c.mtl_image_free(rgb_ptr);
        return self.encodeRgb(rgb_ptr[0 .. @as(usize, w) * @as(usize, h) * 3], w, h);
    }

    pub fn encodeImageBytes(self: *VisionEncoder, bytes: []const u8, max_pixels: u32) !VisionEmbedding {
        var w: u32 = 0;
        var h: u32 = 0;
        const align_px = self.patch_size * self.spatial_merge;
        const rgb_ptr = c.mtl_image_decode_bytes(bytes.ptr, bytes.len, align_px, max_pixels, &w, &h) orelse return error.ImageDecodeFailed;
        defer c.mtl_image_free(rgb_ptr);
        return self.encodeRgb(rgb_ptr[0 .. @as(usize, w) * @as(usize, h) * 3], w, h);
    }

    pub fn encodeClipboard(self: *VisionEncoder, max_pixels: u32) !VisionEmbedding {
        var w: u32 = 0;
        var h: u32 = 0;
        const align_px = self.patch_size * self.spatial_merge;
        const rgb_ptr = c.mtl_image_decode_clipboard(align_px, max_pixels, &w, &h) orelse return error.ClipboardNoImage;
        defer c.mtl_image_free(rgb_ptr);
        return self.encodeRgb(rgb_ptr[0 .. @as(usize, w) * @as(usize, h) * 3], w, h);
    }

    /// Run the full 27-layer FP16 ViT + 2D RoPE + 2x2 Spatial Merger on Metal GPU in a single command buffer.
    pub fn encodeRgb(self: *VisionEncoder, rgb: []const u8, img_w: u32, img_h: u32) !VisionEmbedding {
        const grid_w = img_w / self.patch_size;
        const grid_h = img_h / self.patch_size;
        const n_patches: u32 = grid_w * grid_h;
        const merge_sq = self.spatial_merge * self.spatial_merge;
        const n_tokens: u32 = n_patches / merge_sq;
        const d_model = self.d_model;
        const d_ff = self.d_ff;
        const merge_dim: u32 = d_model * merge_sq; // 4608

        // Allocate temporary Metal scratch buffers (freed immediately after GPU finishes!)
        const buf_rgb = c.mtl_buf_alloc_shared(self.ctx, rgb.len) orelse return error.OutOfMemory;
        defer c.mtl_buf_free(buf_rgb);
        @memcpy(@as([*]u8, @ptrCast(c.mtl_buf_contents(buf_rgb)))[0..rgb.len], rgb);

        const buf_x = c.mtl_buf_alloc_private(self.ctx, @as(usize, n_patches) * d_model * 4) orelse return error.OutOfMemory;
        defer c.mtl_buf_free(buf_x);
        const buf_norm_f16 = c.mtl_buf_alloc_private(self.ctx, @as(usize, n_patches) * d_model * 2) orelse return error.OutOfMemory;
        defer c.mtl_buf_free(buf_norm_f16);
        const buf_qkv = c.mtl_buf_alloc_private(self.ctx, @as(usize, n_patches) * d_model * 3 * 4) orelse return error.OutOfMemory;
        defer c.mtl_buf_free(buf_qkv);
        const buf_attn_f16 = c.mtl_buf_alloc_private(self.ctx, @as(usize, n_patches) * d_model * 2) orelse return error.OutOfMemory;
        defer c.mtl_buf_free(buf_attn_f16);
        const buf_ffn_f16 = c.mtl_buf_alloc_private(self.ctx, @max(@as(usize, n_patches) * d_ff, @as(usize, n_tokens) * merge_dim) * 2) orelse return error.OutOfMemory;
        defer c.mtl_buf_free(buf_ffn_f16);
        const out_floats: usize = @as(usize, n_tokens) * self.proj_dim;
        const buf_out = c.mtl_buf_alloc_shared(self.ctx, out_floats * 4) orelse return error.OutOfMemory;
        defer c.mtl_buf_free(buf_out);

        const enc = c.mtl_enc_begin(self.ctx);

        // 1. Patch embedding + bilinear interpolated 48x48 position embedding (2x2 merge block order)
        {
            const pp = VitPatchParams{
                .img_w = img_w,
                .img_h = img_h,
                .grid_w = grid_w,
                .grid_h = grid_h,
                .d_model = d_model,
                .pos_side = self.pos_side,
            };
            var bufs = [_]*c.MtlBuf{ buf_rgb, self.w_buf, self.w_buf, self.w_buf, self.w_buf, buf_x };
            var offs = [_]u64{ 0, self.off_patch_w0, self.off_patch_w1, self.off_patch_b, self.off_pos_emb, 0 };
            c.mtl_enc_run(enc, self.p_patch_pos, &bufs, &offs, 6, &pp, @sizeOf(VitPatchParams), (d_model + 63) / 64, n_patches, 1, 64, 1, 1);
        }

        const ln_p = VitLnParams{ .N = n_patches, .D = d_model, .eps = self.ln_eps };
        const rope_p = VitRopeParams{ .N = n_patches, .grid_w = grid_w, .n_head = self.n_head, .head_dim = self.head_dim };

        // 2. 27 ViT Transformer Layers
        for (self.layers) |L| {
            // 2a. LN1 -> buf_norm_f16
            {
                var bufs = [_]*c.MtlBuf{ buf_x, self.w_buf, self.w_buf, buf_norm_f16 };
                var offs = [_]u64{ 0, L.ln1_w, L.ln1_b, 0 };
                c.mtl_enc_run(enc, self.p_ln_f16, &bufs, &offs, 4, &ln_p, @sizeOf(VitLnParams), n_patches, 1, 1, 256, 1, 1);
            }
            // 2b. QKV = norm_f16 @ qkv_w^T + qkv_b -> buf_qkv (f32)
            {
                const gp = VitGemmParams{ .M = n_patches, .N = d_model * 3, .K = d_model, .mode = 0 };
                var bufs = [_]*c.MtlBuf{ buf_norm_f16, self.w_buf, self.w_buf, buf_qkv, buf_attn_f16 };
                var offs = [_]u64{ 0, L.qkv_w, L.qkv_b, 0, 0 };
                c.mtl_enc_run(enc, self.p_gemm_f16, &bufs, &offs, 5, &gp, @sizeOf(VitGemmParams), (gp.N + 31) / 32, (gp.M + 31) / 32, 1, 128, 1, 1);
            }
            // 2c. 2D Vision RoPE in-place on Q, K
            {
                var bufs = [_]*c.MtlBuf{buf_qkv};
                var offs = [_]u64{0};
                c.mtl_enc_run(enc, self.p_qkv_rope, &bufs, &offs, 1, &rope_p, @sizeOf(VitRopeParams), self.n_head, n_patches, 1, self.head_dim / 2, 1, 1);
            }
            // 2d. Tiled Full Bidirectional Attention (4 queries/TG, 16-key shmem tiles) -> buf_attn_f16
            {
                var bufs = [_]*c.MtlBuf{ buf_qkv, buf_attn_f16 };
                var offs = [_]u64{ 0, 0 };
                c.mtl_enc_run(enc, self.p_attn_full, &bufs, &offs, 2, &rope_p, @sizeOf(VitRopeParams), self.n_head, (n_patches + 3) / 4, 1, 128, 1, 1);
            }
            // 2e. Residual add: buf_x += attn_f16 @ out_w^T + out_b
            {
                const gp = VitGemmParams{ .M = n_patches, .N = d_model, .K = d_model, .mode = 2 };
                var bufs = [_]*c.MtlBuf{ buf_attn_f16, self.w_buf, self.w_buf, buf_x, buf_norm_f16 };
                var offs = [_]u64{ 0, L.out_w, L.out_b, 0, 0 };
                c.mtl_enc_run(enc, self.p_gemm_f16, &bufs, &offs, 5, &gp, @sizeOf(VitGemmParams), (gp.N + 31) / 32, (gp.M + 31) / 32, 1, 128, 1, 1);
            }
            // 2f. LN2 -> buf_norm_f16
            {
                var bufs = [_]*c.MtlBuf{ buf_x, self.w_buf, self.w_buf, buf_norm_f16 };
                var offs = [_]u64{ 0, L.ln2_w, L.ln2_b, 0 };
                c.mtl_enc_run(enc, self.p_ln_f16, &bufs, &offs, 4, &ln_p, @sizeOf(VitLnParams), n_patches, 1, 1, 256, 1, 1);
            }
            // 2g. FFN Up + GELU_tanh -> buf_ffn_f16
            {
                const gp = VitGemmParams{ .M = n_patches, .N = d_ff, .K = d_model, .mode = 1 };
                var bufs = [_]*c.MtlBuf{ buf_norm_f16, self.w_buf, self.w_buf, buf_x, buf_ffn_f16 };
                var offs = [_]u64{ 0, L.ffn_up_w, L.ffn_up_b, 0, 0 };
                c.mtl_enc_run(enc, self.p_gemm_f16, &bufs, &offs, 5, &gp, @sizeOf(VitGemmParams), (gp.N + 31) / 32, (gp.M + 31) / 32, 1, 128, 1, 1);
            }
            // 2h. Residual add: buf_x += ffn_f16 @ ffn_down_w^T + ffn_down_b
            {
                const gp = VitGemmParams{ .M = n_patches, .N = d_model, .K = d_ff, .mode = 2 };
                var bufs = [_]*c.MtlBuf{ buf_ffn_f16, self.w_buf, self.w_buf, buf_x, buf_norm_f16 };
                var offs = [_]u64{ 0, L.ffn_down_w, L.ffn_down_b, 0, 0 };
                c.mtl_enc_run(enc, self.p_gemm_f16, &bufs, &offs, 5, &gp, @sizeOf(VitGemmParams), (gp.N + 31) / 32, (gp.M + 31) / 32, 1, 128, 1, 1);
            }
        }

        // 3. Post-LayerNorm -> buf_norm_f16 ([N_patches][1152] == [N_tokens][4608] directly due to 2x2 block order!)
        {
            var bufs = [_]*c.MtlBuf{ buf_x, self.w_buf, self.w_buf, buf_norm_f16 };
            var offs = [_]u64{ 0, self.off_post_ln_w, self.off_post_ln_b, 0 };
            c.mtl_enc_run(enc, self.p_ln_f16, &bufs, &offs, 4, &ln_p, @sizeOf(VitLnParams), n_patches, 1, 1, 256, 1, 1);
        }
        // 4. Spatial Merger MLP: mm.0 (4608 -> 4608 + GELU) -> buf_ffn_f16
        {
            const gp = VitGemmParams{ .M = n_tokens, .N = merge_dim, .K = merge_dim, .mode = 1 };
            var bufs = [_]*c.MtlBuf{ buf_norm_f16, self.w_buf, self.w_buf, buf_out, buf_ffn_f16 };
            var offs = [_]u64{ 0, self.off_mm0_w, self.off_mm0_b, 0, 0 };
            c.mtl_enc_run(enc, self.p_gemm_f16, &bufs, &offs, 5, &gp, @sizeOf(VitGemmParams), (gp.N + 31) / 32, (gp.M + 31) / 32, 1, 128, 1, 1);
        }
        // 5. Spatial Merger MLP: mm.2 (4608 -> 2048 FP32) -> buf_out
        {
            const gp = VitGemmParams{ .M = n_tokens, .N = self.proj_dim, .K = merge_dim, .mode = 0 };
            var bufs = [_]*c.MtlBuf{ buf_ffn_f16, self.w_buf, self.w_buf, buf_out, buf_norm_f16 };
            var offs = [_]u64{ 0, self.off_mm2_w, self.off_mm2_b, 0, 0 };
            c.mtl_enc_run(enc, self.p_gemm_f16, &bufs, &offs, 5, &gp, @sizeOf(VitGemmParams), (gp.N + 31) / 32, (gp.M + 31) / 32, 1, 128, 1, 1);
        }

        const gpu_sec = c.mtl_enc_commit_and_wait(enc);
        self.releasePagesIfLowRam();

        const out_data = try self.allocator.alloc(f32, out_floats);
        const src_ptr: [*]const f32 = @ptrCast(@alignCast(c.mtl_buf_contents(buf_out)));
        @memcpy(out_data, src_ptr[0..out_floats]);

        return .{
            .data = out_data,
            .n_tokens = n_tokens,
            .proj_dim = self.proj_dim,
            .grid_h = grid_h / self.spatial_merge,
            .grid_w = grid_w / self.spatial_merge,
            .img_w = img_w,
            .img_h = img_h,
            .encode_ms = gpu_sec * 1000.0,
        };
    }
};

/// Discover `mmproj-F16.gguf` (or `mmproj-BF16.gguf`) in `./models/`, `$AIRMIND_HOME/models/`, or `~/.airmind/models/`.
pub fn discoverMmprojPath(allocator: Allocator, io: Io) ?[]u8 {
    const subpaths = [_][]const u8{
        "mmproj-F16.gguf",
        "Qwen4-35B-A3B-UD-IQ4_XS/mmproj-F16.gguf",
        "Qwen4-35B-A3B-UD-IQ2_XXS/mmproj-F16.gguf",
        "mmproj-BF16.gguf",
    };
    for (subpaths) |sub| {
        const local = std.fmt.allocPrint(allocator, "models/{s}", .{sub}) catch continue;
        if (Io.Dir.cwd().access(io, local, .{})) |_| return local else |_| allocator.free(local);
    }
    const global_root: ?[]u8 = blk: {
        if (std.c.getenv("AIRMIND_HOME")) |ah| {
            const s = std.mem.trimEnd(u8, std.mem.sliceTo(ah, 0), "/");
            if (s.len > 0) break :blk std.fmt.allocPrint(allocator, "{s}/models", .{s}) catch null;
        }
        if (std.c.getenv("HOME")) |home| {
            const s = std.mem.trimEnd(u8, std.mem.sliceTo(home, 0), "/");
            if (s.len > 0) break :blk std.fmt.allocPrint(allocator, "{s}/.airmind/models", .{s}) catch null;
        }
        break :blk null;
    };
    if (global_root) |gr| {
        defer allocator.free(gr);
        for (subpaths) |sub| {
            const full = std.fmt.allocPrint(allocator, "{s}/{s}", .{ gr, sub }) catch continue;
            if (Io.Dir.cwd().access(io, full, .{})) |_| return full else |_| allocator.free(full);
        }
    }
    return null;
}

/// Check if a file path has a supported image extension (case-insensitive).
pub fn hasImageExtension(path: []const u8) bool {
    const exts = [_][]const u8{ ".png", ".jpg", ".jpeg", ".webp", ".gif", ".heic", ".tiff", ".tif", ".bmp" };
    for (exts) |ext| {
        if (path.len >= ext.len and std.ascii.eqlIgnoreCase(path[path.len - ext.len ..], ext)) return true;
    }
    return false;
}

/// Unescape shell-escaped dragged file path (e.g. `/Users/me/Screen\ Shot\ 1.png`, `'path'`, or `file:///path%201.png`)
/// and split off any trailing prompt text after the path.
pub fn extractLeadingImagePath(allocator: Allocator, input: []const u8) !?struct { path: []u8, rest: []const u8 } {
    const s = std.mem.trim(u8, input, " \t\r\n");
    if (s.len < 5) return null;

    var raw_path: std.ArrayList(u8) = .empty;
    errdefer raw_path.deinit(allocator);

    var i: usize = 0;
    if (s[0] == '\'' or s[0] == '"') {
        const q = s[0];
        i = 1;
        while (i < s.len and s[i] != q) : (i += 1) {
            try raw_path.append(allocator, s[i]);
        }
        if (i < s.len and s[i] == q) i += 1;
    } else {
        while (i < s.len) : (i += 1) {
            if (s[i] == '\\' and i + 1 < s.len) {
                i += 1;
                try raw_path.append(allocator, s[i]);
            } else if (s[i] == ' ' or s[i] == '\t' or s[i] == '\n') {
                break;
            } else {
                try raw_path.append(allocator, s[i]);
            }
        }
    }

    // Handle macOS `file:///...` URI pastes (e.g. Cmd+C in Finder -> Cmd+V) with %XX URL-decoding
    if (std.mem.startsWith(u8, raw_path.items, "file://")) {
        const uri = raw_path.items["file://".len..];
        var decoded: std.ArrayList(u8) = .empty;
        errdefer decoded.deinit(allocator);
        var ui: usize = 0;
        while (ui < uri.len) : (ui += 1) {
            if (uri[ui] == '%' and ui + 2 < uri.len) {
                if (std.fmt.parseInt(u8, uri[ui + 1 .. ui + 3], 16)) |byte| {
                    try decoded.append(allocator, byte);
                    ui += 2;
                    continue;
                } else |_| {}
            }
            try decoded.append(allocator, uri[ui]);
        }
        raw_path.deinit(allocator);
        raw_path = decoded;
    }

    if (!hasImageExtension(raw_path.items)) {
        raw_path.deinit(allocator);
        return null;
    }
    const rest = std.mem.trim(u8, s[i..], " \t\r\n");
    return .{ .path = try raw_path.toOwnedSlice(allocator), .rest = rest };
}

test "vision image path extraction handles dragged escaped paths, quoted paths, and file URIs" {
    const a = std.testing.allocator;
    const r1 = (try extractLeadingImagePath(a, "/tmp/Screen\\ Shot\\ 1.png 这是什么图")).?;
    defer a.free(r1.path);
    try std.testing.expectEqualStrings("/tmp/Screen Shot 1.png", r1.path);
    try std.testing.expectEqualStrings("这是什么图", r1.rest);

    const r2 = (try extractLeadingImagePath(a, "'/tmp/my photo.jpg' describe this")).?;
    defer a.free(r2.path);
    try std.testing.expectEqualStrings("/tmp/my photo.jpg", r2.path);
    try std.testing.expectEqualStrings("describe this", r2.rest);

    const r3 = (try extractLeadingImagePath(a, "file:///tmp/my%20shot.png check")).?;
    defer a.free(r3.path);
    try std.testing.expectEqualStrings("/tmp/my shot.png", r3.path);
    try std.testing.expectEqualStrings("check", r3.rest);

    try std.testing.expect((try extractLeadingImagePath(a, "hello world.txt")) == null);
}
