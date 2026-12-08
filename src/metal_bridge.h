#ifndef AIRMIND_METAL_BRIDGE_H
#define AIRMIND_METAL_BRIDGE_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MtlCtx MtlCtx;
typedef struct MtlBuf MtlBuf;
typedef struct MtlPipe MtlPipe;
typedef struct MtlEnc MtlEnc;

MtlCtx *mtl_init(const char *msl_source, size_t msl_len);
void mtl_deinit(MtlCtx *ctx);

const char *mtl_device_name(MtlCtx *ctx);
uint64_t mtl_max_buffer_length(MtlCtx *ctx);
uint64_t mtl_recommended_working_set(MtlCtx *ctx);

// Buffer management
MtlBuf *mtl_buf_alloc_shared(MtlCtx *ctx, size_t len);
MtlBuf *mtl_buf_alloc_private(MtlCtx *ctx, size_t len);
MtlBuf *mtl_buf_wrap_nocopy(MtlCtx *ctx, void *page_aligned_ptr, size_t page_aligned_len);
void *mtl_buf_contents(MtlBuf *buf);
void mtl_buf_free(MtlBuf *buf);

// Pipeline management
MtlPipe *mtl_pipe_create(MtlCtx *ctx, const char *fn_name);
MtlPipe *mtl_pipe_create_spec(MtlCtx *ctx, const char *fn_name, uint32_t fc0, uint32_t fc1);
void mtl_pipe_free(MtlPipe *pipe);

// Command buffer + single compute encoder lifecycle
MtlEnc *mtl_enc_begin(MtlCtx *ctx);
void mtl_enc_set_pipe(MtlEnc *enc, MtlPipe *pipe);
void mtl_enc_set_buf(MtlEnc *enc, MtlBuf *buf, uint64_t offset, uint32_t index);
void mtl_enc_set_bytes(MtlEnc *enc, const void *data, size_t len, uint32_t index);
void mtl_enc_set_tg_mem(MtlEnc *enc, size_t len, uint32_t index);
void mtl_enc_dispatch(
    MtlEnc *enc,
    uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
    uint32_t tg_x, uint32_t tg_y, uint32_t tg_z
);
// Fast batched dispatch: sets pipeline, N buffers in ONE setBuffers:offsets:withRange: call, optional bytes at index N, and dispatches!
void mtl_enc_run(
    MtlEnc *enc,
    MtlPipe *pipe,
    MtlBuf *const *bufs,
    const uint64_t *offsets,
    uint32_t n_bufs,
    const void *params,
    size_t params_len,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t tx, uint32_t ty, uint32_t tz
);
// Commits command buffer asynchronously (non-blocking) to the serial Metal queue.
void mtl_enc_commit_async(MtlEnc *enc);
// Commits command buffer and blocks until GPU finishes. Returns GPU execution time in seconds.
double mtl_enc_commit_and_wait(MtlEnc *enc);

// Zero-dependency macOS native image decoding (PNG/JPEG/WebP/GIF/HEIC/TIFF) & clipboard paste!
// Resizes preserving aspect ratio to multiples of `align_px` (32 for Qwen4 ViT) with total pixels <= max_pixels.
// Returns malloc'd RGB8 buffer [out_h * out_w * 3] (caller frees via mtl_image_free), or NULL on error.
uint8_t *mtl_image_decode_file(const char *path, uint32_t align_px, uint32_t max_pixels, uint32_t *out_w, uint32_t *out_h);
uint8_t *mtl_image_decode_bytes(const uint8_t *data, size_t len, uint32_t align_px, uint32_t max_pixels, uint32_t *out_w, uint32_t *out_h);
uint8_t *mtl_image_decode_clipboard(uint32_t align_px, uint32_t max_pixels, uint32_t *out_w, uint32_t *out_h);
void mtl_image_free(uint8_t *rgb);

#ifdef __cplusplus
}
#endif

#endif // AIRMIND_METAL_BRIDGE_H
