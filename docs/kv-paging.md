# KV Paging — 1M context, RAM-flat (LMR-style)

Goal: `-c 1048576` on 16 GiB M1 with the same RAM profile as 64K, models unchanged
(IQ3_XXS + BF16 engram). Target decode >= 11 tok/s short-ctx (today's level).

## Measured frontier (baseline commit, 2026-12-08)

| ctx | tok/s prose | TTFT | RAM free | status |
|-----|------------|------|----------|--------|
| 64K | 11.6-11.8 | 1.0-1.5s | 25% | old default |
| 128K | 11.4-11.6 | 1.0-1.7s | 19% | full speed |
| 256K | 11.0-11.3 | 1.4-1.9s | 13% | full speed, now default |
| 512K | 6.2-8.1 | 2.4-3.6s | 12% | cache auto-shrunk to ~2 GiB |
| 1M | - | - | - | boots, kIOGPUCommandBufferCallbackErrorOutOfMemory on compute |

KV math (Q8_0, n_qsa_layers=10, 544 B/tok/layer, K+V):
- 256K = 2.9 GiB, 512K = 5.7 GiB, 1M = 11.4 GiB (+ idx ~1.3 GiB at 1M).
- dense 1.78 GiB + KV 11.4 + idx 1.3 > ws 12.1 GiB -> 1M impossible without paging.

## The hook (verified in code)

`k_qsa_attn_sparse_flash` tile load (qwen4.metal ~4213):

    uint pos = sPos[load_k];
    uint h_off = (pos * p.n_head_kv + kh) * head_bytes;
    device const uchar *kp = kv_k + h_off;   // pure position-addressed read

Selection: `k_qsa_idx_select_top512` writes `buf_idx_sel_blks [groups][512]`
per layer (bound with `pool_layer_off`, overwritten per layer within one encoder).
Attended set per layer per token <= 512 blocks x kpool(4) = 2048 positions.

## v1 design (position-remap paging)

Buffers per layer (paged mode only, ctx > KV_RING=65536):
- ring_k/v: [KV_RING][n_head_kv][272] Q8_0 (713 MiB total, 10 layers) — recent
  positions, write target for QsaIdxStore/split.
- stage_k/v: [10][STG_TOKS=2048][n_head_kv][272] — staged attended rows.
- pos_row: [max_ctx] u32 — position -> {RING_FLAG | (pos & (RING_RING-1))} or
  {STG_FLAG | ordinal}. 1 MiB at 1M. Ring entries written at K/V store time.
- kv file: `~/.airmind/kv/<model>.kv` sparse [10][max_ctx][2][272]; ring slide
  flushes evicted chunk via pwrite (async thread, same pattern as expert
  streamer). Prefill chunked writes go through the same ring + flush.

Kernel change (k_qsa_attn_sparse_flash): add buffers (8..11) ring_k, ring_v,
stage_k, stage_v, pos_row + `paged` flag in QsaSparseFlashParams. Tile load:
    uint rr = pos_row[pos];
    const device uchar *kb = (rr & RING_FLAG) ? ring_k : stage_k;
    uint h_off = ((rr & ROW_MASK) * p.n_head_kv + kh) * head_bytes;
`paged=0` branch must be byte-identical to today (regression-free).

Staging flow (decode v1 = split-encoder, paged mode only):
per layer: encode pre-attn + idx_select -> commit -> readback sel (<=512 u32,
~50us) -> CPU: for each selected block: ring hit = memcpy ring->stage;
miss = pread kv file -> stage; write pos_row[pos] -> encode flash + rest of
layer -> commit. Cost ~0.3-0.7 ms x 10 layers = 3-7 ms/token (<=8% at 90 ms).
v2: single-encoder + prefetch from previous token's selection (sel buffers
become [10][groups][512], read back once per token after commit; adjacent-token
selection coherence is high; cold first token pays one sync).

Prefill (chunked, prefill_cap): same per-chunk staging (prefill already waits
between chunks).

## Speed roadmap (18 tps)

1. MTP is built-in (default_use_spec=true, mtp_k=2) but auto-disabled when
   trunk > resident limit; measured ZERO gain with streaming (11.1-11.7
   with --spec == without). Fix = route draft-layer experts (blk.40 is a
   256-expert MoE itself) through ExpertCache with async prefetch + batch
   verify. llama.cpp proof on this chip: IQ1_M 15.7 -> 17-19 tok/s (MTP n2,
   new Dec-7 MTP). IQ3_XXS realistic: 14-16.
2. Cache size: 8 GiB measured == 6 GiB at 64K (hot set already resident).
   Not a lever. MTP is.

## Build & safety

- zig 0.17.1 (brew install zig), `zig build` in repo root, binary
  zig-out/bin/airmind. Stable backup: ~/.airmind/bin/airmind-stable.
- Baseline commit: "baseline: working IQ3_XXS+BF16, 256K full-speed".
- Regression bar: 256K bench (prosa 11.0-11.3, TTFT 1.4-1.9s) unchanged.
