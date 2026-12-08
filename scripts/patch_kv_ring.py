#!/usr/bin/env python3
"""Patch metal.zig for KV ring paging (Step 1+2: ring alloc + pos_row indirection)."""
import re

P = '/Users/sems/.t3/scratch/2026-12-07-qwen4-t3-context-v1-thread-0ce57974/benchmark/AirMind/src/metal.zig'
s = open(P).read()
orig = s

# --- 1. Add constants after the existing const definitions (after line ~119) ---
anchor = "fn kvTokenBytes(cfg: *const qwen4.Config) usize {"
assert anchor in s, "kvTokenBytes anchor not found"
s = s.replace(anchor, """/// KV ring paging: when max_ctx > KV_RING_MAX, KV lives in a ring buffer of
/// KV_RING_MAX positions; older positions page to NVMe (Phase 3).
const KV_RING_MAX: usize = 65536;
const KV_RING_FLAG: u32 = 0x40000000;
const KV_STAGE_FLAG: u32 = 0x00000000;

""" + anchor)

# --- 2. Add fields to MetalEngine struct (after buf_idx_sel_blks) ---
anchor2 = "    buf_idx_sel_blks: *c.MtlBuf,"
assert anchor2 in s, "buf_idx_sel_blks anchor not found"
s = s.replace(anchor2, """    buf_idx_sel_blks: *c.MtlBuf,
    buf_pos_row: *c.MtlBuf,
    buf_kv_stage_k: *c.MtlBuf,
    buf_kv_stage_v: *c.MtlBuf,
    kv_paged: bool,
    kv_ring_size: usize,
    kv_ring_base: usize,""")

# --- 3. Modify buffer allocation: KV at ring size when paged ---
old_kv = """            .buf_kv_k = try allocZeroed(ctx, cfg.n_qsa_layers * max_ctx * kvTokenBytes(&cfg)),
            .buf_kv_v = try allocZeroed(ctx, cfg.n_qsa_layers * max_ctx * kvTokenBytes(&cfg)),"""
assert old_kv in s, "KV alloc anchor not found"
new_kv = """            .buf_kv_k = try allocZeroed(ctx, cfg.n_qsa_layers * kv_alloc_ctx * kvTokenBytes(&cfg)),
            .buf_kv_v = try allocZeroed(ctx, cfg.n_qsa_layers * kv_alloc_ctx * kvTokenBytes(&cfg)),
            .buf_pos_row = try allocZeroed(ctx, if (kv_paged) max_ctx * 4 else 4),
            .buf_kv_stage_k = try allocZeroed(ctx, if (kv_paged) cfg.n_qsa_layers * 2048 * kvTokenBytes(&cfg) else 4),
            .buf_kv_stage_v = try allocZeroed(ctx, if (kv_paged) cfg.n_qsa_layers * 2048 * kvTokenBytes(&cfg) else 4),
            .kv_paged = kv_paged,
            .kv_ring_size = kv_alloc_ctx,
            .kv_ring_base = 0,"""
s = s.replace(old_kv, new_kv)

# --- 4. Add kv_alloc_ctx + kv_paged before the allocation section ---
# Find the line just before buf_kv_k alloc to insert the computation
anchor4 = "            .buf_qsa_split = try allocZeroed(ctx, cfg.n_head * QSA_MAX_SPLITS * (2 + cfg.head_dim) * 4),"
assert anchor4 in s, "buf_qsa_split anchor not found"
s = s.replace(anchor4, """            .buf_qsa_split = try allocZeroed(ctx, cfg.n_head * QSA_MAX_SPLITS * (2 + cfg.head_dim) * 4),
            .kv_paged_dummy = 0, // marker""")

# Actually let me do it differently - insert before the struct init
# Remove the dummy
s = s.replace("            .kv_paged_dummy = 0, // marker\n", "")

# Insert the computation before the .buf_qsa_qfull line (first alloc in the struct init)
anchor5 = "            .buf_qsa_qfull = try allocZeroed(ctx, prefill_cap * 2 * cfg.n_head * cfg.head_dim * 4),"
assert anchor5 in s, "buf_qsa_qfull anchor not found"
s = s.replace(anchor5, """            // KV ring paging: use ring size when max_ctx > KV_RING_MAX
            .kv_paged = max_ctx > KV_RING_MAX,
            .kv_ring_size = if (max_ctx > KV_RING_MAX) KV_RING_MAX else max_ctx,
            .kv_ring_base = 0,
            .buf_qsa_qfull = try allocZeroed(ctx, prefill_cap * 2 * cfg.n_head * cfg.head_dim * 4),""")

# Now use kv_ring_size (the field) for the allocation
# But we can't reference self.kv_ring_size during struct init. Use a local variable.
# Actually, Zig doesn't allow referencing fields during struct literal init.
# Let me use a different approach: compute kv_alloc_ctx before the struct literal.

# Find where the struct literal starts and insert the computation before it.
# The struct literal starts with "const engine = MetalEngine{" or similar
# Actually, looking at the code, it seems like the struct is initialized inline.
# Let me find where the MetalEngine struct literal begins.

# Let me search for the pattern where all these .buf_ assignments are made
# It should be something like: .{ ... .buf_kv_k = ... }
# Let me look for the opening of this literal

# Actually, let me look at the code around line 1060-1070 to find where the struct starts
# Let me use a different approach: find the line just before .buf_ssm_S and insert a local var

# Hmm, this is getting complicated with the struct literal approach.
# Let me instead modify the allocation to use a simpler inline expression:
old_kv2 = """            .buf_kv_k = try allocZeroed(ctx, cfg.n_qsa_layers * kv_alloc_ctx * kvTokenBytes(&cfg)),
            .buf_kv_v = try allocZeroed(ctx, cfg.n_qsa_layers * kv_alloc_ctx * kvTokenBytes(&cfg)),"""
new_kv2 = """            .buf_kv_k = try allocZeroed(ctx, cfg.n_qsa_layers * (if (max_ctx > KV_RING_MAX) KV_RING_MAX else max_ctx) * kvTokenBytes(&cfg)),
            .buf_kv_v = try allocZeroed(ctx, cfg.n_qsa_layers * (if (max_ctx > KV_RING_MAX) KV_RING_MAX else max_ctx) * kvTokenBytes(&cfg)),"""
s = s.replace(old_kv2, new_kv2)

# Fix kv_paged and kv_ring_size in the struct init to use inline expressions too
s = s.replace("""            .kv_paged = max_ctx > KV_RING_MAX,
            .kv_ring_size = if (max_ctx > KV_RING_MAX) KV_RING_MAX else max_ctx,
            .kv_ring_base = 0,""", """            .kv_paged = max_ctx > KV_RING_MAX,
            .kv_ring_size = @min(max_ctx, KV_RING_MAX),
            .kv_ring_base = 0,""")

# --- 5. Modify kv_layer_off to use ring size ---
# Replace all instances of self.max_ctx in kv_layer_off with ring-aware version
# The pattern is: qsa_idx * self.max_ctx * kvTokenBytes(cfg)
old_off = "qsa_idx * self.max_ctx * kvTokenBytes(cfg)"
new_off = "qsa_idx * self.kv_ring_size * kvTokenBytes(cfg)"
count = s.count(old_off)
s = s.replace(old_off, new_off)
print(f"Replaced {count} kv_layer_off calculations")

# --- 6. Also check for idx_k_raw sizing (ring for the raw indexer keys too) ---
old_idx_raw = ".buf_idx_k_raw = try allocZeroed(ctx, if (has_qsa_indexer) cfg.n_qsa_layers * max_ctx * cfg.idx_head_dim * 2 else 4)"
if old_idx_raw in s:
    new_idx_raw = ".buf_idx_k_raw = try allocZeroed(ctx, if (has_qsa_indexer) cfg.n_qsa_layers * @min(max_ctx, @max(prefill_cap, 4096)) * cfg.idx_head_dim * 2 else 4)"
    s = s.replace(old_idx_raw, new_idx_raw)
    print("idx_k_raw ring: OK")
else:
    print("idx_k_raw ring: NOT FOUND (skipped)")

# --- 7. Initialize pos_row for ring positions ---
# Add after engine creation, before the STREAMING message
# Find where "STREAMING GPU EXPERT CACHE" is printed
anchor_stream = "STREAMING GPU EXPERT CACHE"
if anchor_stream in s:
    # Find the line that starts the streaming section and add pos_row init before it
    # Actually, let me add it after the engine is created.
    # Look for where the engine variable is used for the first time
    # The engine is probably created as `const engine = MetalEngine{...}`
    # and then there's post-init logic.
    pass

# Write result
open(P, 'w').write(s)
print(f"\nTotal changes: {sum(1 for a, b in [(orig, s)])} file rewritten")
print(f"Length: {len(orig)} -> {len(s)}")
