# lightllama

> **lightllama** is a fork of [AirMind](https://github.com/fxsjy/AirMind) (MIT)
> tuned for 16 GB Apple Silicon Macs running Qwen4-35B-A3B with the
> [ISTA GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
> builds and the official BF16 n-gram engram.

**What this fork adds on top of AirMind v0.1.2:**

- Support for ISTA GSQ-RCO expert tensor types (IQ3_S / IQ1_M via mixed-IQ dequant paths)
- Streaming serve for the IQ2_S and IQ3_XXS builds with the shared BF16 n-gram shard
- Verified 256K-token context at full decode speed on a 16 GB M1 (streaming GPU expert cache + SSD n-gram reads)
- KV paging design for 1M-token context at flat RAM: [docs/kv-paging.md](docs/kv-paging.md)

Everything below is the upstream README.

---

<div align="center">

# AirMind

**Zero-dependency Zig + Apple Metal inference engine and local coding agent for Qwen4-35B-A3B.**

Runs natively on Apple Silicon — from a **16 GiB MacBook Air** to **48 GiB+ MacBook Pro** — in a single 2 MB binary with no Python, no llama.cpp, and no HTTP hop.

[![macOS Apple Silicon](https://img.shields.io/badge/macOS-Apple%20Silicon%2014%2B-000000?logo=apple)](https://github.com/fxsjy/AirMind/releases)
[![Zig 0.17.1](https://img.shields.io/badge/Zig-0.17.1-F7A41D?logo=zig&logoColor=white)](https://ziglang.org/)
[![Release](https://img.shields.io/github/v/release/fxsjy/AirMind?color=2ea44f)](https://github.com/fxsjy/AirMind/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

<br />

<img src="assets/demo.gif" alt="AirMind Local Coding Agent Demo on Apple M4" width="860" />

</div>

---

## Quick Start

```zsh
brew install fxsjy/tap/airmind
airmind
```

On first launch, `airmind` detects your Mac's unified memory and downloads only the optimal Qwen4-35B-A3B shards into `~/.airmind/models`:

- **≤ 18 GiB RAM** → `UD-IQ2_XXS` (2-bit, full RAM resident) + vision `mmproj`
- **≥ 24 GiB RAM** → `UD-IQ4_XS` (4-bit, full RAM resident) + vision `mmproj`

> Need a mirror or manual selection? Run `HF_ENDPOINT=https://hf-mirror.com airmind setup` or `airmind setup --iq2 | --iq4 | --mmproj`.

---

## Why AirMind

- **Single Native Binary**: Written from scratch in Zig + custom Apple Metal shaders (`simdgroup_matrix` GEMM, FlashAttention-2, GPU QSA Lightning Indexer, Q8_0 KV cache) — 1 second to install, ~1 second cold start with disk-persisted prefix cache.
- **Built-In Coding & Web Agent**: Bare `airmind` drops straight into an in-process agent with 10 tools (`read_outline`, `read_file`, `grep_files`, `list_files`, `web_search`, `web_fetch`, `plot_chart`, plus approval-gated `write_file`, `edit_file`, `run_shell`).
- **Native Vision (`Ctrl-V` / Drag & Drop / HTTP)**: Built-in 27-layer Metal ViT encoder (`mmproj-F16.gguf`) — paste screenshots or drag images in the REPL, or send Anthropic `image` / OpenAI `image_url` base64 payloads directly to `airmind serve` (including from Claude Code), lazy-loaded with zero RAM cost for text-only sessions.
- **Fast & Smart by Default**: Auto-tunes context (**24K / 32K / 128K**), lossless adaptive `blk.40` MTP speculative decoding (`k=1..3` with zero-RAM shortlist LM Head + N-gram lookahead on all Macs), and balanced low-effort `<think>` reasoning (256-tok budget on 16 GiB, 384-tok on ≥24 GiB).
- **Modern Terminal UX**: Multi-line paste, CJK/UTF-8 cursor editing, `Ctrl-O` in-place collapse/expand of thinking & tool logs, `Ctrl-C` live interrupt that keeps 100% of your KV cache intact, and zero on-disk chat history for full local privacy.

---

## Performance (Qwen4-35B-A3B)

| Hardware | Model & Context | Prefill | Decode | Repeat Startup |
| --- | --- | ---: | ---: | ---: |
| **Apple M4 Pro 48 GiB** (20-core GPU) | `UD-IQ4_XS` (default, 128K ctx, MTP on) | 650–790 tok/s | 61–78 tok/s | **18–60 ms** restore |
| **Apple M4 Pro 48 GiB** (46.5K NIAH) | `UD-IQ4_XS` (GPU QSA Indexer) | 646–652 tok/s | 46–55 tok/s | — |
| **Apple M4 16 GiB** (10-core GPU) | `UD-IQ2_XXS` (default, 24K ctx, MTP on) | 350–366 tok/s | 40–50 tok/s | **15–55 ms** restore |
| **Apple M4 16 GiB** (`--iq4` NVMe LRU) | `UD-IQ4_XS` (zero swap on 16 GiB) | 74–120 tok/s | 15–18 tok/s | — |

---

## Use with Claude Code / OpenAI Clients

`airmind serve` natively implements both **Anthropic `/v1/messages`** and **OpenAI `/v1/chat/completions`** (SSE streaming, tools, `tool_choice`, thinking blocks, and disk-cached static prefixes) — no proxy required:

```zsh
# Terminal 1
airmind serve --port 8080

# Terminal 2 (Claude Code)
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 \
ANTHROPIC_AUTH_TOKEN=airmind \
ANTHROPIC_API_KEY="" \
CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 \
claude --model qwen4-35b-a3b
```

---

## Common Usage

```zsh
airmind                     # Interactive local coding agent (default)
airmind --yolo              # Auto-approve write_file / edit_file / run_shell
airmind --low-think         # Balanced 384-token <think> reasoning (default on >=36 GiB)
airmind --think             # Full unbounded <think> reasoning
airmind --no-think          # Instant non-thinking replies
airmind --iq2 / --iq4       # Switch 2-bit vs 4-bit weights
airmind --no-agent          # Plain chat REPL without tools
airmind chat -p "Hello"     # Single-turn CLI chat
airmind --help              # All flags
```

<details>
<summary><strong>Interactive Shortcuts & Slash Commands</strong></summary>

<br />

| Key / Command | Action |
| --- | --- |
| `Ctrl-O` / `/details` | Expand or collapse `<think>` & tool logs in-place (live or after reply) |
| `Ctrl-V` / `/paste [q]` | Attach screenshot from macOS clipboard for vision analysis |
| `/image <path> [q]` | Analyze a local image file (or drag & drop file into terminal) |
| `Ctrl-C` | Interrupt current generation without losing KV cache |
| `Shift/Opt+Enter` or `Ctrl-J` | Insert newline (multi-line paste supported via Bracketed Paste) |
| `/think` | Cycle reasoning effort (`off` / `low` / `high`) |
| `/agent` / `/yolo` | Toggle agent tools / auto-approval |
| `/compact` / `/clear` | Compact history / reset conversation (keeps cached system prompt) |
| `/stats` / `/quit` | Show speed & context stats / exit (`Ctrl-D` also exits) |

</details>

<details>
<summary><strong>Build from Source (Zig 0.17.1)</strong></summary>

<br />

Requires **macOS 14+ on Apple Silicon** and **Zig `0.17.1`** (`brew install zig`):

```zsh
git clone https://github.com/fxsjy/AirMind.git
cd AirMind

# Build ReleaseFast binary + download optimal model for this Mac into ./models
zig build setup
./zig-out/bin/airmind

# Other build targets
zig build setup -Dmodel=iq2      # Force 2-bit UD-IQ2_XXS
zig build setup -Dmodel=iq4      # Force 4-bit UD-IQ4_XS (hardlinks shared Shard 2)
zig build setup -Dmodel=all      # Download IQ2 + IQ4 + vision mmproj
zig build                        # Offline ReleaseFast build
zig build test                   # Run full unit test suite
```

</details>

<details>
<summary><strong>Architecture & Project Structure</strong></summary>

<br />

```text
src/
├── main.zig           # CLI entry, Apple Silicon hardware probe, built-in `airmind setup`
├── root.zig           # Library exports & test root
├── gguf.zig           # Zero-dependency multi-shard GGUF v3 parser + mmap
├── quant.zig          # Pure-Zig CPU dequant & SIMD dot products (13 GGML formats)
├── quant_tables.zig   # IQ2 / IQ3 / IQ4_NL / IQ4_XS lookup tables
├── tokenizer.zig      # Native BPE tokenizer + Qwen4 special tokens
├── sampler.zig        # Zero-alloc SIMD sampler (min_p, top_p, repeat_penalty, Leviathan verify)
├── qwen4.zig          # Qwen4-35B-A3B CPU reference (GDN, QSA, Engram PLE, HC, MoE)
├── metal.zig          # Apple Metal GPU engine, FlashAttention-2, QSA Indexer, L1/L2 prefix cache
├── vision.zig         # Native Qwen4 27-layer FP16 ViT encoder + macOS clipboard/drag image support
├── qwen4.metal        # Custom Metal shaders (simdgroup_matrix, Q8_0 KV, fused GDN/QSA/MoE, ViT)
├── metal_bridge.h/.m  # Minimal Objective-C ARC Metal/AppKit/ImageIO C-ABI bridge
├── expert_cache.zig   # O(1) 2-slab GPU Hot-Expert LRU Cache + 8-thread F_NOCACHE NVMe streamer
├── agent.zig          # Built-in 10-tool local coding, outline, web search/fetch & chart agent
└── server.zig         # In-process Agent REPL + OpenAI & Anthropic (/v1/messages) HTTP server
```

</details>

---

## License

[MIT](LICENSE)
