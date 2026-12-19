# DeepSeek-V4.1-Flash-1214 Prefill Optimization Passdown

## Current State & Git Info
- **Worktree:** `C:/Users/erokh/junie-local-project/engine-experiments/wt-dsv41-unsloth`
- **Branch:** `erokhins/unsloth-b13171-dsv41` (forked from Unsloth `b13171-mix-8dc11a8` at `6fad36d2b`)
- **HEAD (before this passdown commit):** `7f7013530` (`cuda : add opt-in per-op prefill profiler (GGML_CUDA_PROF_OPS=1)`)
- **Hardware:** Windows RTX 5090 (32 GiB VRAM, `sm_120`, 209 TFLOPs FP16/FP32-accum, 419 TFLOPs FP16/FP16-accum, 1,792 GB/s HBM, measured 56.80 GB/s PCIe 5.0 x16 H2D pinned) + Ryzen 9 9950X3D (16C/32T) + 192 GiB RAM.
- **Model:** `models/deepseek-v4.1-flash-1214/UD-IQ2_XXS/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf` (149.6 GiB routed experts 100% pinned in host RAM via `LLAMA_MOE_CACHE_PIN_FRAC=0.82`, 7.84 GiB dense on GPU, 125.9 GiB Engram lazy-mmap on NVMe).
- **Build command:** `cmd //c "engine-experiments\tmp\build_dsv41.bat engine-experiments\wt-dsv41-unsloth"` (MSVC 19.44, CUDA 13.4, Ninja).

## Working Rules & Preferences
- **Commit rule:** Every improvement must be a **separate git commit** on `erokhins/unsloth-b13171-dsv41` with `DEVLOG.md` updated in the same commit.
- **Stay on prefill optimizations** — do NOT ask about or switch to decode optimizations until the user explicitly asks.
- **Always verify parity** after every change (`engine-experiments/tmp/check_compact_parity.py cmp <out.json> engine-experiments/tmp/par_ref.json` against saved reference `par_ref.json` on `req_50k.json`, greedy 64 tokens + logprobs).
- **Safety net:** Avoid `git checkout <ref> -- <path>`, `git worktree remove --force`, and inline `python -c` with shell substitution. Always kill stray `llama-server.exe` processes (`taskkill //F //IM llama-server.exe`) before building or launching.

## Recent Commits on `erokhins/unsloth-b13171-dsv41`
- `f1ffe07c8` — Compact `I32 [2, n_tokens]` range masks (`ggml_top_k_mask_range`) + query-chunked indexer/attention for 512k prefill (`-ub 8192` compute buffer `31.6 GiB OOM -> 8.65 GiB`, 441.5k tok `411.9 s -> 201.1 s`, bit-exact `0.000000` logprob diff).
- `c9aff326b` — Compact `cand_pin` (`I32`/`F32` 1D inputs = 128 KB vs 3.0 GiB) + zero-leaf `p_buf` to fix `-c 524288 -ub 16384` OOM at 384k (`CUDA0` compute buffer `56.1 GiB -> 13.17 GiB`, 441.5k tok `191.41 s` / `2,306.7 tok/s`, bit-exact `0.000000`).
- `d87c1c782` — Fused `ggml_top_k_mask_range_prefix` (eliminated `ggml_concat(rm_c, sel_mask, 0)` across 38 layers) + `K_VECS_PER_BLOCK=64` & early `m_range` causal skip in `lightning_indexer_kernel_mma` (`191.41 s -> 184.32 s` / `2,395.4 tok/s`, compute buffer `12,935 MiB`, bit-exact `0.000000`).
- `58b35ca5e` — cuBLAS FP16 Tensor Core GEMM (`cublasGemmEx`, `CUDA_R_16F`, `CUBLAS_COMPUTE_32F`) + coalesced `li_cublas_reduce_kernel<32>` for prefill `GGML_OP_LIGHTNING_INDEXER` (`GGML_CUDA_LI_CUBLAS=0` kill switch; `184.32 s -> 167.10 s` / `2,642.2 tok/s`, `64/64` exact tokens, `mean_lp_diff = 0.002995`).
- `7f7013530` — Opt-in per-op CUDA prefill profiler (`GGML_CUDA_PROF_OPS=1` with `--log-verbosity 4`).

## Verified Performance & Roofline Baseline (`58b35ca5e`)
- **441,521-token prefill (`-c 524288 -b 65536 -ub 16384`, `--ctx-checkpoints 0`, no DSpark):**
  - **Overall:** **`2,642.2 tok/s`** (`167.10 s` vs `411.91 s` baseline = **2.47x faster**).
  - **Per-ubatch curve:** `3,677 tok/s` (32k) -> `2,714` (128k) -> `2,439` (192k) -> `2,354` (256k) -> `2,156` (320k) -> `2,051` (384k) -> **`2,320 tok/s`** (416k; `compute = 6,944 ms`, `set_inputs = 119 ms`).
- **Theoretical rooflines (`ub = 16,384`):**
  - PCIe H2D ceiling (156.88 GB / 56.80 GB/s): **`2.76 s`** (`5,932 tok/s`, constant with ctx).
  - RTX 5090 compute ceiling at 500k (`~1,022 TFLOPs`): **`4.89 s`** (`3,350 tok/s`) @ 209 TFLOPs FP32-accum, **`2.44 s`** @ 419 TFLOPs FP16-accum.
- **Measured per-op breakdown at ~176k (pre-`d87c1c782`/`58b35ca5e`):**
  - `LIGHTNING_INDEXER` 31.5% (now greatly reduced by `58b35ca5e` — re-profile with `GGML_CUDA_PROF_OPS=1` to get updated breakdown!)
  - `MUL_MAT_ID` 17.4% (~180+ TFLOPs, already near ceiling)
  - `FLASH_ATTN_EXT` 17.2% (`772 ms` at 176k; includes `flash_attn_mask_to_sparse_indices` scanning full `[n_raw+n_comp, nc]` masks across 38 layers, plus `~228 ms x 2` on raw full-causal layers 0–1)
  - `CONCAT` 10.1% (partially eliminated by `d87c1c782`)
  - `MUL_MAT` 9.7%, `TOP_K` 4.1%, `DSV4_HC_POST` 2.5%, `CONT` 1.9%, `RMS_NORM` 1.5%, `TOP_K_MASK` 1.1%.

## Standard Benchmark & Parity Commands
- **Parity check (41.5k, `-c 65536 -ub 16384`):**
  - Start server on port `8795` with `LLAMA_MOE_CACHE_DEVICE=0 LLAMA_MOE_CACHE_PIN_FRAC=0.82 LLAMA_MOE_CACHE_DOWN_DMA=1 LLAMA_MOE_CACHE_PREFILL_BORROW=1 LLAMA_MOE_LAYER_MAJOR=0 GGML_SCHED_PREFETCH_EXPERTS=1 GGML_SCHED_PREFETCH_DEPTH=2` and `-fit off -cmoe --moe-cache-mib 17500 --moe-cache-cpu-share 0.35 -lm auto --lazy-mode on -np 1 -c 65536 -fa on -t 16 -b 65536 -ub 16384 --ctx-checkpoints 0 --port 8795 --host 127.0.0.1`
  - Run `python engine-experiments/tmp/check_compact_parity.py cmp engine-experiments/tmp/par_out.json engine-experiments/tmp/par_ref.json`
- **512k prefill benchmark (441,521 tok, `-c 524288 -b 65536 -ub 16384`):**
  - Same env + `LLAMA_DSV41_PROF_PREFILL=1` (and `--moe-cache-mib 16500 -c 524288 --log-verbosity 4`)
  - Run `python engine-experiments/tmp/bench_500k.py 8795 13`

## Next Steps (Two Priority Prefill Optimization Tasks)
1. **Task 1 — Wire `ggml_flash_attn_ext_rows` (`kv_rows`) into `src/models/deepseek41.cpp` (eliminating dense `[n_raw+n_comp, nc]` masks + `flash_attn_mask_to_sparse_indices`):**
   - `ggml_flash_attn_ext_rows` and `ggml_internal_top_k_rows` are **already implemented** in this tree for `qwen4exp` (see `src/models/qwen4exp.cpp:1149-1405`, `ggml/src/ggml-cuda/top-k-mask.cu:202-640`, `ggml/src/ggml-cuda/fattn-common.cuh:1556-1580`).
   - Adapt or extend `top_k_rows` for DeepSeek-V4.1's `[raw_k (SWA window) | comp_k (top-512 compressed rows)]` layout so 38 compressed layers pass compact per-group `kv_rows` + `[n_list, n_group]` masks directly to `ggml_flash_attn_ext_rows` (eliminating both `ggml_top_k_mask_range_prefix` writes and `flash_attn_mask_to_sparse_indices` scans over 250k columns).
   - Verify parity (`check_compact_parity.py`) and benchmark 441.5k (`bench_500k.py 8795 13`), then commit separately with `DEVLOG.md`.
2. **Task 2 — Further speed up `ggml_cuda_lightning_indexer_cublas` (`ggml/src/ggml-cuda/lightning-indexer.cu`):**
   - Test `CUBLAS_COMPUTE_16F` (419 TFLOPs vs 209 TFLOPs on RTX 5090 — 2x Tensor Core throughput) with parity verification (`check_compact_parity.py` + longer-context check to ensure no FP16 overflow in `K^T @ Q`).
   - Investigate skipping trailing masked-out keys (`max_hi < n_kv`) in the cuBLAS GEMM for earlier chunks/ubatches (e.g., reading `tok_hi` bounds or passing `n_kv_eff` per chunk) and/or tuning `chunk_tok` / `max_bytes` buffer cap.
   - Re-run `GGML_CUDA_PROF_OPS=1` after Tasks 1 & 2 to see the updated per-op breakdown and remaining headroom vs. the 2.76s PCIe / 4.89s compute rooflines.
   - Verify parity and benchmark 441.5k, then commit separately with `DEVLOG.md`.

## Key Files
- `engine-experiments/wt-dsv41-unsloth/src/models/deepseek41.cpp` — DeepSeek-V4.1 graph builder (`build_attention41`, dense/chunked attention, `cand_pin`, Engram).
- `engine-experiments/wt-dsv41-unsloth/src/models/qwen4exp.cpp` — Reference implementation of `qsa_top_k_rows` + `ggml_flash_attn_ext_rows`.
- `engine-experiments/wt-dsv41-unsloth/ggml/src/ggml-cuda/lightning-indexer.cu` — `ggml_cuda_lightning_indexer_cublas` and `lightning_indexer_kernel_mma`.
- `engine-experiments/wt-dsv41-unsloth/ggml/src/ggml-cuda/top-k-mask.cu` — `top_k_mask_kernel` + `ggml_cuda_op_top_k_rows`.
- `engine-experiments/wt-dsv41-unsloth/ggml/src/ggml-cuda/fattn-common.cuh` — `ggml_flash_attn_ext_rows` (`kv_rows`) dispatch.
- `engine-experiments/wt-dsv41-unsloth/ggml/src/ggml-cuda/ggml-cuda.cu` — Opt-in `GGML_CUDA_PROF_OPS=1` profiler.
- `engine-experiments/wt-dsv41-unsloth/DEVLOG.md` — Complete commit-by-commit optimization log (Commits 1–14).
