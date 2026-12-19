# DeepSeek-V4.1-Flash-1214 Decode Optimization Passdown

## Current State & Git Info
- **Worktree:** `C:/Users/erokh/junie-local-project/engine-experiments/wt-dsv41-unsloth`
- **Branch:** `erokhins/unsloth-b13171-dsv41`
- **Latest Commits:**
  - `cd4674587` — `docs : add atomic commit and DEVLOG.md rule to AGENTS.md`
  - `894463dee` — `dsv41 : add opt-in decode profiler (LLAMA_DSV41_PROF_DECODE=1, GGML_CUDA_PROF_OPS=2)`
  - `aa5fa1058` — `dsv41 : re-upload device MoE lookup tables in vram_reclaim()`
  - `83022a8ab` — `sched : flush Windows WDDM CUDA stream before CPU splits (GGML_SCHED_WDDM_FLUSH)`
  - `bf3052555` — `cuda : eliminate decode host_sync stalls via n>=1 1 MiB pinned input batching`
  - `afe1c885d` — `dsv41 : add opt-in async next-layer MoE expert prefetcher (LLAMA_DSV41_PREFETCH_EXP=1)`
  - `c162fabc5` — `dsv41 : reclaim decode VRAM from layer_inp_dev and -cmoed draft compute buffer`
- **Repo Rule (`AGENTS.md`):** Every change must be an atomic commit with its own corresponding entry in `DEVLOG.md` (problem, changes, measurements, parity).
- **Hardware:** Windows 11 RTX 5090 (32,606 MiB VRAM, `sm_120`, 1,792 GB/s HBM3e, 56.8 GB/s PCIe 5.0 x16 contiguous H2D pinned) + Ryzen 9 9950X3D (16C/32T, ~75 GB/s dual-channel DDR5) + 192 GiB DDR5.
- **Target Model:** `models/deepseek-v4.1-flash-1214/UD-IQ2_XXS/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf` (40 layers, `n_embd=5120`, `n_expert=384`, `n_expert_used=6`, 149.6 GiB routed experts 100% pinned in RAM via `LLAMA_MOE_CACHE_PIN_FRAC=0.82` = `9.74 MiB/expert`, 7.36 GiB dense on GPU, 125.9 GiB Engram lazy-mmap on NVMe).
- **Drafter:** `engine-experiments/tmp/dspark_exp_q2k.gguf` (`4,902 MiB`, Q2_K experts + Q8_0 dense/Markov/attn; `650 MiB` VRAM with `-cmoed`, `8.8 ms/step` CPU draft).
- **Build Command:** `cmd //c "engine-experiments\tmp\build_target.bat engine-experiments\wt-dsv41-unsloth llama-server"` (MSVC 19.44, CUDA 13.4, Ninja).

## Benchmark, Profiling & Parity Commands (run from `C:/Users/erokh/junie-local-project`)
- **50k Decode Benchmark:** `bash engine-experiments/tmp/run_decode_exp.sh <tag> <moe_mib> [extra args...]`
  - Standard winning flags: `bash engine-experiments/tmp/run_decode_exp.sh <tag> 21500 -md engine-experiments/tmp/dspark_exp_q2k.gguf -cmoed --moe-cache-cpu-share 0.45`
  - Add `LLAMA_DSV41_PROF_DECODE=1` for undistorted 50-step wall-clock breakdown (`sched`, `moe_copy`, `engram`, `cuda_graph`).
  - Add `GGML_CUDA_PROF_OPS=2 GGML_CUDA_PROF_OPS_SPLITS=81 GGML_CUDA_PROF_OPS_EVERY=4050` for CUDA-event per-op GPU timing (disables CUDA graphs).
- **Parity Check (must match 64/64 tokens):** `bash engine-experiments/tmp/run_measure.sh 65536 17500 0 python engine-experiments/tmp/check_compact_parity.py cmp engine-experiments/tmp/par_out.json engine-experiments/tmp/par_ref.json`

## Verified Measurements (`req_50k.json`, T2 = 512 tok @ 43.6k ctx, `21,458 MiB` MoE cache)

| Config | T1-50k | T2-512 | T2 Verify (ms/step) | `host_sync` | `copy_wt` | `cpu_run` | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Pre-session baseline (`cpu_share=0.35`) | 28.54 t/s | 33.77 t/s | 79.84 ms | 18.92 ms | 21.89 ms | 35.95 ms | `PASSDOWN` range: 31.23–33.35 t/s |
| `bf3052555` (`input-batch.cu` `n>=1, 1 MiB`) `cs=0.35` | 29.72 t/s | 34.17–34.38 t/s | 78.39 ms | **0.00 ms** | 43.00 ms | 31.33 ms | Eliminated all 40x/step `host_sync` stalls |
| **`bf3052555` + `83022a8ab` (`WDDM flush`) + `cs=0.45`** | **30.26 t/s** | **35.13 t/s** | **75.27 ms** | **0.00 ms** | **33.04 ms** | **38.23 ms** | **Current best (`28.41 ms/tok`, 64/64 parity)** |
| `cs=0.00` (pure GPU, no CPU offload) | 27.53 t/s | 31.88 t/s | 83.07 ms | 15.79 ms | 65.58 ms | 0.00 ms | Regression: `28.5 ms + MiB / 32.3 GB/s` |
| `LLAMA_MOE_CACHE_DEVICE=1 LLAMA_MOE_CPU_POOL=1` | 25.11 t/s | 28.69 t/s | ~100 ms | — | — | — | Fixed `vram_reclaim()` (`2/64 -> 64/64`), but SM zero-copy PCIe < DMA |
| `LLAMA_MOE_CACHE_DOWN_DMA=0` (`cs=0.35`) | 27.84 t/s | 33.66 t/s | 80.49 ms | 19.39 ms | 21.94 ms | 36.58 ms | Worse; keep `DOWN_DMA=1` |
| `LLAMA_DSV41_PREFETCH_EXP=1` (`cs=0.45`) | 29.35 t/s | 34.04 t/s | 75.32 ms | 0.00 ms | 37.45 ms | 33.93 ms | Hit rate `70.1 -> 73.8%`, net verify time flat |
| CUDA 13.4 `cudaMemcpyBatchAsync` | — | — | — | — | — | — | Reverted: illegal memory access on WDDM `cudaHostRegisterReadOnly` mmap |

## Exact Bottleneck & Roofline Math (5-Token Verify Step)
- **GPU Compute Floor (`28.5 ms/step` measured CUDA-graphed vs `8.0 ms/step` raw HBM floor):**
  - CUDA graphs hit **99.4%** (`gpu_launch = 1.6 ms/step`). Engram NVMe gather is only `0.4–1.2 ms/step`. `llama_moe_cache::copy()` host CPU work is only `2.4–3.5 ms/step`.
  - Top GPU ops (`GGML_CUDA_PROF_OPS=2`): `MUL_MAT` 26.0%, `MUL_MAT_ID` 17.6%, `CONCAT+REPEAT` 14.2% (`src/models/deepseek41.cpp:1117–1120` repeats `raw_k` 5x and concats with `comp_k` on all 40 layers), `FLASH_ATTN_EXT` 10.4%, `DSV4_HC_*` 8.6%, `TOP_K` 1.8%, `LIGHTNING_INDEXER` 0.9%.
- **The #1 Bottleneck — Fragmented PCIe H2D (`32.3 GB/s` observed vs `56.8 GB/s` peak):**
  - 4 windows of `cpu_share=0.00` fit `Verify_ms = 28.5 + Upload_MiB / 32.3 GB/s` to within `0.8 ms`.
  - At `cpu_share=0.00`, `1,745 MiB/step` (185 missing experts × 9.74 MiB) takes **`54.0 ms/step`** at `32.3 GB/s` instead of **`30.7 ms/step`** at `56.8 GB/s` (**`+23.3 ms/step` lost**).
  - At `cpu_share=0.45`, `1,025 MiB/step` goes over PCIe (`31.7 ms`) and `863 MiB/step` runs on CPU (`38.2 ms` @ `22.6 GB/s` IQ2/IQ3).
  - **Why this is the biggest unlock (`35 -> 50–84 tok/s`):** At `56.8 GB/s`, the `28.5 ms` GPU compute + `8.8 ms` draft window can transfer `37.3 ms × 56.8 MB/ms = 2,119 MiB/step > 1,745 MiB/step`, meaning **full-speed PCIe + compute/H2D overlap can hide nearly 100% of MoE misses** and approach the `~65–84 tok/s` GPU compute floor.

## Immediate Next Steps (Focus: Closing the `32.3 -> 56.8 GB/s` PCIe Gap & H2D/Compute Overlap)
1. **Read Strata sources for inspiration** before designing the implementation:
   - Local Strata repos/worktrees: `~/llm/engines/strata-src` (and `~/llm/engines/strata-src-deploy`, `strata-origin`, `strata-proto`, `strata-qsa`), including branches `expert-prefetch`, `chain-route`, `layer-runner`, `lead2-land`, `deploy`.
   - Also check `git -C ~/llm/engines/strata-src ls-remote origin` (`https://github.com/Niko1221/Strata.git`) and git history for the branch/commits that previously had **DeepSeek** support — study how Strata achieved near-peak PCIe H2D bandwidth on Windows WDDM, packed/staged expert weights (`gate+up+down`), overlapped H2D with Attention/Router compute, and structured its expert cache/prefetch pipeline (`STRATA_ADAPT_FETCH`, `STRATA_L2_PF`, etc.).
2. **Diagnose why `llama.cpp` MoE H2D only reaches `32.3 GB/s` on Windows WDDM** (microbenchmark or instrument):
   - Fragmented 3× `3.17 MiB` `cudaMemcpyAsync` calls (`gate`, `up`, `down` + small `scale_banks`) vs packed `9.74 MiB` contiguous per-expert transfers.
   - `cudaHostRegisterReadOnly` mmap vs `cudaMallocHost` pinned staging / dedicated copy engine stream.
   - PCIe sitting 100% idle during the `~19 ms/step` of Attention+Router compute.
3. **Implement and benchmark the highest-leverage PCIe/overlap wins** as atomic commits (each with `check_compact_parity.py` 64/64 parity check + `DEVLOG.md` entry).
