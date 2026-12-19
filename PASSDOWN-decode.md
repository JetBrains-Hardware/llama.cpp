# DeepSeek-V4.1-Flash-1214 Decode Optimization Passdown

## Current State & Git Info
- **Worktree:** `C:/Users/erokh/junie-local-project/engine-experiments/wt-dsv41-unsloth`
- **Branch:** `erokhins/unsloth-b13171-dsv41`
- **Latest Commits:**
  - `afe1c885d` — `dsv41 : add opt-in async next-layer MoE expert prefetcher (LLAMA_DSV41_PREFETCH_EXP=1)`
  - `c162fabc5` — `dsv41 : reclaim decode VRAM from layer_inp_dev and -cmoed draft compute buffer`
  - `baa053703` — `cuda : 2D L2-tile lightning-indexer cuBLAS with CUBLAS_COMPUTE_16F and half2 reduce` (end of prefill phase)
- **Hardware:** Windows 11 RTX 5090 (32,606 MiB VRAM, `sm_120`, 1,792 GB/s HBM, 56.8 GB/s PCIe 5.0 x16 H2D pinned) + Ryzen 9 9950X3D (16C/32T) + 192 GiB DDR5.
- **Target Model:** `models/deepseek-v4.1-flash-1214/UD-IQ2_XXS/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf` (149.6 GiB routed experts 100% pinned in RAM via `LLAMA_MOE_CACHE_PIN_FRAC=0.82`, 7.36 GiB dense on GPU, 125.9 GiB Engram lazy-mmap on NVMe).
- **Drafter:**
  - Original: `models/deepseek-v4.1-flash-1214/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf` (`7,602 MiB`: `6,885 MiB` MXFP4 MoE experts = 90.6%, `717 MiB` dense/attn/Markov = 9.4%).
  - Quantized experts-only copy (in `tmp/`): `engine-experiments/tmp/dspark_exp_q2k.gguf` (`4,902 MiB`, generated via `llama-quantize --allow-requantize --tensor-type "ffn_.*_exps=q2_k" ... Q8_0 16` — keeps dense/Markov/attn at `Q8_0`).
- **Build Command:** `cmd //c "engine-experiments\tmp\build_target.bat engine-experiments\wt-dsv41-unsloth llama-server"` (MSVC 19.44, CUDA 13.4, Ninja).

## Benchmark & Parity Scripts (in `engine-experiments/tmp/`)
- **50k Decode Benchmark:** `bash engine-experiments/tmp/run_decode_exp.sh <tag> <moe_mib> [extra args...]`
  - Runs `engine-experiments/tmp/bench_dsv41_decode50k.py` on `engine-experiments/traces/replays/req_50k.json` (`-c 65536 -fa on -t 16 -b 8192 -ub 8192 --metrics`):
    - **T1:** post-prefill natural generation (~141–146 tok @ 43.6k ctx)
    - **T2:** 512-tok steady-state decode @ 43.6k ctx
  - Reports tok/s, ms/tok, DSpark acceptance, Prometheus `/metrics` MoE hit rate & MiB/step uploaded, and `nvidia-smi` VRAM.
- **Parity Check:** `bash engine-experiments/tmp/run_measure.sh 65536 17500 0 python engine-experiments/tmp/check_compact_parity.py cmp engine-experiments/tmp/par_out.json engine-experiments/tmp/par_ref.json` (must match 64/64 tokens).
- **Note:** `engine-experiments/scripts/common/gpurun.sh` still points its `LOCK=` path at the old `llama-experiments/tmp/` name; invoke `run_decode_exp.sh` / `run_measure.sh` directly after checking `nvidia-smi`.

## Verified Findings & Measurements (`req_50k.json`, T2 = 512 tok @ 43.6k ctx)

| Config | Drafter VRAM | MoE Cache | T2 Decode | Draft / Step | Verify / Step | Hit Rate & PCIe / Step |
|---|---:|---:|---:|---:|---:|---|
| `dspark-Q8_0` GPU (14.0 GiB) | 7,602 MiB | 13,961 MiB | 30.04 t/s | 1.8 ms | 121.5 ms | `60.7%`, `1,943 MiB/step` (~34.2 ms) |
| `dspark` full `Q2_K` GPU | 4,901 MiB | 14,174 MiB | 23.21 t/s | 1.6 ms | 121.3 ms | *(bad: crushed dense/Markov, acc 67% -> 46%)* |
| `dspark_exp_q2k` GPU | 4,902 MiB | 16,775 MiB | 30.52 t/s | 1.6 ms | 112.3 ms | *(dense kept Q8_0, acc 62.1%)* |
| `dspark-Q8_0` + `-cmoed` | 717 MiB | 19,962 MiB | 30.86 t/s | 12.7 ms | 99.9 ms | *(CPU MXFP4 draft)* |
| **`dspark_exp_q2k` + `-cmoed` (after `c162fabc5`)** | **650 MiB** | **21,458 MiB** | **31.23–33.35 t/s** | **8.3–9.3 ms** | **99.7 ms** | **`69.8%`**, **`1,536 MiB/step`** (~27.0 ms) |
| `+ PREFETCH_EXP=1 (K=6, min_votes=2, max=4)` | 650 MiB | 21,458 MiB | 32.14 t/s | 8.3 ms | 99.8 ms | `73.6%`, `1,622 MiB/step` (~28.6 ms) |
| `PREFETCH_EXP=0, cpu_share=0.00` | 650 MiB | 21,458 MiB | 31.59 t/s | 8.3 ms | 110.6 ms | `70.5%`, `2,269 MiB/step` (~39.9 ms) |

### Key Conclusions So Far
1. **VRAM optimizations completed (`c162fabc5`):**
   - Shrunk `layer_inp_dev` during decode (`480 MiB -> 3.75 MiB` at `-b 8192`; `3,840 MiB -> 3.75 MiB` at `-b 65536`, fixing WDDM spill so `-b 65536 -ub 16384` prefills at `3,228 tok/s`).
   - Shrunk `-cmoed` draft compute buffer (`494 MiB -> 11.04 MiB` for Q2_K, `787 MiB -> ~11 MiB` for MXFP4).
   - Full-drafter eviction per step during checking is strictly worse (PCIe reload costs `86–134 ms/step` and wipes persistent MoE cache slots); permanent `-cmoed` + `dspark_exp_q2k` is the winner (`650 MiB` VRAM, `8.3 ms` CPU draft, `21.5 GiB` MoE cache).
2. **Next-layer expert prediction (`afe1c885d`):**
   - Router prediction recall is strong (Horizon A `pre-attn`: `80.4%` at `K=6`, `87.0%` at `K=8`; Horizon B `pre-ffn(il-1)`: `71.0%` at `K=6`, `78.5%` at `K=8`, `L30-39` up to `92–97%` at `K=12`).
   - However, aggressive prefetching (`min_votes=1`) doubled PCIe uploads due to false positives + stealing `cpu_share` misses; selective prefetching (`min_votes=2, max=4`) raised hit rate `69.8% -> 73.6%` (`31.23 -> 32.14 t/s`) but left verify step time flat (`99.7 -> 99.8 ms/step`).
3. **The Real Bottleneck to Profile Next (`~71–73 ms/step` non-PCIe overhead):**
   - Comparing `cpu_share=0.00` (`2,269 MiB/step`, `110.6 ms/step`) vs `cpu_share=0.35` (`1,536 MiB/step`, `99.7 ms/step`) shows raw PCIe H2D is only **`~27 ms/step`** (at `cpu_share=0.35`) to **`~40 ms/step`** (at `cpu_share=0.00`).
   - **~71–73 ms/step (~73% of verify time!) is NOT PCIe bandwidth.**

## Immediate Next Steps
1. **Profile the `99.7 ms/step` 5-token decode verify step on `req_50k.json`** (`dspark_exp_q2k` + `-cmoed`, `21,458 MiB` MoE cache) to get an exact millisecond breakdown of:
   - The **40 per-layer `ggml_backend_synchronize(backend)` host-GPU stalls + `llama_moe_cache::copy()` host/WDDM submission overhead** (note: `LLAMA_MOE_CACHE_DEVICE=0` forces host lookup on every layer; check whether `LLAMA_MOE_CACHE_IN_GRAPH_PINNED=1` or device-side lookup / batching works on Windows WDDM).
   - **Per-op GPU compute time** during 5-token decode at 43.6k context (`FLASH_ATTN_EXT`, `LIGHTNING_INDEXER`, `MUL_MAT_ID`, `MUL_MAT`, `DSV4_HC_POST`, `TOP_K`, etc. — note `GGML_CUDA_PROF_OPS=1` currently filters `sum > 500.0 ms`, so lower/make that threshold configurable for decode!).
   - **CPU expert pool (`cpu_share=0.35`) wait time** vs GPU overlap and **Engram NVMe gather time** during decode.
2. Once the exact ms breakdown is known, attack the largest contributor(s) one commit at a time (each with `check_compact_parity.py` verification + `DEVLOG.md` update).
