# DeepSeek-V4.1-Flash-1214 Decode Optimization Passdown

## Current State & Git Info
- **Worktree:** `C:/Users/erokh/junie-local-project/engine-experiments/wt-dsv41-unsloth`
- **Branch:** `erokhins/unsloth-b13171-dsv41`
- **Latest Commits:**
  - `be59d3734` - `dsv41 : zero-copy comp_k view and vectorized strided dim=2 CUDA concat` (Commit 32)
  - `fb75b649b` - `docs : record single-turn dspark scaling and 100% VRAM hit-rate diagnostic` (Commit 31)
  - `b7cbc7766` - `docs : add single-turn (no repeated T2) benchmarking rule to AGENTS.md` (Commit 30)
  - `c5602dd52` - `docs : update PASSDOWN-decode.md with Commits 25-28 and dspark handoff` (Commit 29)
  - `640ab7663` - `cpu : add AVX-512 i-quant dot products and multi-token IQ2_S/IQ2_XS kernels` (Commit 28)
- **Repo Rules (`AGENTS.md`):**
  - Every change must be an atomic commit with its own corresponding entry in `DEVLOG.md` (problem, changes, measurements, parity). Use ASCII only and `Assisted-by:` trailer. Ask user confirmation before `git commit`.
  - **Do NOT focus on or optimize for repeated-request Turn 2 (T2) benchmarks**: in real life requests are never repeated. Always measure realistic single-turn / first-turn decode (`req_50k.json` T1 and `req_32k.json` T1).
- **Hardware:** Windows 11 RTX 5090 (32,606 MiB VRAM, `sm_120`, 1,792 GB/s HBM3e, `asyncEngineCount=1`, uncached DDR5-backed WDDM H2D peak `41.0 GB/s` = `38.2 GiB/s`) + Ryzen 9 9950X3D (16C/32T Zen 5 AVX-512, `67-70 GB/s` 2-channel DDR5 shared between CPU and PCIe DMA) + 192 GiB DDR5.
- **Target Model:** `models/deepseek-v4.1-flash-1214/UD-IQ2_XXS/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf` (40 layers, `n_embd=5120`, `n_expert=384`, `n_expert_used=6`, 149.6 GiB routed experts 100% pinned in RAM via `LLAMA_MOE_CACHE_PIN_FRAC=0.82` = `9.74 MiB/expert`: 15L `iq2_s`, 15L `iq3_xxs`, 6L `iq2_xs`, 3L `iq2_xxs`, 1L `q2_K`; 7.36 GiB dense on GPU; 125.9 GiB Engram lazy-mmap on NVMe).
- **Drafter:** `engine-experiments/tmp/dspark_exp_q2k.gguf` (`4,902 MiB`, Q2_K experts + Q8_0 dense/Markov/attn; `650 MiB` VRAM with `-cmoed`, `~8.9 ms/step` draft, `n_draft=3` default).
- **Build Command:** `cmd //c "engine-experiments\tmp\build_target.bat engine-experiments\wt-dsv41-unsloth llama-server"` (MSVC 19.44, CUDA 13.4, Ninja, `/arch:AVX512`).

## Benchmark, Profiling & Parity Commands (run from `C:/Users/erokh/junie-local-project`)
- **Single-Turn T1 Decode Benchmark (use this, NOT T2):** `bash engine-experiments/tmp/run_t1_exp.sh <tag> <moe_mib> [extra args...]`
  - Winning single-turn flags (`req_50k.json` T1, 43.6k ctx, 146 tok): `bash engine-experiments/tmp/run_t1_exp.sh <tag> 17200 -md engine-experiments/tmp/dspark_exp_q2k.gguf --spec-draft-n-max 5 --spec-draft-p-min 0.55`
  - Long single-turn trace (`req_32k.json` T1, 28.5k ctx, 512 tok): prefix with `REQ_PATH="C:/Users/erokh/junie-local-project/engine-experiments/traces/replays/req_32k.json"`
  - Add `LLAMA_DSV41_PROF_DECODE=1` for undistorted 50-step wall-clock breakdown (`sched`, `moe_copy`, `engram`, `cuda_graph`).
  - Add `GGML_CUDA_PROF_OPS=2 GGML_CUDA_PROF_OPS_SPLITS=41 GGML_CUDA_PROF_OPS_EVERY=2050` (with `--moe-cache-cpu-share 0.0`) or `SPLITS=81 EVERY=4050` (`cs=0.45`) for CUDA-event per-op GPU timing (disables CUDA graphs).
- **Parity Check (must match 64/64 tokens):** `bash engine-experiments/tmp/run_measure.sh 65536 17500 0 python engine-experiments/tmp/check_compact_parity.py cmp engine-experiments/tmp/par_out.json engine-experiments/tmp/par_ref.json`

## Verified Measurements (`req_50k.json`, T2 = 512 tok @ 43.6k ctx, `21,458 MiB` MoE cache)

| Commit / Config | T1-50k | T2-512 | Verify (`n=200`) | `copy_wt` | `cpu_run` | `tg=64` (1-tok) | Parity |
|---|---:|---:|---:|---:|---:|---:|---|
| Pre-session (`d00ac96d9`, `cs=0.45`) | `30.26 t/s` | `35.13 t/s` | `75.27 ms` | `33.04 ms` | `38.23 ms` | `20.26 t/s` | `64/64` |
| Commit 25 (`65e444416`, `cs=0.00` pure PCIe) | `29.04 t/s` | `34.55 t/s` (+8.4%) | `75.8 ms` (-7.3 ms) | `75.27 ms` | `0.00 ms` | `20.26 t/s` | `64/64` |
| Commit 26 (`d5697b5ec`, 2-pass full DMA, `cs=0.45`) | `31.51 t/s` | `36.38 t/s` (+3.7%) | `~72.1 ms` | - | - | `20.88 t/s` | `64/64` |
| Commit 27 (`135bd38b7`, broadcast `raw_k` + `uint4` concat, `cs=0.45`) | `33.04 t/s` | **`39.05 t/s`** (+7.3%) | `67.88 ms` | `24.30 ms` | `39.67 ms` | `21.37 t/s` | `64/64` |
| **Commit 28 (`640ab7663`, AVX-512 i-quants + `IQ2_S`/`IQ2_XS` multi, `cs=0.45`)** | **`33.05 t/s`** | `37.47 t/s`* | **`64.69 ms`** (-4.7%) | **`24.15 ms`** | **`36.24 ms`** | **`21.55 t/s`** | **`64/64`** |

*\*Commit 28 note: 512-bit float reduction order shifted 1 token late in T2-512, changing draft acceptance `3.12 -> 3.02` (+5 extra verify steps). Per-step verify time dropped `67.88 -> 64.69 ms/step` (`-3.19 ms/step`, `-4.7%`), and prefill `pp=41565` rose `3189.4 -> 3350.7 t/s` (`+5.1%`).*

## Current Bottleneck Profile (Post-Commit 28, `cs=0.45`, `n=200`)
- **`copy_wt = 24.15 ms/step`** (down from `33.04 ms`): now essentially the pure serial Attention+Router floor (`moe_copy` itself is only `1.28 ms`, `up_submit = 0.35 ms`).
- **`cpu_run = 36.24 ms/step`** (overlapped with `gate+up+down` PCIe H2D via 2-pass full DMA): `989 MiB` PCIe + `832 MiB` CPU = `1,821 MiB` (`1.91 GB`) in `36.24 ms` = **`~52.7 GB/s`** sustained out of `67-70 GB/s` 2-channel DDR5 ceiling.
- Decode compute buffer VRAM dropped `154.33 -> 88.33 MiB` (`-66 MiB` freed).
- Commit E (150 GiB `[gate|up|down]` RAM repack) was intentionally skipped: at `cs=0.45`, PCIe H2D is 100% hidden behind `cpu_run`, so repacking would save `0 ms/step`.

## Single-Turn `dspark` Diagnosis & 100% VRAM Hit-Rate Floor (Post-Commit 30, No T2)

All measurements below are realistic **single-turn / first-turn (T1) only** (per `AGENTS.md`, no repeated T2).

### 1. Real Single-Turn `dspark` Scaling (`req_50k.json` T1 @ 43.6k ctx, `cs=0.45`)
- **No-drafter (`22,143 MiB` cache, `k=1`):** `24.77 t/s` (`40.37 ms/tok`), `hit=74.5%`, `61.2` misses/step (`392 MiB/step` PCIe).
- **Verify batch size scaling (`-cmoed`, `21,458 MiB` cache, `p_min=0`):**
  - `k=2 (n_max=1)`: `28.80 t/s`, `mean_acc=1.88`, `121.5` misses/step (`1.99x`), `draft=7.40 ms`, `verify=58.0 ms`
  - `k=3 (n_max=2)`: `30.40 t/s`, `mean_acc=2.80`, `178.4` misses/step (`2.92x`), `draft=11.82 ms`, `verify=80.3 ms`
  - `k=4 (n_max=3)`: `30.21 t/s`, `mean_acc=3.20`, `231.0` misses/step (`3.77x`), `draft=12.96 ms`, `verify=93.0 ms`
  - `k=5 (n_max=4)`: `31.93 t/s`, `mean_acc=4.03`, `293.9` misses/step (`4.80x`), `draft=17.45 ms`, `verify=108.7 ms`
  - `k=6 (n_max=5)`: `33.24 t/s`, `mean_acc=4.68`, `333.3` misses/step (`5.45x`), `draft=19.02 ms`, `verify=121.7 ms`
- **Loss breakdown:**
  1. Distinct missing experts scale `~0.92 * k` (`verify_ms(k) ~= 24 ms + 16.5 ms * k`): cold tail experts barely overlap across tokens, so every rejected draft token wastes `~16.5 ms` of DDR5 bandwidth.
  2. `-cmoed` runs `dspark`'s 3 MoE layers (`4.25 GiB` Q2_K) on CPU mmap (`12.9-19.0 ms/step` draft, plus ~3.8s prefill overhead on `req_32k.json`).
  3. Global defaults (`common/common.h:355`) left `n_max=3` and `p_min=0.0`, underusing `dspark`'s trained `block_size=5` and `has_confidence_head=true`.
- **Best single-turn config + Commit 32 (`be59d3734`, zero-copy `comp_k` view + `uint4` strided `dim=2` CUDA `concat`):**
  - Config: GPU-resident `dspark_exp_q2k`, `17,164 MiB` cache, `--spec-draft-n-max 5 --spec-draft-p-min 0.55`, `cs=0.45`.
  - `req_50k.json` T1 (146 tok @ 43.6k ctx): **`36.89 t/s`** (`27.11 ms/tok`, `pp=1976.3 t/s`, `acc=86.2%`, `mean_acc=4.39`, `draft=1.93 ms/step`, **`+22.1%`** vs old `n_max=3 -cmoed`, **`1.49x`** vs no-draft).
  - `req_32k.json` T1 (512 tok @ 28.5k ctx): **`41.16 t/s`** (`24.30 ms/tok`, `pp=1875.3 t/s`, `acc=78.4%`, `mean_acc=3.64`, `draft=1.83 ms/step`) vs `40.79 t/s` pre-Commit-32, `39.50 t/s` (`pp=1494 t/s`) old `-cmoed n_max=3`, and `29.85 t/s` no-draft (`21,889 MiB`).
  - Parity: `64/64` exact (`max_lp_diff=0.057666`, `mean_lp_diff=0.001928`).
  - Note: caching `comp_k` across layers regressed `-5.2%` because `ggml_backend_sched` had to preserve/copy the `21.3 MiB` tensor across GPU+CPU splits; passing the strided view directly to vectorized `concat_dim2_row_strided_ne1_1<uint4>` avoided cross-split lifetime and eliminated all 38 `21.3 MiB` `ggml_cont` copies (`-1.82 GB/step` HBM3e).

### 2. 100% VRAM Hit-Rate Floor Diagnostic (`LLAMA_MOE_FORCE_HIT=1`, `0` misses, `0` PCIe, `0` CPU experts)
- Wall-clock step (`LLAMA_DSV41_PROF_DECODE=1`, CUDA graphs ON, `req_50k.json` 43.6k ctx):
  - `k=1, cs=0.00` (41 splits): **`16.12 ms/step`** (`56.7 t/s`, `copy_wt=15.75`, `gpu_launch=0.21`, `copy_inp=0.16`) -> only ~38-42% of RTX 5090 `1,792 GB/s` HBM3e (`~10.9 GB` read should be `~7.3 ms`).
  - `k=1, cs=0.45` (121 splits): **`20.38 ms/step`** (`+4.26 ms`: `copy_wt=17.14`, `cpu_run=1.53`, `gpu_launch=0.84`, `copy_inp=0.50`).
  - `k=2, cs=0.45`: **`22.15 ms/step`** (`copy_wt=18.39`, `cpu_run=2.04`).
  - `k=4, cs=0.45`: **`27.43 ms/step`** (`copy_wt=21.79`, `cpu_run=3.35`).
  - `k=6, cs=0.45`: **`32.92 ms/step`** (**2.04x** `k=1`! `copy_wt=25.09`, `cpu_run=4.54`, `gpu_launch=1.86`, `copy_inp=1.06`).
- Per-op CUDA profile (`GGML_CUDA_PROF_OPS=2`, `cs=0.00`, 100% VRAM hit, `k=1` vs `k=6`):
  - `MUL_MAT`: `9.07 -> 11.64 ms/step` (dense 7.36 GiB only hitting ~42% HBM3e).
  - `MUL_MAT_ID`: `4.49 -> 8.81 ms/step` (`ffn_moe_down` runs `80` times/step = 2 per layer via `use_2p`; `slot_map_2p` already writes `-1` and `mmvq.cu:917` skips `id < 0`).
  - **`FLASH_ATTN_EXT`: `2.00 -> 6.02 ms/step` (3.0x blowup at `k=6`!).**
  - Glue ops (`ADD + CONCAT + CONT + GET_ROWS`): `4.70 -> 7.04 ms/step` (`ADD:ffn_moe_down_merged` `0.36 -> 1.28 ms`, `CONT` `1.66 ms` -> partially fixed in Commit 32, `CONCAT` `1.88 ms`).
  - Empty CPU-split overhead at `cs=0.45`: `+7.25 ms/step` at `k=6` (`cpu_run=4.54`, `copy_inp=1.06`, `gpu_launch=+1.65`) even with 0 CPU experts.

## Immediate Next Step & Full Potential Optimization Backlog

### Immediate Next Step: Fix #2 (`FLASH_ATTN_EXT` `DKQ=512, DV=512, ncols=64` tuning)
- **File:** `ggml/src/ggml-cuda/fattn-mma-f16.cuh:90` (`ggml_cuda_fattn_mma_get_config_ampere`, which `sm_120` uses via line 266) and line `2255` (`V_is_K_view`).
- **Root cause:** At 43.6k ctx decode (`ci.kq_mask` is `I32`, `use_kv_rows=true`, `n_group=8`), `FLASH_ATTN_EXT` runs `ncols1=8, ncols2=8, ncols=64` with `nthreads=256, occupancy=1, nbatch_fa=32, nstages=1, Q_in_reg=false` (zero `cp.async` double-buffering, `max_blk_sm=1`, and `V_is_K_view=false` even though DSV41 MLA has `V == K`!).
- **What to test:**
  1. `nstages = 2` + `Q_in_reg = true` for `(512, 512, 64)` (`nbytes_shared_total = max(65 KiB, 33.6 KiB) = 65 KiB`, fits easily in `sm_120`'s 100 KiB smem), plus check `nbatch_fa = 64` and `nthreads = 128, occupancy = 2` variants.
  2. Check enabling `V_is_K_view` when `DKQ == 512 && DV == 512 && V == K` (avoid reloading `K` twice from HBM3e).
  3. Measure on `req_50k.json` T1 + `req_32k.json` T1 (`run_t1_exp.sh`) and `FORCE_HIT=1` `CUDA_PROF_OPS`, plus `64/64` parity.

### Other Potential Optimizations Discussed This Iteration
1. **Eliminate 38x `21.5 MiB` `k_all = ggml_concat(raw_k, comp_k, 2)` copy (`src/models/deepseek41.cpp:1138`):** Commit 32 removed the 38x `ggml_cont(comp_k)` copies, but `k_all` still copies `21.5 MiB` x 38 layers (`1.63 GB/step` HBM3e at 43.6k ctx, scaling linearly with context!) just to prepend `0.25 MiB` of per-layer `raw_k` to `21.3 MiB` of shared `comp_k`. Passing `raw_k` + `comp_k` directly to `kv_rows` FA (or gathering only the `<= 4,352` active `kv_rows`) would eliminate this completely.
2. **Investigate empty CPU-split overhead (`+7.25 ms/step` at `k=6`, `+4.26 ms` at `k=1`):** At `cs=0.45` with `0` CPU experts (`FORCE_HIT=1`), `cpu_run` burns `4.54 ms`, `copy_inp` burns `1.06 ms`, and `gpu_launch` adds `+1.65 ms` (121 splits vs 41). Profile where the `4.54 ms` inside `cpu_run` goes when `cpu_map` is all `-1` (e.g., threadpool wakeups, activation quantization/copies, `ggml_backend_sched` overhead) and skip empty CPU splits cleanly.
3. **Investigate `k=1` dense `MUL_MAT` HBM3e utilization (`9.07 ms` for `7.9 GB` = ~42% of RTX 5090 `1,792 GB/s`):** Check which dense `MUL_MAT` nodes (`attn_out`, `hc_mixes`, `attn_wo_a`, `ffn_moe_logits`, `ffn_shexp`, `ffn_gate`/`ffn_up`) are underutilizing HBM3e (small `M`/`N`, un-fused Q/K/V or gate/up, or quant kernel choice).
4. **Skip empty Pass 2 in `use_2p` (`src/llama-moe-cache.cpp:4650, 4712`):** Even when `fills.empty()` on a layer, Pass 2 still launches 3 empty `MUL_MAT_ID` kernels + `ADD:ffn_moe_down_merged` (`1.28 ms/step` at `k=6`).
5. **`dspark` VRAM & ergonomics optimizations:**
   - Quantize `models/deepseek-v4.1-flash-1214/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf` routed experts to `IQ2_XS`/`IQ2_XXS` (`~3.0-3.3 GiB` vs `4.25 GiB` `Q2_K`, keeping dense/attn/Markov `Q8_0`): keeps `1.8 ms/step` GPU draft while returning `~1.0-1.2 GiB` VRAM to the target MoE cache (verify acceptance doesn't drop).
   - Mitigate redundant CUDA graph captures on variable `k` when `--spec-draft-p-min 0.55` is active (`+359` extra captures on T1: `248 -> 607`).
   - Default `dspark` `n_max` to `block_size` (5) when `--spec-draft-n-max` is not explicitly set (using existing `params.draft.n_max_set` in `common/speculative.cpp`).
   - Re-evaluate `LLAMA_MOE_CACHE_COLD_CPU` (enabled `+4.2%` on no-draft T1 `24.77 -> 25.81 t/s`, neutral on 512-tok `dspark`) if optimizing short/no-draft cold T1.
