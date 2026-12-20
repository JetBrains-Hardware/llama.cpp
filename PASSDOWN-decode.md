# DeepSeek-V4.1-Flash-1214 Decode Optimization Passdown

## Current State & Git Info
- **Worktree:** `C:/Users/erokh/junie-local-project/engine-experiments/wt-dsv41-unsloth`
- **Branch:** `erokhins/unsloth-b13171-dsv41`
- **Latest Commits:**
  - `HEAD` (Commit 54) - `dsv41 : overlap decode Engram NVMe prefetch and gather per layer`
  - `a2d8f9862` (Commit 53) - `dsv41 : overlap shared expert ffn_shexp inside Split 3*il+1 before dma.ready`
  - `c00feb542` (Commit 52) - `docs : add Step-2 emulation, Shared Expert overlap, and 10-item execution queue`
  - `13caaa9a2` - `docs : clarify table reconciliations and legends in BOTTLENECK-AUDIT-decode.md` (Commit 51)
  - `f440cd999` - `docs : add BOTTLENECK-AUDIT-decode.md (CUPTI GPU floor & DDR5/PCIe saturation audit)` (Commit 50)
  - `e260f5229` - `docs : update PASSDOWN-decode.md with post-Commit-47 bottleneck re-audit handoff` (Commit 49)
  - `9b03c3f6e` - `docs : update PASSDOWN-decode.md with Commit 47 prefill-prepared MoE cache results` (Commit 48)
  - `06076ad78` - `moe-cache : prefill-prepared cache seeding and balanced cold-start CPU share` (Commit 47)
  - `4f78d5dcd` - `moe-cache : add slack-aware per-layer prefetch budgeting for CPU predictor` (Commit 45)
  - `6b8b965a4` - `docs : add PREFETCH-DMA-AUDIT-decode.md (Head-vs-Tail, WDDM overlap, DDR5 utilization)` (Commit 44)
  - `9441774ff` - `docs : update PASSDOWN-decode.md with Commit 41-42 results and L-2/PCIe handoff` (Commit 43)
  - `0677d21de` - `moe-cache : add opt-in CPU cross-layer predictor with reserved prefetch slots` (Commit 42)
  - `2d9644a8e` - `docs : add ROOFLINE-decode.md with T1 VRAM, timing, roofline, and Belady cache analysis` (Commit 41)
  - `7c6cf678c` - `cuda : add split-K float4 F32 mmvf and tune sm_120 mmq-few crossover` (Commit 39)
- **Repo Rules (`AGENTS.md`):**
  - Every change must be an atomic commit with its own corresponding entry in `DEVLOG.md` (problem, changes, measurements, parity). Use ASCII only and `Assisted-by:` trailer. Commit automatically once an atomic change is verified and ready (do not ask before `git commit`; still ask before `git push` / PR actions).
  - **Do NOT focus on or optimize for repeated-request Turn 2 (T2) benchmarks**: in real life requests are never repeated. Always measure realistic single-turn / first-turn decode (`req_50k.json` T1 and `req_32k.json` T1).
- **Hardware:** Windows 11 RTX 5090 (32,606 MiB VRAM, `sm_120`, 1,792 GB/s HBM3e, `asyncEngineCount=1`, uncached DDR5-backed WDDM H2D peak `41.0 GB/s` = `38.2 GiB/s`) + Ryzen 9 9950X3D (16C/32T Zen 5 AVX-512, `67-70 GB/s` 2-channel DDR5 shared between CPU and PCIe DMA) + 192 GiB DDR5.
- **Target Model:** `models/deepseek-v4.1-flash-1214/UD-IQ2_XXS/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf` (40 layers, `n_embd=5120`, `n_expert=384`, `n_expert_used=6`, 149.6 GiB routed experts 100% pinned in RAM via `LLAMA_MOE_CACHE_PIN_FRAC=0.82` = `9.74 MiB/expert`: 15L `iq2_s`, 15L `iq3_xxs`, 6L `iq2_xs`, 3L `iq2_xxs`, 1L `q2_K`; 7.36 GiB dense on GPU; 125.9 GiB Engram lazy-mmap on NVMe).
- **Drafter:** `engine-experiments/tmp/dspark_exp_iq2xxs.gguf` (`4,059 MiB`, IQ2_XXS routed experts + Q8_0 dense/attn + BF16 Markov + F32 hc_fn; saves `844 MiB` VRAM vs `dspark_exp_q2k.gguf` `4,902 MiB`, raising target MoE cache to `18,418 MiB`). Alternatives: `dspark_exp_iq2xs.gguf` (`4,464 MiB`, `18,014 MiB` cache), `dspark_exp_iq2s.gguf` (`4,869 MiB`), `dspark_exp_iq1m.gguf` (`3,552 MiB`).
- **Build Command:** `cmd //c "engine-experiments\tmp\build_target.bat engine-experiments\wt-dsv41-unsloth llama-server"` (MSVC 19.44, CUDA 13.4, Ninja, `/arch:AVX512`).

## Benchmark, Profiling & Parity Commands (run from `C:/Users/erokh/junie-local-project`)
- **Single-Turn T1 Decode Benchmark (use this, NOT T2):** `bash engine-experiments/tmp/run_t1_exp.sh <tag> <moe_mib> [extra args...]`
  - Winning single-turn flags (`req_50k.json` T1, 43.6k ctx): `bash engine-experiments/tmp/run_t1_exp.sh <tag> 18450 -md engine-experiments/tmp/dspark_exp_iq2xxs.gguf --spec-draft-p-min 0.55`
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

## Completed This Session (Commits 34-35) & Negative Results

### Commit 34 (`6fbca18be`): `DKQ=512, DV=512` MMA FlashAttention Tuning + Runtime `V_is_K_view`
- **File:** `ggml/src/ggml-cuda/fattn-mma-f16.cuh`
- **Key findings:**
  - `nstages=2, Q_in_reg=true` on `(512, 512, 64)` regressed prefill (`-3.3%`, `54.30 ms/step`) due to register spilling (`128 Q_B + 128 VKQ_C = 256 > 255` regs/thread).
  - DSV41 decode at `k=6` takes the `gather` path (`Q->ne[1]=1` -> `ncols1=1, ncols2=8`, `ncols=8`), while prefill takes `use_kv_rows` (`Q->ne[1]=8` -> `ncols1=8, ncols2=8`, `ncols=64`). Both pass `V == K` (`k_all`), yet `V_is_K_view` was hardcoded to `DKQ == 576` and `nbatch_K2` was `128`.
- **Changes:** Set Ampere/Blackwell `(512, 512)` configs to `nbatch_K2=256, nbatch_V2=256` (`ncols=8`: `64 thr, occ=3, nbatch_fa=32, Q_in_reg=true`, `32.9 KiB` smem; `ncols=16/32`: `Q_in_reg=true, occ=2`; `ncols=64`: `256 thr, occ=1, Q_in_reg=false`, `99.97 KiB` smem) and enabled `V_is_K_view=true` at runtime when `DKQ==512 && DV==512 && type_K==type_V && nstages<=1` and `V` aliases `K`.
- **Measurements (RTX 5090, single-turn T1, GPU `dspark_exp_q2k`, `17,164 MiB` cache):**
  - `GGML_CUDA_PROF_OPS=2` (`req_50k.json`, `k=6`, `cs=0.0`): decode `FLASH_ATTN_EXT` `3.14 -> 1.95 ms/41-splits` (`5.92 -> 3.66 ms/target-step`, **`-38.2%` / `1.62x` faster**, `-2.26 ms/step`); prefill `FLASH_ATTN_EXT` `53.90 -> 38.46 ms/41-splits` (`3.31 -> 2.15 ms/layer`, **`1.54x` faster**).
  - `req_32k.json` T1 (28.5k ctx, 512 tok, `p_min=0.55`, `cs=0.45`): **`41.69 t/s`** (`mean_acc=3.54`, `copy_wt=21.22-21.61 ms/step` vs `24.15 ms/step`) and `41.15 t/s` (`mean_acc=3.52`) vs `41.16 t/s` (`mean_acc=3.64`) pre-Commit-34 (~3.3-4.1% faster per verify step).
  - `req_50k.json` T1: prefill `pp=43559` `1976.3 -> 2075.9 t/s` (`+5.0%`, `-1.06 s`). Note: fp16 K-reduction order shift (`nbatch_K2: 128 -> 256`) flipped 1 borderline token late in greedy `req_50k.json`, ending at 107 tokens (`mean_acc=4.08`, `32.17 t/s`) vs 146 tokens.
  - Parity (`check_compact_parity.py`): **`64/64` exact** (`max_lp_diff=0.102183`, `mean_lp_diff=0.003423`).

### Commit 35 (`8c60f563b`): Default `--spec-draft-n-max` to `dflash.block_size` for Anchor-First DSpark Drafts
- **Files:** `common/speculative.h`, `common/speculative.cpp`, `common/arg.cpp`
- **Changes:** Added `common_speculative_default_n_max_from_gguf(path)` (reads `dflash.sample_from_anchor == true` + `dflash.block_size`) and applied it in `common/arg.cpp` when `!params.speculative.draft.n_max_set` before target/draft context creation (so backend sampling sizes `n_outputs_max` to `block_size + 1 = 6`).
- **Measurements:** `req_32k.json` T1 without `--spec-draft-n-max` (`--spec-draft-p-min 0.55` only) logged `defaulting --spec-draft-n-max to 5 from draft model metadata (was 3)` and matched explicit `--spec-draft-n-max 5` (`pp=1912.9 t/s`, `tg=40.38 t/s`, `acc=355/466 = 76.2%`, `mean_acc=3.52`). Parity: **`64/64` exact**.

### Commit 37 (`4f2007192`): Cache `ggml_gallocr` Allocation Plans Across Graph Topologies (Priority #1)
- **Files:** `ggml/include/ggml-alloc.h`, `ggml/src/ggml-alloc.c`, `ggml/src/ggml-backend.cpp`
- **Root cause found:** With `moe_cache` active (`gf_small` disabled) and variable verify batch size `k=1..6`, `sched_graph_realloc` fired `17` times on `req_32k.json` T1. Whenever the graph topology briefly switched away from `n_nodes=6596` (compressed-KV block write or `k=1`) and returned on a smaller `k` (`k=2` or `k=3`), `ggml_gallocr_reserve_n` overwrote `galloc->node_allocs` with the smaller `k`'s sizes (`max=40960` instead of `122880`), forcing repeated re-reservations as `k` climbed back up (`k=2 -> 4 -> 5 -> 6`) and shifting every compute-buffer `data` pointer across all 40 layers (up to `3.0x` offset jumps). Note: `GGML_CUDA_GRAPH_STABLE_MIN_FREE_MB=256 GGML_CUDA_GRAPH_STABLE_VARIANTS=8` had zero effect (`3,116` vs `3,115` captures) before stabilizing `ggml_gallocr` and almost zero effect (`1,741` vs `1,747`) after, because each `(split, k)` already gets its own `graph_key`.
- **Changes:** Added an 8-slot LRU plan cache (`GGML_GALLOCR_MAX_PLANS = 8`) inside `ggml_gallocr` for non-shared allocators keyed by `(n_nodes, n_leafs, generation, node_buffer_ids, leaf_buffer_ids)` + `ggml_gallocr_alloc_graph_n(...)` (O(1) pointer swap), tried in `ggml_backend_sched_alloc_splits` before falling back to `ggml_gallocr_reserve_n`.
- **Measurements (RTX 5090, single-turn T1, GPU `dspark_exp_q2k`, `17,164 MiB` cache, `--spec-draft-p-min 0.55`, `cs=0.45`):**
  - `req_32k.json` T1 (28.5k ctx, 512 tok, `acc=355/466 = 76.2%`, `mean_acc=3.52`):
    - `sched_graph_realloc` (`n_same`): `17 -> 3` (`-82%`; remaining 2 decode reallocs are `dsv4_hca_kq_mask` crossing 256-token `n_kv` boundaries).
    - `PROF_DEC cuda_graph` (`calls=16000`): `launch` `10,044 -> 12,802` (`+27.5%`), `capture` `3,115 -> 1,747` (`-43.9%`), `direct` `2,841 -> 1,451` (`-48.9%`).
    - `gpu_launch`: `13.54 / 6.49 / 6.87` (avg `8.97 ms/step`) -> `8.80 / 3.70 / 2.99` (avg `5.16 ms/step`, `-3.81 ms/step`, steady-state `2.99 ms/step`).
    - Decode speed: `37.72 - 40.10 t/s` (`13.55 - 12.74 s`) -> **`41.52 - 41.53 t/s`** (`12.30 - 12.31 s`, `pp=1929.0 t/s`).
  - `req_50k.json` T1 (43.6k ctx, 107 tok, `acc=80/102 = 78.4%`, `mean_acc=4.08`): `31.61 t/s` (`3.35 s`, `pp=1696.0 t/s`).
  - Parity (`check_compact_parity.py`): **`64/64` exact** (`max_lp_diff=0.102183`, `mean_lp_diff=0.003423`, `pp=3461.1 t/s`, `tg=21.62 t/s`).

### Negative Result (Reverted, Do Not Retry Same Approach)
- **CPU `MUL_MAT_ID` dead-slot skip + parallel `dst` `memset` (`ggml/src/ggml-cpu/ggml-cpu.c`):** Skipping quantization of dead `-1` rows and parallelizing `memset` of `-1` slots across 16 threads regressed `req_32k.json` T1 (`41.15 -> 38.27 t/s`) and `tg=64` (`21.40 -> 20.49 t/s`) due to cross-core L2 cache invalidations/snoops and DDR5 write contention with active PCIe H2D DMA. Reverted.

## Completed: Priority #2 & #3 (Commit 39 `7c6cf678c`)

### Priority #2: Dense `MUL_MAT` HBM3e Utilization (`ggml/src/ggml-cuda/mmvf.cu`, `ggml/src/ggml-cuda/mmq-few.cu`)
- **Root causes found:**
  - `hc_mixes` (`(20480, 24)` F32, 80 calls/step) got only `130 GB/s` (7.2% HBM3e): `mmvf` rejected `ne11 > 3`, `mmf` rejected `24 % 32 != 0` (falling back to cuBLAS at `k=4..6`), and `mmvf` launched only 24 blocks across 170 SMs at `k=1..3`.
  - `ffn_moe_logits` (`(5120, 384)` F32, 40 calls/step) got only `399 GB/s` (22% HBM3e): `mmvf` rejected `ne11 > 3`, falling back to 6-12 block `mmf` across 170 SMs.
  - Quantized dense weights (`Q8_0` 27L, `Q6_K`/`Q5_K` 13L) stayed on `mmvq` at `k=2..4` (`mmq-few` `min_ncols` was `Q5_K=3`, `Q6_K=4`, `Q8_0=5`).
- **Changes:** Enabled Blackwell F32 `mmvf` for `ne11 <= 8` when `ne01 * ne11 <= 4096` or `mmf` unsupported; added deterministic `float4` split-K F32 `mmvf` (`k_splits` up to 16 when `ne01 < nsm`, single-kernel `k_splits=1` when `ne01 >= nsm`); lowered `sm_120` `mmq-few` `min_ncols` (`Q5_K: 2`, `Q4_K/Q6_K/Q8_0: 3`).
- **Measurements (`dspark_exp_q2k.gguf`, `17,164 MiB` cache, `--spec-draft-p-min 0.55`, `cs=0.45`):**
  - `req_32k.json` T1 (512 tok @ 28.5k ctx): **`43.00 t/s`** (`11.88 s`, `pp=1922.6 t/s`, `acc=359/468 = 76.7%`, `mean_acc=3.53`, steady-state `copy_wt=19.87 - 21.77 ms/step`) vs `41.52 - 41.53 t/s` (`12.30 s`) in Commit 37 (`+1.47 t/s` / `+3.5%`).
  - `req_50k.json` T1 (99 tok @ 43.6k ctx): `30.05 t/s` (`3.26 s`, `pp=1974.4 t/s`, `acc=73/88 = 83.0%`, `mean_acc=3.92`).
  - Parity (`check_compact_parity.py`): **`64/64` exact** (`max_lp_diff=0.077615`, `mean_lp_diff=0.003065`).

### Priority #3: `dspark` Routed-Expert Quantization with Imatrix
- Generated 9-entry legacy imatrix (`engine-experiments/tmp/dspark_imatrix.dat`) for `blk.{0,1,2}.ffn_{gate,up,down}_exps.weight` and quantized `dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf` (`7,602 MiB`) keeping dense/attn/Markov/hc_fn at `Q8_0`/`BF16`/`F32`:
  - `dspark_exp_iq2s.gguf` (`4,869 MiB`, `17,214 MiB` cache): `req_32k.json` T1 `42.75 t/s` (`acc=83.0%`, `mean_acc=3.69`).
  - `dspark_exp_iq2xs.gguf` (`4,464 MiB`, `18,014 MiB` cache): `req_32k.json` T1 **`44.32 t/s`** (`11.53 s`, `pp=1950.1 t/s`, `acc=79.5%`, `mean_acc=3.64`, `hit=69.8%`); `req_50k.json` T1 `29.51 t/s` (`3.32 s`, `pp=2095.3 t/s`, `acc=75.0%`, `mean_acc=3.77`).
  - **`dspark_exp_iq2xxs.gguf` (`4,059 MiB`, `-844 MiB` vs Q2_K, `18,418 MiB` cache -- winner):** `req_32k.json` T1 **`44.92 - 45.09 t/s`** (`11.33 - 11.38 s`, `pp=1914 - 1953 t/s`, `acc=362/443 = 81.7%`, `mean_acc=3.70`, `hit=70.6%`, `misses=27,942`, `up_tot=155,123 MiB`, `510 MiB` free VRAM); `req_50k.json` T1 `29.65 t/s` (`3.30 s`, `pp=1727.4 t/s`, `acc=74.2%`, `mean_acc=3.77`, `hit=56.7%`).
  - `dspark_exp_iq1m.gguf` (`3,552 MiB`, `-1,350 MiB` vs Q2_K, `18,566 MiB` cache): `req_32k.json` T1 `42.44 t/s` (`acc=77.2%`, `mean_acc=3.52`, `hit=70.7%`, `n=150 total=60.59 ms/step`).

### Completed This Session: Roofline Analysis (`ROOFLINE-decode.md`, Commit 41) & CPU Cross-Layer Predictor (`0677d21de`, Commit 42)
- **`ROOFLINE-decode.md` (Commit 41 `2d9644a8e`):** Full verified accounting of all `32,606 MiB` decode VRAM (`30,545.74 MiB` explicit `llama.cpp` + `956.26 MiB` CUDA/cuBLAS + `172.00 MiB` CUDA graph pool + `418.00 MiB` WDDM + `514.00 MiB` free), per-stage wall-clock (`PROF_DEC`) and GPU kernel (`CUDA_PROF_OPS=2`) timings, RTX 5090 roofline (`0.19 ms/step` compute floor, `1,792 GB/s` GDDR7, `41.0 GB/s` WDDM PCIe H2D, `67-70 GB/s` 2-ch DDR5), and Belady's MIN offline cache simulation (`1,842` slots = `11.99%` of 15,360 experts):
  - `req_32k` T1: Pure LRU `66.55%`, Live CRF-LRFU (`cs=0.45`) `70.61%`, Belady MIN `82.03%` (`-39.0%` misses, `68.9-77.1 t/s` engine ceiling), Compulsory cold-start floor `91.10%` (`8,445` distinct experts).
  - `req_50k` T1: Pure LRU `55.91%`, Live CRF-LRFU `56.67%`, Belady MIN `68.63%`, Compulsory cold-start floor `71.46%` (`91.0%` of Belady misses are unavoidable cold-start compulsory misses).
  - Strata `STRATA_ADAPT_FETCH` (`d=0.7/4..0.95/4`) simulated on exact traces scored `69.88% / 52.83%`, slightly below live CRF-LRFU (`70.61% / 56.67%`) because DeepSeek-V4.1 has strong short-term recency locality and `cs=0.45` already acts as a cold-miss admission filter.
- **CPU Cross-Layer Predictor + Reserved Prefetch Slots (Commit 42 `0677d21de`, `LLAMA_MOE_CPU_PF=1`, default OFF):**
  - Pre-scales `ffn_gate_inp[il+1]` by `ffn_norm[il+1] / ffn_norm[il]` into per-row INT8 (`73.1 MiB` total for 39L -> fits 100% in 9950X3D's 96 MiB 3D V-Cache L3), runs AVX-512 VNNI (`_mm512_dpbusd_epi32`) on a dedicated background thread (`avg_pred = 474 us/layer`, `bg_wait = 0.00 ms`, zero GPU ops), and prefetches into `P` dedicated non-evicting reserved slots (`O(1)` slot swap on hit, zero eviction on wrong guess).
  - `req_32k` T1 (`r1 m2`, `SLOTS=2`, `cs=0.45`): hit `70.6% -> 76.3%` (`+5.7 pp`, `-5,047` misses, `84.2%` prec), `cpu_run` `37.82 -> 29.02 / 24.78 ms` (`n=100 / 150`), `total` `66.01 -> 63.29 / 56.98 ms` (`copy_wt` `22.17 -> 28.14 / 26.88 ms`), `41.80 t/s` (`mean_acc=3.43` vs `3.70`); `req_50k` T1: hit `56.7% -> 62.6%` (`+5.9 pp`, `88.8%` prec), `29.65 -> 29.85 t/s`.
  - Negative result: `MODE=2` (CPU L3 `_mm_prefetch` only) regressed `44.92 -> 43.17 t/s` (`cpu_run` `+2.0 ms/step`) due to L3/DDR5 contention with the 16 AVX-512 worker threads.
  - Parity (`check_compact_parity.py`, `LLAMA_MOE_CPU_PF=1`): **`64/64` exact**.

### Completed This Session: Multi-Horizon Head-vs-Tail, Pass-1 Overlap & DDR5 Utilization Audit (`PREFETCH-DMA-AUDIT-decode.md`, Commit 44)
- **Head vs Tail multi-horizon prediction (`L-1`, `L-2`, `L-3`, exact INT8 VNNI, zero cache perturbation):**
  - Real layer `L` router score margin `#1-#2` is **`0.389 - 0.425`**, while `#6-#7` (top-6 cutoff) is only **`0.049 - 0.051`** (`7.7x - 8.7x` tighter).
  - On `req_32k` T1 misses (`pr<=5`), Head `#1` recall is **`93.5%` (`L-1`) / `88.8%` (`L-2`) / `84.0%` (`L-3`)** and Head `#2` is **`84.2%` / `76.0%` / `68.5%`**, vs Tail `#6` at `33.8%` / `28.2%` / `24.9%`. Tail `#5-#6` miss 2.0x more often (`26.9-32.8%` vs `16.5%`) and make up `44.5%` of all misses.
  - At `L-1 pr==0`, **`73.0%`** of predicted misses land in Head `#1-#2`, **`86.6%`** in Top-6, and **`89.5%`** in Top-10 (`8.6%` Far `#17+`); at `L-1 pr<=5`, `48.6%` hit Top-6 + `15.5%` land in boundary `#7-#10` (`64.1%` Top-10).
- **Execution path & Pass-1 vs PCIe H2D overlap (direct GPU CUDA timing events, graphs ON):**
  - `cpu_pf` already runs asynchronously on a background thread immediately after `dma.submit()` (`avg_pred=396 us/L`, `bg_wait=0.00 ms/39L`, 100% hidden behind `fills` DMA). Moving `L-2` prediction after Pass 1 would start it later and still serialize behind `fills` on RTX 5090's single H2D copy engine (`asyncEngineCount=1`).
  - **Pass 1 vs `fills` DMA overlap is `0.0%` across all `21,151` measured DMA layers** (`p1_s = dma_e + 0.002 ms` across baseline, `CPU_PF=1`, `wait_start=true`, `H2D_BATCH=0`, WDDM flush after Pass 1, and `req_50k`). `dma.submit()` is async on host (`copy_wt=22.45 ms < dma=42.79 ms`); Windows 11 WDDM 3.2 serializes `dma.queue` H2D ahead of `main_stream` Pass 1 (`~6.0 ms/step` overhang past `cpu_run`).
- **PCIe H2D duty cycle & Per-Verification-Step DDR5 Utilization (`68.5 GB/s` 2-channel ceiling):**
  - Contended PCIe H2D BW is `25.7 - 26.4 GB/s`; PCIe duty cycle is `47.1%` steady `32k` (`53.0%` with `CPU_PF=1`), `58.8%` cold `32k`, `71.7%` cold `50k`.
  - **Active-Window DDR5 BW:** `49.2 GB/s (71.8%)` steady `32k`, `43.8 GB/s (63.9%)` full `32k`, `38.9 GB/s (56.8%)` cold `50k`.
  - **Full-Step Avg DDR5 BW:** ONLY **`26.6 GB/s (38.9%)`** steady `32k`, **`24.5 GB/s (35.8%)`** full `32k`, **`26.2 GB/s (38.3%)`** cold `50k` -- because **`32.1 - 41.4 ms/step` (Attention + Router + HC + Launch + Drafter) sits at `0 GB/s` DDR5** (`~1.05 - 1.30 GB/step` = ~105-130 experts/step of FREE uncontended `41 GB/s` PCIe/DDR5 slack!).

### Completed This Session: Slack-Aware Per-Layer Prefetch Budgeting (Commit 45 `4f78d5dcd`)
- **File:** `src/llama-moe-cache.cpp` (`LLAMA_MOE_CPU_PF=1` opt-in path, default OFF).
- **Root cause verified:** In Commit 42 (`BUDGET=0, MAX=2`), appending up to 2 `next_pf` experts unconditionally behind `fills` on `dma.queue` spilled past the `~0.35-0.50 ms` next-layer Attention window on heavy-miss / cold-start (`cpu == 0`) layers, stalling layer `il+1`'s `sel` D2H on RTX 5090's single copy engine (`moe_copy.sync_wait` `0.35 -> 2.79 ms/step`) and Pass 1 (`copy_wt` `22.05 -> 28.06 ms/step`).
- **Changes:**
  - Added deterministic per-layer `cpu_predictor::compute_budget(n_fills, n_cpu)` (`budget_mode=2`, `slack_ms=0.65`, `max_pf=1`, `n_pf_slots=1`, `max_rank=1`, `l2_mode=0`): heavy-miss and cold-start layers skip both background prediction and `next_pf` H2D; layers with slack prefetch 1 Head-priority expert (`r==0` sorted before `r<=1`). Also added `LLAMA_MOE_CPU_PF_BUDGET` (`0/1/2/3`), `_FILLS_CAP`, `_SLACK_MS`, `_TIGHT_RANK`, and opt-in `_L2` (`0/1/2`, reusing `w_i8[il+1]` via per-layer `ffn_norm` ratios with zero extra weight RAM).
  - Upgraded `next_pf.submit_on_queue()` to `h2d_batch_fn` (`cudaMemcpyBatchAsync`), added 2-row specialized AVX-512 VNNI (`vnni_dots_2x<1..6>`), and moved `next_pf.wait_on(backend)` after `promote_prefetched()` so `main_stream` only waits when a reserved slot is promoted.
- **Verified Measurements (single-turn T1, `dspark_exp_iq2xxs.gguf`, `18,450 MiB`, `p_min=0.55`, `cs=0.45`, interleaved pairs):**
  - `req_32k.json` T1 (4 fast-mode pairs): Baseline `44.17 - 44.75 t/s` (mean `44.41 t/s`, `n=100 total=66.54 ms`, `copy_wt=22.05`, `cpu_run=38.13`, `hit=70.6%`) vs Commit 42 `41.56 t/s` (`copy_wt=28.06`, `sync_wait=2.79`) vs **Slack-aware default `45.16 - 46.32 t/s`** (**mean `45.50 t/s`**, **`+2.5%` vs base / `+9.5%` vs C42**, `n=100 total=61.40 - 62.98 ms` (`-6.1%`), `copy_wt=23.98 - 24.85`, `cpu_run=31.40 - 32.18` (`-6.25 ms`), `hit=73.4%`, `prec=86.9%`, `-3,517` misses, `-18.8 GiB` PCIe).
  - `req_50k.json` T1 (interleaved pairs): Baseline `27.45 - 27.92 t/s` (`hit=56.7%`) vs **Slack-aware default `29.82 t/s`** (`+8.1%` vs paired `27.58 t/s`; `27.78` vs `27.45 t/s` in slow-mode pair; `hit=59.3%`, `prec=84.7%`, skipping `401/975` heavy cold-start layers).
  - Evaluated alternatives: `RANK=0` (`89.1%` prec, `44.14 t/s`, `n=100=61.00 ms`), `MAX=2` (`43.11 / 42.15 t/s`, spills past `~0.35 ms` Attn window), `BUDGET=1` `fills`-only cap (`40.85 - 41.17 t/s`), hybrid `L-2` (`L2=1` triggered on only `1.5-2.1%` of `32k` / `0.1%` of `50k` layers for `<=0.1 pp` hit delta; `L2=2` lowered precision to `83.3%` and delayed submission).
  - Parity (`check_compact_parity.py`): **`64/64` exact** for both `LLAMA_MOE_CPU_PF=0` and `LLAMA_MOE_CPU_PF=1`.
  - **Benchmarking note:** Windows 11 9950X3D exhibits bimodal thread placement (`cpu_run` ~35 ms fast vs ~43 ms slow) and occasional startup WDDM OOM at `18450 MiB` (`~510 MiB` free) if back-to-back runs have `<5 s` gap; always run interleaved A/B pairs with `sleep 5` between server restarts.

### Completed This Session: Prefill-Prepared MoE Cache + Balanced Cold-Start CPU Share (Commit 47)
- **Files:** `src/llama-graph.h`, `src/llama-graph.cpp`, `src/llama-context.cpp`, `src/llama-moe-cache.h`, `src/llama-moe-cache.cpp`.
- **Root cause & physical trade-off verified:**
  - Under `LLAMA_MOE_CACHE_PREFILL_BORROW=1`, `vram_lend()` moved `moe_cache` into `moe_cache_lent`, so no prefill routing statistics were recorded, `vram_reclaim()` reset `g.lru` empty (`n_filled=0, crf=0`), and `share_q = 0` kept CPU 100% idle for the first ~5-6 speculative verify steps (`step 1` hit `0.0%`, `761` PCIe fills, `0` CPU, `~350 ms`).
  - Bulk pre-warming `100%` (`1,842` slots = `17,964 MiB` at `33.7-40.6 GB/s` in `471-560 ms` via chunked `<=128` `cudaMemcpyBatchAsync`) lifted `req_50k` step-1 hit rate `0.0% -> 35.2%` and cut `req_32k` `n=50` step time `76.96 -> 71.07 ms/step` (`-295 ms`), but because a pre-warmed expert can save at most 1 compulsory miss before normal decode fills all slots (~5-6 steps), `50%-100%` fill cost more in upload (`250-560 ms`) than it saved in decode (`140-295 ms`).
  - Full `COLD_CPU_SHARE=0.45` overloaded CPU during cold start (`n=50 cpu_run` `35.6 -> 44.3 ms`) and dropped hit rate (`-1.1 to -2.8 pp`).
- **Winning design (enabled by default):**
  - Record per-layer prefill routing frequencies while `vram_lent == true` (`t_moe_route_ids` in `llm_graph_result`, `7.5 MiB` at `ub=8192`, `~1.5 ms/ubatch`, zero `pp` slowdown).
  - On `vram_reclaim()`, seed `crf[]`/`last_use[]` for all 384 experts (`LLAMA_MOE_CACHE_PREFILL_CRF=16.0`), pre-warm the Zipf head (`LLAMA_MOE_CACHE_PREFILL_FILL=0.10`, `186/1842` slots = `1,813 MiB` in `50-55 ms`, ranked globally per group `LLAMA_MOE_CACHE_PREFILL_GLOBAL=1`, uniform full-prompt `LLAMA_MOE_CACHE_PREFILL_DECAY=0`), and use balanced cold-start CPU share `LLAMA_MOE_CACHE_COLD_CPU_SHARE=0.25` while `n_filled < main_cap()` (so CPU computes the coldest 25% of misses while PCIe fills empty VRAM slots with the warmest 75%).
- **Verified Measurements (single-turn T1, `dspark_exp_iq2xxs.gguf`, `18,450 MiB`, `p_min=0.55`, `cs=0.45`, interleaved A/B pairs):**
  - `req_50k.json` T1 (exact 99 tok / 26 steps): Baseline `29.93 / 30.24` (mean `30.09 t/s`, `3257 ms`, `hit=56.7%`, `up_tot=54,159 MiB`) vs **Default (`FILL=0.10, CS=0.25`) `31.00 / 30.67 / 30.40`** (interleaved mean **`30.84 t/s`**, `+2.5%`, **`hit=57.8%` (`+1.1 pp`)**, `-211` misses, `-5.0 GiB` PCIe, `wall=24.31 s`) vs **CRF-only (`FILL=0.00, CS=0.25`, `0.1 ms` upload) `31.22 / 31.27`** (`+3.9%`, `hit=56.8%`, `wall=24.13 s`) vs **Default + `CPU_PF=1` `31.14 / 31.07 / 30.99`** (mean **`31.07 t/s`**, `+3.3%` vs base / `+3.2%` vs `base+PF` `30.10 t/s`, **`hit=59.7%` (`+3.0 pp`)**, `-604` misses, `-7.3 GiB` PCIe).
  - `req_32k.json` T1 (512 tok @ 28.5k ctx): Baseline `45.24 / 46.46` (interleaved mean `45.85 t/s`, `11.15 s`, `n=50 copy_wt=28.52`, `n=100=64.19 ms`, `hit=70.6%`, `up_tot=155,123 MiB`) vs **Default (`FILL=0.10, CS=0.25`) `46.78 / 46.06`** (interleaved mean **`46.42 t/s`**, `11.01 s`, `+1.2%`; `n=50 copy_wt=24.68 ms`, **`n=100=57.53 ms` (`-10.4%`)**, **`hit=71.2%` (`+0.6 pp`)**, `-611` misses, `-7.3 GiB` PCIe, `wall=25.47 s`).
  - Parity (`check_compact_parity.py`): **`64/64` exact** for both `LLAMA_MOE_CPU_PF=0` (`max_lp_diff=0.081178`) and `LLAMA_MOE_CPU_PF=1` (`max_lp_diff=0.101094`).

### Completed This Session: Full CUPTI Bottleneck Re-Audit (`BOTTLENECK-AUDIT-decode.md`, Commit 50)
- Captured 9 Nsight Systems 2026.3.2 CUPTI hardware traces (`--trace=cuda --cuda-graph-trace=node`) plus extended long-generation `PROF_DEC` runs on `req_32k.json` (`1,117 - 1,250` tok), `req_cobol50k.json` (`46.4k` ctx from `qwen4_xhigh_5traj_350k.json`, `508 - 825` tok), and `req_50k.json` (`99` tok). All temporary diagnostic hooks were cleanly stashed/reverted.
- **Instrumentation corrections vs prior `GGML_CUDA_PROF_OPS=2` and Commit 44:**
  - `GGML_CUDA_PROF_OPS=2` (graphs OFF) inflated small ops by `15 - 20 ms/step` of WDDM host-submit latency and skipped fused ops: true CUPTI dense `MUL_MAT` hits **`72 - 82%` of RTX 5090 HBM3e (`1,296 - 1,471 GB/s`)**, real `k=6` `MUL_MAT_ID` hits **`69%` (`1,236 GB/s`)**, and `HC` is only **`0.45 - 0.51 ms/step`** (NOT `5.45 ms`).
  - CUPTI proves **Pass-1 `MMVQ_MOE` DOES overlap with `dma.queue` H2D (`4.12 - 6.05 ms/step`, 66 - 84% of `MMVQ_MOE`)**; WDDM instead imposes a `44 - 46 us/layer` (`1.43 - 1.70 ms/step`) `event_wait(dma.ready)` wakeup stall before Pass 2.
- **Part A (100% VRAM-hit floor, `cs=0.0` vs `cs=0.45`):**
  - `k=1` (`cs=0.0`): `17.94 ms/step` (`12.80 ms` GPU compute + `5.13 ms` GPU idle: `3.39 ms` 40x `moe_copy` sync + `0.91 ms` 8x `k_input_scatter` + `0.60 ms` step boundary); empty `-1` `MMVQ_MOE` takes **`2.53 ms`** due to `grid=(5120,6,1) = 30,720` blocks on `IQ3_XXS` (`28.9 us/call`).
  - `k=6` (`cs=0.0`): `31.37 ms/step` (`23.89 ms` GPU compute + `7.47 ms` GPU idle: `4.00 ms` 40x `moe_copy` + `1.18 ms` 9x `k_input_scatter` + `2.04 ms` step/Engram/`dspark`); `FLASH_ATTN_EXT` is **`3.35 ms/step`** (`55x` above `0.06 ms` roofline; PDL hides `3.14 ms` of `fixup`, `0.10 ms` net); empty Pass 2 is **`1.27 ms`** (unfused); `38x k_all CONCAT` is **`0.84 ms`**.
  - `k=6` (`cs=0.45`, 0 CPU experts): `36.25 ms/step` (`GPU_IDLE` jumps `7.47 -> 12.88 ms`, **`+5.41 ms/step`** pure empty-CPU-split tax).
- **Part B (Real T1 PCIe/DDR5 saturation, `FORCE_HIT=0`, post-Commit 47):**
  - `req_32k` `PF=0` (`70.54 ms/step` steady): `GPU Compute ONLY 14.94 ms (21.2%)`, `PCIe H2D ONLY 28.04 ms (39.8%)`, `OVERLAPPED 4.28 ms (6.1%)`, `BOTH GPU & PCIe IDLE 23.28 ms (33.0%)`; Active DDR5 `41.1 GB/s (60.0%)`, Full-Step Avg DDR5 **`21.84 GB/s (31.9%)`**. `cobol50k` `PF=0` (`99.02 ms/step`): Active DDR5 `41.7 GB/s (60.9%)`, Full-Step Avg **`26.61 GB/s (38.9%)`**. `PF=1` lifts `req_32k` `43.48 -> 45.20 t/s` (`+4.0%`), `cobol50k` `40.80 -> 43.94 t/s` (`+7.7%`), `req_50k` `27.45 -> 29.28 t/s` (`+6.7%`).
  - Exact anatomy of `BOTH GPU & PCIe IDLE` (`23.28 ms` `32k` / `26.69 ms` `cobol50k`): **Synchronous Engram NVMe page faults (`bg_hit=0`) `5.66 / 3.54 ms`**, **CPU FFN overhang past DMA `5.13 / 6.43 ms`**, **40x double-D2H (`pf_inp` + `moe_copy`) `3.93 / 4.28 ms`**, **Split `3*il+3` launch + 9% mid-decode CUDA graph recaptures `2.25 / 4.92 ms`** (plus unreduced `[5120,6,k]` `640 KiB` CPU out H2D), **WDDM `dma.ready` wakeup `1.43 / 1.70 ms`**, **DFlash GPU->CPU->GPU feature bounce `1.11 / 1.30 ms`**.

### Step-2 Emulation & Shared Expert Discovery (`BOTTLENECK-AUDIT-decode.md` Section 5, Commit 52)
- **Dead end eliminated before coding (`32` cache policies emulated on `trace_32k.mct` & `trace_50k.mct`):** Live CRF-LRFU (`hl=128`, `age/2^c`, `cs=0.45`: `70.44%` / `55.82%`) is already within `0.31 - 0.38 pp` of the causal online optimum (`70.75%` / `56.20%`). Every 2-hit / TinyLFU / CRF-vs-victim streaming-bypass gate regressed by `-4 to -6 pp` (`+11 - 20%` more misses) due to DeepSeek-V4.1's bursty short-term reuse. **Do NOT pursue cache-eviction/admission-gate heuristics.**
- **Brand-new zero-risk free win (`-2.2 to -2.5 ms/step`):** `src/models/deepseek41.cpp:1579` expands Shared Expert (`ffn_shexp`) *after* `build_moe_ffn()`, putting `~2.2 - 2.9 ms/step` of dense VRAM matmuls serially into Split `3*il+3`. Moving `ffn_shexp` into Split `3*il+1` alongside Pass 1 (before `event_wait(dma.ready)`) hides it 100% inside the `28 - 51 ms/step` `PCIe H2D ONLY` idle GPU window (`64/64` exact parity).
- **Calibrated end-to-end roadmap (`req_32k`: `45.7 -> 47.2 -> 57.6 -> 59.4 -> 68.9 -> 74.7 t/s`; `req_50k` steady: `35.7 -> 50.2 t/s`):** Step 1 engine fixes + Shared Expert overlap reach `~59 - 60 t/s` (`req_32k`), and **Free-Window `L-2`/`L-1` Predictor Prefetch** (decoupled from `fills`, firing at `41 GB/s` uncontended during Split `3*il+3` Attention+Router with `L-2` 2-layer slack) breaks the serial wall to `~69 - 75 t/s`.

### Next-Session Optimization Execution Queue (All 10 Items -- Execute Sequentially Until All Done)
- **Workloads for every A/B check (NO T2):** `req_32k.json` (`MAX_TOK=1536`, `1,117+` tok), `engine-experiments/tmp/req_cobol50k.json` (`46.4k` ctx, `508 - 825` tok), and `req_50k.json` (`43.6k` ctx, `99` tok); interleaved A/B pairs with `sleep 6 - 8` between restarts; `64/64` parity via `check_compact_parity.py`.
- **Execution rule:** Delegate each optimization point to a subagent (`Neom`, `thinking: medium`), serialized one writer/benchmark at a time (RTX 5090 + single worktree). Commit every atomic change automatically with a `DEVLOG.md` entry + `Assisted-by: pi`. If an optimization does NOT improve realistic T1 decode (neutral or regresses), keep it cleanly gated behind an **opt-in env flag (default OFF)**, record the measured results in `DEVLOG.md`, commit it, and proceed immediately to the next item until all 10 items are completed:
  1. **[DONE - Commit 53, default ON (`LLAMA_DSV41_SHEXP_OVERLAP=1`)] Shared Expert Overlap (`ffn_shexp` in Split `3*il+1` before `event_wait(dma.ready)`):** `src/models/deepseek41.cpp`, `src/llama-moe-cache.{h,cpp}`, `src/llama-graph.{h,cpp}` (`copy_wt` `-0.92 to -1.43 ms/step`; `req_32k` `44.16 -> 46.39 t/s` [`+5.1%`], `cobol50k` `48.50 -> 49.43 t/s` [`+1.9%`, `+2.5%` fast-mode], `req_50k` `27.81 -> 29.29 t/s` [`+5.3%`], `64/64` exact parity).
  2. **[DONE - Commit 54, default ON (`LLAMA_DSV41_ENGRAM_ASYNC=1`)] Async Engram NVMe Prefetch/Overlap (`bg_hit=1` in decode):** `src/models/deepseek41.cpp`, `src/llama-context.{h,cpp}`, `ggml/src/ggml-backend.cpp` (visible Engram stall `1.97-2.51 ms` cold / `0.38-0.69 ms` warm -> **`0.027-0.045 ms`** [`wait=0.001 ms`, `splits=[3,42]`]; `req_32k` `44.78->44.88` warm [`43.80` cold], `cobol50k` `50.42->50.86` [`+0.9%`], `req_50k` `30.45->30.52`, `64/64` exact parity).
  3. **Per-Layer Dynamic CPU/PCIe Share Balancing (cut `5.1 - 6.4 ms` CPU overhang):** `src/llama-moe-cache.cpp` (`-1.8 to -3.5 ms`, `+1.7 to +2.5 t/s` `32k`, `+0.9 to +1.1 t/s` `50k`).
  4. **Eliminate Double-D2H per Layer (`pf_inp` + `moe_copy`) & `k_input_scatter` Bubbles:** `ggml/src/ggml-backend.cpp`, `src/llama-moe-cache.cpp` (`-2.2 to -3.0 ms`, `+1.5 to +2.1 t/s` `32k`, `+0.6 to +0.8 t/s` `50k`).
  5. **Reduce CPU Expert Output `[5120,6,k] -> [5120,k]` on CPU + Skip Empty CPU Splits:** `src/llama-graph.cpp`, `ggml/src/ggml-backend.cpp` (`-1.8 to -2.5 ms`, `+1.2 to +1.7 t/s` `32k`, `+0.4 to +0.6 t/s` `50k`).
  6. **Optimize Sparse Decode `FLASH_ATTN_EXT` (`55x` roofline gap, `bpt=10` over 640 KV):** `ggml/src/ggml-cuda/fattn-mma-f16.cuh`, `fattn-common.cuh` (`-1.5 to -2.0 ms`, `+1.0 to +1.4 t/s` `32k`, `+0.4 to +0.6 t/s` `50k`).
  7. **Eliminate Mid-Decode CUDA Graph Recaptures (`9%` capture rate) + DFlash D2D Copy:** `src/models/deepseek41.cpp`, `common/speculative.cpp` (`-1.5 to -2.0 ms`, `+1.0 to +1.4 t/s` `32k`, `+0.4 to +0.6 t/s` `50k`).
  8. **Skip Empty Pass 2 + Fuse Pass-2 `gate+up+swiglu` + Fix `k=1` 30,720-block `mmvq` + `MUL_MAT_ID` `src1_q8_1` Cache:** `src/llama-moe-cache.cpp`, `ggml/src/ggml-cuda/mmvq.cu` (`-0.8 to -1.2 ms`, `+0.5 to +0.8 t/s` `32k`).
  9. **Eliminate `38x k_all = concat(raw_k, comp_k, 2)` Copy (two-buffer KV gather):** `src/models/deepseek41.cpp`, `ggml/src/ggml-cuda/fattn*` (`-0.6 to -0.8 ms`, `+0.4 to +0.5 t/s` `32k`).
  10. **Free-Window `L-2`/`L-1` Predictor Prefetch (decoupled from `fills`, fired at `41 GB/s` during Split `3*il+3` Attn+Router with zero `sel` D2H spill):** `src/llama-moe-cache.cpp` (`-5 to -10 ms`, `+8 to +15 t/s` `32k`, `+4 to +7 t/s` `50k` -> breaking past `60 t/s` toward `69 - 75 t/s`).
