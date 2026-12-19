# DeepSeek-V4.1-Flash-1214 Single-Turn T1 Decode: Head-vs-Tail Predictor, Pass-1 Overlap & DDR5/PCIe Audit

## Background & Purpose
This document records an empirical audit of four coupled questions in DeepSeek-V4.1-Flash-1214 single-turn (T1) decode with `--moe-cache-mib 18450` and `--moe-cache-cpu-share 0.45`:
1. **Multi-layer-ahead prediction (`L-1`, `L-2`, `L-3`) -- Head vs Tail:** How well can the CPU INT8 cross-layer router predictor (Commit 42, `0677d21de`) predict high-rating **Head** experts (`#1-#2`) vs borderline **Tail** experts (`#5-#6`, where `#6` and `#7` have almost identical scores), and where do predicted "false positives" actually land in real layer `L`?
2. **Execution path & Pass-1 vs PCIe H2D overlap:** Where does `cpu_pf` run in the per-layer split timeline, can `L-2` prediction run after GPU Pass 1 in spare time, and does GPU Pass 1 (already-resident VRAM hits) actually overlap with PCIe H2D uploads of missing experts on Windows 11 WDDM?
3. **PCIe H2D busy time & duty cycle:** How busy is the RTX 5090's single H2D copy engine (`asyncEngineCount=1`) during cold vs steady T1 decode?
4. **Per-verification-step DDR5 utilization:** How well do we utilize the `67-70 GB/s` 2-channel DDR5 bus (both during the active MoE miss window and averaged across the full verification step), and how much uncontended DDR5 slack exists for earlier/smarter prefetching?

### Test Configuration & Hardware
- **Commit / Branch:** `9441774ff` on `erokhins/unsloth-b13171-dsv41` (post Commit 41 `ROOFLINE-decode.md` and Commit 42 `0677d21de` `LLAMA_MOE_CPU_PF=1`).
- **Winning Single-Turn T1 Flags (no T2):** `-m DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf -md engine-experiments/tmp/dspark_exp_iq2xxs.gguf --moe-cache-mib 18450 --moe-cache-cpu-share 0.45 --spec-draft-p-min 0.55 -c 65536 -fa on -t 16 -b 8192 -ub 8192 -fit off -cmoe -lm auto --lazy-mode on --ctx-checkpoints 0` (`LLAMA_MOE_CACHE_PIN_FRAC=0.82`, `LLAMA_MOE_CACHE_DOWN_DMA=1`, `LLAMA_MOE_CACHE_PREFILL_BORROW=1`, CUDA graphs ON).
- **Hardware:** Windows 11 WDDM 3.2 (driver `610.88`, CUDA `13.3/13.4`), NVIDIA GeForce RTX 5090 (`32,606 MiB` VRAM, `asyncEngineCount=1`, isolated WDDM uncached DDR5-backed PCIe H2D peak `41.0 GB/s` = `38.2 GiB/s`) + AMD Ryzen 9 9950X3D (16C/32T Zen 5 AVX-512, 96 MiB 3D V-Cache L3, `67-70 GB/s` 2-channel DDR5 ceiling shared between CPU experts and PCIe DMA, midpoint `68.5 GB/s`).
- **Workloads (exact zero-perturbation baseline trajectories):**
  - `req_32k.json` T1 (`28,522` prompt tok, `512` gen tok, `149` verify steps, `avg_k=3.97`, `acc=362/443 = 81.7%`, `mean_acc=3.70`, `hit=70.6% (67,133/95,075)`, `misses=27,942`, `up_tot=155,123 MiB`).
  - `req_50k.json` T1 (`43,559` prompt tok, `99` gen tok, `26` verify steps, `avg_k=4.63`, `acc=72/97 = 74.2%`, `mean_acc=3.77`, `hit=56.7% (11,386/20,091)`, `misses=8,705`, `up_tot=54,159 MiB`).

---

## 1. Multi-Layer-Ahead Prediction (`L-1`, `L-2`, `L-3`): Head vs Tail Analysis

### Background & Legend
In DeepSeek-V4.1, each MoE layer `L` selects `top-6` experts per token out of `384` using `ffn_gate_inp[L] * RMSNorm(x_L, ffn_norm[L])` + `ffn_exp_probs_b[L]`. The CPU predictor approximates layer `L`'s router logits from an earlier layer `L - d`'s post-`ffn_norm` activation `act[L - d]` using the pre-scaled INT8 router matrix:

`W_pred[L - d -> L] = quantize_i8(ffn_gate_inp[L] * (ffn_norm[L] / ffn_norm[L - d]))`

**Why flat top-6 recall is misleading:** In real layer `L`, the 6 picked experts are not equally separable from the 378 unpicked experts. As Table 1A shows, the score margin between actual `#1` and `#2` is **`0.389 - 0.425`**, whereas the margin between actual `#6` (picked) and `#7` (not picked) is only **`0.049 - 0.051`** (**7.7x - 8.7x narrower**, a ~0.3% relative score difference). Missing a `#6` vs `#7` coin flip is intrinsic router boundary noise, not predictor failure.

We therefore split the actual picked experts of each `(token, layer)` into three sets by their **exact actual rank (`ar`)** in real layer `L`, and compare against the **boundary tail (`#7-#10`)** and **far unpicked experts (`#11+`)**:
- **Head (`#1-#2`, `ar = 0..1`):** Highest-rated, clearly separated experts.
- **Mid (`#3-#4`, `ar = 2..3`):** Medium-confidence picked experts.
- **Tail (`#5-#6`, `ar = 4..5`):** Borderline picked experts right at the top-6 cutoff.
- **Boundary Near-Miss (`#7-#10`, `ar = 6..9`):** Unpicked experts whose real score is nearly tied with `#5-#6`.
- **Far Miss (`#17+`, `ar >= 16`):** Genuine prediction errors.

**Column Definitions:**
- **`ar` (Actual Rank `#1..#6`):** The expert's true rank in real layer `L` for that token (`#1` = highest actual router score).
- **`miss_rate`:** Fraction of `(token, layer)` selections at that actual rank that missed the 18,450 MiB VRAM cache.
- **`pr==0` / `pr<=1` / `pr<=2` / `pr<=5`:** Recall (fraction of actual experts at rank `ar` that the predictor placed in its own top-1 / top-2 / top-3 / top-6 for that token). Shown for both **ALL picked** and **MISSES-ONLY** (experts not resident in VRAM).
- **`Head#1-2`, `Mid#3-4`, `Tail#5-6`, `Top6`, `NearMiss#7-10`, `Top10`, `#11-16`, `Far#17+`:** For all predicted *missing* experts in a given predicted-rank bucket (`pr==0`, `pr<=1`, `pr<=2`, `pr<=5`), the exact percentage that landed in each actual rank bucket of real layer `L`.

### Table 1A: Actual Router Score Margins in Real Layer `L` (Why `#6` vs `#7` Is a Coin Flip)

| Workload | `n_tok_layers` | `#1` | `#2` | `#3` | `#4` | `#5` | `#6` | `#7` (unpicked) | `#8` | **Gap `#1-#2`** | **Gap `#5-#6`** | **Gap `#6-#7`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`req_32k` T1** | 23,440 | 17.356 | 16.966 | 16.749 | 16.607 | 16.512 | 16.444 | 16.393 | 16.356 | **0.3894** | 0.0677 | **0.0506** (`7.7x` smaller) |
| **`req_50k` T1** | 4,760 | 17.409 | 16.984 | 16.748 | 16.595 | 16.486 | 16.412 | 16.363 | 16.328 | **0.4248** | 0.0743 | **0.0488** (`8.7x` smaller) |

*(Normalized weight share across top-6 is nearly flat: `17.3%, 16.9%, 16.6%, 16.5%, 16.4%, 16.3%`, because the bias-shifted scores sit around `~16.4 - 17.4`.)*

### Table 1B: Recall by Actual Rank (`#1` Head -> `#6` Tail) on `req_32k.json` T1 (Misses-Only & All Picked)

| Actual Rank (`ar`) | Group | Cache `miss_rate` (% of all misses) | `L-1` Miss Recall (`pr<=1` / `pr<=2` / `pr<=5`) | `L-2` Miss Recall (`pr<=1` / `pr<=2` / `pr<=5`) | `L-3` Miss Recall (`pr<=1` / `pr<=2` / `pr<=5`) | `L-1` All Picked (`pr<=5`) | `L-2` All Picked (`pr<=5`) | `L-3` All Picked (`pr<=5`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Actual `#1`** | **Head** | 16.7% (12.5%) | **82.6%** / 87.9% / **93.5%** | **75.1%** / 81.8% / **88.8%** | **68.3%** / 75.8% / **84.0%** | **94.8%** | **90.1%** | **84.0%** |
| **Actual `#2`** | **Head** | 16.5% (12.3%) | 54.0% / 68.7% / **84.2%** | 46.6% / 60.5% / **76.0%** | 39.7% / 51.8% / **68.5%** | **88.4%** | **80.4%** | **72.2%** |
| **Actual `#3`** | Mid | 18.7% (14.0%) | 21.7% / 47.8% / 74.3% | 21.8% / 38.5% / 63.3% | 20.3% / 33.4% / 55.1% | 79.6% | 69.3% | 60.2% |
| **Actual `#4`** | Mid | 22.3% (16.7%) | 10.1% / 23.4% / 61.1% | 11.9% / 22.5% / 49.6% | 11.3% / 20.0% / 41.6% | 68.4% | 57.5% | 48.5% |
| **Actual `#5`** | **Tail** | 26.9% (20.0%) | 5.4% / 12.4% / 45.9% | 6.7% / 12.8% / 35.7% | 7.0% / 12.4% / 30.7% | 55.1% | 45.0% | 38.4% |
| **Actual `#6`** | **Tail** | **32.8% (24.5%)** | 3.7% / 7.9% / **33.8%** | 4.5% / 8.7% / **28.2%** | 4.9% / 8.9% / **24.9%** | 41.3% | 34.7% | 30.4% |

### Table 1C: Recall by Actual Rank (`#1` Head -> `#6` Tail) on `req_50k.json` T1 (Misses-Only & All Picked)

| Actual Rank (`ar`) | Group | Cache `miss_rate` (% of all misses) | `L-1` Miss Recall (`pr<=1` / `pr<=2` / `pr<=5`) | `L-2` Miss Recall (`pr<=1` / `pr<=2` / `pr<=5`) | `L-3` Miss Recall (`pr<=1` / `pr<=2` / `pr<=5`) | `L-1` All Picked (`pr<=5`) | `L-2` All Picked (`pr<=5`) | `L-3` All Picked (`pr<=5`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Actual `#1`** | **Head** | 29.1% (13.3%) | **80.6%** / 87.6% / **92.7%** | **73.9%** / 79.7% / **86.7%** | **68.5%** / 74.1% / **80.3%** | **92.4%** | **85.6%** | **77.8%** |
| **Actual `#2`** | **Head** | 30.7% (14.0%) | 56.4% / 70.4% / **82.4%** | 45.9% / 59.5% / **74.2%** | 39.6% / 51.6% / **66.2%** | **84.3%** | **75.3%** | **66.0%** |
| **Actual `#3`** | Mid | 33.2% (15.1%) | 21.3% / 46.7% / 71.3% | 20.5% / 39.0% / 61.4% | 19.6% / 34.9% / 54.3% | 75.2% | 65.5% | 54.2% |
| **Actual `#4`** | Mid | 37.4% (17.1%) | 9.4% / 21.6% / 59.3% | 9.7% / 20.7% / 47.3% | 10.3% / 18.9% / 41.5% | 64.3% | 52.5% | 44.0% |
| **Actual `#5`** | **Tail** | 41.5% (18.9%) | 6.4% / 12.6% / 46.3% | 7.2% / 14.4% / 38.1% | 7.3% / 14.1% / 32.7% | 50.3% | 42.0% | 34.6% |
| **Actual `#6`** | **Tail** | **47.3% (21.6%)** | 2.7% / 7.3% / **33.4%** | 4.0% / 7.8% / **26.0%** | 4.1% / 7.8% / **21.9%** | 36.8% | 30.1% | 25.8% |

### Table 1D: Where Predicted Misses Actually Land in Real Layer `L` (`req_32k` T1 / `req_50k` T1)

| Horizon | Pred Bucket | `Head #1-#2` | `Mid #3-#4` | `Tail #5-#6` | **Actual Top-6 (Hit)** | **`NearMiss #7-#10`** | **Top-10 (Hit + Boundary)** | `#11-#16` | `Far #17+` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`L-1`** | `pr==0` | **73.0%** / 72.3% | 9.4% / 10.6% | 4.2% / 3.5% | **86.6%** / 86.4% | 2.9% / 3.2% | **89.5%** / 89.6% | 1.8% / 1.5% | 8.6% / 9.0% |
| **`L-1`** | `pr<=1` | **57.1%** / 58.4% | 15.9% / 15.2% | 6.7% / 5.9% | **79.7%** / 79.5% | 5.1% / 4.8% | **84.9%** / 84.3% | 3.0% / 2.6% | 12.1% / 13.1% |
| **`L-1`** | `pr<=2` | 40.6% / 43.0% | 22.1% / 21.6% | 9.3% / 8.2% | 71.9% / 72.8% | 7.8% / 6.6% | 79.8% / 79.4% | 4.4% / 4.1% | 15.9% / 16.5% |
| **`L-1`** | `pr<=5` | 17.8% / 20.1% | 16.5% / 17.7% | 14.3% / 13.8% | 48.6% / 51.5% | **15.5%** / 13.5% | **64.1%** / 65.0% | 9.7% / 8.8% | 26.2% / 26.2% |
| **`L-2`** | `pr==0` | **61.4%** / 62.0% | 11.1% / 11.0% | 5.3% / 4.0% | **77.7%** / 76.9% | 4.9% / 3.7% | **82.6%** / 80.6% | 3.1% / 3.0% | 14.3% / 16.4% |
| **`L-2`** | `pr<=1` | 45.4% / 47.7% | 15.1% / 14.1% | 7.5% / 6.7% | 68.0% / 68.5% | 7.0% / 5.4% | 74.9% / 73.9% | 4.7% / 4.3% | 20.3% / 21.8% |
| **`L-2`** | `pr<=2` | 32.6% / 34.8% | 16.8% / 17.5% | 8.7% / 8.3% | 58.1% / 60.5% | 9.4% / 6.8% | 67.5% / 67.3% | 6.4% / 5.5% | 26.1% / 27.2% |
| **`L-2`** | `pr<=5` | 14.7% / 17.1% | 12.2% / 13.6% | 10.2% / 10.3% | 37.1% / 41.0% | **13.2%** / 11.1% | 50.4% / 52.1% | 10.2% / 8.7% | 39.4% / 39.2% |
| **`L-3`** | `pr==0` | 51.4% / 51.7% | 10.2% / 9.6% | 5.7% / 4.9% | 67.2% / 66.3% | 5.4% / 4.0% | 72.6% / 70.3% | 3.6% / 3.0% | 23.8% / 26.7% |
| **`L-3`** | `pr<=1` | 35.8% / 38.1% | 12.5% / 12.4% | 7.0% / 6.2% | 55.4% / 56.8% | 7.3% / 5.8% | 62.7% / 62.6% | 5.6% / 4.8% | 31.7% / 32.6% |
| **`L-3`** | `pr<=2` | 25.7% / 28.0% | 12.9% / 14.1% | 7.6% / 7.5% | 46.1% / 49.6% | 8.6% / 6.9% | 54.7% / 56.5% | 6.7% / 6.0% | 38.6% / 37.5% |
| **`L-3`** | `pr<=5` | 12.0% / 14.0% | 9.2% / 10.8% | 7.8% / 8.0% | 29.0% / 32.7% | 10.6% / 9.8% | 39.6% / 42.5% | 9.4% / 8.1% | 51.0% / 49.3% |

### Table 1E: Layer-Level Capped Prefetch Operating Points (`max2` / `max4` slots per layer, `v>=1`)

| Workload | Cap & Threshold | `L-1` pred/L | `L-1` hit/L | `L-1` Prec / Rec | `L-2` pred/L | `L-2` hit/L | `L-2` Prec / Rec | `L-3` pred/L | `L-3` hit/L | `L-3` Prec / Rec |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`req_32k` T1** | `max2, r==0` | 0.63 | 0.56 | **88.4%** / 12.2% | 0.66 | 0.53 | **80.1%** / 11.7% | 0.71 | 0.51 | 71.5% / 11.3% |
| **`req_32k` T1** | `max2, r<=1` *(default)* | 1.04 | 0.88 | **84.5%** / 19.2% | 1.11 | 0.83 | 74.6% / 18.2% | 1.16 | 0.74 | 63.7% / 16.5% |
| **`req_32k` T1** | `max4, r<=1` | 1.32 | 1.08 | 82.0% / 23.6% | 1.46 | 1.03 | 71.1% / 22.8% | 1.57 | 0.94 | 60.3% / 21.0% |
| **`req_50k` T1** | `max2, r==0` | 1.08 | 0.96 | **88.6%** / 11.9% | 1.12 | 0.90 | **80.7%** / 11.2% | 1.20 | 0.85 | 71.0% / 10.7% |
| **`req_50k` T1** | `max2, r<=1` *(default)* | 1.51 | 1.30 | **85.8%** / 16.1% | 1.55 | 1.18 | 76.4% / 14.8% | 1.64 | 1.07 | 65.3% / 13.5% |
| **`req_50k` T1** | `max4, r<=1` | 2.31 | 1.88 | 81.7% / 23.4% | 2.38 | 1.71 | 71.7% / 21.4% | 2.57 | 1.58 | 61.5% / 19.9% |

### Interpretation of Section 1
1. **The predictor is genuinely strong on Head experts (`#1-#2`), even 2-3 layers ahead:** On `req_32k` T1 misses, `L-1` recalls **`93.5%`** of actual `#1` misses (`84.2%` of `#2`), **`L-2` still recalls `88.8%` of `#1` (`76.0%` of `#2`)**, and even **`L-3` recalls `84.0%` of `#1` (`68.5%` of `#2`)**.
2. **Why aggregate miss recall looks low is a cache-bias + boundary-noise effect:** Head `#1-#2` experts are already hot in VRAM (`16.5%` miss rate on `32k`), whereas Tail `#5-#6` experts miss **2.0x more often** (`26.9% - 32.8%`) and account for **`44.5%` of all cache misses**. Because `#6` and `#7` are separated by only `0.05` score (`7.7x` tighter than `#1-#2`), predicting `#6` vs `#7` is fundamentally noisy (`33.8%` recall at `L-1`, `28.2%` at `L-2`).
3. **Many "false positives" are boundary near-misses (`#7-#10`):** At `L-1 pr<=5`, `48.6%` hit Top-6 and another **`15.5%`** land at `#7-#10` (`64.1%` in Top-10). At `L-1 pr==0`, **`73.0%` land in Head `#1-#2`** and **`89.5%` land in Top-10** (only `8.6%` are far misses `#17+`).

---

## 2. Exact Predictor Execution Path & Timing (`L-1` vs `L-2`)

### Per-Layer Split Structure (`cs=0.45`, 121 Splits = 81 GPU + 40 CPU)
For each layer `il = 0..39`, `ggml_backend_sched_compute_splits()` (`ggml/src/ggml-backend.cpp:3348`) executes three splits:

1. **Split `3*il + 1` (GPU -- MoE Pass 1 + Pass 2):**
   - `ggml_backend_sched_copy_input()` (`ggml/src/ggml-backend.cpp:3012`) calls `ggml_backend_synchronize(main_stream)` to wait for layer `il-1` post + layer `il` Attention + Router + Top-K (`~20 ms/step` total across 40L, recorded in `copy_wt`).
   - `llama_moe_cache::copy()` (`src/llama-moe-cache.cpp:5268`):
     - `pimpl->copy()` (`src/llama-moe-cache.cpp:3979`) asynchronously downloads `sel` (`ids_pin`) and layer `il`'s post-`ffn_norm` activation `cur` (`act_pin`, registered in `src/models/deepseek41.cpp:1552`), waits for any prior `cpu_pf` job (`bg_wait = 0.00 ms/39L`), syncs `main_stream` (`~0.37 ms/step`), promotes any confirmed `next_pf` hit for layer `il` in `O(1)` via reserved-slot swap, runs `g.lru.plan()` to partition misses into `fills` (GPU PCIe) and `cpu` (CPU AVX-512), enqueues the 3 KiB `slot_map_2p` H2D on `main_stream`, and copies `act_pin -> cpu_pf.act_copy` (`~10 us`).
     - `pimpl->dma.submit()` (`src/llama-moe-cache.cpp:1596`) enqueues ALL `fills` (`gate+up+down`) onto the dedicated copy stream `dma.queue` via `cudaMemcpyBatchAsync` (`ggml/src/ggml-cuda/ggml-cuda.cu:6960`), records `dma.ready`, and calls `ggml_backend_sched_set_copy_wait(sched, graph, j2p, dma.ready)`.
     - `pimpl->cpu_pf.kick()` wakes the dedicated background CPU worker thread **immediately after `dma.submit()`**.
   - `ggml_backend_sched_run_split()` (`ggml/src/ggml-backend.cpp:3229`) enqueues `first` (Pass 1: already-resident VRAM hits), `event_wait(dma.ready)`, and `rest` (Pass 2: newly uploaded fills) on `main_stream`, then flushes `main_stream` (`wddm_flush`, `ggml/src/ggml-backend.cpp:3466`).
2. **Split `3*il + 2` (CPU -- `cpu_run`, `~0.95 ms/layer` = `~37.8 ms/step`):**
   - The main thread runs 16-thread AVX-512 CPU experts **in parallel** with GPU Split `3*il + 1` and the `cpu_pf` background thread.
   - `cpu_pf` finishes its INT8 VNNI GEMM in **`avg_pred = 396 us/layer`** (`15.46 ms/39L`, `bg_wait = 0.00 ms/39L`) and calls `next_pf.submit_on_queue(dma)` (`src/llama-moe-cache.cpp:1703`), which appends `next_pf` H2D transfers onto **`dma.queue`** (FIFO behind layer `il`'s `fills`) and flushes `dma.queue`.
3. **Split `3*il + 3` (GPU -- Merge + Shared Expert + HC Post + Layer `il+1` Attn/Router):**
   - Copies CPU expert output (tiny H2D, `~120 KiB`) to GPU and launches Split `3*il + 3` on `main_stream`.

```
Host main thread:  [sync Attn][pimpl->copy][dma.submit][kick cpu_pf][launch P1+P2][--- Split 3*il+2: 16T AVX-512 cpu_run (~0.95 ms) ---][launch Split 3*il+3]
CPU bg thread:                                         [--- cpu_pf INT8 VNNI (0.40 ms) ---][enqueue next_pf on dma.queue]
GPU dma.queue:                             [====== fills H2D (1.05 - 1.55 ms) ======][=== next_pf H2D (0.33 - 0.55 ms) ===]
GPU main_stream:                           (WDDM serialized until fills done)        [P1 0.17ms][P2 0.05ms]  [Split 3*il+3: merge + shexp + L+1 Attn/Router]
```

### Can `L-2` Prediction Run After GPU Pass 1 in Spare Time?
- **No -- moving prediction after Pass 1 makes it later, not earlier:**
  1. `cpu_pf` **already** runs on a background thread starting immediately after `dma.submit()`, before Pass 1 is even launched. Its `0.40 ms` CPU compute is **100% hidden** behind layer `il`'s `fills` DMA (`1.05 - 1.55 ms/layer`), which is why `bg_wait = 0.00 ms/39L`.
  2. `next_pf` waits behind `fills` **not** because `cpu_pf` was slow, but because the RTX 5090 has **one physical H2D copy engine (`asyncEngineCount=1`)** and `dma.queue` is a single FIFO stream. Layer `il`'s mandatory `fills` must use that copy engine first.
  3. Where `L-2` *does* differ is **deadline slack**: `L-2` (`r==0` = `80%` precision) gives `next_pf` an extra full layer (`~1.8 ms`) to finish during idle Attention+Router windows instead of stalling layer `il+1` if layer `il`'s `fills` were unusually large.

---

## 3. Pass-1 vs PCIe H2D Overlap Verification

### Background & Legend
Two-pass full DMA (`two_pass_host`, Commit 26) splits each layer's GPU MoE computation into **Pass 1** (already-resident VRAM hits) and **Pass 2** (newly uploaded misses), separated by `ggml_backend_event_wait(main_stream, dma.ready)`. To verify whether Pass 1 actually overlaps with `dma.queue` H2D on Windows 11 WDDM with CUDA graphs ON, GPU-hardware CUDA timing events (`cudaEventCreate` + `cudaEventElapsedTime`) were recorded on `dma.queue` (`ev_dma_s`, `ev_dma_e`) and `main_stream` (`ev_p1_s`, `ev_p1_e`, `ev_p2_s`, `ev_p2_e`) and harvested at the next layer's `ggml_backend_synchronize(main_stream)` (zero extra host syncs).

**Column Definitions:**
- **`DMA Layers`:** Layers with `fills.size() > 0` that took the two-pass async DMA split path.
- **`p1 (ms/L)` / `p2 (ms/L)`:** Exact GPU-clock duration of Pass 1 (`ev_p1_e - ev_p1_s`) and Pass 2 (`ev_p2_e - ev_p2_s`).
- **`dma (ms/L)`:** Exact GPU-clock duration of `fills` PCIe H2D transfer on `dma.queue` (`ev_dma_e - ev_dma_s`).
- **`off = dma_s - p1_s`:** Exact GPU-clock start offset of `dma.queue` relative to Pass 1. `off = 0` = simultaneous start (ideal overlap); `off == -dma` = **DMA completely finished before Pass 1 even began** (total serialization).
- **`Pass-1 / DMA Overlap`:** Exact overlapped GPU time `max(0, min(p1_e, dma_e) - max(p1_s, dma_s))` in `ms/L` and `% of p1`.
- **`stall (p2_s - p1_e)`:** GPU wait time at `event_wait(dma.ready)` between Pass 1 and Pass 2 (near `0.001 ms` when DMA already finished before Pass 1 started).
- **`Start (before / during / after p1)`:** Count of DMA layers where `dma_s <= p1_s`, `p1_s < dma_s < p1_e`, or `dma_s >= p1_e`.

### Table 3: Measured Pass-1 vs PCIe H2D Overlap Across All Tested Variants

| Run (`req_32k` / `req_50k` T1) | DMA Layers | `p1` (ms/L) | `dma` (ms/L) | `off = dma_s - p1_s` | **Pass-1 / DMA Overlap** | `stall` (`p2_s - p1_e`) | `p2` (ms/L) | Start `(before / during / after p1)` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `req_32k` base (`wait_start=false`, `H2D_BATCH=1`) | 5,169 | 0.169 | 1.225 | **-1.227 ms** | **0.000 ms (0.0%)** | 0.001 ms | 0.052 | **5,169 / 0 / 0** |
| `req_32k` `CPU_PF=1` (`r1 m2`, `SLOTS=2`) | 4,629 | 0.188 | 1.066 | **-1.067 ms** | **0.000 ms (0.0%)** | 0.009 ms | 0.063 | **4,629 / 0 / 0** |
| `req_32k` test (`wait_start=true`, `H2D_BATCH=1`) | 5,169 | 0.171 | 1.209 | **-1.211 ms** | **0.000 ms (0.0%)** | 0.001 ms | 0.052 | **5,169 / 0 / 0** |
| `req_32k` test (`wait_start=true`, `H2D_BATCH=0`) | 5,169 | 0.168 | 1.236 | **-1.238 ms** | **0.000 ms (0.0%)** | 0.001 ms | 0.051 | **5,169 / 0 / 0** |
| `req_32k` test (`wait_start=true` + WDDM flush after Pass 1) | 5,169 | 0.170 | 1.178 | **-1.180 ms** | **0.000 ms (0.0%)** | 0.001 ms | 0.052 | **5,169 / 0 / 0** |
| `req_50k` base (`wait_start=false`, `H2D_BATCH=1`) | 1,015 | 0.174 | 2.195 | **-2.198 ms** | **0.000 ms (0.0%)** | 0.002 ms | 0.090 | **1,015 / 0 / 0** |

### Interpretation of Table 3
1. **Zero overlap (`0.0%`) across all `21,151` measured DMA layers:** In every single layer of every variant, `p1_s = dma_e + 0.002 ms`. Pass 1 never starts until `dma.queue`'s entire `fills` upload has finished.
2. **Proof that `dma.submit()` is async on the host CPU:** Across 40 layers, `dma` totals `42.79 ms/step`, whereas `[PROF_DEC sched] copy_wt` (which includes `llama_moe_cache::copy()` + `dma.submit()`) is only `22.45 ms/step`. The serialization happens inside the **Windows 11 WDDM 3.2 GPU scheduler** (`dma.queue` H2D retires before `main_stream`'s Pass 1 is dispatched).
3. **Wall-clock cost at `cs=0.45`:** Pass 1 is `0.17 ms/L x ~35 DMA layers = ~6.0 ms/step`. Steady-state GPU Split `3*il + 1` (`dma 36.35 + p1 6.0 + p2 1.5 = 43.85 ms/step`) therefore spills `~6.0 ms/step` past `cpu_run` (`37.82 ms/step`) into `copy_wt`.

---

## 4. PCIe H2D Busy Time & Duty Cycle Audit (Cold vs Steady)

### Column Definitions
- **`Wall (ms/step)`:** Wall-clock time per decode verify step (layer 0 of step `t` to layer 0 of step `t+1`).
- **`copy_wt / cpu_run (ms)`:** From `[PROF_DEC sched]` (`copy_wt` = serial GPU wait + `moe_copy`; `cpu_run` = 16-thread AVX-512 CPU experts).
- **`fills DMA` / `next_pf H2D`:** GPU-clock time and MiB transferred per step on `dma.queue`.
- **`PCIe Duty Cycle (% of Wall)`:** `(fills DMA + next_pf H2D) / Wall`.
- **`Achieved PCIe H2D BW`:** `fills_bytes (GB) / fills_dma_time (s)` vs `41.0 GB/s` isolated WDDM PCIe H2D peak.

### Table 4: Per-Step PCIe H2D Busy Time, Duty Cycle & Achieved Bandwidth

| Workload & Window | Steps | Wall (ms/step) | `copy_wt` / `cpu_run` (ms) | `fills` DMA (ms / MiB) | `next_pf` H2D (ms / MiB) | **Total PCIe H2D (ms/step)** | **PCIe Duty Cycle (% of Wall)** | **Achieved PCIe H2D BW** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`req_32k` T1 Base -- Cold (1-25)** | 25 | 117.29 | -- | 76.96 / 1,938.0 | 0.00 / 0.0 | **76.96 ms** | **65.6%** | **26.41 GB/s** |
| **`req_32k` T1 Base -- Cold (1-50)** | 50 | 94.29 | 29.66 / 43.81 | 55.41 / 1,388.4 | 0.00 / 0.0 | **55.41 ms** | **58.8%** | **26.27 GB/s** |
| **`req_32k` T1 Base -- Steady (51-148)** | 98 | 77.17 | 22.45 / 44.64 | 36.35 / 899.8 | 0.00 / 0.0 | **36.35 ms** | **47.1%** | **25.96 GB/s** |
| **`req_32k` T1 Base -- Full (1-148)** | 148 | 82.92 | -- | 42.79 / 1,064.9 | 0.00 / 0.0 | **42.79 ms** | **51.6%** | **26.10 GB/s** |
| **`req_32k` T1 `CPU_PF=1` -- Cold (1-25)** | 25 | 116.48 | -- | 64.06 / 1,596.3 | 20.62 / 498.9 | **84.67 ms** | **72.7%** | **26.13 GB/s** |
| **`req_32k` T1 `CPU_PF=1` -- Cold (1-50)** | 50 | 95.38 | 33.35 / 39.66 | 46.44 / 1,150.0 | 16.69 / 419.7 | **63.13 ms** | **66.2%** | **25.96 GB/s** |
| **`req_32k` T1 `CPU_PF=1` -- Steady (51-148)** | 98 | 72.40 | 27.58 / 33.23 | 26.65 / 653.4 | 11.75 / 312.8 | **38.40 ms** | **53.0%** | **25.71 GB/s** |
| **`req_50k` T1 Base -- Cold (1-26)** | 26 | 119.57 | 44.89 / 48.80 | 85.71 / 2,131.7 | 0.00 / 0.0 | **85.71 ms** | **71.7%** | **26.08 GB/s** |

---

## 5. Per-Verification-Step DDR5 Utilization & Why Low Full-Step Utilization Means Prefetch Can Still Help

### Background & Legend
Because the Ryzen 9 9950X3D has a **2-channel DDR5 ceiling of `67-70 GB/s` (midpoint `68.5 GB/s`)** shared between CPU AVX-512 experts and PCIe H2D DMA, we must distinguish two very different DDR5 utilization numbers per verification step:
1. **Active-Window DDR5 Utilization:** `(PCIe GB + CPU GB) / active_moe_window_s` -- how hard we drive DDR5 *during* the MoE miss window (`cpu_run` overlapped with `fills` DMA).
2. **Full-Step Average DDR5 Utilization:** `(PCIe GB + CPU GB) / total_step_wall_s` -- how much of the DDR5 bus we actually use averaged across the **entire** verification step (including Attention + Router + HC + Launch + Drafter, where DDR5 sits at **0 GB/s**!).

### Table 5: Exact DDR5 Utilization per Verification Step (Clean Baseline, `68.5 GB/s` 2-Channel Ceiling)

| Workload & Window | Total Miss Vol (PCIe + CPU) | Active MoE Window | **Active-Window DDR5 BW (% of 68.5 GB/s)** | Full Step Wall | **Full-Step Avg DDR5 BW (% of 68.5 GB/s)** | **Idle DDR5 Window / Step (0 GB/s)** |
|---|---:|---:|---:|---:|---:|---:|
| **`req_32k` T1 Steady (steps 51-100)** | **1.861 GB** (`1.022` PCIe + `0.839` CPU) | `37.82 ms` | **49.2 GB/s (71.8%)** | `69.90 ms` | **26.6 GB/s (38.9%)** | **`32.1 ms` (45.9% of step!)** |
| **`req_32k` T1 Full Avg (149 steps)** | **1.874 GB** (`1.092` PCIe + `0.782` CPU) | `~42.8 ms` | **43.8 GB/s (63.9%)** | `76.35 ms` | **24.5 GB/s (35.8%)** | **`~33.5 ms` (43.9% of step!)** |
| **`req_50k` T1 Cold Avg (26 steps)** | **3.332 GB** (`2.185` PCIe + `1.147` CPU) | `~85.7 ms` | **38.9 GB/s (56.8%)** | `127.11 ms` | **26.2 GB/s (38.3%)** | **`~41.4 ms` (32.6% of step!)** |

### Why Full-Step DDR5 Utilization Is Only 36-39% -- And How a Predictor Can Exploit It
1. **Where the missing 61-64% of DDR5 capacity goes:**
   - **Idle Attention/Router/HC/Launch/Drafter window (`~26 - 32 ms/step`, `33% - 46%` of every verification step):** DDR5 runs at **`0 GB/s`**. At `41.0 GB/s` uncontended WDDM PCIe H2D, that idle window alone represents **`~1.05 - 1.30 GB/step` (~105-130 experts/step) of completely FREE, uncontended DDR5/PCIe slack**!
   - **Cold-start `share_q = 0` (`llama-moe-cache.cpp:3556`):** For the first ~15-18 steps (over half of `req_50k` T1!), CPU experts are disabled until all 1,842 slots fill, leaving CPU DDR5 at `0 GB/s` and dragging active DDR5 utilization down to `38.9 GB/s` (`56.8%`).
   - **Active-window imbalance (`~28%` gap):** Even in steady state (`71.8%` active), per-layer ramp-up and CPU-vs-PCIe imbalance across 40 layers leave `~19 GB/s` on the table during `cpu_run + DMA`.
2. **Why Commit 42 (`CPU_PF=1`, `L-1`) didn't yet convert that idle DDR5 window into a big `t/s` win -- and what fixes it:**
   - In Commit 42, `next_pf` is appended unconditionally behind layer `il`'s `fills` DMA on `dma.queue`. On heavy-miss layers (`fills = 1.5 ms`), `fills` finishes *after* `cpu_run` (`0.95 ms`), so `next_pf` (`0.4 - 0.8 ms`) spills past layer `il+1`'s Attention window (`~0.50 ms`), **adding `+5.1 ms/step` to `copy_wt`** (`22.45 -> 27.58 ms`) and cancelling out most of the `cpu_run` savings (`37.8 -> 29.0 ms`).
   - **How to actually harvest the `36-39%` -> `55%+` full-step DDR5 slack with prediction:**
     1. **Slack-aware prefetch budgeting:** Only issue `next_pf` (or cap `max_pf` dynamically per layer) when layer `il`'s `fills` is small enough that `fills + next_pf` fits inside `cpu_run + next_layer_Attn` (`~1.45 ms/layer`), so `next_pf` **never spills into `copy_wt`** and runs **uncontended at `41 GB/s`** during Attention!
     2. **Predict Head experts only (`pr==0` or `pr<=1`):** Table 1B/1D proves `pr==0` hits `87-89%` (`L-1`) and `80%` (`L-2`), with `73%` landing in Actual Head `#1-#2` -- avoiding wasted PCIe transfers on `#6` vs `#7` coin flips.
     3. **Enable `share_q = 0.45` during cold-start fill + prefill-seeded CRF:** Directly fixes the `56.8%` cold-start DDR5 underutilization on `req_50k` T1.
