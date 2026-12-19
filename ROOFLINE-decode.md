# DeepSeek-V4.1-Flash-1214 Single-Turn T1 Decode Roofline & Ideal Cache Breakdown

## Configuration & Baselines
- **Commit / Branch:** `9e0c3a046` on `erokhins/unsloth-b13171-dsv41` (post Commit 39 `7c6cf678c` + Priority #3 `dspark_exp_iq2xxs.gguf`).
- **Winning T1 Decode Flags:** `-m DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf -md engine-experiments/tmp/dspark_exp_iq2xxs.gguf --moe-cache-mib 18450 --moe-cache-cpu-share 0.45 --spec-draft-p-min 0.55 -c 65536 -fa on -t 16 -b 8192 -ub 8192 -fit off -cmoe -lm auto --lazy-mode on --ctx-checkpoints 0` (`LLAMA_MOE_CACHE_PIN_FRAC=0.82`, `LLAMA_MOE_CACHE_DOWN_DMA=1`, `LLAMA_MOE_CACHE_PREFILL_BORROW=1`).
- **Measured Single-Turn T1 Baselines (clean, CUDA graphs ON):**
  - `req_32k.json` T1 (`28,522` prompt tok, `512` gen tok, `149` target verify steps = `3.436` tok/step, `avg_k = 3.97`, `acc = 362/443 = 81.7%`, `mean_acc = 3.70` over 134 drafted steps): **`44.92 - 45.09 t/s`** (`22.26 ms/tok`, `76.35 ms/verify-step` full-T1 avg; `66.01 ms/step` steady-state steps 51-100; `tg_3s = 52.33 t/s`).
  - `req_50k.json` T1 (`43,559` prompt tok, `99` gen tok, `26` target verify steps = `3.808` tok/step, `avg_k = 4.63`, `acc = 72/97 = 74.2%`, `mean_acc = 3.77`): **`29.65 t/s`** (`33.72 ms/tok`, `127.11 ms/verify-step` cold-start dominated).
- **Hardware Specs (measured via `nvidia-smi` during decode):**
  - GPU: NVIDIA GeForce RTX 5090 (`sm_120`, 170 SMs, `32,606 MiB` VRAM, 512-bit GDDR7 @ 28 Gbps = `1,792 GB/s` peak / `1,766 GB/s` @ `13,801 MHz` active; graphics boost `2,850 - 2,887 MHz` during decode -> `124.5 TFLOP/s` FP32, `249.0 TFLOP/s` FP16/BF16 Tensor Core FP32-accum, `995.8 TOP/s` INT8 Tensor Core).
  - Host & Interconnect: Windows 11 WDDM uncached DDR5-backed PCIe H2D peak `41.0 GB/s` (`38.2 GiB/s`); AMD Ryzen 9 9950X3D (16C/32T Zen 5 AVX-512), 2-channel DDR5 shared ceiling `67 - 70 GB/s` (`68.5 GB/s` midpoint) shared between CPU experts and PCIe DMA.

---

## 1. Exact VRAM Breakdown During Decode (All 32,606 MiB Accounted For)

Measured from `llama-server` startup/reclaim logs, exact GGUF tensor headers, and live `nvidia-smi` decode polling (graphs ON vs graphs OFF).

| Component | Sub-components (exact GGUF / `llama.cpp` allocations) | VRAM (MiB) | % of 32,606 MiB |
|---|---|---:|---:|
| **1. Target Dense Weights (`CUDA0 model buffer`)** | Attn Q/K/V/O + CSA/HCA/Indexer (`4,870.78`), Shared Experts 40L (`1,269.84`), `lm_head` Q6_K (`517.84`), Routers 40L F32 (`300.12`), Engram GPU dense (`246.25`), HC 40L F32 (`150.01`), Norms + align (`0.82`) | **7,355.66** | 22.56% |
| **2. Target MoE VRAM Cache (`--moe-cache-mib 18450`)** | 7 quant-type groups, **1,842 slots** (`46.05/layer` = `11.99%` of 15,360 routed experts): `1L q2_K` (40 slots, `323.44`), `6L iq2_xs` (277, `2,118.08`), `3L iq2_xxs` (135, `984.81`), `10L iq2_s` (466, `4,382.40`), `5L iq3_xxs` (229, `2,314.60`), `10L iq3_xxs` (466, `5,365.37`), `5L iq2_s` (229, `2,475.62`) = `17,964.32` banks + `454.04` slot maps/metadata/align | **18,418.36** | 56.49% |
| **3. Target KV + HCA/CSA + Decode Compute** | SWA raw KV 8,448 cells x 40L f16 (`330.00`), CSA comp KV 32,768 cells x 3L (`120.00`), HCA comp KV 65,536 cells x 1L (`80.00`), CSA+HCA comp state (`0.16`), decode compute buffer (`87.67`), DFlash target feature buf 3L (`3.75`) | **621.58** | 1.91% |
| **4. Drafter (`dspark_exp_iq2xxs.gguf`)** | Model weights (`4,058.61`: routed IQ2_XXS `3,341.25` + attn Q8_0 `384.97` + fc/Markov `205.94` + shared Q8_0 `107.58` + HC/router/norms `18.87`), SWA KV 256 cells x 3L (`1.50`), compute buffer (`90.03`) | **4,150.14** | 12.73% |
| *Subtotal: Explicit `llama.cpp` CUDA0 buffers* | *Target (`26,395.60`) + Drafter (`4,150.14`)* | *30,545.74* | *93.68%* |
| **5. CUDA Runtime / cuBLAS / Scratch Overhead** | Measured `nvidia-smi` with CUDA graphs OFF (`31,502 - 30,545.74`): CUDA context, cuBLAS/cuBLASLt workspaces, VMM page rounding | **956.26** | 2.93% |
| **6. CUDA Graph Pool (Decode `k=1..6`)** | Measured delta graphs ON (`31,674 MiB`) vs OFF (`31,502 MiB`) across 81 GPU splits (`146 MiB` on `50k` since `k=1` never occurred) | **172.00** | 0.53% |
| **7. Windows WDDM / DWM Reserved** | Hardware/OS reserve invisible to `nvidia-smi memory.used` (`32,606 - (31,674 + 514)`, matches idle `32,607 - 32,187 = 420 MiB`) | **418.00** | 1.28% |
| **8. Free VRAM During Decode** | Measured live via `nvidia-smi` (`514 MiB` on `32k`, `540 MiB` on `50k`) | **514.00** | 1.58% |
| **TOTAL RTX 5090 VRAM** | **100.00% accounted for** | **32,606.00** | **100.00%** |

*(During prefill, `vram_lend` lends the `18,418.36 MiB` MoE cache to host the `8,033.59 MiB` prefill compute buffer + `3,037.50 MiB` prefetch staging + `480 MiB` DFlash buffer = `21,558 MiB` peak prefill VRAM; `vram_reclaim` restores the cache 100% cold right before decode.)*

---

## 2. Measured Timing at Every Decode Stage

### A. Undistorted Wall-Clock Breakdown (CUDA Graphs ON, `LLAMA_DSV41_PROF_DECODE=1`)

| Wall-Clock Component | `req_32k` T1 Full Avg (149 steps, 512 tok) | `req_32k` T1 Steady (steps 51-100) | `req_50k` T1 Full Avg (26 steps, 99 tok) | Per Generated Token (`32k` / `50k`) | Notes |
|---|---:|---:|---:|---:|---|
| **Drafter forward (`dspark_exp_iq2xxs`)** | **1.85 ms** | 1.85 ms | **2.02 ms** | 0.54 / 0.53 ms | `275.58 ms / 149` (`32k`), `52.57 ms / 26` (`50k`), 3L GPU-resident |
| **Target `copy_wt` (Serial GPU Attn+Router+HC+Pass1/2 + PCIe overhang)** | **26.4 ms** | **22.17 ms** | **~58 ms*** | 7.68 / 15.2 ms | Includes `moe_copy` (`1.09 - 1.19 ms`: `sel_get 0.30`, `sync_wait 0.35`, `lru 0.17`, `up_submit 0.32`) |
| **Target `cpu_run` (CPU AVX-512 experts overlapped with PCIe H2D)** | **36.4 ms** | **37.82 ms** | **~46 ms*** | 10.60 / 12.1 ms | `32k` steady: `975 MiB` PCIe + `800 MiB` CPU in `37.82 ms` = `~49.3 GB/s` DDR5; `50k` runs first ~15 steps at `share_q=0` (PCIe-only) while filling 1,842 slots |
| **CUDA graph launch + capture (`gpu_launch`)** | **5.9 ms** | **3.77 ms** | **~16 ms*** | 1.72 / 4.2 ms | Steps 1-50 `8.11 ms` (captures `k=1..6`) -> steady `3.77 ms` (`3,726` launches / `225` captures) |
| **Host input copies + Engram + sync (`copy_inp` + `pf_inp` + `set_inp` + `tail_sync`)** | **3.6 ms** | **3.3 ms** | **~4.5 ms** | 1.05 / 1.18 ms | `copy_inp 1.76`, `pf_inp 0.46`, `engram 0.61` (NVMe gather `0.26` + prefetch `0.34`), `tail_sync 0.82`, `set_inp 0.23` |
| **Residual server/sampling/dispatch overhead** | **2.2 ms** | **1.0 ms** | **~0.6 ms** | 0.67 / 0.16 ms | Device argmax + HTTP SSE + token verify |
| **TOTAL Wall-Clock** | **76.35 ms/step** | **69.9 ms/step** | **127.11 ms/step** | **22.26 / 33.72 ms/tok** | **`44.92 t/s` (`32k`) / `29.65 t/s` (`50k`)** |

*\*`req_50k` T1 has only 26 verify steps (< 50-step `PROF_DEC` print interval), so `copy_wt`/`cpu_run`/`gpu_launch` are partitioned from exact `50k` `up_tot = 54,159 MiB` (`2,083 MiB/step` PCIe), `hit = 56.7%`, and `cuda_graph` (`1,930` launches / `727` captures / `1,343` direct). Because `llama-moe-cache.cpp:3556` sets `share_q = 0` until all 1,842 slots fill (~15-18 steps), over half of `req_50k` T1 runs PCIe-only at `41.0 GB/s` instead of `68.5 GB/s` joint DDR5.*

### B. Per-Stage GPU Kernel Timing (`GGML_CUDA_PROF_OPS=2`, Normalized to 1 Target+Draft Cycle)

Averaged across all pure-decode windows (`9` windows on `32k`, `1` window on `50k`), normalized by exact `40.0 / cnt(GET_ROWS:ffn_moe_slots)` (`scale = 1.4179` on `32k`, `1.4706` on `50k`). `CUDA_PROF_OPS=2` disables CUDA graphs and measures pure GPU-side `cudaEventElapsedTime` per kernel (`MUL_MAT_ID` overlaps with `cpu_run` in wall-clock).

| Decode Stage (GPU Kernels) | `req_32k` T1 (ms/step) | `req_50k` T1 (ms/step) | `req_32k` (ms/tok) | Key Ops Included |
|---|---:|---:|---:|---|
| **Attention Q/K/V/O + Comp/Idx projections** | **5.96** | **6.02** | 1.73 | `attn_out` (`1.72`), `attn_wo_a` (`1.33`), `q_a`/`q_b`/`kv`/`comp`/`idx` (`2.91`, 40 target + 3 draft layers) |
| **FlashAttention (`V_is_K_view=true`, 40L + 3L)** | **3.24** | **3.56** | 0.94 | `FLASH_ATTN_EXT` (`cnt = 43.0`, gather path over 128 SWA + 512 top-k sparse KV) |
| **Concat `k_all` + Lightning Indexer + Top-K + RoPE + KV write** | **3.70** | **4.40** | 1.08 | `CONCAT` (`1.91`/`2.06`), `TOP_K` (`0.89`/`1.10`), `ROPE` (`0.46`), `SET_ROWS` (`0.40`), `LIGHTNING_INDEXER` (`0.04`/`0.41`) |
| **Router (`ffn_moe_logits`) + MoE slot lookup (`GET_ROWS`)** | **2.41** | **2.49** | 0.70 | `ffn_moe_logits` (`0.89`/`0.90`, 43x), `GET_ROWS:ffn_moe_slots` (`1.52`/`1.59`, 40x) |
| **Routed MoE GPU (hits + fills, Pass 1 + Pass 2 + merge)** | **8.40** | **8.56** | 2.44 | `ffn_moe_down` (`3.37`/`3.57`, 83x), `gate` (`1.78`), `up` (`1.70`), `ADD:down_merged` (`1.55`/`1.47`, 80x) |
| **Shared Expert (40L target + 3L draft) + SwiGLU** | **3.62** | **4.23** | 1.05 | `ffn_shexp` (`1.18`/`1.35`), `ffn_up` (`0.86`/`0.97`), `ffn_gate` (`0.78`/`0.94`), `GLU` (`0.80`/`0.97`) |
| **Hyper-Connections (`hc_mixes` + `pre`/`post`/`comb`)** | **5.45** | **5.47** | 1.59 | `hc_comb` (`1.91`), `hc_mixes` (`1.36`), `hc_pre` (`1.18`), `hc_post` (`1.00`) across 86 calls |
| **`lm_head` (`result_output`, target + draft)** | **0.71** | **0.74** | 0.21 | `MUL_MAT:result_output` (`cnt = 2.0`: 1 target Q6_K + 1 draft) |
| **Norms + Residual Adds + `CONT`/`CPY`/other `GET_ROWS`** | **8.61** | **8.54** | 2.51 | `CONT` (`2.02`), `RMS_NORM` (`1.17`), other `GET_ROWS` (`0.92`), other `ADD` (`0.71`), `CPY` (`0.31`), misc/Engram GPU (`3.48`) |
| **Total GPU Kernel Time (`op_sum`, graphs OFF)** | **42.10** | **44.01** | **12.25** | *(Host launch gap without graphs: `split_span - op_sum = 11.9 ms`)* |

---

## 3. Theoretical Hardware Limits Per Stage (RTX 5090 Roofline + PCIe/DDR5)

Computed at RTX 5090 decode clocks (`2.86 GHz`: `124.5 TFLOP/s` FP32, `249.0 TFLOP/s` FP16 TC, `995.8 TOP/s` INT8 TC) and `1,792 GB/s` GDDR7 bandwidth (`req_32k` T1 `avg_k = 3.97` shown; `req_50k` T1 `avg_k = 4.63` in parentheses where different).

| Stage | Exact FLOPs / step | Exact Bytes Read / step | Arith. Intensity (FLOP/B) | Compute Limit (ms/step) | VRAM / Bus Limit (ms/step) | Measured Time (ms/step) | Achieved BW & % of Peak | Bound By |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Drafter forward (`dspark`, 3L, `k=6`, 3 exp/tok)** | 11.2 GFLOP | 1.15 GB VRAM | 9.7 | 0.011 | **0.642** (GDDR7) | **1.85** (wall, graphs ON) | 622 GB/s (**34.7%**) | GDDR7 + 3L launch latency |
| **Attn Q/K/V/O + Comp/Idx proj (40L)** | 40.7 (47.5) GFLOP | 5.11 GB VRAM | 8.0 (9.3) | 0.041 (0.048) | **2.849** (GDDR7) | **5.96** (6.02) | 857 GB/s (**47.8%**) | **GDDR7 BW** (`mmq-few`/`mmvq`) |
| **FlashAttn (40L sparse: 128 SWA + 512 top-k)** | 13.3 (15.5) GFLOP | 0.10 (0.12) GB KV | 128 | 0.053 (0.062) | **0.058** (0.067) | **3.24** (3.56) | 32 GB/s (latency) | Small-tile gather kernel overhead |
| **Concat `k_all` (38L `raw_k + comp_k`)** | 0 | 1.75 (2.33) GB R+W | 0.0 | 0.000 | **0.975** (1.302) | **1.91** (2.06) | 916-1,131 GB/s (**51-63%**) | **GDDR7 BW** (unnecessary copy, Backlog #4) |
| **Router (`ffn_gate_inp`, 40L F32)** | 0.63 (0.73) GFLOP | 0.31 GB VRAM | 2.0 (2.3) | 0.005 (0.006) | **0.176** (GDDR7) | **0.89** (0.90) | 353 GB/s (**19.7%**) | GDDR7 + small-grid F32 `mmvf` |
| **Routed MoE GPU (hits + fills)** | 58.5 (67.2) GFLOP | 5.59 (6.56) GB VRAM | 10.4 (10.2) | 0.059 (0.067) | **3.122** (3.661) | **6.85** (7.09)* | 816-925 GB/s (**46-52%**) | **GDDR7 BW** (2-pass `MUL_MAT_ID` + PCIe contention) |
| **Shared Expert (40L Q5_K/Q8_0)** | 11.2 (13.1) GFLOP | 1.33 GB VRAM | 8.4 (9.8) | 0.011 (0.013) | **0.743** (GDDR7) | **2.82** (3.26) | 472 GB/s (**26.3%**) | GDDR7 + `k=1..6` low occupancy |
| **HC (`hc_mixes` 80x F32 + pre/post/comb)** | 0.31 (0.37) GFLOP | 0.16 GB weights + ~0.5 GB act | 2.0 | 0.003 | **0.368** (GDDR7) | **5.45** (5.47) | ~121 GB/s (**6.8%**) | Launch/sync latency (320 tiny kernels/step) |
| **`lm_head` (`output.weight` Q6_K)** | 5.26 (6.13) GFLOP | 0.54 GB VRAM | 9.7 (11.3) | 0.005 (0.006) | **0.303** (GDDR7) | **0.71** (0.74) | 765 GB/s (**42.7%**) | **GDDR7 BW** |
| **PCIe H2D Miss Fill (`cs=0.00` pure PCIe)** | 0 | 1.82 GB/step (`32k` steady) | 0.0 | 0.000 | **44.4** (`41.0 GB/s`) | **~48.5** (`copy_wt` delta) | **39.3 GB/s (95.9% of WDDM peak)** | **WDDM PCIe H2D ceiling** |
| **Joint PCIe H2D + CPU AVX-512 (`cs=0.45`)** | 12.2 (16.0) GFLOP (CPU) | **1.87 GB/step** (`32k`) / **3.33 GB/step** (`50k`) | 6.5 | ~4 ms (16C AVX-512) | **27.4 ms** (`32k`) / **48.6 ms** (`50k`) @ `68.5 GB/s` | **36.4 - 37.8 ms** (`32k`) | **49.3 - 57 GB/s (72 - 83% of 2-ch DDR5)** | **2-channel DDR5 ceiling (`67-70 GB/s`)** |

*\*`6.85 ms` (`32k`) / `7.09 ms` (`50k`) is `MUL_MAT_ID` (`gate+up+down`); `+1.55 ms` for `ADD:ffn_moe_down_merged`. Total GPU compute floor across all matmuls + FlashAttn is only **`0.19 ms/step`**.*

---

## 4. Ideal / Clairvoyant Cache Limit (Belady's MIN) & Theoretical Decode `t/s` Ceiling

Traced via `LLAMA_MOE_CACHE_TRACE` across all decode steps of `req_32k.json` T1 (`94,873` unique lookups across 149 steps; live server `95,075`) and `req_50k.json` T1 (`20,124` unique lookups across 26 decode + 1 warmup step; live server `20,091`), simulated at the exact 7-group slot capacities of `--moe-cache-mib 18450` (**1,842 total slots = `11.99%` of 15,360 routed experts**).

### A. Cache Hit Rate & Miss Volume Comparison (`--moe-cache-mib 18450`, Cold-Start T1)

| Replacement Policy (Cold-Start T1) | `req_32k` Hit % | `req_32k` Misses (/step) | `req_32k` Miss Vol (GB/step) | `req_50k` Hit % | `req_50k` Misses (/step) | `req_50k` Miss Vol (GB/step) |
|---|---:|---:|---:|---:|---:|---:|
| **Pure LRU (per-group, admit all)** | 66.55% | 31,731 (213.0) | 317.1 GB (2.128) | 55.91% | 8,873 (328.6) | 88.3 GB (3.396) |
| **Live CRF-LRFU (`cs=0.45`, measured)** | **70.61%** | **27,942 (187.5)** | **279.2 GB (1.874)** *(162.7 GB PCIe + 116.5 GB CPU)* | **56.67%** | **8,705 (322.4)** | **86.6 GB (3.332)** *(56.8 GB PCIe + 29.8 GB CPU)* |
| **Belady's MIN (per-group, admit all)** | 81.68% | 17,385 (116.7) | 173.4 GB (1.164) | 68.36% | 6,368 (235.9) | 63.6 GB (2.448) |
| **Belady's MIN (per-group, optimal bypass)** | **82.03%** | **17,053 (114.4)** | **170.4 GB (1.144)** | **68.63%** | **6,312 (233.8)** | **63.1 GB (2.428)** |
| **Belady's MIN (global 1,842 slots, bypass)** | 82.82% | 16,301 (109.4) | 164.4 GB (1.103) | 69.11% | 6,217 (230.3) | 62.3 GB (2.398) |
| **Compulsory Cold-Start Floor (infinite VRAM)** | **91.10%** | **8,445 (56.7)** | **85.3 GB (0.572)** *(55.0% of all 15,360 experts touched)* | **71.46%** | **5,743 (212.7)** | **57.7 GB (2.221)** *(37.4% of all 15,360 experts touched)* |
| **100% VRAM Hit Floor (0 misses, warm/infinite)** | 100.00% | 0 (0.0) | 0.0 GB (0.000) | 100.00% | 0 (0.0) | 0.0 GB (0.000) |

### B. Transfer Time Floor & Theoretical Decode `t/s` Ceilings

- **Engine+DDR5:** Current post-Commit-39 serial GPU + draft + launch floor (`~27.8 ms/step` with misses, `~24.8 ms/step` at 0 misses) + miss bytes at sustained `52 GB/s` (or ideal `68.5 GB/s`) joint CPU+PCIe DDR5.
- **Hardware Roofline (Serial / Overlapped):** Pure GDDR7 hardware floor (`10.4 ms/step` `32k`, `11.4 ms/step` `50k` at `1,792 GB/s`) + (or `max` with) miss bytes at `68.5 GB/s` DDR5 ceiling.

| Scenario | Min PCIe-Only Time (`41.0 GB/s`) | Min Joint DDR5 Time (`68.5 GB/s`) | Current Engine + `52 GB/s` DDR5 | Current Engine + `68.5 GB/s` DDR5 | Pure HW Roofline (Serial / Overlapped) |
|---|---:|---:|---:|---:|---:|
| **`req_32k.json` T1 (512 tok, 3.436 tok/step)** | | | | | |
| Live CRF-LRFU (`cs=0.45`, **measured `44.92 - 45.09 t/s`**) | 45.7 ms/step | 27.4 ms/step | 53.8 t/s *(63.9 ms steady)* | 62.2 t/s | 91.0 / 125.6 t/s |
| **Belady's MIN (per-group, optimal bypass, `82.03%` hit)** | **27.9 ms/step** | **16.7 ms/step** | **68.9 t/s** *(49.8 ms)* | **77.1 t/s** | **126.8 / 205.8 t/s** |
| Compulsory cold-start floor (infinite VRAM, `91.10%` hit) | 14.0 ms/step | 8.4 ms/step | 88.4 t/s *(38.9 ms)* | 94.9 t/s | 183.2 / 330.4 t/s |
| 100% VRAM hit floor (0 misses, 0 PCIe, 0 CPU) | 0.0 ms/step | 0.0 ms/step | 138.3 t/s *(24.8 ms)* | 138.3 t/s | 330.4 / 330.4 t/s |
| **`req_50k.json` T1 (99 tok, 3.808 tok/step)** | | | | | |
| Live CRF-LRFU (`cs=0.45`, **measured `29.65 t/s`**) | 81.3 ms/step | 48.6 ms/step | 40.9 t/s *(93.1 ms steady)* | 49.0 t/s | 63.4 / 78.3 t/s |
| **Belady's MIN (per-group, optimal bypass, `68.63%` hit)** | **59.2 ms/step** | **35.4 ms/step** | **50.3 t/s** *(75.7 ms)* | **59.1 t/s** | **81.3 / 107.4 t/s** |
| Compulsory cold-start floor (infinite VRAM, `71.46%` hit) | 54.2 ms/step | 32.4 ms/step | 53.1 t/s *(71.7 ms)* | 62.0 t/s | 86.9 / 117.5 t/s |
| 100% VRAM hit floor (0 misses, 0 PCIe, 0 CPU) | 0.0 ms/step | 0.0 ms/step | 146.3 t/s *(26.0 ms)* | 146.3 t/s | 334.0 / 334.0 t/s |

## Key Analytical Takeaways
1. Live CRF-LRFU + 45% CPU bypass beats pure LRU by `+4.06 pp` (`-3,789` misses on `32k`) because routing the lowest-CRF 45% of misses to CPU acts as an admission filter against one-shot tail experts.
2. On `req_32k` T1 (512 tok), Belady's MIN reduces misses by `-39.0%` (`70.61% -> 82.03%`, `16.7 ms/step` at `68.5 GB/s` DDR5), raising the realistic current-engine ceiling to `68.9 - 77.1 t/s` (`126.8 / 205.8 t/s` HW roofline).
3. On `req_50k` T1 (99 tok), `91.0%` of Belady's misses (`5,743 / 6,312`) are unavoidable compulsory cold-start misses (Belady `68.63%` vs infinite-VRAM floor `71.46%`). Because `share_q = 0` until all 1,842 slots fill (~15-18 steps), over half of `req_50k` T1 runs PCIe-only (`41.0 GB/s`) without CPU DDR5 help.
4. The 7-group quant-type partitioning costs only `0.79 pp` (`32k`) / `0.48 pp` (`50k`) vs a hypothetical global 1,842-slot Belady pool.
