# DeepSeek-V4.1-Flash-1214 Post-Commit-47 Single-Turn T1 Decode Bottleneck Audit

## Background & Purpose
After Commits 25-47 (2-pass full DMA, broadcast `raw_k` + vectorized `uint4` concat, AVX-512 i-quant CPU kernels, Blackwell `DKQ=512, DV=512` MMA FlashAttention + `V_is_K_view`, `ggml_gallocr` plan caching, Blackwell F32 split-K `mmvf` + `mmq-few` crossover tuning, imatrix-quantized GPU-resident `dspark_exp_iq2xxs.gguf`, slack-aware CPU cross-layer prefetching, and prefill-prepared MoE cache seeding with balanced `0.25` cold-start CPU share), two fundamental performance questions remained open for realistic single-turn (T1) decode:

1. **Part A -- GPU-Resident Floor (100% VRAM Hit / Zero Misses):** Even if we pretend 100% of routed experts fit in RTX 5090 VRAM (0 PCIe fills, 0 CPU experts), why is decode still `17.94 ms/step` at `k=1` (vs `~7.3 ms` GDDR7 roofline) and `31.37 - 36.25 ms/step` at `k=6` (vs `~11.6 ms` GDDR7 roofline)? Which milliseconds are kernel HBM3e bandwidth inefficiency, which are launch/grid bugs, which are unnecessary copies, and which are pure GPU-idle host-sync bubbles?
2. **Part B -- Real T1 PCIe H2D & DDR5 Saturation (`FORCE_HIT=0`):** During real single-turn T1 decode (with `LLAMA_MOE_CPU_PF=0` and `1`), why does full-step average DDR5 utilization sit at only `32 - 39%` (`21.8 - 26.8 GB/s`) of the Ryzen 9 9950X3D's `68.5 GB/s` 2-channel ceiling? Where does every millisecond of the step wall-clock go between GPU compute, active PCIe H2D, overlapped compute+H2D, CPU FFN overhang, synchronous NVMe Engram fetches, and host-GPU sync bubbles?

This document records the complete, hardware-verified post-Commit-47 bottleneck decomposition using `LLAMA_DSV41_PROF_DECODE=1` (CUDA graphs ON), `GGML_CUDA_PROF_OPS=2` (and why it distorted prior GPU kernel estimates), and **9 Nsight Systems 2026.3.2 CUPTI hardware traces (`--trace=cuda --cuda-graph-trace=node`)** with zero event-recording distortion. All temporary diagnostic hooks (`LLAMA_MOE_FORCE_HIT`, `GGML_CUDA_PROF_OPS=3`, `LLAMA_MOE_DMA_AUDIT`) were cleanly reverted after measurement.

---

## Hardware, Software & Workload Setup

- **Commit / Branch:** `e260f5229` (Commit 49, code identical to Commit 47 `06076ad78`) on `erokhins/unsloth-b13171-dsv41`.
- **Hardware:**
  - **GPU:** NVIDIA GeForce RTX 5090 (`sm_120`, 170 SMs, `32,606 MiB` VRAM, 512-bit GDDR7 @ `1,792 GB/s` peak, `96 MiB` L2, `asyncEngineCount=1`, `0.19 ms/step` theoretical compute floor at `2.86 GHz`).
  - **Host & Bus:** Windows 11 WDDM 3.2 (driver `610.88`, CUDA `13.4`), isolated uncached DDR5-backed PCIe H2D peak `41.0 GB/s` (`38.2 GiB/s`); AMD Ryzen 9 9950X3D (16C/32T Zen 5 AVX-512, 96 MiB 3D V-Cache L3), 192 GiB DDR5, 2-channel DDR5 shared ceiling `67 - 70 GB/s` (`68.5 GB/s` midpoint shared between CPU AVX-512 experts and PCIe DMA).
- **Model & Winning Single-Turn T1 Flags (no T2):**
  - Target: `DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf` (40 layers, `n_embd=5120`, `n_expert=384`, `n_expert_used=6`, `7.36 GiB` dense on GPU, `149.6 GiB` routed experts 100% pinned in RAM via `LLAMA_MOE_CACHE_PIN_FRAC=0.82` = `9.74 MiB/expert`, `125.9 GiB` lazy-mmap Engram tables on NVMe).
  - Drafter: `engine-experiments/tmp/dspark_exp_iq2xxs.gguf` (`4,059 MiB` GPU-resident, 3 layers, `block_size=5`).
  - Flags: `--moe-cache-mib 18450 --moe-cache-cpu-share 0.45 --spec-draft-p-min 0.55 -c 65536 -fa on -t 16 -b 8192 -ub 8192 -fit off -cmoe -lm auto --lazy-mode on --ctx-checkpoints 0` (`LLAMA_MOE_CACHE_DOWN_DMA=1`, `LLAMA_MOE_CACHE_PREFILL_BORROW=1`, Commit 47 defaults: `PREFILL_PREP=1, PREFILL_FILL=0.10, PREFILL_CRF=16.0, COLD_CPU_SHARE=0.25`).
- **Realistic Single-Turn T1 Workloads (Extended Long Generations for Steady-State Stability):**
  - **`req_32k.json` T1:** `28,522` prompt tokens, `MAX_TOK=1536` -> naturally generates `1,117 - 1,250` tokens (`305 - 368` verify steps = `6 - 7` full 50-step `PROF_DEC` windows; steady-state capture `t=63..68s`).
  - **`req_cobol50k.json` T1:** Extracted from `qwen4_xhigh_5traj_350k.json` (`cobol_modernization` turn 72), `46,448` prompt tokens, `MAX_TOK=1536` -> naturally generates `508 - 825` tokens (`112 - 199` verify steps = `2 - 4` full 50-step `PROF_DEC` windows; steady-state capture `t=68..73s`). Much more stable at ~50k context than `req_50k.json`'s 99 tokens (26 steps).
  - **`req_50k.json` T1:** `43,559` prompt tokens, `99` generated tokens (`26` verify steps), retained for direct apples-to-apples continuity with `PASSDOWN-decode.md` and `ROOFLINE-decode.md`.

---

## 1. Critical Instrumentation Audit: Why Prior `GGML_CUDA_PROF_OPS=2` Numbers Distorted GPU Bottlenecks

Before interpreting any kernel breakdown, this audit uncovered two severe systematic artifacts in `GGML_CUDA_PROF_OPS=2` (and one in Commit 44's `cudaEvent` cross-stream overlap probe):

1. **`GGML_CUDA_PROF_OPS=2` (CUDA graphs OFF) inflates small kernels by `15 - 20 ms/step` of WDDM host-submit latency:**
   - In `ggml/src/ggml-cuda/ggml-cuda.cu:4634`, `GGML_CUDA_PROF_OPS=2` disables CUDA graphs and executes:
     ```cpp
     cudaEventRecord(ev_s, stream);        // fires immediately on GPU if stream is drained
     ggml_cuda_compute_forward(ctx, node); // CPU takes 10-30 us to build args + submit via WDDM
     cudaEventRecord(ev_e, stream);        // fires after the ~1-3 us kernel
     ```
   - On `fh1_32k_k1_cs0_f0` (`k=1`, 0 routed experts), `GGML_CUDA_PROF_OPS=2` reported `op_sum = 30.48 ms/step`, which is **2.04x larger than the entire real CUDA-graph wall-clock step (`14.95 ms/step`)**!
   - Specifically, `GGML_CUDA_PROF_OPS=2` misreported:
     - `HC` (`dsv4_hc_pre/comb/post/weights`): reported **`5.45 ms/step`** in `ROOFLINE-decode.md` -> true CUPTI CUDA-graph time is **`0.45 - 0.51 ms/step`** (`11x` smaller!).
     - `GET_ROWS:ffn_moe_slots`: reported **`1.24 - 1.52 ms/step`** (`31 us/call`) -> true CUPTI CUDA-graph time is **`< 0.06 ms/step`** (`< 1.5 us/call`).
     - Dense `MUL_MAT` HBM3e efficiency: appeared to be **`~42%`** -> true CUPTI CUDA-graph efficiency is **`72 - 82%` of RTX 5090 HBM3e (`1,296 - 1,471 GB/s`)**!
2. **`GGML_CUDA_PROF_OPS=2` silently skipped fused kernels (`ggml_cuda_try_fuse` & `ggml_cuda_mmvq_multi`):**
   - `ggml_cuda_try_fuse()` runs *before* `do_prof_ev` (`ggml-cuda.cu:4532`) and executes `continue;`. Testing `GGML_CUDA_PROF_OPS=3` (graph-internal `cudaEventRecordExternal`) exposed that Pass 1's `ffn_moe_gate + ffn_moe_up + swiglu_limited` fuses into `FUSE:MUL_MAT_ID:ffn_moe_gate->GLU:ffn_moe_swiglu_limited`, whereas **Pass 2 fails to fuse** and runs as 3 separate unfused ops!
3. **PDL (Programmatic Dependent Launch) overlap on `flash_attn_stream_k_fixup_uniform`:**
   - Raw per-kernel sums in CUPTI show `flash_attn_ext_f16 = 3.21 ms/step` and `flash_attn_stream_k_fixup_uniform = 3.24 ms/step` at `k=6`. However, `fixup_uniform` uses `ggml_cuda_pdl_lc()` / `ggml_cuda_pdl_sync()` (`ggml/src/ggml-cuda/fattn-common.cuh:1252-1280`), so it launches concurrently with `flash_attn_ext_f16` and waits on `pdl_sync`. Exact CUPTI interval overlap proves `3.14 ms/step` (`97%`) of `fixup_uniform` overlaps with `flash_attn_ext_f16`, leaving a **true union of `3.31 ms/step`** (`3.25 ms` main + `0.10 ms` net fixup at `k=6`; `0.93 ms` main + `0.37 ms` net fixup at `k=1`).
4. **Correction to Commit 44's Pass-1 vs DMA overlap measurement:**
   - Commit 44 (`PREFETCH-DMA-AUDIT-decode.md`) used cross-stream `cudaEventElapsedTime` on Windows 11 WDDM and measured `0.0%` overlap between Pass-1 GPU compute and `dma.queue` H2D. Because WDDM batches `cudaEvent` retirement on submission boundaries, cross-stream `cudaEvent` timestamps hid real hardware overlap. Direct CUPTI hardware timestamps on `real_32k_pf0/pf1` and `real_cobol50k_pf0/pf1` prove that **Pass-1 `MMVQ_MOE` DOES overlap with `dma.queue` H2D for `4.12 - 6.05 ms/step` (`66% - 84%` of all `MMVQ_MOE` GPU time)**! What WDDM actually imposes is a **`44 - 46 us/layer` (`1.43 - 1.70 ms/step`) cross-stream `event_wait(dma.ready)` wakeup stall** before Pass 2 starts.

### Measurement Methodology Used in This Audit
- **Sweep-line PDL-adjusted non-overlapped kernel attribution:** Every GPU kernel interval `[start, end)` from CUPTI (`CUPTI_ACTIVITY_KIND_KERNEL`) is swept in timestamp order. Whenever a PDL successor overlaps its predecessor, elapsed time is credited to the active primary kernel so `sum(all categories) == exact GPU_kern_union`, and `GPU_kern_union + GPU_IDLE == exact 100.0% of Wall/step`.
- **Cross-layer slot hashing for Mode 2 (`LLAMA_MOE_FORCE_HIT=2`):** Mapping `slot = e % main_cap()` caused artificial cross-layer L2 aliasing inside shared multi-layer VRAM banks (10 layers reading the same slots inside RTX 5090's 96 MiB L2). We verified and fixed this during testing with `slot = (il * 47 + e * 13) % main_cap()` paired with `LLAMA_MOE_CACHE_PREFILL_FILL=1.0` so all `main_cap()` slots hold real quantized weights from RAM with zero artificial L2 aliasing.

---

## 2. Part A: 100% VRAM-Hit / Skip-Missing-Experts Floor (Post-Commit 47)

### Legend & Column Definitions (Tables 2A, 2A-bis & 2B)
- **Split structure (`41 splits` vs `121 splits`):** When `--moe-cache-cpu-share 0.0`, the target 40-layer graph has **41 GPU splits** (split 0 = embed + layer 0 Attn/Router; splits `1..40` = each layer's GPU MoE + next layer's Attn/Router, with a `moe_copy` host-GPU sync boundary before every layer's MoE). When `--moe-cache-cpu-share 0.45`, each layer is split into **3 splits** = **121 total splits (81 GPU + 40 CPU)**: Split `3*il+1` (GPU MoE Pass 1 + Pass 2), Split `3*il+2` (16-thread AVX-512 CPU MoE, running concurrently with Split `3*il+1`), and Split `3*il+3` (GPU merge + shared expert + HC post + layer `il+1` Attn/Router).
- **Mode 1 (`LLAMA_MOE_FORCE_HIT=1`, skip missing experts):** Sets `fills.clear(); cpu.clear();`, leaves `cpu_map` all `-1`, and maps non-resident experts to `-1` in `slot_map_2p`. With `FILL=0.0`, **0%** of routed experts run (pure dense + attention + glue + empty-`MUL_MAT_ID` + host-sync floor). With `FILL=0.10`, only the 10% pre-warmed resident hits (~9 - 13%) run.
- **Mode 2 (`LLAMA_MOE_FORCE_HIT=2`, force 100% VRAM hit):** With `FILL=1.0`, maps every selected expert to a valid resident VRAM slot `(il * 47 + e * 13) % main_cap()` with 0 PCIe fills and 0 CPU experts (all 6 experts/token run on GPU from VRAM).
- **Fixed `k=6`:** Runs `dspark_exp_iq2xxs.gguf` with `--spec-draft-n-max 5 --spec-draft-p-min 0.0` so every drafted verify step executes `k=6` tokens (1 anchor + 5 draft tokens), isolating batch-6 GPU scaling without gibberish-induced acceptance variance.
- **`Steady sched` (`copy_wt`, `cpu_run`, `gpu_launch`, `copy_inp+pf_inp`):** Steady-state (`n=100..250`) averages from `[PROF_DEC sched]` with CUDA graphs ON. **Crucially, `sched` times ONLY `ggml_backend_sched_compute_splits()` for the 40-layer target model** -- starting *after* `set_inputs` (Engram) and stopping the instant the CPU launches the final split (Split 41 / 121) asynchronously on CUDA, **before** `tail_sync` waits for `lm_head` + `argmax` + D2H to finish on GPU, and **excluding** `dspark`'s own context/scheduler.
- **`Steady Wall`:** Full end-to-end step-to-step wall time (`step t` -> `step t+1`), including target `sched` + `tail_sync` + `dspark` draft + DFlash feature copy + `set_inputs`/Engram/verify loop (plus CUPTI node-tracing overhead on rows tagged `*(nsys)*`; see Table 2A-bis for the exact reconciliation).
- **`GPU_kern_union`:** Exact merged union of all GPU kernel intervals per step from CUPTI `nsys` (`sum` of all non-overlapped kernel categories, covering both target 40L and `dspark` 3L GPU kernels).
- **`GPU_IDLE`:** Exact `Wall/step - GPU_kern_union` (time where **zero** GPU kernels are executing on the RTX 5090).

### Table 2A: Wall-Clock Floor Across `k=1` vs `k=6`, Mode 1 vs Mode 2, `cs=0.0` (41 splits) vs `cs=0.45` (121 splits)

| Workload & Config (`18,450 MiB`, CUDA graphs ON) | Mode (`FILL`) | Splits | Steady `sched` (ms) | `copy_wt` | `cpu_run` | `gpu_launch` | `copy_inp` + `pf_inp` | `dspark` draft | Steady Wall (ms/step) | `eval` `tg` (t/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `req_32k` `k=1`, `cs=0.0` (0% exp, all `-1`) | Mode 1 (`0.0`) | 41 | **14.95** | 14.50 | 0.00 | 0.28 | 0.15 | 0.00 | **17.08** *(nsys)* | 60.44 |
| `req_32k` `k=1`, `cs=0.0` (~13% cached hits) | Mode 1 (`0.1`) | 41 | **15.08** | 14.64 | 0.00 | 0.27 | 0.16 | 0.00 | **16.82** | 59.44 |
| `req_32k` `k=1`, `cs=0.0` (100% hit, 240 exp) | Mode 2 (`1.0`) | 41 | **15.81** | 15.36 | 0.00 | 0.27 | 0.15 | 0.00 | **17.94** *(nsys)* | 53.91 (`tg_3s 59.89`) |
| `req_32k` `k=1`, `cs=0.45` (100% hit, 0 CPU) | Mode 2 (`1.0`) | 121 | **19.85** | 16.99 | **1.40** | **0.71** | **0.72** | 0.00 | **22.33** | 44.78 |
| `req_32k` `k=6`, `cs=0.0` (0% exp, all `-1`) | Mode 1 (`0.0`) | 41 | **17.63** | 16.96 | 0.00 | 0.40 | 0.26 | 1.76 | **23.25** *(nsys)* | 250.86 (`tg_3s 275.1`) |
| `req_32k` `k=6`, `cs=0.0` (~9% cached hits) | Mode 1 (`0.1`) | 41 | **18.78** | 18.11 | 0.00 | 0.42 | 0.25 | 1.77 | **24.31** | 240.98 |
| `req_32k` `k=6`, `cs=0.0` (100% hit, ~930 exp) | Mode 2 (`1.0`) | 41 | **25.25** | 24.47 | 0.00 | 0.47 | 0.24 | 1.76 | **31.37** *(nsys)* | 180.04 |
| `req_32k` `k=6`, `cs=0.45` (100% hit, 0 CPU) | Mode 2 (`1.0`) | 121 | **30.70** | 23.95 | **4.40** | **0.90** | **1.40** | 1.80 | **36.25** *(nsys)* | 152.38 (`tg_3s 170.4`) |
| `req_32k` `k=1..6` (`p_min=0.55`), `cs=0.45` | Mode 2 (`1.0`) | 121 | **30.69** | 23.88 | 4.38 | 0.97 | 1.43 | 1.80 | **38.44** | 150.68 |
| `cobol50k` (`46.4k`) `k=6`, `cs=0.0` (100% hit) | Mode 2 (`1.0`) | 41 | **25.49** | 24.67 | 0.00 | 0.51 | 0.30 | 1.79 | **33.42** | 174.62 |

### Table 2A-bis: Why `Steady Wall` Exceeds `Steady sched` by `+2.1 to +6.1 ms/step` (Exact Reconciliation)

The gap between `Steady sched` and `Steady Wall` in Table 2A has **two distinct components**:
1. **Real work outside target `sched` (`+0.89 ms` at `k=1`, `+3.13 - 3.39 ms` at `k=6` on `FORCE_HIT`, and `+7.5 - 8.5 ms` on real T1):**
   - **`tail_sync` (`~0.60 - 0.80 ms` per ubatch):** `sched` returns immediately after *launching* Split 41/121 asynchronously, so waiting for Layer 39's tail + `lm_head` (`0.34 - 0.68 ms`) + `argmax` + D2H lives in `llama-context.cpp`'s `tail_sync`. With speculative decoding (`k=6`), there are `~2.86` ubatches per verify step (`1` target verify + `~1.86` `dspark` accept/draft ubatches).
   - **`dspark` drafter forward (`+1.76 - 1.80 ms/step`):** Runs in its own separate `llama_context` / scheduler.
   - **DFlash target-feature D2H->CPU->H2D copy (`+0.75 - 1.1 ms/step` at `k=6`):** Copies 3 target hidden states via host RAM between target `sched` and `dspark`.
   - **`set_inputs` + Engram + server verify/SSE loop:** Only `~0.12 - 0.39 ms` on `FORCE_HIT` (repetitive gibberish tokens hit the OS page cache), but **`3.54 - 5.66 ms/step`** on real T1 decode when diverse tokens page-fault from the `125.9 GiB` NVMe Engram file.
2. **CUPTI `--cuda-graph-trace=node` overhead (`+1.24 - 2.49 ms/step` on `*(nsys)*` rows):** Tracing `2,627 - 3,252` individual graph nodes per step adds `~0.45 - 0.70 us/node`. Meanwhile, full-run `eval tg` is slower than `tg_3s` on Mode 2 because `eval` includes the one-time `~500 ms` `FILL=1.0` bulk prewarm + initial CUDA graph capture on step 1.

| Config | `Steady sched` (no `nsys`) | True Steady Wall (no `nsys`, from `tg_3s`) | Real Work Outside `sched` | `nsys` Steady Wall | CUPTI Node-Trace Overhead |
|---|---:|---:|---:|---:|---:|
| **`k=1`, `cs=0.0` (`fh2`, 100%-hit)** | `15.81 ms` | **`16.70 ms`** (`59.89 t/s`) | **`+0.89 ms`** (`tail_sync` `0.60` + `set_inp`/loop `0.29`) | `17.94 ms` | `+1.24 ms` |
| **`k=6`, `cs=0.0` (`fh1`, 0-exp)** | `17.63 ms` | **`20.76 ms`** (`275.1 t/s @ 5.71`) | **`+3.13 ms`** (`dspark` `1.76` + `tail_sync`/DFlash `1.00` + loop `0.37`) | `23.25 ms` | `+2.49 ms` |
| **`k=6`, `cs=0.45` (`fh2`, 100%-hit)** | `30.70 ms` | **`34.09 ms`** (`170.4 t/s @ 5.81`) | **`+3.39 ms`** (`dspark` `1.80` + `tail_sync`/DFlash `1.20` + loop `0.39`) | `36.25 ms` | `+2.16 ms` |

### Table 2B: Exact Millisecond Decomposition vs RTX 5090 Roofline (CUPTI Hardware Timestamps, PDL-Adjusted)

Every column sums to `100.0%` of measured `Wall/step` with zero unaccounted residual.

| Component (Per Verify Step) | `k=1` 0-exp (`fh1`, `cs=0`) | `k=1` 100%-hit (`fh2`, `cs=0`) | `k=6` 0-exp (`fh1`, `cs=0`) | `k=6` 100%-hit (`fh2`, `cs=0`) | `k=6` 100%-hit (`fh2`, `cs=0.45`) | RTX 5090 Roofline (`k=1` / `k=6`) | Gap Type & Root Cause |
|---|---:|---:|---:|---:|---:|---:|---|
| **Dense `MUL_MAT` (`MMVQ` + `MMQ_FEW` + `F32`/`BF16`)** | 5.50 ms | **5.37 ms** | 6.91 ms | **6.87 ms** | 6.79 ms | 4.41 / 4.97 ms | **GDDR7 BW (72 - 82% of peak!):** `7.90 GB` (`k=1`) -> `1,471 GB/s` (**82.1%**); `~8.9 GB` (`k=6`, target+draft) -> `1,296 GB/s` (**72.3%**). |
| **Routed MoE `MMVQ_MOE` (Pass 1 + Pass 2)** | **2.53 ms** | **3.47 ms** | **1.27 ms** | **9.15 ms** | 8.78 ms | 1.40 / 5.43 ms | **Grid bug at `k=1` + unfused empty Pass 2:** `k=1` empty `-1` launches `grid=(5120,6,1) = 30,720` blocks (`28.9 us/call` on `IQ3_XXS`, `2.53 ms` for 0 experts!). `k=6` empty Pass 2 takes `1.27 ms` (unfused); real `k=6` 930 experts (`9.73 GB`) = `7.88 ms` (**69.0% HBM3e**). |
| **`FLASH_ATTN_EXT` (`main` + net `fixup`)** | 1.28 ms | **1.29 ms** | 3.33 ms | **3.35 ms** | 3.34 ms | **0.06 / 0.06 ms** | **55x above roofline (under-occupancy / over-splitting):** 38L gather `flash_attn_ext_f16<512,512,1,8>` launches `480` 2-warp stream-K blocks (`80.0 us/L` = `3.05 ms`) for only `640` KV tokens (`0.10 GB` -> `32 GB/s`). PDL hides `3.14 ms` of `fixup` (`0.10 ms` net at `k=6`, `0.37 ms` at `k=1`). |
| **`CONCAT` (`38x k_all` + small)** | 0.28 ms | **0.28 ms** | 0.88 ms | **0.89 ms** | 0.88 ms | 0.00 ms | **Unnecessary memory copy:** `0.84 ms` at `k=6` (`22.1 us/L` x 38L) copying `raw_k + comp_k` into contiguous `k_all`. |
| **`RMS_NORM`** | 0.62 ms | **0.62 ms** | 0.76 ms | **0.76 ms** | 0.75 ms | ~0.15 / 0.20 ms | `253 - 276` launches/step (`4.2 - 5.6 us/call`). |
| **`HC_KERNELS` (`weights` + `pre` + `comb` + `post`)** | 0.41 ms | **0.45 ms** | 0.49 ms | **0.51 ms** | 0.50 ms | ~0.15 / 0.20 ms | **11x smaller than `CUDA_PROF_OPS=2` claimed!** `399 - 428` tiny kernels (`1.9 - 3.1 us/call`), tightly packed in CUDA graphs. |
| **`TOP_K_ROUTER` + `LIGHTNING_INDEXER`** | 0.43 ms | **0.43 ms** | 0.73 ms | **0.74 ms** | 0.72 ms | ~0.15 / 0.25 ms | `topk_moe_cuda<384>` + 8x `lightning_indexer_kernel_mma` (`0.25 ms` at `k=6`) + `top_k_radix`. |
| **`QUANTIZE_Q8_1`** | 0.41 ms | **0.40 ms** | 0.27 ms | **0.29 ms** | 0.25 ms | ~0.05 / 0.05 ms | `292 - 483` launches/step (`1.1 - 2.7 us/call`); `MUL_MAT_ID` disables `src1_q8_1` caching (`mmvq.cu:2539`). |
| **Other Glue (`CPY_CONT`, `ADD/MUL`, `GET/SET_ROWS`, `ROPE`, `GLU`, `OTHER`)** | 0.51 ms | **0.49 ms** | 1.27 ms | **1.33 ms** | 1.41 ms | ~0.20 / 0.25 ms | `CPY_CONT` `0.26 ms`, `ADD/MUL` `0.18 ms`, `GET/SET_ROWS` `0.16 ms`, `ROPE` `0.14 ms`, `GLU` `0.08 ms`, `OTHER` (`k_input_scatter`, argmax, masks) `0.52 ms`. |
| ***Subtotal: Active GPU Compute (`GPU_kern_union`)*** | ***11.97 ms*** | ***12.80 ms (71.4%)*** | ***15.91 ms*** | ***23.89 ms (76.2%)*** | ***23.42 ms (64.5%)*** | ***~6.6 / ~11.4 ms*** | *Overall 52% of HBM3e floor; Dense+MoE GEMMs are 69 - 82%, while FA + empty Pass-2 + CONCAT + glue add +8 - 10 ms.* |
| **40x `moe_copy` Host-GPU Sync (`sel` D2H -> `plan` -> `sm` H2D)** | 3.31 ms | **3.39 ms** | 3.94 ms | **4.00 ms** | 4.00 ms | 0.00 ms | **CPU/GPU sync bubble:** GPU drains cold `~85 - 100 us/layer` waiting on `ggml_backend_synchronize(main_stream)` + host `plan()` + `cudaGraphLaunch`. |
| **8 - 9x Extra `k_input_scatter` Sync Bubbles** | 0.90 ms | **0.91 ms** | 1.18 ms | **1.18 ms** | 1.18 ms | 0.00 ms | **Extra WDDM host-sync bubble:** `113 - 131 us` GPU-idle stall on 8 - 9 layers between `topk_moe_cuda` / `cpy_rows_bytes` and `ffn_moe_slots`! |
| **40x Empty CPU-Split GPU-Idle Bubbles (`cs=0.45`)** | 0.00 ms | 0.00 ms | 0.00 ms | 0.00 ms | **5.41 ms** | 0.00 ms | **Empty split tax:** Even with **0 CPU experts**, 40 empty CPU splits add `+31` GPU-idle gaps (`116 - 190 us` each): D2H `copy_inp` + 16-thread wake/zero-memset + H2D return + Split `3*il+3` launch (`+3.80 ms` at `k=1`, `+5.41 ms` at `k=6`). |
| **Step Boundary + Engram + `dspark` Handoff** | 0.68 ms | **0.60 ms** | 1.98 ms | **2.04 ms** | 2.04 ms | ~0.20 ms | `argmax -> next step` (`0.60 ms`) + `dspark` draft/target handoff + Engram NVMe (`[500, 5000) us` gaps). |
| **Intra-Graph Kernel Launch Gaps (`<5 us`)** | 0.24 ms | **0.23 ms** | 0.24 ms | **0.25 ms** | 0.25 ms | 0.00 ms | `0.2 us/gap` across `2,627 - 3,252` kernels -- CUDA graphs eliminate intra-split launch overhead. |
| ***Subtotal: Pure GPU Idle (`GPU_IDLE`)*** | ***5.12 ms*** | ***5.13 ms (28.6%)*** | ***7.35 ms*** | ***7.47 ms (23.8%)*** | ***12.88 ms (35.5%)*** | ***~0.20 ms*** | **Single largest gap vs RTX 5090 roofline!** |
| **TOTAL STEP WALL-CLOCK (`100.0%`)** | **17.08 ms** | **17.94 ms** | **23.25 ms** | **31.37 ms** | **36.25 ms** | **~7.3 / ~11.6 ms** | **Every millisecond accounted for.** |

**Clarifying notes on Table 2B & Table 2C:**
- **Where `dspark` (`1.76 ms`) lives in Table 2B:** `dspark`'s 3 GPU layers are included directly inside the `GPU_kern_union` rows (`Dense MUL_MAT`, `MMVQ_MOE`, `FLASH_ATTN`, `RMS_NORM`, etc.) for the `k=6` columns, while the host-side transition between target and `dspark` (sampling, DFlash target-feature D2H/H2D copy, draft graph launch) lives inside `Step Boundary + Engram + dspark Handoff` (`2.04 ms`).
- **Why `MMVQ_MOE` is slightly lower in `fh2_k6_cs45` (`8.78 ms`) than in `fh2_k6_cs0` (`9.15 ms`):** Under `FORCE_HIT=2`, gibberish output trajectories diverge slightly between runs, yielding fewer distinct routed experts per 6-token batch in `cs=0.45` (`~590` unique hits/step vs `~930` in `cs=0.0`). The measured `+5.41 ms/step` empty-CPU-split GPU-idle tax at `cs=0.45` is therefore a **lower bound** (at identical expert counts, `cs=0.45` would be even slower relative to `cs=0.0`).
- **Raw vs net time in Table 2C (`1.320 ms` vs `0.40 ms net` for `QUANTIZE_Q8_1`, `3.068 ms` vs `0.10 ms net` for `fixup_uniform`):** Both kernels use Blackwell PDL (`ggml_cuda_pdl_lc` / `ggml_cuda_pdl_sync`) and/or concurrent graph streams, so their raw summed GPU lifetimes overlap heavily with adjacent kernels. Table 2B always reports the **net non-overlapped critical-path time** (sweep-line union), whereas Table 2C reports the **raw per-kernel sum** (with net non-overlapped time in parentheses where PDL hides most of it).

### Table 2C: Smoking-Gun Kernel Signatures Extracted from CUPTI (`fh1_k1`, `fh2_k1`, `fh2_k6`)

| Kernel Signature | Config | Calls / Step | Avg (`us`) | Total (`ms/step`) | Grid / Block | Why It Is Slow |
|---|---|---:|---:|---:|---|---|
| `flash_attn_ext_f16<512,512,1,8>` | `fh2_k6` | 38.0 | **80.04 us** | **3.045 ms** | `(480,1,1)` / `(32,2,1)` | 480 tiny 2-warp stream-K blocks (`blocks_per_tile=10`) over only `640` sparse KV tokens (`20` K-tiles!). Only ~32 GB/s effective BW. |
| `flash_attn_stream_k_fixup_uniform<512,1,8>` | `fh2_k6` | 38.0 | 80.64 us *(2.6 us net)* | 3.068 ms *(0.10 ms net)* | `(48,1,8)` / `(512,1,1)` | `97%` hidden behind `flash_attn_ext_f16` via PDL at `k=6`; at `k=1` (`grid=(8,1,8)`, `64` blocks on 170 SMs, `bpt=63`), `0.369 ms` is NOT hidden! |
| `mul_mat_vec_q<IQ3_XXS, ncols=1>` | `fh1_k1` (**ALL `-1`!**) | 30.0 | **28.90 us** | **0.867 ms** | **`(5120,6,1)`** / `(32,4,1)` | Launches **`30,720` thread blocks (`3.9M` threads)** when `rows_per_cuda_block=1` just to hit `if (id < 0) return;`! Almost identical to 100% hits (`29.75 us`)! |
| `mul_mat_vec_q<IQ2_XXS/IQ2_S, ncols=1>` | `fh1_k1` (**ALL `-1`!**) | 60.0 | **13.07 us** | **0.784 ms** | **`(2304,6,1)`** / `(32,4,1)` | Launches **`13,824` blocks** per call on empty `-1` slots (`2.53 ms/step` total across all quant types for 0 experts at `k=1`). |
| `concat_cont<uint4, 2>` (`k_all`) | `fh2_k6` | 38.0 | **22.12 us** | **0.841 ms** | `(2240,6,1)` / `(256,1,1)` | Unnecessary `1.75 - 2.33 GB/step` HBM3e copy of `raw_k + comp_k` (Backlog #4). |
| `quantize_q8_1<float>` | `fh2_k1` | **483.0** | 2.73 us | **1.320 ms** *(0.40 ms net)* | `(6..20, 1..6, 1)` / `(256,1,1)` | Re-quantizes `src1` on every `MUL_MAT_ID` call (caching disabled when `ids != nullptr` at `mmvq.cu:2539`). |

---

## 3. Part B: Real Single-Turn T1 PCIe H2D & DDR5 Saturation Audit (Post-Commit 47)

### Legend & Column Definitions (Tables 3A & 3B)
- **4-Way Exclusive Wall Partition:** Every nanosecond of a verify step is assigned to exactly one of four mutually exclusive GPU/PCIe states (summing to `100.0%` of `Wall/step`):
  1. **`GPU Compute ONLY`:** GPU kernels executing while PCIe H2D is completely idle (`0 GB/s` PCIe).
  2. **`PCIe H2D ONLY`:** Big (`>= 256 KiB`) PCIe H2D expert transfers active while GPU compute is completely idle (note: CPU AVX-512 experts run concurrently on the host during this window!).
  3. **`OVERLAPPED (GPU Compute + H2D)`:** Both GPU compute kernels (`main_stream`, primarily Pass-1 `MMVQ_MOE`) and big PCIe H2D (`dma.queue`) executing simultaneously on GPU hardware clock.
  4. **`BOTH GPU & PCIe IDLE`:** Neither GPU compute nor PCIe H2D/D2H is active (composed of CPU FFN overhang past DMA, synchronous Engram NVMe page faults, double-D2H host syncs, CUDA graph launches/recaptures, WDDM `event_wait` wakeups, and DFlash feature copies).
- **`PCIe Duty Cycle`:** `(PCIe H2D ONLY + OVERLAPPED) / Wall`.
- **`Active-Window DDR5 BW`:** `(PCIe_GB + CPU_GB) / (active_PCIe_ms + CPU_overhang_ms)` vs `68.5 GB/s` 2-channel ceiling.
- **`Full-Step Avg DDR5 BW`:** `(PCIe_GB + CPU_GB) / Wall_s` vs `68.5 GB/s` 2-channel ceiling.

### Table 3A: Exact 4-Way GPU+PCIe Wall Partition & DDR5 Utilization (Post-Commit 47, `FORCE_HIT=0`, `cs=0.45`)

| Metric (Per Verify Step) | `req_32k` T1 `PF=0` (1,117 tok) | `req_32k` T1 `PF=1` (1,250 tok) | `cobol50k` T1 `PF=0` (825 tok) | `cobol50k` T1 `PF=1` (508 tok) | `req_50k` T1 `PF=0` / `PF=1` (99 tok) |
|---|---:|---:|---:|---:|---:|
| **End-to-End Decode `t/s` (no `nsys`)** | `43.48 t/s` (`hit 71.2%`) | **`45.20 t/s`** (`+4.0%`, `hit 74.3%`) | `40.80 t/s` (`hit 70.5%`) | **`43.94 t/s`** (`+7.7%`, `hit 67.7%`) | `27.45` / **`29.28 t/s`** (`+6.7%`, `hit 57.8 / 59.7%`) |
| **`PROF_DEC sched` Steady (`n=100..300`)** | `60.5 ms` (`copy_wt 20.9`, `cpu 34.9`, `gl 2.9`) | `61.8 ms` (`copy_wt 24.5`, `cpu 31.7`, `gl 3.2`) | `56.4 - 89.2 ms` (`copy_wt 21.4`, `cpu 28.5 - 59.2`) | `77.0 ms` (`copy_wt 25.3`, `cpu 43.7`) | `137.3` / `128.7 ms` (26-step cold avg) |
| **CUPTI Trace Wall / Step (`nsys`)** | **70.54 ms** (`70.9` steps) | **74.07 ms** (`67.5` steps) | **99.02 ms** (`50.5` steps) | **100.50 ms** (`49.8` steps) | `137.33` / `128.74 ms` (`DMA_AUDIT`) |
| **1. GPU Compute ONLY (`0 GB/s` PCIe)** | **14.94 ms (21.2%)** | **14.05 ms (19.0%)** | **15.55 ms (15.7%)** | **14.60 ms (14.5%)** | ~15.5 / ~14.6 ms |
| **2. PCIe H2D ONLY (GPU idle, CPU active)** | **28.04 ms (39.8%)** | **33.90 ms (45.8%)** | **51.47 ms (52.0%)** | **54.00 ms (53.7%)** | ~75.8 / ~78.5 ms |
| **3. OVERLAPPED (GPU Compute + H2D)** | **4.28 ms (6.1%)** | **5.32 ms (7.2%)** | **5.31 ms (5.4%)** | **6.40 ms (6.4%)** | ~5.3 / ~6.4 ms |
| **4. BOTH GPU & PCIe IDLE (CPU/sync/Engram)** | **23.28 ms (33.0%)** | **20.80 ms (28.1%)** | **26.69 ms (27.0%)** | **25.51 ms (25.4%)** | ~40.7 / ~29.2 ms |
| **Active PCIe H2D (`dma.queue` + `main`)** | `32.33 ms` (**45.8% duty**), `808 MiB` @ **26.22 GB/s** | `39.22 ms` (**52.9% duty**), `973 MiB` @ **26.02 GB/s** | `56.78 ms` (**57.3% duty**), `1,396 MiB` @ **25.79 GB/s** | `60.39 ms` (**60.1% duty**), `1,471 MiB` @ **25.54 GB/s** | `81.1` / `84.9 ms` (**59.1 / 66.0% duty**), **24.85 / 25.54 GB/s** |
| **PCIe H2D IDLE Window (`0 GB/s` PCIe)** | **38.21 ms (54.2%)** | **34.86 ms (47.1%)** | **42.24 ms (42.7%)** | **40.11 ms (39.9%)** | **56.2 / 43.8 ms (40.9 / 34.0%)** |
| **CPU Expert Read Volume (est. from ratio)** | `661 MiB` (`0.693 GB`) | `626 MiB` (`0.656 GB`) | `1,117 MiB` (`1.171 GB`) | `1,080 MiB` (`1.132 GB`) | `1.39` / `1.28 GB` |
| **Active-Window DDR5 BW (`%` of `68.5 GB/s`)** | **41.1 GB/s (60.0%)** *(overlapped peak 46.3 GB/s)* | **40.1 GB/s (58.5%)** | **41.7 GB/s (60.9%)** | **41.2 GB/s (60.1%)** | ~39.5 GB/s (57.7%) |
| **Full-Step Avg DDR5 BW (`%` of `68.5 GB/s`)** | **21.84 GB/s (31.9%)** | **22.64 GB/s (33.1%)** | **26.61 GB/s (38.9%)** | **26.78 GB/s (39.1%)** | **24.54 / 26.1 GB/s (35.8 / 38.1%)** |

*(Reconciling Table 3A numbers -- four subtle points that otherwise look paradoxical:)*
1. **Why `nsys` Wall (`70.54 ms`) is `+10.0 ms` above `PROF_DEC sched` (`60.5 ms`):** Just as in Table 2A-bis, `PROF_DEC sched` only covers target 40-layer `compute_splits()`. Adding `dspark` (`1.8 ms`) + synchronous Engram NVMe / `set_inputs` / `tail_sync` / DFlash feature bounce (`~5.7 ms`) + CUPTI node-trace overhead (`~2.5 ms`) equals `70.5 ms`.
2. **Where `cpu_run` (`34.9 ms/step`) lives in the 4-way GPU+PCIe partition:** CUPTI only observes **GPU hardware** (compute + PCIe DMA), not host CPU threads. The 16-thread AVX-512 `cpu_run` executes on the Ryzen 9950X3D **in parallel** with Categories 2 & 3 (`PCIe H2D = 32.33 ms`). Only its **overhang tail** -- the `5.13 ms/step` (`32k`) / `6.43 ms/step` (`cobol50k`) where CPU finishes *after* both GPU and PCIe DMA are already done -- appears inside Category 4 (`BOTH GPU & PCIe IDLE`).
3. **Why `PCIe H2D IDLE` (`38.21 ms`) is larger than `DDR5 IDLE` (`33.08 ms`):** During the `5.13 ms` CPU-overhang tail, PCIe H2D is idle (`0 GB/s`), but CPU AVX-512 is still reading DDR5 at `~20 GB/s`. Therefore `DDR5 IDLE = PCIe H2D IDLE - CPU_overhang = 38.21 - 5.13 = 33.08 ms` (`46.9%` of step) on `req_32k` and `42.24 - 6.43 = 35.81 ms` (`36.2%` of step) on `cobol50k`.
4. **Why `req_32k PF=1` shows higher `nsys` `ms/step` (`74.07` vs `70.54 ms`) yet FASTER end-to-end `tg` (`45.20` vs `43.48 t/s`, `+4.0%`):** First, the 5-second `nsys` window (`t=63..68s`) for `PF=1` sampled verify steps with a larger average verify batch `k` (`mean_acc = 3.67` vs `3.55` -> more tokens produced per step and `973 MiB` vs `808 MiB` transferred in that slice, so `t/s = tok_per_step / step_ms` is higher). Second, Windows 11 9950X3D exhibits bimodal thread-placement variance (`~35 ms` vs `~43 ms` `cpu_run`), AND `PF=1` still pays a `+3.6 ms` `copy_wt` spill (`20.9 -> 24.5 ms`, of which `+1.17 ms` is `moe_copy` `sel_get + sync_wait`) when `next_pf` contends with layer `il+1`'s `sel` D2H on the single copy engine -- which is the exact bug targeted by **Rank #4** below.

### Table 3B: Exact Anatomy of the `23.28 ms` (`32k`) / `26.69 ms` (`cobol50k`) "BOTH GPU & PCIe IDLE" Window

Every single millisecond of Category 4 (`BOTH GPU & PCIe IDLE`) was identified by its exact CUPTI `(prev_event -> next_event)` boundary:

| Exact CUPTI Transition (`prev -> next`) | `real_32k` `PF=0` | `real_32k` `PF=1` | `cobol50k` `PF=0` | Count / Step | Avg Gap (`us`) | Exact Mechanism & Code Location |
|---|---:|---:|---:|---:|---:|---|
| **`D2H(s16, SM) -> H2D(s14, 36-219K)`** | **5.66 ms** | **5.02 ms** | **3.54 ms** | `1.0` | `3,573 - 5,645 us` | **Synchronous Engram NVMe page faults (`bg_hit=0` on 100% of decode steps!)** + target `set_inputs` right after `dspark` finishes (`src/models/deepseek41.cpp:539-565`). `[PROF_DEC engram]` confirms `1.80 - 6.04 ms/step` (`prefetch = 1.62 - 5.76 ms`) with GPU, PCIe, and DDR5 all at `0%`! |
| **`K(Pass2 add) -> H2D(s14, 640K)`** | **5.13 ms** | **2.58 ms** | **6.43 ms** | `~38` | `116 - 175 us` | **CPU AVX-512 FFN overhang past GPU+PCIe DMA:** Because static `cs=0.45` does not balance per-layer quant bytes vs CPU throughput, CPU Split `3*il+2` finishes `132 - 175 us` *after* DMA+Pass 2 finish, leaving both GPU and PCIe idle. `PF=1` cuts this by `-2.55 ms`! |
| **`K(cpy) -> D2H(s14, cur) -> D2H(s14, sel) -> H2D(s14, sm)`** | **3.93 ms** | **4.04 ms** | **4.28 ms** | `~40` | `45 + 30 + 32 us` | **Double-D2H + host-GPU sync per layer:** `ggml_backend_sched_prefetch_inputs()` (`ggml-backend.cpp:3407`) copies `cur` (`80 - 120 KiB`) D2H on `main_stream` (`45.5 us` gap), then `29.5 us` later `llama_moe_cache::copy()` issues a *second* `sel` D2H (`96 B`) + `ggml_backend_synchronize()` + `lru.plan()` (`31.8 us` gap)! |
| **`H2D(s14, CPU out 640K) -> K(Split 3*il+3)`** | **2.25 ms** | **1.94 ms** | **4.92 ms** | `~34` | `53 - 152 us` | **Split `3*il+3` launch + mid-decode CUDA graph re-captures (`9%` capture rate even after 200+ steps!)** + `k_input_scatter`. Note also: CPU Split `3*il+2` copies unreduced `[5120, 6, k]` (`640 KiB` x 30L = `18.6 - 24.8 MiB/step` on `stream 14`) instead of reduced `[5120, k]` (`107 KiB`, `6x` smaller)! |
| **`H2D(s15, fills) -> K(Pass2 quantize)`** | **1.43 ms** | **0.80 ms** | **1.70 ms** | `32 - 37` | `41 - 46 us` | **WDDM cross-stream event wakeup latency** at `ggml_backend_event_wait(main_stream, dma.ready)` between `dma.queue` and Pass 2. |
| **`D2H(s13, BIG) -> H2D(s16)`** | **1.11 ms** | **1.12 ms** | **1.30 ms** | `~3.3` | `155 - 426 us` | **DFlash target hidden-state GPU->CPU->GPU bounce** (`common/speculative.cpp:711-722`): 3 target layers copied D2H on `s13`, interleaved via CPU `memcpy`, then copied H2D on `s16` on the **same RTX 5090** instead of D2D! |
| **Other small gaps (`H2D(sm)->H2D(s15)`, 0-fill launches, `<20 us`)** | **3.77 ms** | **5.30 ms** | **4.52 ms** | -- | -- | `H2D(sm) -> H2D(s15)` WDDM copy-queue kick (`40 us`), `H2D(sm) -> K(get_rows)` on 0-fill layers (`113 us`), `<20 us` intra-graph (`0.61 - 0.98 ms`). |
| **TOTAL `BOTH GPU & PCIe IDLE`** | **23.28 ms** | **20.80 ms** | **26.69 ms** | -- | -- | **Matches Table 3A Category 4 to `0.01 ms`.** |

### Real T1 Per-Layer Execution Timeline (Reconstructed from CUPTI Hardware Timestamps)

```
[Step Boundary: ~6.8 ms @ 0 GB/s DDR5]
  dspark draft (1.8 ms) -> D2H(s16) -> [=== ENGRAM SYNC NVMe FAULT: 3.5-5.7 ms (0% GPU/PCIe/DDR5!) ===] -> H2D(219K) -> Layer 0

[Per-Layer Loop il = 0..39 (~1.60 ms/layer on req_32k, ~2.30 ms/layer on cobol50k)]
  main_stream (s14): [Attn+Router+HC ~0.37 ms]--(45us)--[D2H cur]--(30us)--[D2H sel]--(32us)--[H2D sm]..[Pass1 MMVQ (OVERLAPPED w/ DMA!)]..(44us wait)..[Pass2]---(132-175us IDLE waiting for CPU!)---[H2D CPU out 640K]--(53-125us launch)--[Split 3*il+3 merge+shexp]
  dma.queue   (s15):                                                                         [============= fills H2D (0.81 - 1.42 ms @ 26 GB/s) =============]
  CPU 16T AVX-512  :                                                                               [================ cpu_run (0.87 - 1.50 ms @ ~20 GB/s) =================]
  DDR5 Bus Status  : [-------- 0 GB/s (~0.48 ms/L) --------]                                       [========= ACTIVE: 41-46 GB/s (60-68% of 68.5) =========][--- 0 GB/s (~0.18 ms/L) ---]
```

### Quantitative Attribution of the `61 - 68%` DDR5 Non-Saturation (`21.8 - 26.6 GB/s` vs `68.5 GB/s`)
Out of the `33.0 - 35.8 ms/step` where DDR5 is completely idle (`0 GB/s`) and the `38.2 - 42.2 ms/step` where PCIe H2D is idle:
1. **(a) Slow GPU-resident serial floor + Engram + DFlash bounce (~55% of lost DDR5 capacity):**
   - `GPU Compute ONLY` (`14.94 - 15.55 ms`: Attention `2.29 - 2.64 ms`, Dense Q/K/V/O/shexp `5.6 - 6.6 ms`, `CONCAT` `0.62 - 0.72 ms`, Norms/HC/Glue `3.0 ms`, `dspark` `1.8 ms`) + synchronous Engram NVMe (`3.54 - 5.66 ms`) + DFlash D2H->H2D bounce (`1.11 - 1.30 ms`) = **`~20.4 - 21.7 ms/step`** at `0 GB/s` DDR5.
   - Every `1 ms` shaved off this serial floor removes `1 ms` of `0 GB/s` DDR5 dead time on **every** workload!
2. **(b) Per-layer double-D2H + WDDM stream/graph launch bubbles (~25% of lost DDR5 capacity):**
   - Double-D2H `pf_inp` + `moe_copy` (`3.93 - 4.28 ms`) + Split `3*il+3` launch/mid-decode CUDA graph recaptures (`2.25 - 4.92 ms`) + WDDM `dma.ready` cross-stream wakeup (`1.43 - 1.70 ms`) = **`~7.6 - 10.9 ms/step`** at `0 GB/s` DDR5.
3. **(c) Per-layer CPU/PCIe imbalance + active-window DDR5 overhead (~20% of lost DDR5 capacity):**
   - Static `cs=0.45` leaves `5.13 ms/step` (`32k`) to `6.43 ms/step` (`cobol50k`) of pure CPU overhang after DMA finishes (GPU+PCIe idle, only CPU reading DDR5 at ~20 GB/s), and other layers have PCIe overhang after CPU finishes (only PCIe reading DDR5 at ~26 GB/s). Fixing per-layer balance lifts active DDR5 from `41.1 - 41.7 GB/s` (`60 - 61%`) toward `52 - 58 GB/s` (`76 - 85%`).

---

## 4. Ranked Optimization Plan (Verified Estimates)

Baseline targets: `req_32k` T1 = `45.0 t/s` (`~70.5 ms/step` steady, `3.32 - 3.44` tok/step); `req_50k` T1 = `30.1 t/s` (`~126.5 ms/step`, `3.81` tok/step); `cobol50k` T1 = `40.8 t/s` (`~99.0 ms/step`, `4.15` tok/step).

| Rank | Optimization | Exact Target & Mechanism | Code Location(s) | Est. `ms/step` Saved (`32k` / `50k`) | Est. `t/s` Gain on `req_32k` T1 | Est. `t/s` Gain on `req_50k` T1 | Effort / Risk |
|---:|---|---|---|---:|---:|---:|---|
| **1** | **Async Engram NVMe prefetch/overlap (`bg_hit=1` in decode)** | Hide the `3.54 - 5.66 ms/step` synchronous NVMe Engram stall by launching background `llama_dsv41_engram_bg_start()` immediately when draft tokens are sampled (and/or splitting Engram upload per Engram layer so later Engram layers overlap behind layers `0..il-1`). | `src/models/deepseek41.cpp`, `src/llama-context.cpp` | **`-3.5 to -4.5 ms`** / **`-3.0 to -4.0 ms`** | **`+2.5 to +3.2 t/s` (`+5.5 - 7.0%`)** | **`+0.7 to +1.0 t/s` (`+2.5 - 3.3%`)** | Low-Med (reuses existing bg worker!) |
| **2** | **Per-layer dynamic CPU/PCIe share balancing (slack-matched)** | Replace static `cs=0.45` accumulator with a per-layer cost balancer matching `est_dma_ms(n_fills, quant_bytes)` to `est_cpu_ms(n_cpu, n_tokens, quant_type)` so CPU and PCIe finish simultaneously on every layer, eliminating the `5.13 - 6.43 ms/step` CPU-overhang idle gap. | `src/llama-moe-cache.cpp` | **`-2.5 to -3.5 ms`** / **`-3.5 to -4.5 ms`** | **`+1.7 to +2.5 t/s` (`+3.8 - 5.4%`)** | **`+0.9 to +1.1 t/s` (`+2.9 - 3.7%`)** | Low |
| **3** | **Eliminate per-layer double-D2H (`pf_inp` + `moe_copy`) & `k_input_scatter` bubbles** | Reuse `pf_inp`'s already-fetched `sel` (or coalesce `cur` + `sel` into a single D2H + single sync before Split `3*il+1`), removing the `29.5 us/L` (`1.18 ms`) double-D2H gap and eliminating the 8 - 9x `k_input_scatter` extra stalls (`0.91 - 1.18 ms`). | `ggml/src/ggml-backend.cpp`, `src/llama-moe-cache.cpp` | **`-2.2 to -3.0 ms`** / **`-2.5 to -3.2 ms`** | **`+1.5 to +2.1 t/s` (`+3.3 - 4.6%`)** | **`+0.6 to +0.8 t/s` (`+2.0 - 2.6%`)** | Med |
| **4** | **Free-window cross-layer PCIe prefetch (fix `PF=1` `+3.6 ms` `copy_wt` spill)** | Keep `LLAMA_MOE_CPU_PF=1` hits (`+3.1 pp` on `32k`, `+1.9 pp` on `50k`) while preventing `next_pf` from stalling layer `il+1`'s `sel` D2H (which currently adds `+0.94 ms` `sync_wait` and `+2.5 ms` `copy_wt`). Issue `next_pf` strictly inside the `15 ms` GPU-compute-only `0 GB/s` PCIe window (`41 GB/s` uncontended) or via `L-2` slack scheduling. | `src/llama-moe-cache.cpp` | **`-2.5 to -3.5 ms`** / **`-3.5 to -5.0 ms`** | **`+1.7 to +2.5 t/s` (`+3.8 - 5.4%`)** | **`+0.9 to +1.2 t/s` (`+2.9 - 4.1%`)** | Med |
| **5** | **Reduce CPU expert output `[5120,6,k] -> [5120,k]` on CPU + skip empty CPU splits** | Apply router weights and sum the 6 expert slots on CPU before H2D (`6x` smaller H2D on `main_stream`: `640 -> 107 KiB`, saving `15 - 20 MiB/step` H2D + removing GPU `ADD:down_merged`), and skip CPU Split `3*il+2` entirely when `cpu_experts.empty()` (eliminating the `+5.41 ms` empty-split tax on high-hit layers). | `src/llama-graph.cpp`, `ggml/src/ggml-backend.cpp` | **`-1.8 to -2.5 ms`** / **`-1.8 to -2.2 ms`** | **`+1.2 to +1.7 t/s` (`+2.7 - 3.8%`)** | **`+0.4 to +0.6 t/s` (`+1.5 - 1.8%`)** | Med |
| **6** | **Optimize sparse decode `FLASH_ATTN_EXT` (`55x` roofline gap)** | `38L` gather `flash_attn_ext_f16<512,512,1,8>` takes `3.05 ms` at `k=6` (`2.29 - 2.64 ms` real T1) vs `0.06 ms` roofline due to `480` 2-warp stream-K blocks (`bpt=10`) over only `640` KV tokens. Cap `blocks_per_tile` to `2 - 4` (avoiding tiny 2-tile blocks) and/or batch `ncols1 = k` queries sharing the overlapping 128 SWA + top-512 KV set. | `ggml/src/ggml-cuda/fattn-mma-f16.cuh`, `fattn-common.cuh` | **`-1.5 to -2.0 ms`** / **`-1.8 to -2.3 ms`** | **`+1.0 to +1.4 t/s` (`+2.2 - 3.0%`)** | **`+0.4 to +0.6 t/s` (`+1.4 - 1.9%`)** | Med-High |
| **7** | **Eliminate mid-decode CUDA graph recaptures (`9%` capture rate) + DFlash D2D copy** | Pad `dsv4_hca_kq_mask` / KV-boundary shapes so `sched_graph_realloc` never fires mid-decode (`gpu_launch` `3.0 -> ~1.2 ms`), and copy the 3 DFlash target hidden states directly D2D on RTX 5090 instead of `D2H(s13) -> CPU memcpy -> H2D(s16)` (`-0.75 to -1.1 ms`). | `src/models/deepseek41.cpp`, `common/speculative.cpp` | **`-1.5 to -2.0 ms`** / **`-1.8 to -2.4 ms`** | **`+1.0 to +1.4 t/s` (`+2.2 - 3.0%`)** | **`+0.4 to +0.6 t/s` (`+1.4 - 2.0%`)** | Low-Med |
| **8** | **Skip empty Pass 2 + fuse Pass-2 `gate+up+swiglu` + fix `k=1` 30,720-block `mmvq`** | Skip Pass 2 when `fills.empty()` (`-1.27 ms` at `k=6`), enable `gate+up+swiglu` fusion on Pass 2, enable `src1_q8_1` caching for `MUL_MAT_ID`, and fix `rows_per_cuda_block=1` on `IQ3_XXS` `k=1` (`grid=(5120,6,1)` -> `2.53 ms` for 0 experts). | `src/llama-moe-cache.cpp`, `ggml/src/ggml-cuda/mmvq.cu` | **`-0.8 to -1.2 ms`** / **`-0.8 to -1.2 ms`** | **`+0.5 to +0.8 t/s` (`+1.2 - 1.7%`)** | **`+0.2 to +0.3 t/s` (`+0.6 - 1.0%`)** | Low-Med |
| **9** | **Eliminate `38x k_all = concat(raw_k, comp_k, 2)` copy (Backlog #4)** | Pass `raw_k` and `comp_k` directly to sparse FlashAttention (two-buffer gather) to remove the `0.62 - 0.84 ms/step` `concat_cont<uint4, 2>` copy. | `src/models/deepseek41.cpp`, `ggml/src/ggml-cuda/fattn*` | **`-0.6 to -0.8 ms`** / **`-0.7 to -0.9 ms`** | **`+0.4 to +0.5 t/s` (`+0.9 - 1.2%`)** | **`+0.2 t/s` (`+0.6 - 0.7%`)** | Med |

### Cumulative Projection (Executing Ranks #1 - #8)
*(Note on additivity: Individual `ms/step` savings in the table above are measured independently against the current baseline; some items partially overlap -- e.g., Rank #2 per-layer CPU/PCIe balancing and Rank #4 free-window prefetch both compress the same miss-transfer window, and Rank #5 skipping empty CPU splits interacts with Rank #3 coalescing D2H. The cumulative projection below discounts overlapping savings conservatively to `~16 - 20 ms/step` on `req_32k` and `~18 - 22 ms/step` on `req_50k` / `cobol50k` rather than summing all 9 rows naively.)*
- **`req_32k.json` T1 (steady-state `70.5 -> ~51 - 54 ms/step`):** `45.0 t/s` -> **`~60 - 65 t/s`** (`+33 - 44%`).
- **`req_cobol50k.json` T1 (`99.0 -> ~77 - 81 ms/step`):** `40.8 t/s` -> **`~51 - 55 t/s`** (`+25 - 35%`).
- **`req_50k.json` T1 (`126.5 -> ~104 - 108 ms/step`):** `30.1 t/s` -> **`~36 - 39 t/s`** (`+20 - 30%`).
- **Full-Step Avg DDR5 Utilization:** `32 - 39%` (`21.8 - 26.8 GB/s`) -> **`~50 - 55%` (`34 - 38 GB/s`)**.

---

## 5. Step-2 Theory-Crafting & Trace Emulation: Breaking Past the `~60 - 65 t/s` Serial Ceiling

### 5A. Why Step 1 Caps Around `~60 - 65 t/s` (Two-Bus Physics)
On `req_32k` T1 (`3.44` accepted tok/step, `71.2%` hit rate -> `188` misses/step = `1.87 GB/step` DDR5), every verify step moves two independent piles of bytes:
1. **Pile 1 -- VRAM bytes (`14.65 GB/step` @ `1,792 GB/s` GDDR7):** `8.2 ms` at 100% peak, `~11.0 ms` at realistic 75% GDDR7 efficiency (we already achieve `72 - 82%` on dense and `69%` on MoE).
2. **Pile 2 -- DDR5 miss bytes (`1.87 GB/step` @ `68.5 GB/s` 2-channel DDR5):** `27.3 ms` at 100% peak, `~34.0 ms` at realistic 80% sustained DDR5 (`55 GB/s`).

Because layer `L`'s GPU Attention+Router runs **in series** with DDR5 miss transfers, realistic serial execution physically caps around `11.0 + 34.0 + 4.0 (minimal 40L WDDM sync) = 49.0 ms/step` (`~70 t/s`). Step 1 (`45 -> ~60 t/s`) closes almost all engine overhead up to that serial wall. Breaking past `~65 t/s` toward **`70 - 75+ t/s`** requires **either** hiding more GPU work behind `dma.queue`, **or** shrinking `1.87 GB/step` via prediction / cache admission.

### 5B. Brand-New Free Overlap Win: Move Shared Expert (`ffn_shexp`) into Split `3*il+1` (`-2.2 to -2.5 ms/step`)
In `src/models/deepseek41.cpp:1566-1587`, `ffn_shexp = build_ffn(cur, ...)` is built **after** `build_moe_ffn(cur, ...)`. Consequently, `ggml_backend_sched` places all 40 layers of Shared Expert matmuls (`ffn_gate + ffn_up + swiglu + ffn_down` = `~2.2 - 2.9 ms/step`) into **Split `3*il+3`**, running **serially after** both `dma.queue` PCIe H2D and `cpu_run` finish (when DDR5 sits at `0 GB/s`).
- Yet `ffn_shexp` depends **only on `cur` (post-`ffn_norm`)** -- zero dependency on routed experts, `sel`, `fills`, or `cpu_run`!
- Scheduling `ffn_shexp` inside **Split `3*il+1` right alongside Pass 1, before `event_wait(dma.ready)`** (so it executes *after* `dma.submit()` launches `fills`, not before!) runs all `~2.2 - 2.5 ms/step` of Shared Expert GPU compute **100% hidden inside the `28 - 51 ms/step` `PCIe H2D ONLY (GPU idle)` window**, bit-identical (`64/64` parity).

### 5C. Offline Cache Admission & Eviction Emulation (`32` Policies on `trace_32k.mct` & `trace_50k.mct`)
To test whether causal cache admission / eviction tweaks could close the `+11.4 pp` gap between live CRF-LRFU (`70.61%`) and Belady MIN (`82.03%`), we calibrated an exact offline simulator (`engine-experiments/tmp/emu_step2.py`, `emu_step2_v2.py`) against live `src/llama-moe-cache.cpp` (`70.44%` emulated vs `70.61%` measured) and tested 32 policies across `trace_32k.mct` (149 steps, 94,873 lookups) and `trace_50k.mct` (27 steps, 20,124 lookups):

| Policy (all at `1,842` slots, `cs=0.45`) | `req_32k` Hit % | `req_32k` Misses (vs base) | `req_50k` Hit % | `req_50k` Misses (vs base) | Finding |
|---|---:|---:|---:|---:|---|
| **Belady MIN (clairvoyant oracle)** | **82.03%** | **17,053 (-39.2%)** | **68.63%** | **6,312 (-29.0%)** | Offline future-knowledge ceiling |
| **Live CRF-LRFU (`hl=128`, `age/2^c`, `cs=0.45`)** | **70.44%** | **28,049 (+0.0%)** | **55.82%** | **8,891 (+0.0%)** | **Already within `0.3 pp` of causal optimum!** |
| Pure LRU + `cs=0.45` (coldest CRF to CPU) | 69.42% | 29,015 (+3.4%) | 55.84% | 8,886 (-0.1%) | Worse on long gen |
| Shorter `hl=16 / 32 / 64` (`age/2^c`) | 69.62 - 70.44% | +0.0 to +2.7% | 55.69 - 55.80% | +0.0 to +0.3% | No gain |
| Longer `hl=512 / 2048` (exact decayed-CRF) | 67.13 - 67.45% | +10.1 to +11.2% | 52.11% | +8.4% | **Regresses badly** |
| Streaming bypass (`B=12/grp`) + 2-hit admit | 66.03% | 32,224 (+14.9%) | 50.52% | 9,957 (+12.0%) | **Regresses badly** |
| Streaming bypass (`B=12/grp`) + `CRF >= 1.0*vic` | 66.39% | 31,887 (+13.7%) | 51.03% | 9,855 (+10.8%) | **Regresses badly** |
| Streaming bypass (`B=12`) + Tail `#5-#6` 2-hit + TinyLFU | 64.41 - 65.38% | +17.1 to +20.4% | 50.06 - 51.31% | +10.2 to +13.0% | **Regresses badly** |
| **Best causal tweak (`exact age/crf + tok_w + rank_cpu`, `hl=256`)** | **70.75%** | **27,746 (-1.1%)** | **56.20%** | **8,814 (-0.9%)** | **Only `+0.31 to +0.38 pp`!** |

**Key conclusion:** DeepSeek-V4.1 exhibits strong bursty short-term reuse (a newly missed expert is frequently reused `2 - 15` tokens later), and `cs=0.45` already acts as an optimal 45% admission filter onto CPU without sacrificing VRAM capacity. Any extra 2-hit / TinyLFU / bypass gate hurts by `-4 to -6 pp`. **Do NOT spend engineering time on eviction/admission-gate heuristics** -- only **cross-layer prediction (`L-2` / `L-1`)** can cross the `70.8%` causal hit-rate ceiling.

### 5D. Calibrated End-to-End Emulation: Step 1 + Shared Expert + Free-Window `L-2`/`L-1` Predictor
Using exact per-layer `(fills, cpu, bytes, n_tok)` streams from `trace_32k.mct` and `trace_50k.mct` with CUPTI-calibrated speeds (`26.1 GB/s` contended PCIe, `41.0 GB/s` uncontended PCIe, `20.5 GB/s` CPU AVX-512):

| Cumulative Stage | `req_32k` Wall (ms/step) | `req_32k` MoE Win (`CPU ovh`) | **`req_32k` `t/s`** | `req_32k` DDR5 Avg | `req_50k` Wall (ms/step) | **`req_50k` `t/s`** |
|---|---:|---:|---:|---:|---:|---:|
| **A. Current Post-C47 Baseline** *(CUPTI-calibrated)* | 75.1 ms | 45.8 (`6.2`) | **45.7 t/s** | 25.1 GB/s (36.6%) | 106.5 ms* | **35.7 t/s*** |
| **B. + Shared Expert Overlap** (`ffn_shexp` in Split `3*il+1`) | 72.8 ms | 45.8 (`6.2`) | **47.2 t/s** (`+1.5`) | 25.9 GB/s (37.8%) | 104.2 ms | **36.5 t/s** |
| **C. + Step-1 Engine Fixes** (Engram + D2H + FA + Recap + DFlash + Concat) | 59.7 ms | 45.8 (`6.2`) | **57.6 t/s** (`+10.4`) | 31.6 GB/s (46.1%) | 91.1 ms | **41.8 t/s** |
| **D. + Per-Layer Dynamic CPU/PCIe Balancing** (`0.44 CPU / 0.56 GPU`) | 57.9 ms | 44.0 (`3.6`) | **59.4 t/s** (`+1.8`) | 32.6 GB/s (47.5%) | 88.6 ms | **43.0 t/s** |
| **E. + Free-Window `L-2`/`L-1` Prefetch** (`0.9` hit/L, zero `copy_wt` spill) | **49.8 ms** | **36.0 (`2.5`)** | **68.9 t/s** (`+9.5`) | 31.0 GB/s (45.2%) | **80.6 ms** | **47.2 t/s** |
| **F. + Aggressive Free-Window `L-2`/`L-1`** (`1.5` hit/L across Attn+`dspark`) | **46.0 ms** | **32.2 (`4.4`)** | **74.7 t/s** (`+5.8`) | 29.2 GB/s (42.6%) | **75.9 ms** | **50.2 t/s** |

*\*`req_50k` trace steady model excludes one-time cold-start `share_q=0` / graph-capture startup tax (`~30 t/s` live vs `35.7 t/s` steady).*

**Design blueprint for Free-Window `L-2`/`L-1` Prefetch (Stage E/F):**
- On RTX 5090 (`asyncEngineCount=1`), `L-1` appended behind `fills(L)` only has Layer `L+1`'s `0.37 ms` Attention+Router window before stalling `sel` D2H (`+3.6 ms` `copy_wt` spill in Commit 45).
- Predicting **2 layers ahead (`L-2`: `80.1 - 80.7%` prec, `88.8%` recall on Head `#1` misses)** gives **2 full layers (`~3.2 ms`) of deadline slack** and lets us **decouple `next_pf` from `fills`** -- firing `next_pf` onto `dma.queue` strictly when Split `3*il+3` (Attention+Router, CPU idle -> **`41 GB/s` uncontended**) launches, paced to `<= 0.30 ms/window` so Layer `il+1`'s `sel` D2H is **never** stalled!
