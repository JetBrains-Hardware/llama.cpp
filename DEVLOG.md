# DeepSeek-V4.1-Flash-1214 Optimization Devlog

Target hardware:
- GPU: NVIDIA GeForce RTX 5090 (32,606 MiB VRAM, PCIe 5.0 x16, Windows 11 WDDM 3.2, driver 610.88)
- CPU: AMD Ryzen 9 9950X3D (16C/32T)
- RAM: 192 GiB DDR5 (194,191 MiB)
- Model: `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` `UD-IQ2_XXS` (146.11 GiB routed experts + 7.84 GiB dense/shared/embd + 125.9 GiB lazy-mmap Engram on NVMe)
- Drafter: `dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf` (7.43 GiB; 6.72 GiB MXFP4 MoE + 0.56 GiB Q8_0)

Base branch: `erokhins/unsloth-b13171-dsv41` (imported from `unslothai/llama.cpp` `b13171-mix-8dc11a8` on `unsloth/base/b13171`).

---

## Commit 1: Configurable MoE expert pin budget & pre-in-graph pinning (`src/llama-moe-cache.cpp`)

### Problem
1. Stock `init_device_lookup` (`LLAMA_MOE_CACHE_DEVICE=1`) tries to `cudaHostRegisterMapped` entire raw mmap shard ranges into GPU-mapped space, hitting `CUDA error: out of memory` on Windows WDDM during the first CUDA transfer.
2. With `LLAMA_MOE_CACHE_DEVICE=0`, `llama_moe_cache` pins mmap'd expert tensors in place via `pins.pin()`, but hardcodes the budget to `ram_total / 2 - 4 GiB` (92.1 GiB on 192 GiB RAM), leaving 57.5 GiB of `UD-IQ2_XXS` experts unpinned (pageable H2D copies).
3. `pins.pin()` also ran after `supports_in_graph()`, preventing pinned mmap tensors from being considered for in-graph cache fill.

### Changes
- Added `LLAMA_MOE_CACHE_PIN_FRAC` (default `0.5`, up to `0.95`) and `LLAMA_MOE_CACHE_PIN_MAX_MIB` overrides to `pins.pin()`, still bounded by `ram_free - 4 GiB` and stopping cleanly if `cudaHostRegister` fails.
- Added `LLAMA_MOE_CACHE_PIN_MMAP=1` to allow in-place pinning when `-lm mmap` is explicitly passed.
- Moved `pins.pin()` before `supports_in_graph()` and added opt-in `LLAMA_MOE_CACHE_IN_GRAPH_PINNED=1` so `supports_in_graph()` can accept `pins.has(w)` when the backend confirms device-readable host pointers.

### Measurements (C++20 LRU cache prompt, `-c 32768 -fa on -t 16 -b 2048 -ub 512 --temp 0.0`)

| Config | Pinned Experts | Cache | CPU Share | DSpark | AL | Hit Rate | Step Time | Decode |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| Baseline (no DSpark, `DEVICE=0`) | 92.1 / 149.6 GiB | 18.0 GiB (12.0%) | 0% | Off | 1.00 | 76.1% | 52.1 ms | 19.2 tok/s |
| DSpark Q8_0 (`n_max=3`, `DEVICE=0`) | 92.1 / 149.6 GiB | 11.0 GiB (7.3%) | 0% | On | 3.45 | 56.0% | 174.4 ms | 19.8 tok/s |
| `PIN_FRAC=0.65`, `n_max=4`, `cpu=0.25` | 121.7 / 149.6 GiB | 11.5 GiB (7.5%) | 25% | On | 3.84 | 55.0% | 150.6 ms | 25.5 tok/s |
| `PIN_FRAC=0.82`, `n_max=4`, `cpu=0.25` | 149.6 / 149.6 GiB (100%) | 11.5 GiB (7.5%) | 25% | On | 3.43 | 55.4% | 105.0 ms | 32.6 tok/s |

Key takeaway: Windows 11 WDDM 3.2 (driver 610.88) successfully pins 100% of all 149.6 GiB expert weights via `cudaHostRegisterReadOnly`, cutting step time from 174 ms to 105 ms (+65% over baseline).

---

## Commit 2: Generalize async `down_dma` copy queue to 3-bank MoE layers & `cpu_share > 0` (`src/llama-moe-cache.cpp`)

### Problem
`llama_moe_cache::impl::down_dma` overlaps `ffn_down_exps` H2D copies (1/3 of all missed expert bytes) on a dedicated CUDA copy queue while the compute stream runs `ffn_gate_exps` + `ffn_up_exps` + activation, synchronizing only right before `ffn_down_exps` `MUL_MAT_ID`. However, it was hardcoded to Gemma4 (`LLM_ARCH_GEMMA4`, 2-bank `Q4_K`/`Q5_1`, `src == l.slot_map`, max 24 regions), so DeepSeek-V4.1-Flash (3-bank `gate`/`up`/`down`, up to 30 misses for 5-token DSpark verify, `src == l.slot_map_cpu` when `cpu_share > 0`) serialized all `down` uploads on the compute stream.

### Changes
- Added opt-in `LLAMA_MOE_CACHE_DOWN_DMA=1` enabling `down_dma` for general multi-bank (`>= 2` banks) MoE models on single-GPU CUDA, supporting both `src == l.slot_map` and `src == l.slot_map_cpu`.
- Raised `down_dma::max_parts` from 24 to 64 to cover speculative verify batches (e.g., 5 tokens x 6 experts = 30).
- Extended `down_dma::boundary()` to allow `GGML_OP_UNARY`, `GGML_OP_MUL`, `GGML_OP_SCALE`, and `GGML_OP_CONT` between `gate`/`up` and `down`.

### Measurements
Resident `llama-server` on port 8795 (`UD-IQ2_XXS` + `dspark-Q8_0`, `n_max=4`, `moe-cache-mib=12500`, `PIN_FRAC=0.82`, `cpu_share=0.35`, `-t 16`, `-c 32768 -fa on`, greedy `temp=0.0`, thinking off, 256 tok per prompt):

- Verified active: `MoE down DMA: 493 split waits, 0 serial fallbacks` (32-token smoke check).
- `cpu_share` sweep (single-turn C++20 LRU prompt, 256 tok): `0.25 -> 32.6 tok/s`, `0.35 -> 40.2 tok/s` (optimal), `0.45 -> 35.1 tok/s`.

| Prompt (256 tok, greedy) | `DOWN_DMA=0` | `DOWN_DMA=1` | Delta | DSpark Acceptance |
|---|---:|---:|---:|---|
| `cpp_lru` | 42.42 tok/s (23.5 ms/tok) | **43.95 tok/s** (22.7 ms/tok) | +3.6% | 193/246 (78.5%, identical) |
| `py_parser` | 35.26 tok/s (28.3 ms/tok) | **36.49 tok/s** (27.3 ms/tok) | +3.5% | 187/272 (68.8%, identical) |
| `cuda_gemm` | 29.67 tok/s (33.6 ms/tok) | **30.87 tok/s** (32.3 ms/tok) | +4.0% | 172/330 (52.1%, identical) |
| **Aggregate (768 tok)** | **35.17 tok/s** (21.84 s) | **36.48 tok/s** (21.05 s) | **+3.7%** | Bit-identical |

---

## Commit 3: Prefill VRAM borrow -- evict MoE cache for large prefill, shrink decode compute buffer (`src/llama-moe-cache.{h,cpp}`, `src/llama-context.{h,cpp}`)

### Problem
`sched_reserve()` permanently reserved the worst-case prefill compute buffer (`n_ubatch = 512 -> 3,189 MiB`, `n_ubatch = 2048 -> 3,715 MiB`) throughout decode, even though decode/DSpark verify (`<= 8` tokens) only needs `59.4 MiB`. Meanwhile, during large prefill we do not decode, so the MoE expert cache (`11.5-14.5 GiB`) sits idle in VRAM instead of funding a large prefill ubatch.

### Changes
- Added `llama_moe_cache::vram_lend()` and `vram_reclaim()` (preserving host `pins` and CRF frequency history; clearing tensor buffer/data pointers before re-allocating VRAM banks on reclaim).
- Added opt-in `LLAMA_MOE_CACHE_PREFILL_BORROW=1` in `llama_context`:
  - `sched_reserve()` reserves only `<= 8` tokens during decode (`59.4 MiB` vs `3,189 MiB`, freeing `3,130 MiB` of VRAM for the MoE expert cache).
  - On prefill batches (`n_tokens > 8`), `decode()` lends `moe_cache` VRAM (`vram_lend()`), resets `sched`, and reserves the full `cparams.n_ubatch` (`2048` -> `3,715 MiB`).
  - On returning to decode (`n_tokens <= 8`), `decode()` shrinks `sched` back to `59.0 MiB` and reclaims `moe_cache` VRAM (`vram_reclaim()`, ~141 ms).

### Measurements
Resident `llama-server` on port 8795 (`UD-IQ2_XXS` + `dspark-Q8_0`, `n_max=4`, `-fit off -cmoe --moe-cache-mib 14500`, `PIN_FRAC=0.82`, `DOWN_DMA=1`, `PREFILL_BORROW=1`, `cpu_share=0.35`, `-np 1 -c 65536 -fa on -t 16 -b 4096 -ub 2048`, greedy `temp=0.0`, thinking off):

- Decode compute buffer: `3,189 MiB -> 59.4 MiB` (`-3,130 MiB`).
- MoE expert cache during decode: `11,476 MiB (7.5%) -> 14,486 MiB (9.5%)` (`+3,010 MiB`).
- `vram_lend` + prefill reserve (`ub=2048`, `3,715 MiB`): ~55 ms; shrink + `vram_reclaim` (`14,486 MiB`): ~141 ms.

| Benchmark | Commit 2 (`11.5 GiB` cache, `ub=512`) | Commit 3 (`14.5 GiB` cache, `ub=2048` borrow) | Delta | DSpark Acceptance |
|---|---:|---:|---:|---|
| `cpp_lru` (256 tok) | 43.95 tok/s | **50.31 tok/s** (19.8 ms/tok) | **+14.5%** | 193/246 (78.5%) |
| `py_parser` (256 tok) | 36.49 tok/s | **43.17 tok/s** (23.1 ms/tok) | **+18.3%** | 189/261 (72.4%) |
| `cuda_gemm` (256 tok) | 30.87 tok/s | **34.25 tok/s** (29.1 ms/tok) | **+11.0%** | 173/326 (53.1%) |
| **Decode Aggregate (768 tok)** | **36.48 tok/s** | **41.69 tok/s** | **+14.3%** | |
| **`req_50k` prefill (41,564 tok)** | *(OOM at ub=2048 without borrow)* | **770.4 tok/s** (53.95 s) | | |
| **`req_50k` post-prefill decode (121 tok)** | | **43.28 tok/s** (22.9 ms/tok) | | 93/108 (86.1%) |

---

## Commit 4: Auto-enable async expert prefetch (`prefetch_experts`) under prefill VRAM borrow (`src/llama-context.cpp`)

### Problem
Measured raw H2D PCIe 5.0 x16 ceiling on RTX 5090 + 9950X3D (`pcie_bw.cu`): `57.23 GB/s` (`cudaHostAlloc`), `56.80 GB/s` (`cudaHostRegister`, 512 MiB), `55.83 GB/s` (4 MiB), `17.81 GB/s` (pageable).
However, `nvidia-smi dmon -s put` during 41.5k prefill (`ub=8192`) showed GPU power at only 200-250 W, `mem=8-15%`, and `GGML_SCHED_PREFETCH=0` gave the exact same time as `GGML_SCHED_PREFETCH=1` (`33.02 s` vs `32.98 s`). Root cause: `llama_context` defaults `prefetch_experts = false` unless `GGML_SCHED_PREFETCH_EXPERTS=1`, so `sched_copy_all_experts()` returned `false` and forced `GGML_BACKEND_SCHED_PREFETCH_SYNC` (serializing all 120 expert H2D uploads with GPU compute).

### Changes
- When `LLAMA_MOE_CACHE_PREFILL_BORROW=1` is enabled and `GGML_SCHED_PREFETCH_EXPERTS` is unset, automatically set `prefetch_experts = true` so `ggml_backend_sched` overlaps expert H2D prefetch with GPU compute across the borrowed prefill VRAM.

### Measurements (`req_50k.json`, 41,565 tokens, `UD-IQ2_XXS` + `dspark-Q8_0`, `-c 65536 -fit off -cmoe --moe-cache-mib 14500`, `PIN_FRAC=0.82`, `DOWN_DMA=1`, `PREFILL_BORROW=1`, `cpu_share=0.35`)

| Config | Prefill Compute Buf | 41.5k Prefill | Time | GPU Power / Peak Real PCIe | Post-41.5k Decode |
|---|---:|---:|---:|---|---:|
| `ub=2048` (sync) | 3,715 MiB | 770.4 tok/s | 53.95 s | | 43.3 tok/s |
| `ub=4096` (sync) | 4,648 MiB | 1,008.4 tok/s | 41.22 s | | 40.4 tok/s |
| `ub=8192` (sync, `PREFETCH_EXPERTS=0`) | 6,849 MiB | 1,260.3 tok/s | 32.98 s | 200-250 W / ~35 GB/s | 40.6 tok/s |
| `ub=16384` (sync) | 12,825 MiB | 1,104.2 tok/s | 37.64 s | *(regresses)* | 26.8 tok/s |
| `ub=8192` + `PREFETCH_EXPERTS=1`, `DEPTH=2` | ~7.9 GiB | 1,472.7 tok/s | 28.22 s | 350-430 W / ~51.3 GB/s (90% ceiling) | 40.6 tok/s |
| **`ub=8192` + `PREFETCH_EXPERTS=1`, `DEPTH=4`** | ~9.5 GiB | **1,574.4 tok/s** | **26.40 s** | **+25% vs sync, 2.04x vs ub=2048** | **40.3 tok/s** |

---

## Commit 5: Add opt-in prefill profiler (`LLAMA_DSV41_PROF_PREFILL=1`) and eliminate checkpoint prompt fragmentation (`src/llama-context.cpp`)

### Problem
Even with `PREFETCH_EXPERTS=1, DEPTH=4`, 41.5k prefill was 26.40 s (1,574 tok/s) vs the ~18.8 s 50 GB/s PCIe floor, with CPU < 50%.

### Diagnosis (via `LLAMA_DSV41_PROF_PREFILL=1`)
`llama-server`'s default context checkpoints (`n_ctx_checkpoints > 0`) were splitting the 41,565-token prompt into **10 uneven chunks** (`8192, 2171, 3628, 6192, 1979, 6963, 428, 3820, 6298, 1890`) to save intermediate KV checkpoints -- forcing 10 full 146 GiB PCIe expert passes instead of 6 (even a 428-token chunk paid 2.21 s of PCIe streaming!).

### Changes
- Added opt-in `LLAMA_DSV41_PROF_PREFILL=1` in `llama_context::graph_evaluate` to log per-ubatch `set_inputs` (Engram gather), `compute`, and `total` times for `n_tokens > 32`.

### Measurements (`req_50k.json`, 41,565 tokens, `ub=8192`, `PREFILL_BORROW=1`, `PREFETCH_EXPERTS=1`, `DEPTH=4`)

| Config | Ubatches | 41.5k Prefill | Time | Per-8192 Ubatch Breakdown |
|---|---:|---:|---:|---|
| Default checkpoints | 10 uneven | 1,574.4 tok/s | 26.40 s | |
| **`--ctx-checkpoints 0`** | **5 x 8192 + 1 x 605** | **2,303.9 tok/s** | **18.04 s** | `set_inputs=506-544 ms`, `compute=2,502-2,729 ms` (**2,717 tok/s steady-state**, saturating PCIe 5.0 x16) |

---

## Commit 6: Multi-thread `dsv4_set_kq_mask` and 16-thread host Engram gather (`src/llama-graph.cpp`, `src/models/deepseek41.cpp`)

### Problem
Live `nvidia-smi dmon -s put` at `ub=16384` (no DSpark, `--ctx-checkpoints 0`) showed the RTX 5090 pegged at 495-526 W (100% SM, 55-63% mem) during `compute` (12.2 s), interrupted by 3 dead GPU pauses (85-90 W, 0% SM, 3.24 s total = 20% of prefill) during `set_inputs()`.
Per-input profiling revealed:
- `llm_graph_input_dsv4::set_input` (attention masks): `1,565 ms` (single-threaded branchy loop filling 3 giant masks)
- `llm_graph_input_dsv41::set_input` (Engram NVMe gather): `1,450 ms` (`prefetch=594 ms`, `gather=534 ms`, `upload=122 ms`, capped at 8 threads)
- `llm_graph_input_embd::set_input`: `151 ms`

### Changes
- Parallelized `dsv4_set_kq_mask()` across up to 16 threads using `memset` + `std::fill` instead of a single-threaded branchy inner loop (`src/llama-graph.cpp`).
- Raised `llm_graph_host_get_rows()` thread cap from 8 to 16 (`src/llama-graph.cpp`).
- Added per-input and Engram phase timing under `LLAMA_DSV41_PROF_PREFILL=1` (`src/llama-graph.cpp`, `src/models/deepseek41.cpp`).

### Measurements (`req_50k.json`, 41,565 tokens, `ub=16384`, `--ctx-checkpoints 0`, no DSpark, `PREFILL_BORROW=1`, `PREFETCH_EXPERTS=1, DEPTH=2`)

| Metric | Before | After | Delta |
|---|---:|---:|---:|
| `set_input[2]` (`dsv4` masks, 3 ubatches) | 1,565 ms | **1,026 ms** | **-539 ms (-34%)** |
| `engram gather` (3 ubatches) | 534 ms | **455 ms** | **-79 ms (-15%)** |
| Total `set_inputs` pause | 3,170 ms | **2,546 ms** | **-624 ms (-20%)** |
| **41.5k Prefill** | 2,536.6 tok/s (16.39 s) | **2,609.2 tok/s (15.93 s)** | **+2.9% (2,968 tok/s steady-state)** |

---

## Commit 7: Overlap `dsv4` mask fill with `dsv41` Engram gather in `set_inputs` (`src/llama-graph.cpp`)

### Problem
After multi-threading `dsv4_set_kq_mask`, `llm_graph_input_dsv4::set_input` (masks, ~1.03 s total) and `llm_graph_input_dsv41::set_input` (Engram NVMe prefetch + host gather, ~1.37 s total) still ran sequentially before each prefill ubatch, keeping the GPU idle for ~2.55 s across 3 ubatches.

### Changes
- In `llm_graph_result::set_inputs()`, for large prefill ubatches (`n_tokens > 256`), launch `llm_graph_input_dsv4::set_input` on a parallel thread concurrently with `llm_graph_input_embd` + `llm_graph_input_dsv41` (`LLAMA_PARALLEL_SET_INPUTS=0` to disable).

### Measurements (`req_50k.json`, 41,565 tokens, `ub=16384`, `--ctx-checkpoints 0`, no DSpark, `PREFILL_BORROW=1`, `PREFETCH_EXPERTS=1, DEPTH=2`)
- Total `set_inputs` pause across 3 ubatches: `3,170 ms` (Commit 5) -> `2,546 ms` (Commit 6) -> **`1,989 ms`** (**-37% total**).
- Ubatch 1 (`16384` tok): `set_inputs = 908 ms`, total `5,638 ms` (**2,906 tok/s**).
- Ubatch 2 (`16384` tok): `set_inputs = 739 ms`, total `5,391 ms` (**3,039 tok/s**).
- Ubatch 3 (`8797` tok): `set_inputs = 342 ms`, total `3,573 ms` (**2,462 tok/s**).

---

## Commit 8: Background Engram NVMe prefetch + host gather pipelining (`src/llama-model.h`, `src/models/deepseek41.cpp`, `src/llama-context.{h,cpp}`)

### Problem
Even with parallel `dsv4` mask fill, `llm_graph_input_dsv41::set_input` still stalled before every prefill ubatch on synchronous NVMe Engram `llama_prefetch_rows` + `llm_graph_host_get_rows` (~400-670 ms per 16k ubatch).

### Changes
- Added `llama_dsv41_engram_bg_start()` and `llama_dsv41_engram_bg_wait()` in `src/models/deepseek41.cpp` (declared in `src/llama-model.h`, enabled by default, `LLAMA_DSV41_ENGRAM_ASYNC=0` to disable).
- In `llama_context::decode()`, when a multi-ubatch single-sequence prefill batch arrives (`n_batch > n_ubatch`), `process_ubatch()` launches a background thread right after `set_inputs()` (concurrently with `graph_compute()`) to hash, NVMe-prefetch, and host-gather Engram rows for ubatch `k+1`.
- In `llm_graph_input_dsv41::set_input()`, a 64-bit FNV-1a checksum of `(model, n_tokens, tokens, pos, prev)` guarantees bit-exactness before skipping straight to `ggml_backend_tensor_set()`.

### Measurements (`req_50k.json`, 41,565 tokens, `--ctx-checkpoints 0`, `LLAMA_MOE_LAYER_MAJOR=0`, `PREFILL_BORROW=1`, `PREFETCH_EXPERTS=1`)

| Config | 41.5k Prefill | Time | Ubatch `set_inputs` (`bg_hit=1`) | Steady-State |
|---|---:|---:|---|---:|
| Commit 7 (`-b 16384 -ub 16384`, no DSpark) | 2,594.0 tok/s | 16.02 s | 739 ms (ub2), 342 ms (ub3) | 3,039 tok/s |
| **Commit 8 (`-b 65536 -ub 16384`, no DSpark)** | **3,028.5 tok/s** | **13.72 s** | **471 ms (ub2), 183 ms (ub3)** *(Engram key=1-2 ms, upload=40-56 ms)* | **3,788 tok/s** |
| Commit 8 (`-b 65536 -ub 8192`, with DSpark) | 2,095.8 tok/s | 19.83 s | **132-154 ms** (down from 544 ms; note `-b 65536` enlarges DSpark hookup buffer, use `-b 16384`/`32768` with DSpark) | 2,480 tok/s |

---

## Commit 9: Multi-thread `set_input_attn_mask_impl` across 16 threads (`src/llama-kv-cache.cpp`)

### Problem
Even after Commit 6 parallelized `dsv4_set_kq_mask`, `llm_graph_input_dsv4::set_input` still took 470-510 ms per 16k ubatch because `inp_raw->set_input()` called `llama_kv_cache::set_input_attn_mask_impl`, which filled all 16,384 x 16,896 mask elements on a single CPU thread.

### Changes
- Parallelized `set_input_attn_mask_impl()` in `src/llama-kv-cache.cpp`: for single-sequence non-alibi batches with `n_tps * n_kv >= 1M`, row 0 builds `seq_idxs` on the main thread and rows `1..n_tps-1` run across up to 16 threads in parallel (disjoint output slices, bit-identical).

### Measurements (`req_50k.json`, 41,565 tokens, `-b 65536 -ub 16384`, `--ctx-checkpoints 0`, no DSpark, `PREFILL_BORROW=1`, `PREFETCH_EXPERTS=1, DEPTH=2`)
- `set_input[2]` (`llm_graph_input_dsv4` masks):
  - Ubatch 1: `510.1 ms -> 100.3 ms` (**5.1x faster**)
  - Ubatch 2: `470.4 ms -> 123.0 ms` (**3.8x faster**)
  - Ubatch 3: `182.7 ms -> 71.5 ms` (**2.6x faster**)
  - Total mask fill across 41.5k prompt: `1,163 ms -> 295 ms` (**-868 ms, 3.9x faster**).
- Ubatch 2 (`16,384` tok): `set_inputs = 319.2 ms` (down from `1,303 ms` originally), total `4,173.0 ms` -> **`3,926.2 tok/s` steady-state** (`3,030.9 tok/s` overall across 41,565 tok in `13.71 s`).

---

## Commit 10: Compact `I32 [2, n_tokens]` range masks and query-chunked indexer/attention for 512k prefill (`ggml`, `src/llama-graph.{h,cpp}`, `src/models/deepseek41.cpp`)

### Problem
At `-c 524288` (512k context), `-ub 8192` OOM'd trying to allocate `31,573 MiB` (`-ub 16384` wanted `56,126 MiB`), forcing prefill down to `-ub 2048` (`1,071.9 tok/s`, `411.9 s` for 441.5k tokens). Root causes:
1. `inp_csa/hca/lid.kq_mask` allocated full 2D `F16 [n_kv, n_tokens]` masks (`34.4 GiB` at 512k x 16k) just to encode a single integer `n_visible[i]` per token.
2. `ggml_lightning_indexer` disabled query chunking when `fused_idx` was true (`score = F32 [n_comp, n_tok]`, up to `17.2 GiB`).
3. Dense `build_top_k_mask` + `ggml_concat` + `build_attn_mha` materialized full `[n_raw + n_comp, nt]` masks without query chunking or per-chunk `ggml_build_forward_expand()` lifetime boundaries.

### Changes
- Added `ggml_top_k_mask_range()` (`ggml/include/ggml.h`, `ggml/src/ggml.c`) and `m_range` template path in `ggml/src/ggml-cuda/top-k-mask.cu` to accept `I32 [2, n_tokens]` `[lo, hi)` range masks directly on CUDA.
- In `dsv4_build_comp_inputs()` / `dsv4_set_kq_mask()` (`src/llama-graph.{h,cpp}`), emit `I32 [2, n_tokens]` range masks (128 KB instead of 34.4 GB) for prefill (`n_tokens > 32`, `!plan.pool`, `flash_attn`, disable via `LLAMA_DSV4_COMPACT_MASK=0`).
- In `src/models/deepseek41.cpp`, enabled `fused_idx` on `I32` masks, chunked `ggml_lightning_indexer` (`<= 512 MiB` score buffer) and dense `build_attn_mha` (`<= 512 MiB` mask buffer), with `ggml_build_forward_expand()` per chunk so `ggml_gallocr` reuses chunk buffers immediately.

### Parity & Measurements
- **Bit-exact parity (`req_50k.json`, 41,565 tok, `-c 65536 -b 65536 -ub 16384`, `temp=0.0`, 64 generated tok):**
  - `LLAMA_DSV4_COMPACT_MASK=0`: `2,604.7 tok/s` (`15.96 s`)
  - `LLAMA_DSV4_COMPACT_MASK=1`: **`3,222.9 tok/s`** (`12.90 s`, **+23.7%**)
  - **Parity:** `exact_text=True`, `tok_match=64/64`, `max_lp_diff=0.000000`, `mean_lp_diff=0.000000`.
- **512k context prefill (`441,521` tokens, `-c 524288 -b 65536`, `--ctx-checkpoints 0`, `PREFILL_BORROW=1`, `PREFETCH_EXPERTS=1, DEPTH=2`, no DSpark):**
  - `-ub 8192` compute buffer: `31,573 MiB (OOM) -> 8,655 MiB` (**-22.9 GiB**).
  - Overall 441,521 tok: `1,071.9 tok/s (411.9 s, ub=2048)` -> **`2,195.2 tok/s (201.1 s, ub=8192)`** (**2.05x faster**; `3,539 tok/s` at 16k, `2,468` at 64k, `2,155` at 128k, `1,802` at 256k, `1,682` at 424k).
  - *(Note: `-ub 16384` at `-c 524288` also dropped from `56,126 MiB -> 14,517 MiB` and ran at `3,856 tok/s` at 32k / `2,126 tok/s` at 256k / `1,893 tok/s` at 320k, hitting a WDDM OOM at ~384k inside `cand_pin`.)*

---

## Commit 11: Compact `I32`/`F32` `cand_pin` (`64 KB` vs `3.0 GiB`) to fix `-c 524288 -ub 16384` OOM (`src/models/deepseek41.cpp`, `src/models/models.h`)

### Problem
With `deepseek41.attention.indexer.candidate_block_size = 8`, `cand_pin` (`F32 [n_blk, n_tokens]`) grew to `49,152 x 16,384 x 4 B = 3.0 GiB` at 384k context (`ub#24`), spending `735 ms` per ubatch allocating/zeroing/uploading a 3 GiB pageable buffer with at most **one** non-zero (`1e30f`) per token and triggering a WDDM `cudaErrorMemoryAllocation` OOM at 384k.

### Changes
- Replaced `cand_pin` (`F32 [n_blk, n_tokens]`) with two compact 1D inputs: `cand_pin` (`I32 [1, n_tok, 1, n_stream]`, block index `row / bs`) and `cand_pin_val` (`F32 [1, n_tok, 1, n_stream]`, `1e30f` if `nv > 0` else `0.0f`) — `128 KB` total instead of `3.0 GiB`.
- In `build_attention41()` (`pick_blk`), expand `p_buf` per chunk on a computed node (`ggml_fill(ctx0, ggml_reshape_4d(ctx0, bmax, ...), 0.0f)`) so `ggml_gallocr` immediately reuses the chunk buffer instead of retaining per-chunk leaves.

### Parity & Measurements
- **Bit-exact parity (`req_50k.json`, 41,565 tok, `-c 65536 -b 65536 -ub 16384`, greedy 64 tok):**
  - **`3,252.7 tok/s`** (`12.78 s`) | `exact_text=True`, `tok_match=64/64`, `max_lp_diff=0.000000`, `mean_lp_diff=0.000000`.
- **512k context prefill (`441,521` tokens, `-c 524288 -b 65536 -ub 16384`, `--ctx-checkpoints 0`, `PREFILL_BORROW=1`, `PREFETCH_EXPERTS=1, DEPTH=2`, no DSpark):**
  - `CUDA0` compute buffer: `56,126 MiB (OOM) -> 17,264 MiB (with leaf) -> 13,168 MiB` (**-43.0 GiB**).
  - `set_inputs` at 384k–416k: `735 ms -> 118–149 ms`.
  - **Overall 441,521 tok:** **`2,306.7 tok/s` (`191.41 s` = 3m 11s)** — **2.15x faster** than the `ub=2048` baseline (`1,071.9 tok/s`, `411.9 s`).
  - Per-ubatch curve: `3,372 tok/s` (32k) -> `2,682` (64k) -> `2,518` (128k) -> `2,176` (192k) -> `2,035` (256k) -> `1,862` (320k) -> `1,874` (416k).

---

## Commit 12: Fused `ggml_top_k_mask_range_prefix` (eliminates mask `CONCAT`) + `K_VECS=64` & early `m_range` skip in `lightning_indexer_kernel_mma` (`ggml`, `src/models/deepseek41.cpp`)

### Problem
Per-op CUDA profiling at ~176k context (`ub=16384`) showed the top 3 GPU bottlenecks were:
1. `LIGHTNING_INDEXER` (`31.5%`, `1,413 ms` at 176k; `lightning_indexer_kernel_mma` used `K_VECS_PER_BLOCK=32` with `WARPS_PER_BLOCK=4` leaving 2/4 warps idle during MMA, and computed masked-out causal blocks).
2. `FLASH_ATTN_EXT` (`17.2%`, `772 ms`).
3. `CONCAT` (`10.1%`, `456 ms` at 176k -> ~`1,000 ms` at 440k) from `ggml_concat(rm_c, sel_mask, 0)` copying the entire `[n_raw + n_comp, nc]` mask across 38 layers.

### Changes
- Added `ggml_top_k_mask_range_prefix()` (`ggml/include/ggml.h`, `ggml/src/ggml.c`, `ggml/src/ggml-cuda/top-k-mask.cu`) and wired it in `src/models/deepseek41.cpp` so `rm_c` and `sel_mask` are written into `[n_raw + n_comp, nc]` in a single kernel launch, eliminating `ggml_concat(rm_c, sel_mask, 0)`.
- In `ggml/src/ggml-cuda/lightning-indexer.cu`, increased `K_VECS_PER_BLOCK` from `32 -> 64` for `n_head=32` (`N_KV_TILES=4 == WARPS_PER_BLOCK`, 100% warp utilization) and added an early causal range skip when `m_range` is true.

### Parity & Measurements
- **Bit-exact parity (`req_50k.json`, 41,565 tok, `-c 65536 -ub 16384`, greedy 64 tok):**
  - `exact_text=True`, `tok_match=64/64`, `max_lp_diff=0.000000`, `mean_lp_diff=0.000000`.
- **512k context prefill (`441,521` tokens, `-c 524288 -b 65536 -ub 16384`, `--ctx-checkpoints 0`):**
  - `CUDA0` compute buffer: `13,168 MiB -> 12,935 MiB`.
  - Overall 441,521 tok: `191.41 s (2,306.7 tok/s)` -> **`184.32 s (2,395.4 tok/s)`** (**-7.1 s**; `3,632 tok/s` at 32k, `2,128` at 256k, `1,802` at 384k, `1,951` at 416k).

---

## Commit 13: cuBLAS FP16 Tensor Core GEMM + coalesced ReLU-W reduction for prefill `GGML_OP_LIGHTNING_INDEXER` (`ggml/src/ggml-cuda/lightning-indexer.cu`)

### Problem
Per-op CUDA profiling showed `LIGHTNING_INDEXER` was the #1 GPU bottleneck at long context (`31.5%` of total GPU time at 176k, scaling linearly to ~3.0–3.5 s/ubatch at 440k), achieving only ~74 TFLOPs on RTX 5090 because `lightning_indexer_kernel_mma` processed 1 token per block (`16x16` MMA loop) with shared-memory `qk_chunk` spill.

### Changes
- Added `ggml_cuda_lightning_indexer_cublas()` for prefill (`n_batch >= 32, n_head == 32, n_embd == 128, k->type == F16`, disable via `GGML_CUDA_LI_CUBLAS=0`):
  - Chunks queries into `chunk_tok` tokens capped at `256 MiB` temporary `F16` buffer in `ctx.pool()`.
  - Computes `K^T @ Q_f16 -> [n_kv, 32 * chunk_tok]` (`CUDA_R_16F`, `CUBLAS_COMPUTE_32F`) using cuBLAS Tensor Cores.
  - Reduces the 32 heads with `ReLU(qk) * W + mask` in a single coalesced `li_cublas_reduce_kernel<32>` (stride-1 along `i_kv`, early `-INFINITY` mask skip).

### Parity & Measurements
- **Parity (`req_50k.json`, 41,565 tok, `-c 65536 -ub 16384`, greedy 64 tok):**
  - `exact_text=True`, `tok_match=64/64`, `mean_lp_diff=0.002995` (F16 output vs F32 accumulator tie-break).
- **512k context prefill (`441,521` tokens, `-c 524288 -b 65536 -ub 16384`, `--ctx-checkpoints 0`):**
  - Overall 441,521 tok: `184.32 s (2,395.4 tok/s)` -> **`167.10 s (2,642.2 tok/s)`** (**-17.2 s**; **2.47x faster** than the `411.9 s` baseline!).
  - Per-ubatch curve: `3,677 tok/s` (32k) -> `2,714` (128k) -> `2,439` (192k) -> `2,354` (256k) -> `2,156` (320k) -> `2,051` (384k) -> **`2,320 tok/s` (416k)** (`compute` at 416k dropped from `8,626 ms` -> **`6,944 ms`**!).

---

## Commit 14: Opt-in per-op CUDA prefill profiler (`GGML_CUDA_PROF_OPS=1`) (`ggml/src/ggml-cuda/ggml-cuda.cu`)

### Purpose
Provide a zero-overhead-when-disabled per-op CUDA timing breakdown across non-graph prefill ubatches (`--log-verbosity 4`) to identify remaining GPU compute and HBM bottlenecks at long context without external `nsys`.

### Changes
- In `ggml/src/ggml-cuda/ggml-cuda.cu`, gated on `GGML_CUDA_PROF_OPS=1` (and `!use_cuda_graph && !is_concurrent_event_active`), synchronize around each non-noop op, accumulate per-`ggml_op` GPU time + inter-split wall time, and print the top 12 ops at each ubatch boundary (`> 100 ms` gap).
- Verified 1-ubatch breakdown at ~176k context (pre-Commit 12/13): `LIGHTNING_INDEXER` 31.5% (`1,413 ms`), `MUL_MAT_ID` 17.4% (`783 ms`), `FLASH_ATTN_EXT` 17.2% (`772 ms`), `CONCAT` 10.1% (`456 ms`), `MUL_MAT` 9.7% (`435 ms`), `TOP_K` 4.1% (`184 ms`).

---

## Commit 15: Wire `ggml_flash_attn_ext_rows` (`kv_rows`) into DeepSeek-V4.1 compressed attention (`ggml`, `src/llama-context.cpp`, `src/models/deepseek41.cpp`)

### Problem
Even after `ggml_top_k_mask_range_prefix` (Commit 12), the 38 compressed attention layers in DeepSeek-V4.1 still materialized dense `[n_raw + n_comp, nc]` F16 masks (up to 512 MiB per chunk, ~8.2 GB/layer at 440k) and ran `flash_attn_mask_to_sparse_indices` scanning all ~250k columns per query, then dispatched `use_sparse` with `ncols1=1, ncols2=8` (`ncols=8`, low K/V arithmetic intensity).

### Changes
- Added internal CUDA op `ggml_internal_top_k_rows_range` (`ggml/src/ggml-cuda/top-k-mask.{cuh,cu}`, `ggml/src/ggml-cuda/internal-ops.cu`) that builds compact per-group `kv_rows` (`I32 [n_res, n_grp]`) and `kq_mask` (`F16 [n_res, n_grp * n_group]`) for DeepSeek-V4.1's `[raw_k (SWA) | comp_k (top-512 gated by I32 [lo, hi) range)]` layout using an in-SMEM bitonic sort + deduplication (`<= 16 KiB` SMEM, zero auxiliary global memory).
- Enabled `cparams.auto_fkvr` for `LLM_ARCH_DEEPSEEK41` (`n_seq_max == 1`) in `src/llama-context.cpp`.
- Wired `ggml_flash_attn_ext_rows` via `build_attn_mha(..., kv_rows, ...)` in `src/models/deepseek41.cpp` (`src/models/models.h`), caching `(kv_rows, kq_mask)` per `topk_src` across layers sharing the same indexer (default `n_group=8` -> `ncols1=8, ncols2=8` full 64-column MMA tile; configurable via `LLAMA_DSV41_KV_ROWS_GROUP`, kill switch `LLAMA_DSV41_KV_ROWS=0`).

### Parity & Measurements
- **Parity (`req_50k.json`, 41,565 tok, `-c 65536 -ub 16384`, greedy 64 tok, `n_group=8`):**
  - **`3,232.0 tok/s`** (`12.86 s`, up from `3,003.3 tok/s` / `13.84 s`) | `exact_text=True`, `tok_match=64/64`, `max_lp_diff=0.052109`, `mean_lp_diff=0.002033`.
- **512k context prefill (`441,521` tokens, `-c 524288 -b 65536 -ub 16384`, `--ctx-checkpoints 0`):**
  - `n_group` sweep: `n_group=1` -> `195.56 s (2,257.7 tok/s)`; `n_group=4` -> `152.20 s (2,900.9 tok/s)`; **`n_group=8` -> `150.76 s (2,928.6 tok/s)`**.
  - Overall 441,521 tok: `167.10 s (2,642.2 tok/s)` -> **`150.76 s (2,928.6 tok/s)`** (**-16.34 s / +10.8%**, **2.73x faster** than the `411.9 s` baseline!).
  - 416k ubatch `compute`: `6,944 ms (2,320 tok/s)` -> **`6,058 ms (2,657 tok/s)`** (**-886 ms/ubatch**).

---

## Commit 16: 2D L2-tiled `ggml_cuda_lightning_indexer_cublas` + `CUBLAS_COMPUTE_16F` + `half2` reduce (`ggml/src/ggml-cuda/lightning-indexer.cu`)

### Problem
In Commit 13, `ggml_cuda_lightning_indexer_cublas` chunked only over `t0` with `qk_buf` up to `256 MiB` (`[n_kv, 32 * chunk_tok]`), which exceeded RTX 5090's 96 MiB L2 cache and forced a full HBM round-trip on `qk_buf` (~460 GB/layer at 440k) plus repeated HBM reads of `K`. As a result, `CUBLAS_COMPUTE_16F` alone was HBM-bound (`151.03 s` at `max_mib=256`, `150.33 s` at `max_mib=64`). Note: trimming trailing masked-out keys (`max_hi < n_kv`) on the host would require a `cudaStreamSynchronize` on `m_d` for only ~1.8–3.6% of keys across a 441.5k prefill, while `li_cublas_reduce_kernel` already early-exits masked pairs without reading `qk_buf`.

### Changes
- Refactored `ggml_cuda_lightning_indexer_cublas` into a 2D `(t0, k0)` tile loop (`GGML_CUDA_LI_KV_TILE=8192`, `GGML_CUDA_LI_CHUNK_TOK=128` -> `qk_buf = 64 MiB`, `K_tile = 2 MiB`, `Q_tile = 1 MiB`) so `qk_buf` stays L2-resident between `cublasGemmEx` and `li_cublas_reduce_kernel` while keeping GEMM `N = 4096` for peak Tensor Core utilization and reducing `K` HBM reads by ~16x.
- Enabled `CUBLAS_COMPUTE_16F` (419 TFLOPs on RTX 5090; disable via `GGML_CUDA_LI_FP16_ACC=0` -> `CUBLAS_COMPUTE_32F`).
- Vectorized `li_cublas_reduce_kernel<32>` to cache `W[0..31]` in `__shared__ float sw[32]` and process `i_kv` in `half2` pairs with fast `m_range` `[lo, hi)` early exit.

### Parity & Measurements
- **Parity (`req_50k.json`, 41,565 tok, `-c 65536 -ub 16384`, greedy 64 tok):**
  - **`3,223.5 tok/s`** (`12.89 s`) | `exact_text=True`, `tok_match=64/64`, `max_lp_diff=0.048509`, `mean_lp_diff=0.001745` (no FP16 overflow).
- **Per-op `GGML_CUDA_PROF_OPS=1` at ~170k (`5x req_50k`, `gpu_sum = 4,595.5 ms`):**
  - `LIGHTNING_INDEXER`: `835.0 ms (17.4%)` -> `723.0 ms` (`32F` + 2D tile) -> **`627.6 ms (13.7%)`** (`16F` + 2D tile, **-24.8%**).
  - Updated top ops: `FLASH_ATTN_EXT` 28.8% (`1,325 ms`), `MUL_MAT_ID` 25.7% (`1,183 ms`), `LIGHTNING_INDEXER` 13.7% (`628 ms`), `MUL_MAT` 13.6% (`626 ms`), `TOP_K` 5.1% (`236 ms`), `DSV4_HC_POST` 3.3% (`153 ms`), `CONT` 2.3% (`108 ms`), `RMS_NORM` 2.1% (`99 ms`).
- **512k context prefill (`441,521` tokens, `-c 524288 -b 65536 -ub 16384`, `--ctx-checkpoints 0`):**
  - Overall 441,521 tok: `150.76 s (2,928.6 tok/s)` -> **`145.77 s (3,028.9 tok/s)`** (**-4.99 s / +3.4%**, **-21.33 s / +14.6%** over `08d453c66`, **2.83x faster** than the `411.9 s` baseline!).
  - Late ubatches: 384k `6,875 ms -> 6,307 ms` (**-568 ms**), 416k `6,058 ms -> 5,827 ms (2,758 tok/s)`, 441.5k `7,192 ms -> 6,629 ms` (**-563 ms**).

---

## Commit 17: Reclaim decode VRAM from `layer_inp_dev` and `-cmoed` draft compute buffer (`src/llama-context.cpp`, `common/speculative.cpp`)

### Problem
1. `layer_inp_dev_alloc()` sized the target->draft hidden-state device buffer to `[n_layer_inp * n_embd, cparams.n_batch]` permanently (`480 MiB` at `-b 8192`, `3,840 MiB` at `-b 65536`), even though decode/DSpark verify only writes `<= 8` rows. At `-b 65536` with DSpark enabled, this pushed 32 GiB VRAM into WDDM shared-RAM spill (`vram_reclaim` 2.2 s, decode collapsed to `12.75 tok/s`).
2. `common_speculative_size_block_ubatch()` floored `draft n_ubatch` at `64` even when `--spec-draft-cpu-moe` (`-cmoed`) / tensor overrides placed draft MoE experts on CPU. During `sched_reserve()` at `n_ubatch = 64`, `ggml_backend_sched` assigned `MUL_MAT_ID` to CUDA0 and permanently reserved a full expert copy buffer (`494 MiB` for Q2_K, `787 MiB` for MXFP4) in VRAM even though block-5 drafting runs on CPU.

### Changes
- `src/llama-context.cpp`: Under `LLAMA_MOE_CACHE_PREFILL_BORROW=1`, size `layer_inp_dev` to `min(n_batch, 64)` (`3.75 MiB`) during decode, growing to `n_batch` on prefill entry (while MoE cache VRAM is lent) and shrinking back to `3.75 MiB` before `vram_reclaim()` (synchronizing `ev_layer_inp_read` before reallocation).
- `common/speculative.cpp`: When `params.speculative.draft.tensor_buft_overrides` is non-empty, use a floor of `8` instead of `64` in `common_speculative_size_block_ubatch()`.

### Measurements (`req_50k.json`, `-c 65536 -fa on -t 16`, `dspark_exp_q2k` + `-cmoed`, `PIN_FRAC=0.82`, `DOWN_DMA=1`, `PREFILL_BORROW=1`, `cpu_share=0.35`)
- `layer_inp_dev`: `480 MiB -> 3.75 MiB` (`-b 8192`), `3,840 MiB -> 3.75 MiB` (`-b 65536`).
- Draft `CUDA0 compute buffer`: `494.35 MiB -> 11.04 MiB` (`-483.3 MiB` freed; `-775.8 MiB` for `mxfp4`).
- Decode MoE cache expanded `20,479 -> 21,458 MiB` (`hit=69.8%`, `1,536 MiB/step`) at identical `31.2 GiB` VRAM; `-b 65536 -ub 16384` now prefills at **`3,228 tok/s` (13.49 s)** without WDDM spill during decode.
- Parity (`req_50k.json`, 41,565 tok, greedy 64 tok): `exact_text=True`, `tok_match=64/64`, `mean_lp_diff=0.001745`.

---

## Commit 18: Opt-in async next-layer MoE expert prefetcher (`LLAMA_DSV41_PREFETCH_EXP=1`) (`src/llama-moe-cache.{h,cpp}`, `src/models/deepseek41.cpp`)

### Motivation & Prediction Probe
Measured next-layer expert router prediction across 150 5-token verify steps (`n_exp=384`, `top-6`, `avg 20.0` unique true experts/layer across `L1..L39`) on `req_50k.json`:
- Horizon A (`pre-attn(il)` -> router `il`, overlaps Attention `il`): `80.4%` block-union recall at `K=6` (`87.0%` at `K=8`, `91.8%` at `K=12`; `L30-39` hits `85.3/96.7%`).
- Horizon B (`pre-ffn(il-1)` -> router `il`, overlaps entire MoE `il-1` + Attention `il`): `71.0%` block-union recall at `K=6` (`78.5%` at `K=8`, `85.5%` at `K=12`; `L30-39` hits `77.3/92.0%`).

### Changes
- `src/models/deepseek41.cpp`: Under `LLAMA_DSV41_PREFETCH_EXP=1` (decode `n_tokens <= 8`), computes layer `il+1`'s predicted top-`K` (`LLAMA_DSV41_PREFETCH_K`, default 6) expert IDs from layer `il`'s `hc_ffn_pre` in layer `il`'s router split and binds them via `moe_cache->set_prefetch_ids(il, p_ids)`.
- `src/llama-moe-cache.{h,cpp}`:
  - Added `moe_cache_lru::plan_prefetch()` ranking predicted misses by `(token_votes, best_rank, CRF)`, protecting active experts of layer `il` (`seen[] == seen_gen`) and predicted experts of `il+1`, and inserting at class 0 (`LLAMA_DSV41_PREFETCH_MIN_VOTES`, default 2; `LLAMA_DSV41_PREFETCH_MAX`, default 4).
  - Enqueues `gate`/`up`/`down` H2D copies asynchronously on `dma.queue` after layer `il`'s `down_dma`, with GPU-side `next_pf.wait_on(backend)` on layer `il+1` after `plan()` (0 extra host syncs) and host sync on `vram_lend()`.

### Measurements (`req_50k.json`, `-c 65536 -b 8192 -ub 8192`, `dspark_exp_q2k` + `-cmoed`, `21,458 MiB` MoE cache)
- Parity (`req_50k.json`, 41,565 tok, greedy 64 tok): `exact_text=True`, `tok_match=64/64`, `mean_lp_diff=0.002120`.
- Control (`PREFETCH_EXP=0`, `cpu_share=0.35`): T1 `27.46 t/s`, T2 `31.23 t/s` (`99.7 ms/step` verify, `hit=69.8%`, `1,536 MiB/step`).
- `PREFETCH_EXP=1` (`K=6, min_votes=2, max=4`, `cpu_share=0.35`): T1 `29.14 t/s`, T2 `32.14 t/s` (`99.8 ms/step` verify, `hit=73.6%`, `1,622 MiB/step`).
- `PREFETCH_EXP=1` (`K=6, min_votes=1, max=12`, `cpu_share=0.35`): T2 `25.18 t/s` (`133.4 ms/step`, `hit=83.0%`, `2,797 MiB/step` — false positives + stealing CPU-share misses nearly doubled PCIe traffic).
- Control (`PREFETCH_EXP=0`, `cpu_share=0.00`): T2 `31.59 t/s` (`110.6 ms/step` verify, `hit=70.5%`, `2,269 MiB/step` = `39.9 ms` PCIe floor -> ~71 ms/step non-PCIe overhead).

---

## Commit 19: Eliminate decode `host_sync` stalls via `n >= 1`, `1 MiB` pinned input batching (`ggml/src/ggml-cuda/input-batch.cu`, `ggml/src/ggml-backend.cpp`)

### Problem
Decode profiling showed `host_sync = 16.97-20.61 ms/step` (and `41.21 ms/step` in T1) inside `ggml_backend_sched_compute_splits()` because `ggml_cuda_input_batch_set()` rejected `n < 2` and `size > 64 KiB`. In 5-token decode, each layer's CPU expert output (`ffn_moe_out_cpu`, `n == 1`) and `attn_inp_kq_mask` (`436 KiB`) fell back to pageable `set_tensor_async` + `ggml_backend_synchronize(CUDA0)` 40x/step.

### Changes
- `ggml/src/ggml-cuda/input-batch.cu`: Raised `INPUT_BATCH_MAX_SIZE` to `1 MiB` and `INPUT_BATCH_HALF` to `2 MiB`; allowed `n >= 1` with a direct pinned `cudaMemcpyAsync` fast path for `n == 1` (no `st->dev` copy or scatter kernel).
- `ggml/src/ggml-backend.cpp`: Lowered `set_tensors_async` batch threshold from `n_batch >= 2` to `n_batch >= 1`.

### Measurements (`req_50k.json`, `dspark_exp_q2k` + `-cmoed`, `21,458 MiB` MoE cache)
- `host_sync`: `18.92 ms/step` (T2 avg) / `41.21 ms/step` (T1) -> **`0.00 ms/step`**.
- `cpu_share=0.35`: T1 `28.54 -> 29.72 t/s` (`+1.18 t/s`, `-5.89 ms/step`), T2 `33.77 -> 34.17-34.38 t/s` (`79.84 -> 78.39 ms/step` verify).
- `cpu_share` sweep with `host_sync=0`: `0.00` (`83.07 ms`, `31.88 t/s`), `0.20` (`82.47 ms`, `32.68 t/s`), `0.25` (`79.05 ms`, `32.71 t/s`), `0.35` (`78.39 ms`, `34.17 t/s`), **`0.45` (`75.34 ms`, T1 `30.31 t/s`, T2 `34.38 t/s`)**, `0.55` (`75.80 ms`, `32.32 t/s`).
- Parity (`req_50k.json`, 41,565 tok, greedy 64 tok): `exact_text=True`, `tok_match=64/64`, `mean_lp_diff=0.001745`.

---

## Commit 20: Flush Windows WDDM CUDA stream before CPU splits (`GGML_SCHED_WDDM_FLUSH`) (`ggml/src/ggml-cuda/ggml-cuda.cu`, `ggml/src/ggml-backend.cpp`)

### Problem
On Windows WDDM, CUDA kernel/H2D submissions are batched in user-mode command buffers; when the scheduler immediately enters a synchronous CPU expert split (`cpu_run`, ~0.8-1.0 ms/layer), GPU FFN + H2D work can sit queued until WDDM's batch timer fires.

### Changes
- `ggml/src/ggml-cuda/ggml-cuda.cu`: Exposed `ggml_backend_flush` backend proc calling `cudaStreamQuery(cuda_ctx->stream())`.
- `ggml/src/ggml-backend.cpp`: Invokes `ggml_backend_flush` right after launching a GPU split when the next split runs on CPU (default ON on `_WIN32`, override with `GGML_SCHED_WDDM_FLUSH=0|1`).

### Measurements (`req_50k.json`, `dspark_exp_q2k` + `-cmoed`, `21,458 MiB` MoE cache, `cpu_share=0.45`)
- T2 (512 tok): `34.38 t/s (14,863 ms)` -> **`34.58 t/s (14,775 ms)`** with profiler enabled, **`35.13 t/s (14,545 ms, 28.41 ms/tok)`** clean (`T1 = 30.26 t/s`, `75.27 ms/step` verify).
- Parity (`req_50k.json`, 41,565 tok, greedy 64 tok): `exact_text=True`, `tok_match=64/64`, `mean_lp_diff=0.001745`.

---

## Commit 21: Re-upload device MoE lookup tables in `vram_reclaim()` (`src/llama-moe-cache.cpp`)

### Problem
Under `LLAMA_MOE_CACHE_PREFILL_BORROW=1` + `LLAMA_MOE_CACHE_DEVICE=1`, `vram_reclaim()` reallocated `d.buf` and zero-filled it, leaving `g.map` filled with `0` (slot 0) instead of `-1` (empty) and leaving `g.dev.counts` stale (causing unsigned underflow in hit/miss metrics and `2/64` broken parity because `GGML_OP_MOE_CACHE_LOOKUP` treated every expert as cached at zeroed slot 0).

### Changes
- `src/llama-moe-cache.cpp`: In `vram_reclaim()`, reset `g.dev.counts`, bump `g.gen++`, and call `upload_lookup(g)` whenever `g.dev_lookup && g.map && g.state`.

### Measurements (`req_50k.json`, `LLAMA_MOE_CACHE_DEVICE=1 LLAMA_MOE_CPU_POOL=1`)
- Parity (`req_50k.json`, 41,565 tok, greedy 64 tok): `2/64` (`max_lp_diff=3.48`) -> **`exact_text=True`, `tok_match=64/64`, `mean_lp_diff=0.002056`**.
- Note: Device lookup (SM zero-copy PCIe reads) remains slower than host lookup + DMA `cudaMemcpyAsync` on Windows RTX 5090 (`28.69 t/s` vs `35.13 t/s` T2), so `LLAMA_MOE_CACHE_DEVICE=0` stays the recommended default.

---

## Commit 22: Opt-in decode profiler (`LLAMA_DSV41_PROF_DECODE=1`, `GGML_CUDA_PROF_OPS=2`) (`ggml/src/ggml-backend.cpp`, `ggml/src/ggml-cuda/ggml-cuda.cu`, `src/llama-{context,graph,moe-cache}.cpp`, `src/models/deepseek41.cpp`)

### Changes
- `LLAMA_DSV41_PROF_DECODE=1`: Undistorted wall-clock decode profiler printing 50-step averages for `process_ubatch` (`set_inputs`, `graph_compute`, `tail_sync`), `llm_graph_input_dsv41` Engram NVMe gather, `llama_moe_cache::copy()` (`sel_get`, `sync_wait`, `lru`, `up_submit`), `ggml_backend_sched_compute_splits()` (`copy_wt`, `cpu_run`, `gpu_launch`, `copy_inp`, `host_sync`, `pf_inp`), and CUDA graph hit/miss counts.
- `GGML_CUDA_PROF_OPS=2`: CUDA-event-based per-op and per-node-prefix GPU profiler (zero inter-op `cudaStreamSynchronize`, one event sync per split, configurable via `GGML_CUDA_PROF_OPS_SPLITS` and `GGML_CUDA_PROF_OPS_EVERY`).

### Key Findings (`req_50k.json`, 43.6k ctx, `dspark_exp_q2k` + `-cmoed`)
- `cpu_share=0.00` regression across 4 windows fits `28.5 ms (CUDA-graphed GPU compute floor) + Upload_MiB / 32.3 GB/s` to within `0.8 ms`: effective fragmented MoE PCIe H2D bandwidth is `32.3 GB/s` (vs `56.8 GB/s` contiguous peak), while CUDA graphs hit `99.4%` (`gpu_launch = 1.6 ms/step`) and Engram NVMe gather is only `0.4-1.2 ms/step`.
- Top GPU compute ops (`GGML_CUDA_PROF_OPS=2`): `MUL_MAT` 26.0%, `MUL_MAT_ID` 17.6%, `CONCAT+REPEAT` 14.2% (from `raw_k` repeat+concat in `deepseek41.cpp:1117-1120`), `FLASH_ATTN_EXT` 10.4%, `DSV4_HC_*` 8.6%, `TOP_K` 1.8%, `LIGHTNING_INDEXER` 0.9%.

---

## Commit 23: Add atomic commit and `DEVLOG.md` rule to `AGENTS.md` (`AGENTS.md`)

- Added rule to `AGENTS.md` requiring every change to be an atomic commit with a corresponding `DEVLOG.md` entry.

---

## Commit 24: Update `PASSDOWN-decode.md` with profiling, wins, and Strata PCIe study plan (`PASSDOWN-decode.md`)

- Recorded Commits 19–23 (`35.13 t/s` T2, `30.26 t/s` T1, `64/64` parity), roofline napkin math (`28.5 ms` GPU floor, `32.3 GB/s` vs `56.8 GB/s` PCIe H2D), and next-session plan to study Strata sources (including historical DeepSeek branch).

---

## Commit 25: WDDM `cudaMemcpyBatchAsync` with device-alias lookup and pinned MoE slot/id staging (`ggml/src/ggml-cuda/ggml-cuda.cu`, `src/llama-moe-cache.cpp`)

### Problem
In `llama_moe_cache::copy()`, each missing expert issues 3 separate `cudaMemcpyAsync` calls (`gate`, `up`, `down`, ~3.25 MiB each) plus pageable `ids` D2H and pageable `slot_map` H2D, hitting only ~32.3 GiB/s on Windows WDDM vs ~38.2 GiB/s uncached DDR5 H2D peak. Previously, `cudaMemcpyBatchAsync` faulted on Windows WDDM because `cudaHostRegisterReadOnly` pointers have a different GPU-visible alias than their host address.

### Changes
- `ggml/src/ggml-cuda/ggml-cuda.cu`: Register host buffers with `cudaHostRegisterPortable | cudaHostRegisterMapped | cudaHostRegisterReadOnly` (fallback to `Portable | ReadOnly`), cache `(base, size, alias)` from `cudaHostGetDevicePointer` for O(1) offset translation, and expose `ggml_backend_h2d_batch_async` using CUDA 13+ `cudaMemcpyBatchAsync` (with CUDA 13.4 `cudaMemcpyFlagPreferOverlapWithCompute`, opt-out via `GGML_CUDA_H2D_BATCH=0`, clean fallback to `cudaMemcpyAsync`).
- `src/llama-moe-cache.cpp`: Allocate `buf_host` (`slot_map`, `ids_pin`) with pinned `ggml_backend_dev_host_buffer_type` on single-GPU setups; batch per-layer `gate+up+slot_map` H2D on the main stream and `down` H2D on `dma.queue` via `ggml_backend_h2d_batch_async`.

### Measurements (`req_50k.json`, `dspark_exp_q2k` + `-cmoed`, `21,458 MiB` MoE cache)
- `cpu_share=0.00` (pure PCIe H2D): T1 `27.53 -> 29.04 t/s` (`+5.5%`), T2 `31.88 -> 34.55 t/s` (`+8.4%`, verify `83.07 -> 75.8 ms/step`, `-7.3 ms/step`); `up_submit` `1.52 -> 0.55 ms`, `sel_get` `0.82 -> 0.33 ms`; effective PCIe H2D `32.3 -> ~36.9 GiB/s` (near `38.2 GiB/s` uncached DDR5 peak).
- `cpu_share=0.45`: T2 `35.09 t/s` (unchanged because `cpu_run` 38.2 ms is now the longer pole).
- Parity (`req_50k.json`, 41,565 tok, greedy 64 tok): `exact_text=True`, `tok_match=64/64`, `max_lp_diff=0.048509`, `mean_lp_diff=0.001745`.

---

## Commit 26: Two-pass host-routed MoE with full `gate+up+down` async DMA overlap (`src/llama-moe-cache.cpp`)

### Problem
In host-routed MoE (`LLAMA_MOE_CACHE_DEVICE=0`), `llama_moe_cache::copy()` enqueued `gate` and `up` H2D copies (2/3 of all missing expert bytes) on the main compute stream, serializing the ~70% VRAM-resident hit experts and `wddm_flush` behind `gate+up` PCIe transfers. In addition, CPU-offloaded misses were still mapped to zero-weight GPU slots and computed on GPU.

### Changes
- `src/llama-moe-cache.cpp`:
  - Added per-layer pinned `[2, n_expert]` `slot_map_2p` / `slot_map_2p_cpu` (column 0 = VRAM hit slots, column 1 = newly-filled miss slots, `-1` elsewhere, skipping CPU-offloaded experts on GPU completely).
  - Enabled two-pass `slots` + `slots_miss` graph building for host-routed small decode batches (`n_tokens <= 16`, opt-out via `LLAMA_MOE_CACHE_TWO_PASS=0`).
  - Upgraded `down_dma` to carry per-part target banks (`max_parts = 128`) and added `boundary_two_pass()` to place `ggml_backend_sched_set_copy_wait` right before Pass 2's first `MUL_MAT_ID`. All `gate+up+down` fills now stream asynchronously on `dma.queue` in one `cudaMemcpyBatchAsync` while Pass 1 (VRAM hits) and the CPU split run concurrently.

### Measurements (`req_50k.json`, `dspark_exp_q2k` + `-cmoed`, `21,458 MiB` MoE cache, `cpu_share=0.45`)
- T1-50k: `30.00 -> 31.51 t/s` (`+1.51 t/s`, `+5.0%`).
- T2-512: `35.09 -> 36.38 t/s` (`14,564 -> 14,046 ms`, `-518 ms`, `+1.29 t/s`, `27.43 ms/tok`, identical acceptance `347/490`, `3.12` mean len, `70.1%` hit rate).
- 1-token greedy decode (`tg=64` @ 41.6k ctx): `20.26 -> 20.88 t/s` (`+3.1%`).
- Parity (`req_50k.json`, 41,565 tok, greedy 64 tok): `exact_text=True`, `tok_match=64/64`, `max_lp_diff=0.048509`, `mean_lp_diff=0.001745`.

---

## Commit 27: Zero-copy broadcast `raw_k` view and vectorized `uint4`/`uint32` `concat_cont_cuda` (`src/models/deepseek41.cpp`, `ggml/src/ggml-cuda/concat.cu`)

### Problem
In `src/models/deepseek41.cpp:1102-1120`, sparse gathered attention repeated `raw_k` (`[576, 1, n_raw, 1]`) `nt=5` times (via `ggml_repeat_4d` for F16 or doubling `ggml_concat` for quantized KV) and then concatenated it with `comp_k` using a 2-byte (`uint16_t`) or 1-byte (`uint8_t`) per-thread `concat_cont_cuda` kernel on all 40 layers, costing 14.2% of total GPU compute time inside the 100% serial Attention+Router critical path.

### Changes
- `src/models/deepseek41.cpp`: Replaced the `ggml_repeat_4d` / doubling-concat loop with a zero-copy 4D broadcast view (`ggml_view_4d(..., nb3=0, 0)`), which satisfies `ggml_is_contiguous_to_3()` and lets `concat_cont_cuda` read `raw_k` directly (`stride_x = 0`) for both F16 and quantized KV caches.
- `ggml/src/ggml-cuda/concat.cu`: Added 16-byte (`uint4`) and 4-byte (`uint32_t`) vectorized dispatch paths in `ggml_cuda_op_concat` for contiguous-to-3 `dim != 3` concatenations when row sizes, dim-3 strides, and base pointers are aligned.

### Measurements (`req_50k.json`, `dspark_exp_q2k` + `-cmoed`, `21,458 MiB` MoE cache, `cpu_share=0.45`)
- T1-50k: `31.51 -> 33.04 t/s` (`+1.53 t/s`, `+4.9%`).
- T2-512: `36.38 -> 39.05 t/s` (`14,046 -> 13,085 ms`, `-961 ms` / `-5.9 ms/step`, `+2.67 t/s`, `+7.3%`, `25.56 ms/tok`, identical acceptance `347/490`, `3.12` mean len, `70.1%` hit rate).
- Decode compute buffer VRAM: `154.33 -> 88.33 MiB` (`-66.0 MiB`).
- 1-token greedy decode (`tg=64` @ 41.6k ctx): `20.88 -> 21.37 t/s` (`+2.3%`).
- Parity (`req_50k.json`, 41,565 tok, greedy 64 tok): `exact_text=True`, `tok_match=64/64`, `max_lp_diff=0.048509`, `mean_lp_diff=0.001745`.

---

## Commit 28: AVX-512 i-quant dot products and multi-token `IQ2_S`/`IQ2_XS` CPU kernels (`ggml/src/ggml-cpu/arch/x86/quants.c`)

### Problem
97.5% of DeepSeek-V4.1-Flash UD-IQ2_XXS routed experts are `IQ2_S` (15 layers, 37.5%), `IQ3_XXS` (15 layers, 37.5%), `IQ2_XS` (6 layers, 15.0%), and `IQ2_XXS` (3 layers, 7.5%). In `ggml-cpu/arch/x86/quants.c`, none of these 4 formats had AVX-512 implementations (despite `/arch:AVX512` being enabled on Zen 5), and `IQ2_S` + `IQ2_XS` (52.5% of layers) were completely missing from `ggml_cpu_vec_dot_multi()`, forcing single-token weight re-decoding across the 5-token verify step.

### Changes
- `ggml/src/ggml-cpu/arch/x86/quants.c`:
  - Added `#if defined(__AVX512BW__) && defined(__AVX512VL__)` 512-bit paths (64 values/iter, `_mm512_mask_sub_epi8` + `_mm512_maddubs_epi16` + `_mm512_madd_epi16`) for single-token and multi-token `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, and `IQ3_XXS`.
  - Added `ggml_vec_dot_iq2_xs_q8_K_multi` and `ggml_vec_dot_iq2_s_q8_K_multi` and wired both into `ggml_cpu_vec_dot_multi()`.

### Measurements (`req_50k.json`, `dspark_exp_q2k` + `-cmoed`, `21,458 MiB` MoE cache, `cpu_share=0.45`)
- Verify step (`LLAMA_DSV41_PROF_DECODE=1`, steady-state window `n=200`): `67.88 -> 64.69 ms/step` (`-3.19 ms/step`, `-4.7%`); `cpu_run` per expert `0.440 -> 0.424 ms` (`39.67 -> 36.24 ms`, saturating ~52.7 GB/s combined CPU+PCIe DDR5 bandwidth out of 67 GB/s peak).
- 1-token greedy decode (`tg=64` @ 41.6k ctx): `21.37 -> 21.55 t/s` (`+0.8%`), prefill `3189.4 -> 3350.7 t/s` (`+5.1%`).
- Note on T2-512 `req_50k.json`: T1 `33.05 t/s`, T2 `37.47 t/s` (draft acceptance shifted `3.12 -> 3.02` due to 512-bit float reduction order, adding 5 verify steps; per-step verify time improved `-4.7%`).
- Parity (`req_50k.json`, 41,565 tok, greedy 64 tok): `exact_text=True`, `tok_match=64/64`, `max_lp_diff=0.057666`, `mean_lp_diff=0.001928`.

---

## Commit 29: Update `PASSDOWN-decode.md` with Commits 25-28 results and `dspark` efficiency handoff (`PASSDOWN-decode.md`)

- Recorded Commits 25-28 (`33.04-33.05 t/s` T1, `39.05 t/s` peak T2 / `64.69 ms/step` verify, `21.55 t/s` 1-tok, `-66 MiB` VRAM, `64/64` parity), post-Commit-28 bottleneck profile (`copy_wt=24.15 ms`, `cpu_run=36.24 ms` @ `~52.7 GB/s` DDR5), and next-session focus on why `dspark` speculative drafting yields only `~1.6-1.7x` net speedup despite `3.02-3.54` mean accepted tokens.

---

## Commit 30: Add single-turn (no repeated T2) benchmarking rule to `AGENTS.md` (`AGENTS.md`)

- Added rule to `AGENTS.md` prohibiting optimization/focus on repeated-request Turn 2 (T2) benchmarks, requiring evaluation on realistic single-turn / first-turn decode instead.

---

## Commit 31: Record single-turn `dspark` scaling and 100% VRAM hit-rate diagnostic (`PASSDOWN-decode.md`)

- Recorded realistic single-turn (T1-only) `dspark` scaling across `k=1..6` on `req_50k.json` (`24.77 t/s` no-draft -> `30.21 t/s` old `-cmoed n=3` -> `36.80 t/s` GPU `dspark n=5 p_min=0.55`) and `req_32k.json` (`29.85 -> 39.50 -> 40.79 t/s`).
- Recorded 100% VRAM hit-rate floor diagnostic (`LLAMA_MOE_FORCE_HIT=1`, `0` misses): `k=1 cs=0.0` takes `16.12 ms/step` (~38-42% HBM3e), `k=1 cs=0.45` takes `20.38 ms/step`, `k=6 cs=0.45` doubles to `32.92 ms/step` (`FLASH_ATTN_EXT` 3x `2.00 -> 6.02 ms`, `MUL_MAT_ID` `4.49 -> 8.81 ms` with 80 `ffn_moe_down` ops/step, empty CPU-split overhead `+7.25 ms/step`).

---

## Commit 32: Zero-copy `comp_k` view and vectorized strided `dim=2` CUDA `concat` (`src/models/deepseek41.cpp`, `ggml/src/ggml-cuda/concat.cu`)

### Problem
In the `use_kv_rows` / dense attention branch of `deepseek41.cpp:1120-1139`, `comp_k` (a `[512, 1, n_comp, 1]` view of `comp_all` with stride 640) called `ggml_cont(ctx0, comp_k)` on all 38 compressed layers before `ggml_concat(ctx0, raw_k, comp_k, 2)`, copying `21.3 MiB` 38 times (`~1.82 GB/step` HBM3e at 43.6k ctx). Removing `ggml_cont` alone fell back to scalar `uint16_t` `concat_cuda`.

### Changes
- `src/models/deepseek41.cpp`: removed redundant `ggml_cont(ctx0, comp_k)` when `comp_k->type == raw_k->type` (passing the strided view directly to `ggml_concat`).
- `ggml/src/ggml-cuda/concat.cu`: added zero-division `concat_dim2_row_strided_ne1_1<uint4>` fast path for 16-byte-aligned `dim == 2, ne[1] == 1` strided views.

### Measurements (realistic single-turn T1, GPU-resident `dspark_exp_q2k`, `17,164 MiB` cache, `n_max=5`, `p_min=0.55`, `cs=0.45`)
- `req_32k.json` T1 (28.5k ctx, 512 tok): decode `40.79 -> 41.16 t/s` (`12,527 -> 12,416 ms`, `-0.75 ms/step`), prefill `1864.0 -> 1875.3 t/s` (`-92 ms`).
- `req_50k.json` T1 (43.6k ctx, 146 tok): decode `36.80 -> 36.89 t/s` (`3,940 -> 3,931 ms`), prefill `1943.0 -> 1976.3 t/s` (`-379 ms`).
- Parity (`req_50k.json`, 41,565 tok, greedy 64 tok): `exact_text=True`, `tok_match=64/64`, `max_lp_diff=0.057666`, `mean_lp_diff=0.001928`.

---

## Commit 33: Update `PASSDOWN-decode.md` with Commit 32 results, Fix #2 plan, and full optimization backlog (`PASSDOWN-decode.md`)

- Updated `PASSDOWN-decode.md` with Commit 32 (`be59d3734`) measurements, single-turn `run_t1_exp.sh` benchmark commands, Fix #2 (`fattn-mma-f16.cuh:90` `DKQ=512, DV=512, ncols=64` tuning + `V_is_K_view`) handoff, and full backlog of remaining potential optimizations (38x `k_all` concat, empty CPU-split overhead, dense `MUL_MAT` HBM3e utilization, empty `use_2p` Pass 2, and `dspark` IQ2 quant / variable-`k` graph capture / default `n_max`).

---

## Commit 34: Tune `DKQ=512, DV=512` Ampere/Blackwell MMA FlashAttention and enable `V_is_K_view` (`ggml/src/ggml-cuda/fattn-mma-f16.cuh`)

### Problem
In `ggml_cuda_fattn_mma_get_config_ampere` (`fattn-mma-f16.cuh:87-90`, used by RTX 5090 `sm_120`), all `(512, 512)` MMA FlashAttention configs used `nbatch_K2=128, nbatch_V2=128, Q_in_reg=false` and `V_is_K_view` was hardcoded to `DKQ == 576` (`fattn-mma-f16.cuh:2255`). Because DSV41 MLA passes `V == K` (`k_all`) for both decode (`gather` path -> `ncols1=1, ncols2=8`, `ncols=8`) and prefill (`use_kv_rows` path -> `ncols1=8, ncols2=8`, `ncols=64`), both kernels reloaded the entire 512-dim KV rows twice from HBM3e and reloaded `Q` from shared memory on every tile. Testing `nstages=2, Q_in_reg=true` on `(512, 512, 64)` regressed prefill (`-3.3%`) due to register spilling (`128 Q_B + 128 VKQ_C = 256` regs/thread > 255).

### Changes
- `ggml/src/ggml-cuda/fattn-mma-f16.cuh`:
  - Updated Ampere/Blackwell `(512, 512)` configs to `nbatch_K2=256, nbatch_V2=256` (full 512-dim K tile in smem so `V_is_K_view` reuses 100% of K for V with zero V global loads):
    - `ncols=8`: `nthreads=64, occupancy=3, nbatch_fa=32, nbatch_K2=256, nbatch_V2=256, nstages=1, Q_in_reg=true` (`32.9 KiB` smem -> 3 blocks/SM, 128 regs/thread, zero spills).
    - `ncols=16`: `nthreads=128, occupancy=2, nbatch_fa=32, nbatch_K2=256, nbatch_V2=256, nstages=1, Q_in_reg=true`.
    - `ncols=32`: `nthreads=256, occupancy=2, nbatch_fa=32, nbatch_K2=256, nbatch_V2=256, nstages=1, Q_in_reg=true`.
    - `ncols=64`: `nthreads=256, occupancy=1, nbatch_fa=32, nbatch_K2=256, nbatch_V2=256, nstages=1, Q_in_reg=false` (`99.97 KiB` smem for `ncols1=8, ncols2=8`, zero register spills).
  - In `ggml_cuda_flash_attn_ext_mma_f16_case`, deduplicated the non-sparse dispatch and enabled `V_is_K_view=true` at runtime for `DKQ == 512 && DV == 512 && type_K == type_V` when `nstages <= 1` and `V` aliases `K` (`V == K` or same data pointer and strides).

### Measurements (RTX 5090, realistic single-turn T1, GPU-resident `dspark_exp_q2k`, `17,164 MiB` cache)
- CUDA per-op profile (`GGML_CUDA_PROF_OPS=2`, `req_50k.json`, `k=6`, `cs=0.0`, `41 splits`):
  - Decode `FLASH_ATTN_EXT`: `3.14 -> 1.95 ms/41-splits` (`148.1 -> 91.5 us/call`, `5.92 -> 3.66 ms/target-step`, `-38.2%` / `1.62x` faster, `-2.26 ms/step`).
  - Prefill `FLASH_ATTN_EXT`: `53.90 -> 38.46 ms/41-splits` (`3.31 -> 2.15 ms/layer`, `1.54x` faster).
- `req_32k.json` T1 (28.5k ctx, 512 tok, `n_max=5`, `p_min=0.55`, `cs=0.45`): `41.69 t/s` (`mean_acc=3.54`, `copy_wt=21.22-21.61 ms/step` vs `24.15 ms/step`) and `41.15 t/s` (`mean_acc=3.52`) vs `41.16 t/s` (`mean_acc=3.64`) pre-Fix-#2 (~3.3-4.1% faster per verify step).
- `req_50k.json` T1 (43.6k ctx, `n_max=5`, `p_min=0.55`, `cs=0.45`): prefill `pp=43559` improved `1976.3 -> 2075.9 t/s` (`+5.0%`, `-1.06 s`); note greedy decode ended at 107 tokens (`mean_acc=4.08`, `32.17 t/s`) vs 146 tokens (`mean_acc=4.39`) due to fp16 K-reduction order shift (`nbatch_K2: 128 -> 256`).
- Parity (`req_50k.json`, 41,565 tok, greedy 64 tok): `exact_text=True`, `tok_match=64/64`, `max_lp_diff=0.102183`, `mean_lp_diff=0.003423` (`pp=3373.6-3402.9 t/s`, `tg=21.40-22.43 t/s`).

---

## Commit 35: Default `--spec-draft-n-max` to `dflash.block_size` for anchor-first DSpark drafts (`common/speculative.h`, `common/speculative.cpp`, `common/arg.cpp`)

### Problem
`common_params_speculative_draft::n_max` defaults to `3` (`common/common.h:355`), underusing anchor-first DSpark draft models trained with `dflash.block_size=5` (`+10-15%` single-turn T1 decode vs `n_max=3`). Setting `n_max` inside `common_speculative_impl_draft_dspark` is too late because target/draft contexts already size `n_outputs_max` for backend sampling from `params.speculative.draft.n_max`.

### Changes
- `common/speculative.h`, `common/speculative.cpp`: added `common_speculative_default_n_max_from_gguf(path)` which reads GGUF metadata (`no_alloc`) and returns `dflash.block_size` for anchor-first DSpark drafts (`general.architecture == "dflash"` and `dflash.sample_from_anchor == true`).
- `common/arg.cpp`: when `!params.speculative.draft.n_max_set`, applies `common_speculative_default_n_max_from_gguf` before target/draft context creation so explicit `--spec-draft-n-max` overrides continue to work.

### Measurements (RTX 5090, single-turn T1, GPU `dspark_exp_q2k`, `17,164 MiB` cache, `cs=0.45`)
- `req_32k.json` T1 without `--spec-draft-n-max` (`--spec-draft-p-min 0.55` only): automatically defaulted `n_max` `3 -> 5`, matching explicit `--spec-draft-n-max 5` (`pp=1912.9 t/s`, `tg=40.38 t/s`, `acc=355/466 = 76.2%`, `mean_acc=3.52`).
- Parity (`req_50k.json`, 41,565 tok, greedy 64 tok): `exact_text=True`, `tok_match=64/64`, `max_lp_diff=0.102183`, `mean_lp_diff=0.003423` (`pp=3386.7 t/s`, `tg=21.33 t/s`).

---

## Commit 36: Update `PASSDOWN-decode.md` with Commits 34-35, negative results, and #1/#2/#3 handoff (`PASSDOWN-decode.md`)

- Recorded Commits 34 (`6fbca18be`, `DKQ=512, DV=512` MMA FlashAttention + `V_is_K_view`: `1.62x` faster decode FA, `1.54x` faster prefill FA, `41.69 t/s` peak on `req_32k.json` T1) and 35 (`8c60f563b`, default `--spec-draft-n-max` to `dflash.block_size=5` for anchor-first DSpark drafts), reverted CPU `MUL_MAT_ID` parallel `memset` regression, and detailed handoff for Priority #1 (CUDA graph recaptures), Priority #2 (dense `MUL_MAT` HBM3e utilization), and Priority #3 (`dspark` `IQ2_XS`/`IQ2_S` expert quantization with imatrix).

---

## Commit 37: Cache `ggml_gallocr` allocation plans across graph topologies to eliminate CUDA graph recaptures (`ggml/include/ggml-alloc.h`, `ggml/src/ggml-alloc.c`, `ggml/src/ggml-backend.cpp`)

### Problem
On `req_32k.json` T1 with variable speculative verify batch size (`k=1..6`, `--spec-draft-p-min 0.55`, `moe_cache` active so `gf_small` is disabled), decode triggered `17` `sched_graph_realloc` events and `3,115` CUDA graph captures (`2,841` direct calls, `gpu_launch=8.97 ms/step` avg across `n=50/100/150`). Root cause: whenever the graph topology briefly switched away from `n_nodes=6596` (e.g. compressed-KV block write or `k=1` steps) and returned on a smaller `k` (`k=2` or `k=3`), `ggml_gallocr_reserve_n` overwrote `galloc->node_allocs` with the smaller `k`'s sizes (`max=40960` instead of `122880`), forcing repeated re-reservations as `k` climbed back up (`k=2 -> 4 -> 5 -> 6`) and shifting every compute-buffer `data` pointer across all 40 layers (up to `3.0x` offset jumps).

### Changes
- `ggml/include/ggml-alloc.h`, `ggml/src/ggml-alloc.c`:
  - Added an 8-slot LRU plan cache (`GGML_GALLOCR_MAX_PLANS = 8`) inside `ggml_gallocr` storing `(n_nodes, n_leafs, generation, node_buffer_ids, leaf_buffer_ids, node_allocs, leaf_allocs)` for non-shared allocators.
  - Before `ggml_gallocr_reserve_n_impl` overwrites the active plan, saves it into the plan cache by O(1) pointer move (automatically invalidated whenever `galloc->generation` increments on buffer replacement or `ggml_gallocr_release`).
  - Added `ggml_gallocr_alloc_graph_n(galloc, graph, node_buffer_ids, leaf_buffer_ids)` which restores a matching cached plan (exact topology + buffer-id match and every tensor fits `size_max`) via O(1) pointer swap and allocates the graph with identical `data` addresses.
- `ggml/src/ggml-backend.cpp`:
  - In `ggml_backend_sched_alloc_splits`, tries `ggml_gallocr_alloc_graph_n` before falling back to `ggml_gallocr_reserve_n`.

### Measurements (RTX 5090, single-turn T1, GPU `dspark_exp_q2k`, `17,164 MiB` cache, `--spec-draft-p-min 0.55`, `cs=0.45`)
- `req_32k.json` T1 (28.5k ctx, 512 tok, `acc=355/466 = 76.2%`, `mean_acc=3.52`):
  - `sched_graph_realloc` (`n_same`): `17 -> 3` (`-82%`).
  - `PROF_DEC cuda_graph` (`calls=16000`): `launch` `10,044 -> 12,802` (`+27.5%`), `capture` `3,115 -> 1,747` (`-43.9%`), `direct` `2,841 -> 1,451` (`-48.9%`).
  - `gpu_launch`: `13.54 / 6.49 / 6.87` (avg `8.97 ms/step`) -> `8.80 / 3.70 / 2.99` (avg `5.16 ms/step`, `-3.81 ms/step`).
  - Single-turn T1 decode: `37.72 - 40.10 t/s` (`13.55 - 12.74 s`) -> **`41.52 - 41.53 t/s`** (`12.30 - 12.31 s`, `pp=1929.0 t/s`).
- `req_50k.json` T1 (43.6k ctx, 107 tok, `acc=80/102 = 78.4%`, `mean_acc=4.08`): `31.61 t/s` (`3.35 s`, `pp=1696.0 t/s`).
- Parity (`req_50k.json`, 41,565 tok, greedy 64 tok): `exact_text=True`, `tok_match=64/64`, `max_lp_diff=0.102183`, `mean_lp_diff=0.003423` (`pp=3461.1 t/s`, `tg=21.62 t/s`).

---

## Commit 38: Update `PASSDOWN-decode.md` with Commit 37 and #2/#3 handoff (`PASSDOWN-decode.md`)

- Recorded Commit 37 (`4f2007192`, `ggml_gallocr` 8-slot LRU allocation plan cache: `sched_graph_realloc` `17 -> 3`, CUDA graph captures `3,115 -> 1,747`, `gpu_launch` `8.97 -> 5.16 ms/step`, `req_32k.json` T1 `41.52 - 41.53 t/s`, `64/64` parity) and updated handoff for Priority #2 (dense `MUL_MAT` HBM3e utilization) and Priority #3 (`dspark` `IQ2_XS`/`IQ2_S` expert quantization with imatrix).

---

## Commit 39: Improve dense `MUL_MAT` HBM3e utilization on `sm_120` via split-K/float4 F32 `mmvf` and `mmq-few` crossover tuning (`ggml/src/ggml-cuda/mmvf.cu`, `ggml/src/ggml-cuda/mmq-few.cu`)

### Problem
Per-op CUDA profiling (`GGML_CUDA_PROF_OPS=2`, `k=6`) on RTX 5090 (`sm_120`, 170 SMs, 1,792 GB/s HBM3e) showed dense `MUL_MAT` taking `11.6-12.8 ms/step`:
- `hc_mixes` (`(20480, 24)` F32, 80 calls/step, `157 MB/step`) took `1.22 ms/step` (`130 GB/s`, 7.2% HBM3e): `mmvf` rejected `ne11 > 3` and `mmf` rejected `ne01 = 24 % 32 != 0`, falling back to cuBLAS SGEMM at `k=4..6` and launching only 24 blocks across 170 SMs at `k=1..3`.
- `ffn_moe_logits` (`(5120, 384)` F32, 40 calls/step, `315 MB/step`) took `0.79 ms/step` (`399 GB/s`, 22% HBM3e): `mmvf` rejected `ne11 > 3`, sending `k=4..6` to `mmf` with only 6-12 blocks across 170 SMs.
- For quantized dense weights (`Q8_0` in 27/40 layers, `Q6_K`/`Q5_K` in 13/40 layers), `ggml_cuda_mmq_few_min_ncols` defaulted to `Q5_K=3`, `Q6_K=4`, `Q8_0=5`, keeping `k=2..4` on `mmvq` instead of tensor-core `mmq-few`.

### Changes
- `ggml/src/ggml-cuda/mmvf.cu`:
  - Enabled `ggml_cuda_should_use_mmvf` for `GGML_TYPE_F32` on Blackwell (`blackwell_mma_available(cc)`) up to `ne11 <= MMVF_MAX_BATCH_SIZE` (`<= 8`) whenever `ne01 * ne11 <= 4096` or `mmf` does not support the shape.
  - Added a deterministic `float4`-vectorized F32 `mmvf` kernel (`mul_mat_vec_f_f32_split_k` + `mul_mat_vec_f_f32_split_k_reduce`) for contiguous 2D F32 weights (`ne01 <= 1024`, `ne00 >= 2048`, 16-byte aligned, `ncols_dst <= 8`), using split-K (`k_splits` up to 16) when `ne01 < nsm` (`hc_mixes`: `24 * 15 = 360` blocks across 170 SMs) and single-kernel `float4` (`k_splits = 1`, zero pool alloc) when `ne01 >= nsm` (`ffn_moe_logits`: 384 blocks).
- `ggml/src/ggml-cuda/mmq-few.cu`:
  - Added `GGML_CUDA_CC_BLACKWELL` (`sm_120`) `ggml_cuda_mmq_few_min_ncols` entries lowering `Q5_K` `3 -> 2`, `Q4_K` `4 -> 3`, `Q6_K` `4 -> 3`, and `Q8_0` `5 -> 3`.

### Measurements (RTX 5090, single-turn T1, `--spec-draft-p-min 0.55`, `cs=0.45`)
- **Priority #2 alone (`dspark_exp_q2k.gguf`, `17,164 MiB` cache):**
  - `req_32k.json` T1 (28.5k ctx, 512 tok, `acc=359/468 = 76.7%`, `mean_acc=3.53`): **`43.00 t/s`** (`11.88 s` eval, `pp=1922.6 t/s`) vs `41.52 - 41.53 t/s` (`12.30 s`, `mean_acc=3.52`) in Commit 37 (`+1.47 t/s` / `+3.5%`). Steady-state `copy_wt` dropped to `19.87 - 21.77 ms/step` (down from `21.8 - 30.1 ms/step`).
  - `req_50k.json` T1 (43.6k ctx, 99 tok, `acc=73/88 = 83.0%`, `mean_acc=3.92`): `30.05 t/s` (`3.26 s`, `pp=1974.4 t/s`).
  - Parity (`req_50k.json`, 41,565 tok, greedy 64 tok): `exact_text=True`, `tok_match=64/64`, `max_lp_diff=0.077615`, `mean_lp_diff=0.003065` (`pp=3155.5 t/s`, `tg=20.96 t/s`).
- **Priority #3 (`dspark` routed experts quantized from `mxfp4` with imatrix, dense/attn/Markov/hc_fn kept at `Q8_0`/`BF16`/`F32`, freed VRAM returned to target MoE cache):**
  - Generated 9-entry legacy imatrix (`engine-experiments/tmp/dspark_imatrix.dat`) for `blk.{0,1,2}.ffn_{gate,up,down}_exps.weight` and quantized `models/deepseek-v4.1-flash-1214/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf` (`7,602 MiB`):
    - `dspark_exp_iq2s.gguf` (`4,869 MiB`, `17,214 MiB` cache): `req_32k.json` T1 `42.75 t/s` (`11.95 s`, `acc=366/441 = 83.0%`, `mean_acc=3.69`).
    - `dspark_exp_iq2xs.gguf` (`4,464 MiB`, `-439 MiB` vs Q2_K, `18,014 MiB` cache): `req_32k.json` T1 **`44.32 t/s`** (`11.53 s`, `pp=1950.1 t/s`, `acc=365/459 = 79.5%`, `mean_acc=3.64`, `hit=69.8%`, `misses=29,018`); `req_50k.json` T1 `29.51 t/s` (`3.32 s`, `pp=2095.3 t/s`, `acc=72/96 = 75.0%`, `mean_acc=3.77`).
    - **`dspark_exp_iq2xxs.gguf` (`4,059 MiB`, `-844 MiB` vs Q2_K, `18,418 MiB` cache -- winner):** `req_32k.json` T1 **`44.92 - 45.09 t/s`** (`11.33 - 11.38 s`, `pp=1914 - 1953 t/s`, `acc=362/443 = 81.7%`, `mean_acc=3.70`, `hit=70.6%`, `misses=27,942`, `up_tot=155,123 MiB`, `510 MiB` free VRAM); `req_50k.json` T1 `29.65 t/s` (`3.30 s`, `pp=1727.4 t/s`, `acc=72/97 = 74.2%`, `mean_acc=3.77`, `hit=56.7%`).
    - `dspark_exp_iq1m.gguf` (`3,552 MiB`, `-1,350 MiB` vs Q2_K, `18,566 MiB` cache): `req_32k.json` T1 `42.44 t/s` (`12.04 s`, `pp=1992.2 t/s`, `acc=358/464 = 77.2%`, `mean_acc=3.52`, `hit=70.7%`, `n=150 total=60.59 ms/step`); slight acceptance dip (`3.52` vs `3.70`) offset the cache gain.

---

## Commit 40: Update `PASSDOWN-decode.md` with Commit 39, Priority #3 drafter quantization, and roofline/ideal-cache handoff (`PASSDOWN-decode.md`)

- Recorded Commit 39 (`7c6cf678c`, split-K/float4 F32 `mmvf` + `sm_120` `mmq-few` crossover: `43.00 t/s` on `req_32k.json` T1, `64/64` parity) and Priority #3 (`dspark_exp_iq2xxs.gguf` `4,059 MiB` + `18,418 MiB` MoE cache: `44.92 - 45.09 t/s` on `req_32k.json` T1, `acc=81.7%`, `mean_acc=3.70`), and added next-session handoff for full decode VRAM breakdown, per-stage timing, hardware roofline limits (GPU compute, HBM3e VRAM read, PCIe H2D, DDR5), and Belady-optimal clairvoyant cache limit.

---

## Commit 41: Add single-turn T1 decode roofline, VRAM breakdown, and Belady ideal-cache analysis (`ROOFLINE-decode.md`)

- **Problem:** Needed a verified, end-to-end accounting of decode VRAM (`32,606 MiB`), per-stage timing, RTX 5090 / PCIe / DDR5 hardware roofline limits, and Belady's MIN offline cache ceiling on realistic single-turn T1 decode (`req_32k.json` T1 and `req_50k.json` T1) for the winning `dspark_exp_iq2xxs.gguf` + `--moe-cache-mib 18450` (`cs=0.45`) configuration.
- **Changes:** Added `ROOFLINE-decode.md` with:
  1. Complete `32,606 MiB` decode VRAM accounting (explicit `llama.cpp` buffers `30,545.74 MiB`, CUDA/cuBLAS `956.26 MiB`, CUDA graph pool `172.00 MiB`, WDDM/DWM `418.00 MiB`, free `514.00 MiB`).
  2. Undistorted `LLAMA_DSV41_PROF_DECODE=1` wall-clock breakdown and normalized `GGML_CUDA_PROF_OPS=2` per-stage GPU kernel timings on `req_32k.json` T1 (`44.92 - 45.09 t/s`) and `req_50k.json` T1 (`29.65 t/s`).
  3. Per-stage GPU compute (`0.19 ms/step` total floor), GDDR7 (`1,792 GB/s`), WDDM PCIe H2D (`41.0 GB/s`), and joint 2-channel DDR5 (`67 - 70 GB/s`) roofline limits.
  4. Exact `LLAMA_MOE_CACHE_TRACE` Belady's MIN simulation at 1,842 slots (`11.99%` of 15,360 experts): `82.03%` hit rate vs `70.61%` live CRF-LRFU (`-39.0%` misses, `68.9 - 77.1 t/s` engine ceiling) on `req_32k` T1, and `68.63%` vs `56.67%` (`91.0%` compulsory cold-start misses) on `req_50k` T1.
- **Parity:** Docs-only commit; no code modified (`64/64` parity unchanged from `7c6cf678c`).

---

## Commit 42: Add opt-in CPU cross-layer predictor with reserved prefetch slots (`src/llama-moe-cache.{h,cpp}`, `src/models/deepseek41.cpp`)

- **Problem:** Existing GPU-side Horizon-B predictor (`LLAMA_DSV41_PREFETCH_EXP=1`) added `~2.5 ms/step` to the GPU critical path (`copy_wt` `22.17 -> 26.05 ms`, `44.92 -> 39.10 t/s`) and prefetched directly into the main LRU cache, polluting resident slots on wrong guesses.
- **Changes:**
  - Added opt-in (`LLAMA_MOE_CPU_PF=1`, default OFF) CPU-side cross-layer predictor (`cpu_predictor` in `src/llama-moe-cache.cpp`) inspired by Strata's `RouterLookahead`:
    - Pre-scales `ffn_gate_inp[il+1]` by `ffn_norm[il+1] / ffn_norm[il]` once at load time and quantizes to per-row INT8 (`73.1 MiB` total for 39 layers -> fits 100% inside Ryzen 9 9950X3D's 96 MiB 3D V-Cache L3).
    - Downloads post-`ffn_norm` `cur` (`80-120 KiB`) into pinned host memory (`act_pin`) alongside `sel` in `llama_moe_cache::copy()` (`deepseek41.cpp` registers `cur` via `set_prefetch_act(il, cur)` with zero extra GPU ops).
    - Runs AVX-512 VNNI (`_mm512_dpbusd_epi32`) prediction on a dedicated background thread kicked after `dma.submit()` (`bg_wait = 0.00 ms`, `avg_pred = 474 us/layer`), flushing the Windows WDDM copy queue (`ggml_backend_flush`) on `d.queue`.
  - Added dedicated non-evicting reserved prefetch slots (`pf_slots` / `promote_prefetched()` in `moe_cache_lru`): prefetched experts land in `P` reserved slots inside `g.banks[]`; confirmed hits at layer `il+1` promote via O(1) slot-index swap with the coldest main-cache victim (0 bytes copied), while wrong guesses are discarded with zero main-cache eviction.
  - Supports `LLAMA_MOE_CPU_PF_MODE` (`1`=GPU VRAM reserved slots, `2`=CPU L3 `_mm_prefetch`, `3`=both), `_SLOTS`, `_MAX`, `_RANK`, `_VOTES`.
- **Measurements (RTX 5090, single-turn T1, `dspark_exp_iq2xxs.gguf`, `18,418 MiB` cache, `--spec-draft-p-min 0.55`):**
  - `req_32k.json` T1 (`r1 m2`, `SLOTS=2`, `cs=0.45`): hit rate `70.6% -> 76.3%` (`+5.7 pp`, `-5,047` misses, `84.2%` precision); `cpu_run` `37.82 -> 29.02 / 24.78 ms` (`n=100 / 150`); per-step `total` `66.01 -> 63.29 / 56.98 ms` (`-4.1%` / `-13.8%`), `copy_wt` `22.17 -> 28.14 / 26.88 ms`; wall `41.80 t/s` (`mean_acc=3.43` vs `3.70` due to 1 late greedy flip).
  - `req_32k.json` T1 (`r2 m3`, `SLOTS=3`, `cs=0.45`): hit rate `78.4%` (`+7.8 pp`, `-7,418` misses, `74%` prec), `copy_wt=35.01 ms`, `cpu_run=27.93 ms`, `42.17 t/s`.
  - `req_32k.json` T1 (`MODE=2` CPU L3 `_mm_prefetch` only): negative result (`43.17 t/s`, `cpu_run` `37.82 -> 39.82 ms`).
  - `req_50k.json` T1 (`r1 m2`, `cs=0.45`): hit rate `56.7% -> 62.6%` (`+5.9 pp`, `-1,360` misses, `88.8%` prec), `29.65 -> 29.85 t/s` (`mean_acc=3.77`).
- **Parity (`check_compact_parity.py`, `LLAMA_MOE_CPU_PF=1`):** `exact_text=True`, `tok_match=64/64`, `max_lp_diff=0.119404`, `mean_lp_diff=0.003712`.

---

## Commit 43: Update `PASSDOWN-decode.md` with Commit 41-42 results and `L-2`/PCIe-saturation handoff (`PASSDOWN-decode.md`)

- Recorded Commit 41 (`2d9644a8e`, `ROOFLINE-decode.md`) and Commit 42 (`0677d21de`, `LLAMA_MOE_CPU_PF=1` CPU cross-layer predictor + reserved prefetch slots), added Strata prefill-seeded cache (`STRATA_RAM_ADAPT2` / `sp.on_routes`) + cold-start `share_q` to backlog, and documented next-session focus on `L-1`/`L-2`/`L-3` predictor accuracy, execution path, Pass-1 vs PCIe DMA overlap verification, and per-turn PCIe H2D saturation audit.

---

## Commit 44: Add `PREFETCH-DMA-AUDIT-decode.md` and update `PASSDOWN-decode.md` (`PREFETCH-DMA-AUDIT-decode.md`, `PASSDOWN-decode.md`)

- **Problem:** Needed ground-truth single-turn T1 measurements of (1) `L-1`/`L-2`/`L-3` predictor accuracy split by actual Head (`#1-#2`) vs Tail (`#5-#6`) and boundary near-misses (`#7-#10`), (2) exact predictor execution path and whether GPU Pass 1 actually overlaps with PCIe H2D DMA on Windows 11 WDDM, and (3) per-verification-step PCIe H2D duty cycle and DDR5 utilization (`68.5 GB/s` 2-channel ceiling).
- **Changes:** Added `PREFETCH-DMA-AUDIT-decode.md` (with full legends, background, ASCII split timeline, and 5 verified tables) and updated `PASSDOWN-decode.md` with the findings and next-session focus on slack-aware prefetch budgeting. No runtime code modified (all temporary diagnostic instrumentation reverted cleanly).
- **Key Verified Measurements (`req_32k.json` T1 & `req_50k.json` T1, `dspark_exp_iq2xxs.gguf`, `18,450 MiB` cache, `cs=0.45`, CUDA graphs ON):**
  - **Head vs Tail prediction:** Actual router score gap `#1-#2` = `0.389 - 0.425` vs `#6-#7` = `0.049 - 0.051` (`7.7x - 8.7x` narrower). On `req_32k` T1 misses (`pr<=5`), Head `#1` recall is `93.5%` (`L-1`) / `88.8%` (`L-2`) / `84.0%` (`L-3`) and Head `#2` is `84.2%` / `76.0%` / `68.5%`, vs Tail `#6` at `33.8%` / `28.2%` / `24.9%`. Tail `#5-#6` miss 2.0x more often (`26.9-32.8%` vs `16.5%`) and represent `44.5%` of all misses. At `L-1 pr==0`, `73.0%` of predicted misses land in Head `#1-#2`, `86.6%` in Top-6, and `89.5%` in Top-10 (`8.6%` Far `#17+`).
  - **Pass-1 vs PCIe H2D overlap:** `0.0%` overlap across all `21,151` measured DMA layers (`p1_s = dma_e + 0.002 ms` on `req_32k` base, `CPU_PF=1`, `wait_start=true`, `H2D_BATCH=0`, WDDM flush after Pass 1, and `req_50k` base). `dma.submit()` is async on host (`copy_wt=22.45 ms < dma=42.79 ms`), proving Windows 11 WDDM 3.2 serializes `dma.queue` H2D ahead of `main_stream` Pass 1 (`~6.0 ms/step` overhang past `cpu_run`).
  - **PCIe H2D & DDR5 utilization per verification step:** Achieved PCIe H2D BW is `25.7 - 26.4 GB/s` (contended with CPU on 2-ch DDR5); PCIe duty cycle is `47.1%` steady `32k`, `58.8%` cold `32k`, `71.7%` cold `50k` (`53.0%` / `66.2%` with `CPU_PF=1`). Active-window DDR5 utilization is `49.2 GB/s (71.8%)` steady `32k` / `38.9 GB/s (56.8%)` cold `50k`, while **full-step average DDR5 utilization is only `24.5 - 26.6 GB/s` (`35.8% - 38.9%` of `68.5 GB/s`)** due to `32.1 - 41.4 ms/step` of `0 GB/s` idle DDR5 during Attention/Router/HC/Launch/Drafter (`~1.05 - 1.30 GB/step` free uncontended `41 GB/s` PCIe/DDR5 slack).
- **Parity:** Docs-only commit; no code changes.

---

## Commit 45: Add slack-aware per-layer prefetch budgeting to CPU predictor (`src/llama-moe-cache.cpp`)

- **Problem:** In Commit 42 (`LLAMA_MOE_CPU_PF=1`), `next_pf` appended up to 2 experts unconditionally behind layer `il`'s `fills` on `dma.queue`. On heavy-miss layers (`fills >= 3-4` or cold-start layers with `cpu == 0`), `next_pf` spilled past the `~0.35-0.50 ms` next-layer Attention+Router idle DDR5 window, stalling layer `il+1`'s `sel` D2H (`sync_wait` `0.35 -> 2.79 ms/step`) and Pass 1 (`copy_wt` `22.05 -> 28.06 ms/step`, `+6.0 ms/step`) and causing wall-clock decode regression (`44.41 -> 41.56 t/s` on `req_32k.json` T1).
- **Changes (`src/llama-moe-cache.cpp`, `LLAMA_MOE_CPU_PF=1` opt-in path, default OFF):**
  - Added deterministic per-layer slack-aware prefetch budgeting (`cpu_predictor::compute_budget(n_fills, n_cpu)`): estimates `t_fills` (`0.39` contended / `0.25 ms` uncontended), `t_cpu` (`0.10 + 0.43 * n_cpu`), and `t_start = max(t_fills, t_pred)` against `t_cpu + slack_ms` (`0.65 ms` default) so heavy-miss and cold-start layers (`budget == 0`) skip both background prediction and `next_pf` H2D, while layers with slack issue Head-priority (`r==0` sorted before `r<=1`) prefetches (`0/1` default via `max_pf=1, n_pf_slots=1`; configurable up to `2` via `LLAMA_MOE_CPU_PF_MAX=2`).
  - Added `LLAMA_MOE_CPU_PF_BUDGET` (`0`=unconditional, `1`=`fills_cap - n_fills`, `2`=slack `(fills, cpu)` default, `3`=min of both), `_FILLS_CAP`, `_SLACK_MS`, `_TIGHT_RANK`, and opt-in `_L2` (`0`=off default, `1`=zero-`fills` hybrid `L-2` `r==0`, `2`=spare-budget `L-2`, reusing `w_i8[il+1]` via per-layer `ffn_norm` ratio with zero extra weight RAM).
  - Optimized `next_pf.submit_on_queue()` to use `h2d_batch_fn` (`cudaMemcpyBatchAsync`), specialized `cpu_pf.predict()` with 2-row AVX-512 VNNI unrolling (`vnni_dots_2x<1..6>`), and moved `next_pf.wait_on(backend)` after `promote_prefetched()` so `main_stream` only waits when a reserved prefetch slot is actually promoted.
- **Measurements (RTX 5090, single-turn T1, `dspark_exp_iq2xxs.gguf`, `--moe-cache-mib 18450`, `--spec-draft-p-min 0.55`, `cs=0.45`, `LLAMA_DSV41_PROF_DECODE=1`):**
  - `req_32k.json` T1 (512 tok @ 28.5k ctx, 4 interleaved fast-mode pairs):
    - Baseline (`CPU_PF=0`, 4 runs): `44.17 - 44.75 t/s` (mean `44.41 t/s`, `11,491 ms`, `n=100 total=66.54 ms`, `copy_wt=22.05 ms`, `cpu_run=38.13 ms`, `hit=70.6%`, `misses=27,942`).
    - Commit 42 unconditional (`BUDGET=0, MAX=2`): `41.56 t/s` (`12,297 ms`, `n=100 total=63.02 ms`, `copy_wt=28.06 ms`, `sync_wait=2.79 ms`, `cpu_run=28.48 ms`, `hit=76.3%`, `prec=84.2%`).
    - **Slack-aware default (`BUDGET=2, SLACK_MS=0.65, MAX=1, SLOTS=1, RANK=1`, 4 runs):** **`45.16 - 46.32 t/s`** (**mean `45.50 t/s`**, **`+1.09 t/s` / `+2.5%` vs baseline**, **`+3.94 t/s` / `+9.5%` vs Commit 42**; `n=100 total=61.40 - 62.98 ms` (`-4.1 ms/step` / `-6.1%`), `copy_wt=23.98 - 24.85 ms`, `cpu_run=31.40 - 32.18 ms` (`-6.25 ms/step`), `hit=73.4%` (`+2.8 pp`, `-3,517` misses, `-18.8 GiB` PCIe), `prec=86.9%` (`2,212/2,544`)).
    - Comparisons: `RANK=0` (`r==0` only, `89.1%` prec) scored `44.14 t/s` (`n=100 total=61.00 ms`, `copy_wt=23.39 ms`, `hit=72.9%`); `MAX=2` scored `43.11 t/s` (`s=0.55`) / `42.15 t/s` (`s=0.65`) because 2 experts (`0.52-0.76 ms`) still spill past the `~0.35 ms` Attention window; `BUDGET=1` (`fills_cap=2/3`) underperformed slack `(fills, cpu)` (`40.85 - 41.17 t/s`); hybrid `L-2` (`L2=1` on `fills==0`) triggered on only `1.5-2.1%` of `req_32k` layers (`0.1%` on `req_50k`) for `<=0.1 pp` hit delta while `L2=2` lowered precision (`83.3%`) and raised `sync_wait` (`1.01 -> 1.76 ms`).
  - `req_50k.json` T1 (99 tok @ 43.6k ctx, interleaved pairs):
    - Baseline (`CPU_PF=0`): `27.45 - 27.92 t/s` (`3,510 - 3,570 ms`, `hit=56.7%`, `misses=8,705`, `up_tot=54,159 MiB`).
    - **Slack-aware default (`LLAMA_MOE_CPU_PF=1`):** **`29.82 t/s`** (`3,287 ms`, **`+2.24 t/s` / `+8.1%`** vs paired baseline `27.58 t/s`; `27.78` vs `27.45 t/s` in slow-mode pair; `hit=59.3%`, `+2.6 pp`, `-563` misses, `-3.07 GiB` PCIe, `prec=84.7%` (`394/465`), skipping `401/975` heavy cold-start layers).
- **Parity (`check_compact_parity.py`):**
  - `LLAMA_MOE_CPU_PF=0`: `exact_text=True`, `tok_match=64/64`, `max_lp_diff=0.077615`, `mean_lp_diff=0.003065`.
  - `LLAMA_MOE_CPU_PF=1`: `exact_text=True`, `tok_match=64/64`, `max_lp_diff=0.146778`, `mean_lp_diff=0.003893`.

---

## Commit 46: Update `PASSDOWN-decode.md` with Commit 45 results and prefill-prepared MoE cache handoff (`PASSDOWN-decode.md`)

- Recorded Commit 45 (`4f78d5dcd`, slack-aware per-layer prefetch budgeting for `LLAMA_MOE_CPU_PF=1`: `req_32k.json` T1 `44.41 -> 45.50 t/s` mean / `46.32 t/s` peak, `n=100` `66.54 -> 62.48 ms`, `hit 70.6% -> 73.4%`, `prec 86.9%`; `req_50k.json` T1 `27.58 -> 29.82 t/s`, `hit 56.7% -> 59.3%`; `64/64` parity) and added exact code pointers (`llama-context.cpp`, `llama-moe-cache.cpp`, and `~/llm/engines/strata-src/`) for the next session's focus on preparing the MoE cache from prefill routing statistics + cold-start `share_q`.

---

## Commit 47: Add prefill-prepared MoE cache seeding and balanced cold-start CPU share (`src/llama-graph.h`, `src/llama-graph.cpp`, `src/llama-context.cpp`, `src/llama-moe-cache.h`, `src/llama-moe-cache.cpp`)

- **Problem:** Under `LLAMA_MOE_CACHE_PREFILL_BORROW=1`, `vram_lend()` moves `moe_cache` into `moe_cache_lent` during prefill so `build_seed_ids()` and `seed()` never run. On `vram_reclaim()` right before T1 decode starts, `g.lru` is reset completely empty (`n_filled = 0`, `crf[] = 0`, `last_use[] = -1`), and the `g.lru.n_filled == g.lru.main_cap()` gate forces `share_q = 0` (CPU 100% idle, PCIe-only cold fill) for the first ~5-6 speculative verify steps (`step 1` hit rate `0.0%`, `761` PCIe fills, `0` CPU, `~350 ms`).
- **Changes:**
  - `src/llama-graph.h`, `src/llama-graph.cpp`, `src/llama-context.cpp`: pass `moe_cache_seed_only` in `llm_graph_params` while `moe_prefill_borrow_active` is true so `build_moe_ffn()` emits contiguous output `ffn_moe_topk_out` tensors (`7.5 MiB` total at `ub=8192`) stored in `llm_graph_result::t_moe_route_ids` (surviving graph reuse), and tally them into `moe_cache_lent->record_prefill_routes()` after each prefill ubatch (`~1.5 ms/ubatch`, zero prefill `pp t/s` regression).
  - `src/llama-moe-cache.h`, `src/llama-moe-cache.cpp`:
    - Record per-layer prefill routing frequencies (uniform full-prompt default; optional token-level exponential tail decay via `LLAMA_MOE_CACHE_PREFILL_DECAY=<tokens>`).
    - In `vram_reclaim()`, call `prefill_prepare()` before `upload_lookup()`: seed `g.lru.crf[]` and `last_use[]` for all experts (`crf = prefill_crf_scale * p_route`, default `16.0`, env `LLAMA_MOE_CACHE_PREFILL_CRF`), rank top experts globally per group (`LLAMA_MOE_CACHE_PREFILL_GLOBAL=1`, `0` = equal per layer), assign physical slots sorted by `(il, e)` for coalesced sequential H2D DMA, attach slots to class LRU tails in ascending score order (keeping empty slots at `head[0]` so `victim()` fills empty slots first), and bulk upload via chunked (`<=128`) `h2d_batch_fn` (`cudaMemcpyBatchAsync`, `34 - 41 GB/s`).
    - Relaxed the cold-start `share_q` gate to use `cold_cpu_share_q` (`LLAMA_MOE_CACHE_COLD_CPU_SHARE`, default `0.25`, clamped to `cpu_share`) while `n_filled < main_cap()`, so CPU runs the coldest 25% of cold-start misses (lowest prefill CRF) in parallel with PCIe filling the warmest 75% into empty VRAM slots without overloading CPU or hurting hit rate.
    - Default `LLAMA_MOE_CACHE_PREFILL_PREP=1`, `LLAMA_MOE_CACHE_PREFILL_FILL=0.10` (Zipf head: `186/1842` slots = `1,813 MiB` in `50-55 ms`), `LLAMA_MOE_CACHE_COLD_CPU_SHARE=0.25`.
- **Measurements (RTX 5090, realistic single-turn T1 only, `dspark_exp_iq2xxs.gguf`, `--moe-cache-mib 18450`, `--spec-draft-p-min 0.55`, `cs=0.45`, `LLAMA_DSV41_PROF_DECODE=1`, interleaved A/B pairs with `sleep 8`):**
  - **Fill-ratio & recency trade-off (`req_50k` & `req_32k` T1):**
    - Pre-warming `100%` (`1,842` slots, `17,964 MiB`, `471-560 ms` at `33.7-40.6 GB/s`) lifted `req_50k` step-1 hit rate from `0.0%` -> `35.2%` and cut `req_32k` `n=50` step time `76.96 -> 71.07 ms/step` (`-295 ms`), but a pre-warmed expert can save at most 1 compulsory miss before normal decode fills all slots (~5-6 steps), so `50%-100%` fill paid more in upload (`250-560 ms`) than it saved in decode (`140-295 ms`).
    - Tail decay (`DECAY=512 / 2048`), per-layer equal quota (`GLOBAL=0`), `CRF=0`, and `COLD_CPU_SHARE=0.45` (`n=50 cpu_run` `35.6 -> 44.3 ms`, hit `-1.1 to -2.8 pp`) all underperformed uniform full-prompt + `GLOBAL=1` + `CRF=16` + `COLD_CPU_SHARE=0.25`.
  - **`req_50k.json` T1 (99 tok / 26 verify steps @ 43.6k ctx, 2 interleaved rounds, identical 99-tok path):**
    - Baseline (`PREP=0, CS=0`): `29.93 / 30.24` (mean `30.09 t/s`, `3257.3 ms`, `hit=56.7%`, `misses=8,705`, `up_tot=54,159 MiB`, `wall=24.75-27.45 s`).
    - Standalone `COLD_CS=0.25` (`PREP=0`): `30.61 / 30.10` (mean `30.36 t/s`, `3228.3 ms`, `hit=55.6%` `-1.1 pp`, `misses=8,855`).
    - Standalone `FILL=0.10` (`COLD_CS=0`): `30.53 / 30.86` (mean `30.70 t/s`, `3192.7 ms`, `+2.0%`, `hit=58.1%` `+1.4 pp`, `misses=8,417`).
    - CRF-only + `COLD_CS=0.25` (`FILL=0.00`, `0.1 ms` upload): `31.22 / 31.27` (mean `31.25 t/s`, `3136.1 ms`, `+3.9%`, `hit=56.8%`, `up_tot=50,672 MiB`, `wall=24.13 s`).
    - **Default (`FILL=0.10, CRF=16, COLD_CS=0.25`, `54.2 ms` upload):** `31.00 / 30.67` (plus `30.40` final default check; interleaved mean **`30.84 t/s`**, `3178.0 ms`, **`+2.5%`**, **`hit=57.8%` (`+1.1 pp`)**, `misses=8,494` (`-211`), `up_tot=49,163 MiB` (`-5.0 GiB`), `wall=24.31 s`).
    - **Default + `LLAMA_MOE_CPU_PF=1`:** `31.14 / 31.07 / 30.99` (mean **`31.07 t/s`**, `3154.6 ms`, **`+3.3%` vs base / `+3.2%` vs `base+PF` `30.10 t/s`**, **`hit=59.7%` (`+3.0 pp`)**, `misses=8,101` (`-604`), `up_tot=46,908 MiB` (`-7.3 GiB`), `wall=23.91-24.39 s`).
  - **`req_32k.json` T1 (512 tok @ 28.5k ctx, 2 interleaved rounds + sweep):**
    - Baseline (`PREP=0, CS=0`): `45.24 / 46.46` (interleaved mean `45.85 t/s`, `11.15 s`; all 4 runs mean `45.07 t/s`; `n=50=72.84 ms` (`copy_wt=28.52`), `n=100=64.19 ms`, `hit=70.6%`, `misses=27,942`, `up_tot=155,123 MiB`).
    - CRF-only + `COLD_CS=0.25` (`FILL=0.00`): `45.44 / 46.01` (mean `45.73 t/s`, `11.18 s`, `n=100=61.55 ms`, `hit=70.7%`, `up_tot=152,903 MiB`).
    - **Default (`FILL=0.10, CRF=16, COLD_CS=0.25`, `50-55 ms` upload):** `46.78 / 46.06` (interleaved mean **`46.42 t/s`**, `11.01 s`, `+1.2%` vs interleaved base; all 5 runs `45.75 / 46.78 / 46.06 / 45.35 / 45.12` mean `45.81 t/s`; `n=50 copy_wt=24.68 ms` (`-3.84 ms`), **`n=100=57.53 ms` (`-6.66 ms/step` / `-10.4%`)**, **`hit=71.2%` (`+0.6 pp`)**, `misses=27,331` (`-611`), `up_tot=147,778 MiB` (`-7.3 GiB`), `wall=25.47 s`).
    - Combined with `LLAMA_MOE_CPU_PF=1`: `base+PF` `46.95 / 46.68` (`131` steps = `83.3 ms/step`, `n=50=76.18 ms`, `hit=73.4%`); `FILL=0.00+CS=0.25+PF` `46.19 / 45.68` (`136` steps = `81.8 ms/step`, `n=50=71.90 ms` `-4.28 ms/step`, `hit=73.2%`); `FILL=0.10+CS=0.25+PF` `44.59 / 44.41` (`137` steps, `hit=73.6%` `+3.0 pp`, `n=100=59.98 ms`).
- **Parity (`check_compact_parity.py`, default binary):**
  - `LLAMA_MOE_CPU_PF=0`: `exact_text=True`, `tok_match=64/64`, `max_lp_diff=0.081178`, `mean_lp_diff=0.002140` (`tg=64: 21.41 t/s`).
  - `LLAMA_MOE_CPU_PF=1`: `exact_text=True`, `tok_match=64/64`, `max_lp_diff=0.101094`, `mean_lp_diff=0.003730` (`tg=64: 20.94 t/s`).

---

## Commit 48: Update `PASSDOWN-decode.md` with Commit 47 prefill-prepared MoE cache results (`PASSDOWN-decode.md`)

- Recorded Commit 47 (`06076ad78`, prefill-prepared MoE cache seeding + balanced `0.25` cold-start CPU share) verified single-turn T1 measurements on `req_50k.json` and `req_32k.json`, fill-ratio trade-offs (`0% / 10% / 25% / 50% / 75% / 100%`), `64/64` parity results, and updated the remaining backlog.

---

## Commit 49: Update `PASSDOWN-decode.md` with post-Commit-47 bottleneck re-audit handoff (`PASSDOWN-decode.md`)

- Added Next Session Focus for a full post-Commit-47 bottleneck re-audit covering both (1) the simulated 100%-VRAM-hit GPU floor vs RTX 5090 HBM3e/compute roofline and (2) why PCIe/DDR5 remains under-saturated during real single-turn T1 decode.

---

## Commit 50: Add post-Commit-47 CUPTI GPU-floor and PCIe/DDR5 bottleneck audit (`BOTTLENECK-AUDIT-decode.md`, `PASSDOWN-decode.md`)

- **Problem:** Needed an end-to-end, undistorted post-Commit-47 decomposition of (A) why the 100%-VRAM-hit floor (`17.94 ms/step` at `k=1`, `31.37 - 36.25 ms/step` at `k=6`) remains far from RTX 5090's HBM3e (`1,792 GB/s`) / compute (`0.19 ms`) roofline, and (B) why real single-turn T1 decode still sustains only `32 - 39%` (`21.8 - 26.8 GB/s`) of the `68.5 GB/s` 2-channel DDR5 ceiling.
- **Changes (docs only; all temporary diagnostic hooks cleanly reverted):**
  - Added self-contained `BOTTLENECK-AUDIT-decode.md` with full hardware/workload setup, legends, instrumentation audit (exposing `GGML_CUDA_PROF_OPS=2` WDDM host-submit bubble inflation + fusion skipping, PDL overlap accounting on `flash_attn_stream_k_fixup_uniform`, and correcting Commit 44's Pass-1 vs DMA overlap finding using CUPTI hardware timestamps), Part A 100%-VRAM-hit / 0-expert floor tables (`k=1` vs `k=6`, `cs=0.0` vs `0.45`), Part B real T1 4-way GPU+PCIe wall partition and exact `BOTH GPU & PCIe IDLE` transition anatomy, and a 9-item ranked optimization plan with quantified `ms/step` and `t/s` estimates.
  - Updated `PASSDOWN-decode.md` with the Commit 50 findings and re-ranked optimization backlog, and updated `AGENTS.md` / `PASSDOWN-decode.md` to commit verified atomic changes automatically without asking before `git commit`.
- **Measurements (9 Nsight Systems 2026.3.2 CUPTI traces `--trace=cuda --cuda-graph-trace=node` + `PROF_DEC` on `req_32k` 1,117-1,250 tok, `req_cobol50k` 46.4k ctx 508-825 tok, and `req_50k` 99 tok, winning T1 config):**
  - **Part A (100% VRAM-hit floor):** `k=1 cs=0`: `17.94 ms` (`12.80 ms` GPU compute [Dense `5.37 ms` = **82.1% HBM3e**, MoE `3.47 ms` incl. `2.53 ms` 30,720-block empty-`-1` bug, FA `1.29 ms`, HC `0.45 ms`] + `5.13 ms` GPU idle); `k=6 cs=0`: `31.37 ms` (`23.89 ms` GPU compute [Dense `6.87 ms` = **72.3% HBM3e**, MoE `9.15 ms` incl. `1.27 ms` unfused empty Pass 2, FA `3.35 ms` = **55x roofline**, `k_all CONCAT` `0.84 ms`] + `7.47 ms` GPU idle); `k=6 cs=0.45` (0 CPU experts): `36.25 ms` (`+5.41 ms` pure empty-CPU-split idle tax).
  - **Part B (Real T1 `FORCE_HIT=0`, post-Commit 47):** `req_32k` `PF=0` (`70.54 ms/step` steady): `GPU Compute ONLY 14.94 ms (21.2%)`, `PCIe H2D ONLY 28.04 ms (39.8%)`, `OVERLAPPED 4.28 ms (6.1%)` (Pass-1 `MMVQ_MOE` overlaps `66 - 84%` with `dma.queue` H2D!), `BOTH GPU & PCIe IDLE 23.28 ms (33.0%)` (Engram sync NVMe `5.66 ms` + CPU FFN overhang `5.13 ms` + 40x double-D2H `3.93 ms` + Split `3*il+3` launch/9% recaptures `2.25 ms` + WDDM `dma.ready` wakeup `1.43 ms` + DFlash D2H->H2D bounce `1.11 ms`); Active DDR5 `41.1 GB/s (60.0%)`, Full-Step Avg `21.84 GB/s (31.9%)` (`cobol50k` `26.61 GB/s` / `38.9%`).
- **Parity:** Docs-only commit; worktree source code is bit-identical to Commit 47 (`06076ad78`, `64/64` parity verified).

---

## Commit 51: Clarify reconciliations and legends in `BOTTLENECK-AUDIT-decode.md` (`BOTTLENECK-AUDIT-decode.md`)

- Added Table 2A-bis reconciling `Steady sched`, true steady wall (no `nsys`, from `tg_3s`), and `nsys` CUPTI node-trace wall (`+1.24 - 2.49 ms/step` overhead); documented the `41` vs `121` split structure; clarified `dspark` accounting, Mode-2 expert-dedup variance, and raw-vs-net PDL timings in Tables 2B/2C; reconciled `PROF_DEC sched` vs `nsys` wall, `cpu_run` placement, `PCIe IDLE` vs `DDR5 IDLE`, and `PF=1` `ms/step` vs `t/s` in Table 3A; and added an additivity note for Section 4 cumulative projections.

---

## Commit 52: Add Step-2 trace emulation, Shared Expert overlap discovery, and 10-item execution queue (`BOTTLENECK-AUDIT-decode.md`, `PASSDOWN-decode.md`)

- **Problem:** Needed to determine whether Step 2 (breaking past the `~60 - 65 t/s` serial ceiling) should focus on cache admission/eviction heuristics, additional free GPU-behind-DMA overlap, or free-window `L-2`/`L-1` cross-layer prefetching, and prepare a clean handoff queue for the next session.
- **Changes (docs only):**
  - Added Section 5 to `BOTTLENECK-AUDIT-decode.md`: two-bus physics floor, brand-new Shared Expert (`ffn_shexp` in `src/models/deepseek41.cpp:1579`) Split-`3*il+1` overlap discovery (`-2.2 to -2.5 ms/step`, zero risk, `64/64` parity), 32-policy offline cache emulation on `trace_32k.mct` and `trace_50k.mct` (proving live `CRF-LRFU` `70.44%` / `55.82%` is already within `0.31 - 0.38 pp` of the causal optimum and 2-hit/TinyLFU/streaming-bypass gates regress `-4 to -6 pp`), and calibrated end-to-end progression (`req_32k`: `45.7 -> 47.2 -> 57.6 -> 59.4 -> 68.9 -> 74.7 t/s`; `req_50k` steady: `35.7 -> 50.2 t/s`).
  - Updated `PASSDOWN-decode.md` with the 10-item sequential optimization queue and next-session subagent/opt-in workflow rules.
- **Parity:** Docs-only commit; worktree source code is bit-identical to Commit 47 (`06076ad78`, `64/64` parity verified).

---

## Commit 53: Overlap DeepSeek-V4.1 shared expert (`ffn_shexp`) inside Split `3*il+1` before `event_wait(dma.ready)` (`src/models/deepseek41.cpp`, `src/llama-moe-cache.h`, `src/llama-moe-cache.cpp`, `src/llama-graph.h`, `src/llama-graph.cpp`)

- **Problem:** In `src/models/deepseek41.cpp`, `ffn_shexp = build_ffn(cur, ...)` was built and expanded after `build_moe_ffn()`, placing all 40 layers of Shared Expert GPU matmuls serially into Split `3*il+3` after `dma.queue` PCIe H2D and `cpu_run` finished (0 GB/s DDR5 window), even though `ffn_shexp` depends only on post-`ffn_norm` `cur`.
- **Changes:**
  - Added optional `ggml_tensor * overlap = nullptr` parameter to `llm_graph_context::build_moe_ffn()` and `llama_moe_cache::build_experts()`.
  - When two-pass MoE cache is active (`lookup.slots_miss != nullptr`) and `overlap != nullptr`, `llama_moe_cache::build_experts()` expands `overlap` into `g.gf` immediately after Pass 1 (`lookup.slots`) and before Pass 2 (`lookup.slots_miss` / `event_wait(dma.ready)`), placing all 4 shared-expert nodes (`ffn_up_shexp`, `ffn_gate_shexp`, `ffn_swiglu`, `ffn_down_shexp`) inside Split `3*il+1` alongside Pass 1 (`submit: first MoE async DMA split at node 15 -> 19`, split count unchanged at `121`, `CUDA0 compute buffer size` unchanged at `88.33 MiB`).
  - Wired `ffn_shexp` in `src/models/deepseek41.cpp` when `moe_cache != nullptr` and shared-expert weights are device-resident, controlled by `LLAMA_DSV41_SHEXP_OVERLAP` (default `1`).
- **Measurements (RTX 5090, single-turn T1, `dspark_exp_iq2xxs.gguf`, `18,450 MiB`, `--spec-draft-p-min 0.55`, `cs=0.45`, interleaved A/B pairs `OFF=0` vs `ON=1`, `sleep 8` between restarts):**
  - `req_32k.json` T1 (`1,117` tok, `acc=779/973 = 80.1%`, `mean_len=3.55`, `hit=71.2%`):
    - `OFF (A1/A2)`: `43.37 / 44.94` (mean `44.16 t/s`; matched-mode A2 `n=150..300 copy_wt=21.83/22.33/22.31/21.46 ms`)
    - `ON  (B1/B2)`: **`46.68 / 46.10`** (**mean `46.39 t/s`**, **`+2.23 t/s` / `+5.1%`**; matched-mode B2 vs A2 `44.94 -> 46.10 t/s` [`+2.6%`], `copy_wt` down `-0.92 to -1.31 ms/step` on every window: `20.91/21.29/21.21/20.32 ms`)
  - `req_cobol50k.json` T1 (`825` tok, `acc=625/751 = 83.2%`, `mean_len=4.29`, `hit=70.5%`):
    - `OFF (A1/A2)`: `47.96` (slow CPU mode) / `49.03` (fast CPU mode) -> mean `48.50 t/s`
    - `ON  (B2/B1)`: **`48.58`** (slow CPU mode) / **`50.27`** (fast CPU mode) -> **mean `49.43 t/s`** (**`+0.93 t/s` / `+1.9%`**; matched-mode fast `+1.24 t/s` / `+2.5%`, `copy_wt` down `-1.06 to -1.43 ms/step` on every window)
  - `req_50k.json` T1 (`99` tok, `acc=73/97 = 75.3%`, `mean_len=3.81`):
    - `OFF (A1/A2)`: `27.53 / 28.09` (mean `27.81 t/s`)
    - `ON  (B1/B2)`: **`30.42 / 28.16`** (**mean `29.29 t/s`**, **`+1.48 t/s` / `+5.3%`**)
- **Parity (`check_compact_parity.py`, `LLAMA_DSV41_SHEXP_OVERLAP=1`):** **`64/64` exact** (`exact_text=True`, `max_lp_diff=0.081178`, `mean_lp_diff=0.002140`, `pp=2255.5 t/s`, `tg=21.29 t/s`).

---

## Commit 54: Overlap DeepSeek-V4.1 Engram NVMe prefetch and gather per layer during decode (`src/models/deepseek41.cpp`, `src/llama-context.{h,cpp}`, `src/llama-model.h`, `ggml/include/ggml-backend.h`, `ggml/src/ggml-backend.cpp`)

- **Problem:** `llama_dsv41_engram_bg_start()` only ran for multi-ubatch prefill (`n_tokens > 256`), leaving `bg_hit=0` on 100% of decode steps. Every decode step synchronously faulted and gathered both Engram layers (`deepseek41.ple.layers = [1, 14]`) from the 125.9 GiB lazy-mmap NVMe file inside `set_inputs` before Layer 0 started (`1.97 - 5.66 ms/step` cold NVMe stall, `0.38 - 0.69 ms/step` warm page cache, with GPU/PCIe/DDR5 all idle).
- **Changes:**
  - Added pre-split scheduler hook `ggml_backend_sched_set_split_callback()`, `ggml_backend_sched_get_tensor_first_split()`, and `ggml_backend_sched_get_alloc_seq()` in `ggml/include/ggml-backend.h` and `ggml/src/ggml-backend.cpp`.
  - Added persistent decode worker `dsv41_engram_dec_state` in `src/models/deepseek41.cpp` (controlled by `LLAMA_DSV41_ENGRAM_ASYNC`, default `1`): on decode ubatches (`n_tokens <= 32`), `llm_graph_input_dsv41::set_input()` hashes all Engram layers (`~0.008 ms`) and wakes the worker without blocking Layer 0.
  - The worker prefetches and gathers Layer 1 (`e=0`) then Layer 14 (`e=1`), signaling each layer independently. Right before each consuming split (`split 3` for Layer 1 after Layer 0; `split 42` for Layer 14 after Layers 0..13), `llama_context::sched_split_engram()` waits on that layer's ready flag and uploads via `ggml_backend_tensor_set_async()`. Tensor pointers and CUDA graphs remain unchanged.
- **Measurements (RTX 5090, single-turn T1, `dspark_exp_iq2xxs.gguf`, `18,450 MiB`, `--spec-draft-p-min 0.55`, `cs=0.45`, interleaved A/B pairs `OFF=0` vs `ON=1`, `sleep 8`):**
  - `[PROF_DEC engram]` visible main-thread stall: `1.971 - 2.510 ms/step` cold NVMe (`0.380 - 0.688 ms/step` warm OS page cache, `bg_hit=0`) -> **`0.027 - 0.045 ms/step`** (`bg_hit=1`, `wait=0.001 ms` [`w0=0.000 ms`, `w1=0.000-0.001 ms`], `splits=[3,42]`, **-95% to -98% stall**).
  - `req_32k.json` T1 (`1,117` tok, `mean_acc=3.55`, `hit=71.2%`): `OFF` `44.90 / 44.66` (warm mean `44.78 t/s`; cold A1 `43.80 t/s`) vs `ON` **`44.84 / 44.92`** (mean **`44.88 t/s`**, `+0.10 t/s` warm / `+1.08 t/s` vs cold).
  - `req_cobol50k.json` T1 (`825` tok, `mean_acc=4.29`, `hit=70.5%`): `OFF` `50.47 / 50.36` (mean `50.42 t/s`) vs `ON` **`50.84 / 50.87`** (mean **`50.86 t/s`**, **`+0.44 t/s` / `+0.9%`**).
  - `req_50k.json` T1 (`99` tok, `mean_acc=3.81`, `hit=57.8%`): `OFF` `30.37 / 30.52` (mean `30.45 t/s`, `set_inp=0.19-0.57 ms`) vs `ON` **`30.66 / 30.38`** (mean **`30.52 t/s`**, `+0.07 t/s`, `set_inp=0.04-0.05 ms`).
- **Parity (`check_compact_parity.py`, `LLAMA_DSV41_ENGRAM_ASYNC=1`):** **`64/64` exact** (`exact_text=True`, `max_lp_diff=0.081178`, `mean_lp_diff=0.002140`).
























