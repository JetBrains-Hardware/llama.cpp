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

