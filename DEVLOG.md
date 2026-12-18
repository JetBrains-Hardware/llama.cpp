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
