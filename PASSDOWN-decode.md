# DeepSeek-V4.1-Flash-1214 Decode Optimization Passdown

## Current State & Git Info
- **Worktree:** `C:/Users/erokh/junie-local-project/engine-experiments/wt-dsv41-unsloth`
- **Branch:** `erokhins/unsloth-b13171-dsv41`
- **Latest Commits:**
  - `640ab7663` - `cpu : add AVX-512 i-quant dot products and multi-token IQ2_S/IQ2_XS kernels` (Commit 28)
  - `135bd38b7` - `dsv41 : zero-copy broadcast raw_k view and uint4 vectorized CUDA concat` (Commit 27)
  - `d5697b5ec` - `dsv41 : two-pass host-routed MoE with full gate+up+down async DMA overlap` (Commit 26)
  - `65e444416` - `cuda : add WDDM cudaMemcpyBatchAsync with device-alias lookup and pinned MoE staging` (Commit 25)
  - `d00ac96d9` - `docs : update PASSDOWN-decode.md with decode profile, wins, and PCIe/Strata plan` (Commit 24)
- **Repo Rule (`AGENTS.md`):** Every change must be an atomic commit with its own corresponding entry in `DEVLOG.md` (problem, changes, measurements, parity). Use ASCII only and `Assisted-by:` trailer.
- **Hardware:** Windows 11 RTX 5090 (32,606 MiB VRAM, `sm_120`, 1,792 GB/s HBM3e, `asyncEngineCount=1`, uncached DDR5-backed WDDM H2D peak `41.0 GB/s` = `38.2 GiB/s`) + Ryzen 9 9950X3D (16C/32T Zen 5 AVX-512, `67-70 GB/s` 2-channel DDR5 shared between CPU and PCIe DMA) + 192 GiB DDR5.
- **Target Model:** `models/deepseek-v4.1-flash-1214/UD-IQ2_XXS/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf` (40 layers, `n_embd=5120`, `n_expert=384`, `n_expert_used=6`, 149.6 GiB routed experts 100% pinned in RAM via `LLAMA_MOE_CACHE_PIN_FRAC=0.82` = `9.74 MiB/expert`: 15L `iq2_s`, 15L `iq3_xxs`, 6L `iq2_xs`, 3L `iq2_xxs`, 1L `q2_K`; 7.36 GiB dense on GPU; 125.9 GiB Engram lazy-mmap on NVMe).
- **Drafter:** `engine-experiments/tmp/dspark_exp_q2k.gguf` (`4,902 MiB`, Q2_K experts + Q8_0 dense/Markov/attn; `650 MiB` VRAM with `-cmoed`, `~8.9 ms/step` draft, `n_draft=3` default).
- **Build Command:** `cmd //c "engine-experiments\tmp\build_target.bat engine-experiments\wt-dsv41-unsloth llama-server"` (MSVC 19.44, CUDA 13.4, Ninja, `/arch:AVX512`).

## Benchmark, Profiling & Parity Commands (run from `C:/Users/erokh/junie-local-project`)
- **50k Decode Benchmark:** `bash engine-experiments/tmp/run_decode_exp.sh <tag> <moe_mib> [extra args...]`
  - Standard winning flags: `bash engine-experiments/tmp/run_decode_exp.sh <tag> 21500 -md engine-experiments/tmp/dspark_exp_q2k.gguf -cmoed --moe-cache-cpu-share 0.45`
  - Add `LLAMA_DSV41_PROF_DECODE=1` for undistorted 50-step wall-clock breakdown (`sched`, `moe_copy`, `engram`, `cuda_graph`).
  - Add `GGML_CUDA_PROF_OPS=2 GGML_CUDA_PROF_OPS_SPLITS=81 GGML_CUDA_PROF_OPS_EVERY=4050` for CUDA-event per-op GPU timing (disables CUDA graphs).
- **Parity Check (must match 64/64 tokens):** `bash engine-experiments/tmp/run_measure.sh 65536 17500 0 python engine-experiments/tmp/check_compact_parity.py cmp engine-experiments/tmp/par_out.json engine-experiments/tmp/par_ref.json`
- **PCIe H2D Microbenchmark:** `engine-experiments/tmp/bench_pcie_h2d.cu` (`cmd //c "engine-experiments\tmp\run_bench_pcie.bat"`).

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

## Next Session Focus: Why Does `dspark` Speculative Drafting Give So Little Net Speedup?
Observed numbers right now on `req_50k.json`:
- **No drafter (1-token decode, `tg=64` @ 41.6k ctx):** `21.55 t/s` (`46.4 ms/tok`, `17.5 GiB` cache; likely `~23-24 t/s` / `~42 ms/tok` with `22.2 GiB` cache when `dspark`'s `650 MiB` VRAM is given back to the MoE cache!).
- **With `dspark_exp_q2k` (`-cmoed`, `21.5 GiB` cache):** `37.47-39.05 t/s` (`25.6-26.6 ms/tok`), `mean_acc_len = 3.02-3.54`, `acc rate/pos = (0.893, 0.717, 0.590)`.
- **Net speedup from `dspark` is only `~1.6-1.7x` despite `3.02-3.54` mean accepted tokens per step!**

Concrete hypotheses to investigate & quantify next session:
1. **Verify-step miss blowup (`n_tokens = 1` vs `4/5`):** With `n_expert=384, n_expert_used=6`, how many distinct missing experts per layer are activated for `n_tokens = 1` vs `2, 3, 4, 5, 6, 8`? At `n_tokens=4` (`n_draft=3`), `~185-200` missing experts/step (`~1,821 MiB` DDR5) take `36.2 ms` of `cpu_run`, whereas at `n_tokens=1`, far fewer distinct experts miss per step (smaller union of top-6 across tokens)!
2. **Draft length (`--draft-max` / `--draft-min` / `--draft-p-min`):** Currently `dspark` only drafts `3` tokens (`#gen tokens = 490 / 164 = 3.0`), yet pos 2 still has `59-76%` acceptance! Check `--draft-max 4, 5, 6, 8` and `p_min` tuning (and whether `dspark` supports >3 draft tokens or is hardcoded/capped).
3. **Draft overhead (`8.9 ms/step`) + VRAM tax (`650 MiB` = ~67 MoE cache slots) + acceptance quality:**
   - Profile `dspark` itself (`common_specu` + `dspark_exp_q2k` vs `dspark_q8` vs GPU-resident draft vs `--draft-max`).
   - Compare exact no-drafter baseline (`req_50k.json` T1+T2 with `22,200 MiB` MoE cache, no `-md`) against `dspark` to measure the **exact** net speedup ratio and break down where every millisecond of the `3.1x -> 1.6x` efficiency loss goes (`verify_ms(k) / verify_ms(1)`, `draft_ms(k)`, `hit_rate(k)`, `vram_tax`).
4. **Alternative / complementary drafters or optimizations:** Check prompt lookup / suffix / n-gram drafting, `dspark` draft-time optimization (e.g., overlapping draft with target or reducing `8.9 ms/step`), and optimal `n_draft` + `cpu_share` jointly.
