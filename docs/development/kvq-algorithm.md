# Two-Tier KV Cache Offloading (`--kvq`): Algorithm & Implementation Architecture

This document is a detailed technical reference for the two-tier KV cache offloading algorithm (`--kvq`) and companion VRAM optimizations implemented on the `erokhins/inkling` branch of `JetBrains-Hardware/llama.cpp`. It enables running **500K-token `Q8_0` context** for 26B–27B models (such as **Inkling-2-Mini** in `UD-Q3_K_XL` + DSpark-333M drafter) inside **16 GiB of discrete GPU VRAM** (`~15.5 GiB` active at 500K context) paired with system RAM, while preserving `Q8_0`-level attention quality and matching or exceeding in-VRAM decode throughput at long context.

---

## 1. Motivation and Memory Budget

For a hybrid full/local-attention architecture like Inkling-2-Mini (`UD-Q3_K_XL` weights ≈ `12.70 GiB`, `DSpark-333M` drafter ≈ `0.32 GiB`), fitting 500K tokens inside a 16 GiB discrete GPU leaves less than **~2.5 GiB** of VRAM for the entire KV cache, prefill scratch, decode buffers, and CUDA runtime overhead.

A conventional full-precision or `Q8_0` KV cache cannot fit:

| Component at 500K context | Stock `llama.cpp` (`Q8_0` KV) | `--kvq` Two-Tier Architecture |
|---|---|---|
| Full-attention KV cache in VRAM | `~8.5 GiB` (`17 KiB/tok` target + `4 KiB/tok` draft) | **`~2.0 GiB` compressed K2V1** (`~3.1 KiB/tok` total VRAM growth) |
| Prefill attention mask compute buffer (`-ub 2048`) | `~8.0 GiB` (`+16 KiB/tok` `kq_mask`) | **`0 MiB`** (position-derived `posmask`) |
| Vision projector compute buffer (`mmproj`) | `~3.1 GiB` permanently resident | **`0 MiB`** during text decode (`--mmproj-vram-swap`) |
| Exact `Q8_0` KV store | in VRAM (OOM) | **`~8.5 GiB` in pinned host RAM** (+`~2 GiB` peak during prefill) |
| **Total active VRAM at 500K** | **`~35.6 GiB` (OOM on 16 & 24 GB)** | **`15.5 GiB` (fits 16 GB GPU)** |

The core design solves both halves of the problem differently because **prefill** and **decode** have opposite arithmetic intensities:

1. **Prefill (compute-bound, `~350 ms` per 2,048-token ubatch):** Stream exact `Q8_0` KV **one full-attention layer at a time** from pinned host RAM over PCIe while the GPU processes the preceding layers, freeing each layer's VRAM immediately after attention.
2. **Decode (latency-bound, `~200–300 µs` per layer):** Keep a **4× smaller metric-weighted K2V1 compressed KV cache** in VRAM for all 500K tokens, use **Layer `N-2` lookahead** to predict the top `1,024` tokens two layers ahead of each full-attention layer, deduplicate against a **4,096-slot resident `Q8_0` LRU cache**, asynchronously fetch **only the missing `Q8_0` rows (`~300 KiB`/layer)** from pinned host RAM in parallel with GPU compute, and evaluate **hybrid two-tier attention** (exact `Q8_0` on hot resident + tail tokens, compressed K2V1 in the code domain on the low-weight tail).

---

## 2. Two-Tier Memory Layout and Boundaries

For every sequence (`seq_state` in `src/llama-kvq-store.h`), full-attention KV positions `[0, n_pos)` are partitioned into two contiguous regions separated by `n_coarse` (and host spill boundary `n_host`):

```text
[ 0 .................... n_coarse ) [ n_coarse .......... n_pos )
|<-------- Coarse Region --------->|<------ Recent Tail ------->|
  • Host RAM: exact Q8_0 rows         • Host ring (pinned RAM)
  • VRAM:     packed K2V1 codes       • VRAM: rotating tail buffers (N_TBUF)
              + per-chunk tables      • Evaluated at exact Q8_0 precision
              + 4,096-slot Q8_0 LRU
              + 4 pinned attention sinks
```

- **Chunk granularity (`n_chunk_rows = 8192`):** The coarse region is divided into fixed 8,192-row chunks managed by a shared page pool (`llama_kvq_pool`, `src/llama-kvq-pool.{h,cpp}`). Each logical chunk maps through a per-sequence page table `pt[chunk] -> physical_page`, enabling zero-copy prefix sharing (`seq_cp`) and on-demand host RAM allocation/reclamation.
- **Resident exact `Q8_0` slots (`rkv`, `ridx`):** Per `(layer, kv_head)`, VRAM holds `cap_tot = n_sink + resident_cap + 1` exact `Q8_0` rows:
  - `[0, n_sink)`: First `n_sink = 4` tokens ("attention sinks") permanently pinned in VRAM and masked out of prefetch scoring.
  - `[n_sink, n_sink + resident_cap)`: `resident_cap = 4096` LRU-evictable exact `Q8_0` slots.
  - `cap_tot - 1`: One trash slot absorbing unused scatter writes in branchless `set_rows` updates.
- **Shared ~0.6 GiB device workspace (`llama_kvq_store`):** Prefill scratch, GPU chunk fitting (`llama_kvq_fitter::shared_min`), and decode resident/staging buffers never execute simultaneously; they alias the same device memory pool. With `--kvq-prefill-free-codes`, the packed device code buffers (`kc`, `vc`) are also temporarily released during large prefills to give compute graphs maximum headroom, then re-uploaded from their pinned host mirror in `~10 ms` before decode starts.

---

## 3. Metric-Weighted K2V1 Transform Codec

Implemented in `src/llama-kvq-codec.{h,cpp}`, `src/llama-kvq-fit.{h,cpp}`, and `ggml/src/ggml-cuda/kvq-fit.cu`.

### 3.1 Objective: Minimizing Attention-Weighted Error

Naive uniform 2-bit/1-bit quantization of raw K/V coordinates suffers severe accuracy loss because head dimensions have strongly anisotropic variance and unequal impact on attention logits and output projections. Instead, for every `(layer, kv_head)` and every 8,192-row chunk, `--kvq` fits a per-chunk affine decorrelating transform that minimizes the **metric-weighted reconstruction error**:

$$\min_{\hat{x}} \; \mathbb{E}\big[(x - \hat{x})^\top M (x - \hat{x})\big]$$

where the positive semi-definite weighting matrix $M \in \mathbb{R}^{D \times D}$ is chosen differently for Keys and Values:

- **Keys ($K$):** $M_K = \sum_{t \in \text{chunk}} q_t q_t^\top$ — the empirical query Gram matrix accumulated on-device (`qstat`) during chunk prefill. Minimizing $(k - \hat{k})^\top M_K (k - \hat{k})$ directly minimizes the expected squared attention-logit error $\mathbb{E}[(q^\top (k - \hat{k}))^2]$.
- **Values ($V$):** $M_V = W_o^\top \, \operatorname{diag}\!\big(\bar{g}^2\big) \, W_o$ — the output projection (`o_proj`) Gram matrix weighted by the chunk's mean squared attention gate $\bar{g} = \mathbb{E}[\sigma(\text{gate})]$ (`gstat`). Minimizing $(v - \hat{v})^\top M_V (v - \hat{v})$ directly minimizes distortion in the post-`o_proj` residual stream.

### 3.2 Whitening, Reverse Water-Filling, and Bit Allocation

Given chunk moments $(\mu, \Sigma)$ and metric $M$ (`llama_kvq_fit_cov` / GPU `ggml_kvq_fit`):

1. **Cholesky + Symmetric Eigendecomposition (`llama_kvq_eigh`):** Factor $M = L L^\top$ (with ridge regularization for numerical stability) and diagonalize $L^\top \Sigma L = U \Lambda U^\top$. The resulting forward and inverse transforms
   $$F = L U, \qquad F^{-1} = U^\top L^{-1}$$
   map centered rows $y = (x - \mu) F$ into uncorrelated components that are **isotropic in metric $M$**, so Euclidean quantization error in $y$-space equals $M$-weighted error in $x$-space.
2. **Reverse Water-Filling (`llama_kvq_alloc_bits`):** Allocate an integer bitwidth $b_c \in [0, 8]$ to each transformed coordinate $c \in \{0, \dots, D-1\}$ proportional to $\log_2(\sigma_c^2)$ subject to $\sum_c b_c = \operatorname{round}(\bar{b} \cdot D)$, with default averages **$\bar{b}_K = 2$ bits/dim** and **$\bar{b}_V = 1$ bit/dim** (**K2V1**). Low-variance coordinates automatically receive `0` bits (represented by their chunk mean $\mu$), while high-energy attention directions receive `3–5` bits.
3. **Uniform Mid-Rise Quantizer (`llama_kvq_fit_bits`):** Each active component $c$ ($b_c > 0$) is quantized with a Gaussian-optimal uniform mid-rise step `step[c]` scaled by $\sigma_c$, and bit-packed into dense 32-bit word arrays `kc` (`[nwk, C, G, n_pages]`) and `vc` (`[nwv (+1), C, G, n_pages]`).
4. **Per-Token V-Gain Split & RMSNorm-V Optimization (`GGML_KVQ_NO_VGAIN`):**
   - For general models, $V$ rows are separated into a scalar per-token norm ("gain") stored in an extra word per row plus a normalized shape vector quantized at 1 bit/dim.
   - For models with RMSNorm-normalized Values (such as Inkling-2-Mini), `GGML_KVQ_NO_VGAIN` drops the per-row V-gain word entirely, removing an extra 4 bytes/row of VRAM and memory traffic with zero quality loss.

### 3.3 Asynchronous On-Device Chunk Fitting (`llama_kvq_fitter`)

Whenever a ubatch completes an 8,192-row chunk boundary, `llama_kvq_fitter::poll()` schedules GPU fitting jobs on the main stream between ubatches inside the shared workspace (`fit_alloc`), processing full-attention layers in groups of `n_grp`. Because every chunk's transform table is purely a function of its own `Q8_0` rows and query/gate statistics, chunks are fitted independently from scratch, making rollback, truncation, and prefix sharing exact and deterministic.

---

## 4. Prefill: Layer-by-Layer Streaming from Pinned RAM

During large ubatches (`-ub 2048`), full-attention Flash Attention requires exact `Q8_0` rows `[0, p0 + n_ubatch)` for **only one layer at a time**. At 3,000–5,000 tok/s prefill, a single 2,048-token forward pass takes `~350–650 ms` across all layers, giving ample PCIe bandwidth to hide per-layer host-to-device streaming:

1. **`KIND_SCR_UP` (async copy stream):** Immediately after the previous full-attention layer finishes (or at graph start), a copy callback waits on the main stream event and uploads exact `Q8_0` rows `[0, p0)` of the *next* full-attention layer from pinned host RAM into the single shared VRAM scratch buffer (one copy per KV head).
2. **`KIND_SCR_JOIN` (main stream):** Before Flash Attention runs on layer `il`, the main stream waits on the copy-stream upload event — typically `0 ms` stall because the upload overlapped with the intervening layers.
3. **Exact `Q8_0` Flash Attention + `posmask`:** The graph writes new ubatch K/V rows directly into positions `[p0, p0 + n_ubatch)` of the scratch buffer and runs exact `Q8_0` Flash Attention using a **position-derived causal mask (`posmask`)** instead of materializing an $O(n_{\text{ubatch}} \times n_{\text{ctx}})$ `kq_mask` tensor (saving `16 KiB/tok` = `6.7 GiB` at 384K).
4. **`KIND_SCR_RB` (async readback):** Newly produced `Q8_0` K/V rows are copied back into the pinned host store, and the VRAM scratch buffer is immediately reused by the next full-attention layer.

---

## 5. Decode: Layer `N-2` Lookahead Prefetch & Resident LRU Cache

During decode (and speculative verification ubatches of `1..8` tokens), per-layer compute is only `~200–300 µs`, so streaming gigabytes of KV cache per layer is impossible. Instead, `--kvq` exploits **attention sparsity** and **cross-layer residual similarity**.

### 5.1 Why `Layer N-2` Lookahead Works

In residual-stream transformers, hidden states evolve gradually across adjacent layers: $h_{N-2} \approx h_N$. Consequently, projecting a "lookahead query" $q^{\text{early}}_N = W_{q,N} \cdot \operatorname{norm}(h_{N-2})$ at the input of layer $N - \text{lead}$ (default `lead = 2`) and scoring it against the VRAM-resident K2V1 codes of layer $N$ yields approximate attention weights whose **top `1,024` tokens** cover nearly all of layer $N$'s true top-64 high-attention tokens.

### 5.2 Striped Top-K Scoring (`GGML_KVQ_SCORE_TOPK`)

To avoid allocating a full `[G, n_coarse, N]` float score buffer in VRAM at 500K context, scoring runs in striped tiles (`GGML_KVQ_SCORE_TOPK`):
- Each threadblock computes normalized coarse attention weights across a stripe of rows in log₂-domain (`kvq_score`), summing across GQA query heads sharing each KV head (`n_rep`), masking pinned sinks `[0, n_sink)`.
- A fused GPU top-K pass extracts only the top `prefetch_n = 1,024` indices per `(kv_head, token)` and writes the compact index list to staging.

### 5.3 Event-Synchronized Async Prefetch & LRU Deduplication

`llama_kvq_store` coordinates GPU compute, PCIe transfers, and CPU row gathering via three streams/threads without blocking the main GPU stream (`ggml_backend_sched_set_copy_callback_early`):

```text
Main GPU Stream:   [Layer N-2: Early Score] --ev_sel--> [Layer N-2 Compute] -> [Layer N-1 Compute] --wait(ev_up)--> [Layer N Two-Tier Attn]
                                                 |                                                                        ^
Copy Stream:                                     +-> [D2H top-1024 indices] --ev_read--> (CPU Worker) -> [H2D ~300 KiB misses] --ev_up-+
```

1. **`KIND_PREFETCH` callback (at `Layer N-2`):** Records `ev_sel`, reads back the top-1,024 index list on the dedicated copy stream, and signals the background CPU worker thread via `ev_read`.
2. **CPU Worker Deduplication & LRU Slot Planning:**
   - Unions the top-1,024 indices across all tokens in a packed speculative verification ubatch (`K + 1` tokens; if union exceeds `resident_cap`, truncates by max score).
   - Checks each requested row against the layer's resident slot table. Because adjacent decode steps repeatedly attend to the same hot context (system prompt, active files, recent tool output), **most requested rows are already resident in the 4,096-slot VRAM LRU cache** and require zero PCIe transfer.
   - Evicts only the oldest non-requested LRU slots, gathers **only the missing `Q8_0` rows** from pinned host RAM into the contiguous staging buffer `stage`, and updates the host resident mirror + slot mapping `(slots, ridx)`.
3. **`KIND_JOIN` callback (before `Layer N`):** Waits for the CPU worker to finish gathering misses, uploads `(stage, slots, ridx)` on the copy stream (~`300 KiB`/layer regardless of whether context is 32K or 500K), and records `ev_up`.
4. **Branchless Scatter (`set_rows`) & Rotating Buffers:** The main stream waits on `ev_up`, scatters the newly uploaded `Q8_0` rows from `stage` into `rkv` using `slots` (unused lanes write harmlessly to `trash_row`), and immediately launches Layer `N` attention. When `layer_bufs` rotating buffers are enabled, base mirror uploads overlap similarly on a separate `ev_base` stream.

---

## 6. Fused Two-Tier CUDA Attention Kernel (`ggml/src/ggml-cuda/kvq-attn.cu`)

At full-attention layer `il`, attention must combine three disjoint token sets **without double-counting** and **without decompressing K2V1 rows into full `D`-dimensional vectors per token**:
1. **Coarse non-resident rows:** $i \in [0, n_{\text{coarse}}) \setminus \mathcal{R}$ (scored & summed in compressed K2V1 code space).
2. **Resident exact rows:** $i \in \mathcal{R}$ (`4` pinned sinks + `4,096` LRU `Q8_0` slots in `rkv`, indexed by `ridx`).
3. **Unfitted recent tail rows:** $i \in [n_{\text{coarse}}, n_{\text{pos}})$ (exact `Q8_0` in rotating tail buffers).

### 6.1 Computing Directly in the Code Domain

Rather than applying the inverse transform $F^{-1}$ to every compressed key and value row (which would cost $O(n_{\text{coarse}} D^2)$), `kvq-attn.cu` pushes $F^{-1}$ onto the query and the per-chunk accumulator (costing only $O(n_{\text{chunk}} D^2)$ — **8,192× cheaper!**):

1. **`kvq_prep` (once per `(chunk, kv_head)`):**
   - Pre-transforms each query into the chunk's code basis: $q_t = (F_K^{-\top} q) \odot \text{step}_K$, computes the mean offset scalar $q \cdot \mu_K$, and records `max |qt|` per 32-dim slice for `f16` power-of-2 dynamic scaling.
   - Builds the bit-unpacking lookup tables (`kpair`, `vfld`) and sets bits in `resmap` for every coarse row currently present in `ridx`.
2. **`kvq_coarse` (Tensor Core MMA in code domain):**
   - Tiles coarse rows in blocks of `KVQ_T = 64` rows with double-buffered `cp.async` staging (`KVQ_NBUF = 2`), unpacking 2-bit $K$ and 1-bit $V$ codes on the fly.
   - Computes exact code-space logits $s_i = (c_{K,i}^\top q_t + q \cdot \mu_K) \cdot \text{scale} \cdot \log_2(e)$ via `f16` Tensor Core MMA.
   - **Disjoint masking:** For every row $i$ with bit `resmap[i] == 1`, forces $s_i = -\infty$ so resident tokens contribute **zero** weight to the coarse branch and are evaluated exclusively at exact `Q8_0` precision in `kvq_precise`.
   - Performs online `exp2` softmax and accumulates $V$ directly in code space via MMA ($O_{\text{code}} = \sum p_i c_{V,i}$), outputting per-block partials $(m, z, O_{\text{code}}^\top)$.
3. **`kvq_precise` (exact `Q8_0` on resident + tail):**
   - Evaluates standard exact `Q8_0` dot products and value accumulations over the resident slots (`KVQ_RROWS = 256` rows/block) and recent tail rows (`KVQ_PROWS = 64` rows/block), producing exact dim-domain partials $(m, z, O)$.
4. **`kvq_merge` & `kvq_combine` (once per `(chunk, kv_head)`):**
   - Merges block partials within each 8,192-row chunk, scales by `step_V`, and applies the inverse value transform **once per chunk**:
     $$O_{\text{chunk}} = (O_{\text{code}} \odot \text{step}_V) F_V^{-1} + z_{\text{chunk}} \cdot \mu_V$$
5. **`kvq_final` (once per `(query, kv_head)`):**
   - Performs numerically stable log-sum-exp online-softmax reduction across all coarse chunks, all resident exact partials, and all tail exact partials to write the final attention output `dst_attn` and `dst_lse`.

Because a single query attends to 500K tokens by reading **2-bit/1-bit compressed codes** (~4× less GPU HBM traffic than `Q8_0` and ~8× less than `BF16`) plus only `4,096` resident `Q8_0` rows, `--kvq` is not only smaller in VRAM — it also **cuts decode HBM bandwidth**, delivering `+12–36%` faster long-context decode even on 96 GB–128 GB GPUs where full KV caches fit in memory.

---

## 7. Companion Optimizations on `erokhins/inkling`

To hit `15.5 GiB` at 500K context and maintain high speculative decoding throughput on consumer GPUs (including Windows WDDM and unified-memory Blackwell Spark systems), the branch pairs `--kvq` with five companion optimizations:

| Optimization | Mechanism | Primary Files |
|---|---|---|
| **Position-derived FA mask (`posmask`)** | Derives causal/windowed attention bounds from token positions inside Flash Attention instead of materializing an F16 `kq_mask` tensor (`−16 KiB/tok`, `−6.7 GiB` at 384K). | `ggml/src/ggml-cuda/fattn-*.cuh`, `src/llama-graph.cpp` |
| **Multimodal VRAM swap (`--mmproj-vram-swap`)** | Releases the `~3.1 GiB` vision encoder compute buffer between multimodal calls so text decode runs inside 16 GiB. | `tools/server/server-context.cpp` |
| **Lazy grammar + `--backend-sampling` (PR #13)** | Keeps token sampling on-device (avoiding `~1 MB` logit D2H copies and CUDA graph recaptures) until a tool-call grammar actually triggers. | `common/sampling.cpp`, `tools/server/server-context.cpp` |
| **`fast_async_host_input` (PR #14)** | Eliminates per-input `cudaStreamSynchronize` stalls on Windows WDDM / WSL2 (`−9.2 ms/step`). | `ggml/src/ggml-cuda/ggml-cuda.cu` |
| **`mmq-few` odd-`K` + `NVFP4` MMA (PR #15, #16)** | Adds `single_unit`, `half_tail` (`128`), `src1` `q8_1` cache reuse, and Tensor Core `m16n8k16` MMA for `NVFP4` MoE experts (`ne00 = 1152 / 2304`) during speculative verification (`K = 4..7`). | `ggml/src/ggml-cuda/mmq-few.cu`, `ggml/src/ggml-cuda/quantize.cu` |

---

## 8. Source Code Map

| File | Responsibility |
|---|---|
| `src/llama-kvq-codec.{h,cpp}` | Metric-weighted covariance fit (`llama_kvq_fit_cov`), Cholesky/eigen whitening (`llama_kvq_eigh`), reverse water-filling bit allocation (`llama_kvq_alloc_bits`), uniform mid-rise step fitting (`llama_kvq_fit_bits`). |
| `src/llama-kvq-fit.{h,cpp}`, `ggml/src/ggml-cuda/kvq-fit.{cuh,cu}` | On-device chunk statistics, GPU fitting graph (`ggml_kvq_fit`), async job scheduler (`llama_kvq_fitter`), rollback/settle handling. |
| `src/llama-kvq-pool.{h,cpp}` | Chunk page allocator, on-demand pinned host RAM allocation and reclamation, multi-sequence prefix page sharing. |
| `src/llama-kvq-store.{h,cpp}` | Per-sequence two-tier state, rotating device buffers, shared scratch/fitter/LRU memory pool, early copy callbacks (`KIND_PREFETCH`, `KIND_JOIN`, `KIND_SCR_UP/JOIN/RB`), CPU LRU deduplication & gather worker. |
| `src/llama-kvq-pack.{h,cpp}` | Packed multi-sequence batching and token-union request merging. |
| `src/llama-memory-hybrid-kvq.{h,cpp}` | Integration with `llama_memory_i` for hybrid full-attention + local/recurrent models (including recurrent state rollback by replay). |
| `ggml/src/ggml-cuda/kvq-attn.{cuh,cu}` | Fused two-tier CUDA kernels: `kvq_prep`, `kvq_coarse` (MMA in code domain), `kvq_precise` (`Q8_0` resident + tail), `kvq_merge`, `kvq_combine`, `kvq_final`, and striped `kvq_score` (`GGML_KVQ_SCORE_TOPK`). |
| `tests/test-kvq-attn.cpp`, `tests/kvq-ref.h` | CPU reference codec/attention and CUDA kernel correctness tests. |

---

## 9. Key Runtime Flags

- `--kvq`: Enable two-tier K2V1 VRAM + `Q8_0` RAM KV cache (automatically sets `-ctk q8_0 -ctv q8_0`).
- `--kvq-resident-cap 4096`: Number of evictable exact `Q8_0` LRU slots per `(layer, kv_head)` in VRAM (default `4096`, plus `4` pinned attention sinks).
- `--kvq-prefill-free-codes`: Temporarily release VRAM K2V1 code buffers during large prefills to maximize compute headroom, then re-upload from pinned RAM (`~10 ms`).
- `--mmproj-vram-swap`: Release multimodal projector VRAM buffers during text-only decoding.
- `--backend-sampling`: Keep sampling on GPU (pairs with lazy tool-call grammar for zero-recapture CUDA graphs).
