# llama.cpp fork: Inkling-2-Mini with 500k context on a 16 GiB GPU

This is the fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) that contains a preview of JetBrains implementation of
the **two-tier KV-cache** -- our invention that enables 500K context for Inkling 2 Mini on 16 GB cards without sacrificing any quality or performance
This fork empowers Junie Local support for Inkling 2 Mini.
For a general overview of how all of that was achieved, please read our [blog post](https://blog.jetbrains.com/junie/2026/12/inkling-2-mini-junie-local/)


## Running with 500k context

Full `llama-server` command for `-c 500000` (with vision):

```sh
LLAMA_DSPARK_KV_CAP=8192 llama-server.exe \
  -m Inkling-2-Mini-UD-Q3_K_XL.gguf \
  -md Inkling-2-Mini-DSpark-333M.gguf \
  --spec-type draft-dspark --spec-draft-n-max 4 --spec-draft-n-ubatch 512 \
  -ngl 99 -ngld 99 -fa on -c 500000 -b 2048 -ub 2048 -np 1 \
  --kvq --kvq-prefill-free-codes --kvq-resident-cap 4096 \
  -mm mmproj-F16.gguf --mmproj-vram-swap --image-max-tokens 5184 \
  -lm none --cache-ram 2048 \
  --port 8765 --jinja
```

## Running with 150k context on a 12 GiB NVIDIA GPU

With the Q3_K_XL model, move the MoE expert weights in blocks 0-5 and 20-23 to system RAM. The repeated blocks 6-17 stay on the GPU. A 512-token microbatch keeps prefill and image processing within the measured budget while KVQ and the DSpark drafter remain enabled.

From PowerShell, run the CUDA build with the three GGUF files listed below in the current directory. The 160,000-token server window allows 150,000 tokens of conversation plus 10,000 tokens of headroom. For a 50,000-token conversation, change `-c 160000` to `-c 60000`.

```powershell
$env:LLAMA_DSPARK_KV_CAP = '8192'
.\llama-server.exe --fit off -m Inkling-2-Mini-UD-Q3_K_XL.gguf `
  --host 127.0.0.1 --port 8765 -c 160000 -np 1 -ngl all -fa on --jinja `
  -ctk q8_0 -ctv q8_0 -b 2048 -ub 512 --load-mode none --cache-ram 2048 --reasoning off `
  --override-tensor 'blk\.([0-5]|2[0-3])\.ffn_.*_exps=CPU' `
  -md Inkling-2-Mini-DSpark-333M.gguf --spec-type draft-dspark --spec-draft-n-max 4 `
  --spec-draft-ngl all --spec-draft-n-ubatch 512 --spec-draft-type-k f16 --spec-draft-type-v f16 `
  --kvq --kvq-prefill-free-codes --kvq-resident-cap 4096 `
  --mmproj mmproj-F16.gguf --mmproj-vram-swap --image-max-tokens 5184
```

We tested on a 24 GiB RTX 3090 under Windows with driver 591.86, a Ryzen 9 9950X and 64 GiB of system RAM. A separate CUDA allocation held 12,288 MiB throughout each run to simulate the smaller card. The long runs also held an extra 512 MiB for background load. The peak below subtracts only the first 12,288 MiB from total board usage, so it includes the desktop and the extra load. Free VRAM was sampled independently with `nvidia-smi` every 250 ms.

| Prompt tokens | Peak on a 12 GiB budget | Minimum free VRAM |
|---|---:|---:|
| 50,050 | 10,673 MiB | 1,362 MiB |
| 150,051 then 150,000 in the same process, both uncached | 11,175 MiB | 860 MiB |
| 158,051 | 11,259 MiB | 776 MiB |

At 158,051 input tokens the model retrieved the expected text and KVQ compressed 157,027 rows into 20 chunks. The same run also passed a code question, a tool call and a 1200 x 1200 image check. Validation on a physical 12 GiB RTX 4070 Ti is pending.

## Model files

| Role | File | Size |
|---|---|---:|
| Target (`-m`) | [unsloth/Inkling-2-Mini-GGUF: `Inkling-2-Mini-UD-Q3_K_XL.gguf`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/blob/main/Inkling-2-Mini-UD-Q3_K_XL.gguf) | 13,631,779,296 B |
| DSpark drafter (`-md`) | [Ninnix96/Inkling-2-Mini-DSpark-GGUF: `Inkling-2-Mini-DSpark-333M.gguf`](https://huggingface.co/Ninnix96/Inkling-2-Mini-DSpark-GGUF/blob/main/Inkling-2-Mini-DSpark-333M.gguf) | 333,053,536 B |
| Vision projector (`-mm`, optional) | [unsloth/Inkling-2-Mini-GGUF: `mmproj-F16.gguf`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/blob/main/mmproj-F16.gguf) | 639,348,160 B |

For text only, drop the `-mm mmproj-F16.gguf --mmproj-vram-swap --image-max-tokens 5184` line. Host RAM needed at 500k is about 13 GiB, so use a machine with 32 GB RAM.

## CLI arguments

Fork-specific flags used in the recommended 500k command above. All other flags in the command are from mainstream llama.cpp.

| Flag | Value | What it does |
|---|---|---|
| `LLAMA_DSPARK_KV_CAP` (env) | `8192` | Caps the DSpark drafter global-layer KV to a sliding window. Required at 500k: without it the drafter KV grows at ~4.0 KiB/tok and the card does not fit. |
| `--kvq` | n/a | Two-tier KV cache (qwen35, inkling2). Small batches attend through packed K/V codes and a resident set of q8_0 rows from pinned host memory. K and V tables are fitted per 8k chunk in the background. Forces 1 slot, q8_0 K/V, flash attention, no context shift, no cache reuse. Slot save/restore and the RAM prompt cache work. Default: off. |
| `--kvq-prefill-free-codes` | n/a | Frees the device copy of the codes and tables while a prompt is processed. The pinned host copy holds them. Needed to fit 250k into 15.5 GiB. Refused with more than one sequence. |
| `--kvq-resident-cap` | `4096` | Resident q8_0 rows per (attention layer, kv head). Default 0 = 8 x `--kvq-prefetch-n` (the whole request of a verify batch of 8). A larger union is cut by the max score. |
| `--mmproj-vram-swap` | n/a | No resident projector weights. They are read from the file into a transient GPU buffer at each image encode. |

Other fork flags that you may want to tune (all have defaults that work with the command above):

- `--kvq-prefetch-n` (default: 1024) - rows per (kv head, position) prefetched to the resident set.
- `--phase-buffers` / `--no-phase-buffers` - compute buffers per phase. A single-sequence GPU context frees the prompt compute buffers while it generates. Default: on with `--kvq` and for the DFlash drafter, off otherwise.

## Algorithm

If you want to learn about the algorithm in detail, please read [the doc](docs/development/kvq-algorithm.md).

## F.A.Q

### Why is there no PR for `llama.cpp`?

We haven't opened one yet because we prioritized getting a working version first and paid little to no attention to code quality.
In its current state, the code is not ready to be merged upstream

### Are we open to contributions?

If you want to help, the most useful contribution would be to bring this optimization upstream into llama.cpp
rather than continue developing the fork.
We welcome any help, including someone doing exactly that for us :)
We spent around two full weeks bringing this optimization to a working state.

### Can the community use the code and ideas from this branch?

Yes, absolutely. The code uses the same license as the main `llama.cpp` repository: the MIT License.
And we believe that ideas should be used freely without limitations.
We only ask that you don't present these ideas as your own and that you give us credit :)

### Which platforms and GPUs are supported?

Right now, we support only NVIDIA GPUs; we haven't tested any other GPUs or platforms. \
This is not a fundamental limitation; there is nothing CUDA-specific about the ideas or requirements behind this optimization.
Support for other platforms simply hasn't been implemented yet.

### Is the 500K figure just marketing?

Only a little. We stopped optimizing once we achieved a 500K context window (or 530K to be precise) on an RTX 5070 Ti.
But some parts are still not optimized, so it may be possible to gain another 100K–200K tokens of context.

## Authors

- Author of the general idea: [Stanislav Erokhin](https://x.com/erokhins) @ JetBrains
- Materialize the idea into reality: [Stanislav Erokhin](https://x.com/erokhins) and [Vladimir Sotnikov](https://x.com/Vvsotnikov) @ JetBrains

## Acknowledgments

- The original [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) model by [Thinking Machines](https://huggingface.co/thinkingmachines)
- The [Unsloth](https://huggingface.co/unsloth) [UD-Q3_K_XL quantization](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) (also the source of the vision projector)
- The [Ninnix96](https://huggingface.co/Ninnix96) [DSpark drafter quantization](https://huggingface.co/Ninnix96/Inkling-2-Mini-DSpark-GGUF)
- The [llama.cpp](https://github.com/ggml-org/llama.cpp) project and its very active community around it
- Other inference engines, such as [Strata](https://github.com/Niko1221/Strata) and [project-maya](https://github.com/mw00/project-maya), which inspired ideas for several of our optimizations.

Upstream: [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)
