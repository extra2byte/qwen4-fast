# What did not work

Everything tried on the RTX 6000 Ada that failed, lost, or made no measurable difference, with the log or
rows behind it. Kept so nobody walks the same path twice. Same protocol as the README unless a row says
otherwise; screening rows have a run-to-run spread of about 2%.

## Did not start

| what | what happened | evidence |
|---|---|---|
| The official recipe as published (`--max-model-len auto`) | Weights 38.3 GiB + CUDA graphs 2.8 GiB + activations 1.3 GiB leave 0.47 GiB for the KV cache; start-up ends with "not enough GPU memory available to serve even a single token". It starts with an explicit 32k limit. | [log](../results/stock-fp8-mtp3-auto-FAILED/server.log) |
| Target `lm_head` to int4 at load time (`int4_per_group_32_asym`, needs `qwen4-lm-head-quant.patch`) | `AssertionError` in `kernels/linear/mixed_precision/marlin.py`, `transform_w_s`: the online head hands Marlin a plain tensor where it expects a vLLM parameter. An upstream bug on this path, not yet patched here. | [log](../results/p01-FAILED-int4-head/server.log) |
| Target `lm_head` to NVFP4 weights at load time | Refused by design: "Nvfp4WeightOnlyOnlineLinearMethod does not support the lm_head". Only the drafter's copy of the head can take this format (`draft_lm_head_quantization`). | [error](../results/p02-FAILED-nvfp4-head/error.txt) |

## A 24 GB budget (emulated on the 48 GB card with `--gpu-memory-utilization`)

`recipes/fast-4bit.env` holds 22.6 GiB of weights, but CUDA graphs, activations and warm-up come on top.
This only tests memory, on the same sm_89 code paths as an RTX 4090; it says nothing about speed there.

| budget | settings | result | evidence |
|---|---|---|---|
| 23.0 GiB | 32k context, default slots, vision tower loaded | "No available memory for the cache blocks" | [error](../results/p07-FAILED-24gb-budget/error.txt) |
| 23.0 GiB | 16k context, 4 slots, text only | 0.20 GiB left for the KV cache, 0.53 GiB needed | [error](../results/p08-FAILED-24gb/error.txt) |
| 23.7 GiB | 8k context, 4 slots, text only | 0.41 GiB left, 0.47 GiB needed: 60 MiB short | [error](../results/p09-FAILED-24gb/error.txt) |

So this recipe does not fit a 24 GB card as it is. It needs about 0.5-1 GiB more: a quantized target
`lm_head` (-0.7 GiB, blocked by the int4 head bug above) or `embed_tokens` kept in host memory (-0.95 GiB).

## Ran, and lost or did nothing

| what | result | reading |
|---|---|---|
| A third MTP draft (the recipe's default) | MTP-3 139 / 153 tok/s against MTP-2 156 / 162 (default / greedy) on the stock weights; with a cheap draft head 209 / 218 against 210 / 228 | Tokens per step rise by 0.1-0.15, the step by one more draft pass. Use MTP-2 on this card. |
| Draft vocabulary of 40,978 rows, id list borrowed from HyperQwen's Qwen3.8 count | 210 / 228 tok/s against 207 / 223 without it | +2%, inside the noise. The draft head was already 4-bit, so the slice saves 0.26 GB minus 0.17 GB per draft. The list is also the wrong one (another model's outputs, no Turkish); it will be re-counted on Qwen4's own outputs before it is judged. |
| Marlin (4-bit or 8-bit) for small matrices | A 2 MB matrix: 4.0 µs in BF16, 11 µs through Marlin; a 4 MB one: 6.7 against 7-8 µs | Marlin has a floor of about 7-10 µs per call. Only matrices of 17 MB and more gain (20.5 -> 7.8 µs, 39.7 -> 13.2 µs), so hyper-connections, routers and shared experts stay BF16. `experimental/gemm_coldbench.py` |

## Measurements that misled

| what | why it was wrong |
|---|---|
| Timing one matrix in a loop (`experimental/gemm_microbench.py`) | A 17-34 MB matrix stays in the GPU's L2 cache, so BF16 looked as fast as 4-bit (10-14 µs each). A decode step reads about 400 different matrices once each. The cold-cache version in a CUDA graph is the one to trust. |
| "decode = C x 1000 / mean TPOT" at 4 and 8 streams on the stock recipe | It reads 416 and 858 tok/s while the server delivers 267 and 270: the KV pool holds two 32k requests, the rest wait in the queue (first token after 2.7 s and 9.3 s). Quote the end-to-end rate when requests queue. |
| First estimate of the stock recipe (150-200 tok/s) and of the patched stack (300-350) | Measured 139-153. A trunk pass costs 8.7 ms, of which about 2.1 ms is not memory traffic, and each MTP draft costs about 1.4 ms even with a 4-bit head. |

| Concurrency rows above 8 streams in the first ladder | The prompt file has 8 prompts, so "C16", "C32" and "C64" ran 8 streams each (809-827 tok/s, the C8 number). `run_experiment.sh` now repeats the prompt set. |
| Screening rows quoted as the result | The 4-bit recipe read 238 / 257 tok/s in a one-pass screening run and 229-241 / 246-250 over the three passes of the full protocol. Quote the range. |

| "Speculative greedy output equals the non-speculative output" as a health check | It cannot work on this stack. Of 8 prompts, 0 were identical between: stock FP8 with MTP-3 and without speculation (common prefix 4%); the 4-bit model with MTP-2 or DFlash2 and without (5-7%); and the same configuration after a restart (8%). The diverging texts are equivalent continuations in the reasoning text ("implementing an LRU cache" against ": LRU cache"), so near-ties flip on rounding, and batch-invariant mode does not exist for this model. A broken rollback has to be caught by the quality battery run with the drafter on. |

## Tooling

| what | what happened |
|---|---|
| `hf download` on release day | Stalled for minutes on the 60 GB checkpoint. One connection per file was no better (2-3 MB/s each, the CDN edge had not cached the shards). `prepare/hf_fetch.py` splits every file into ranges over 48 connections: 9 -> 122 MB/s. |
| Editing a shell script while it runs | bash reads a running script from disk by offset; an in-place edit shifted it and broke the run. Scripts are now replaced atomically. |
