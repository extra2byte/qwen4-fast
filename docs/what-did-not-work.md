# What did not work

What was tried on the RTX 6000 Ada and failed, lost, or made no measurable difference, with the file
behind each statement. Numbers follow the rule in the README
([How to read the numbers](../README.md#how-to-read-the-numbers)): decode rate of the kept passes at one
stream, written default sampling / greedy, and end-to-end rate for several streams. Kept passes of one
configuration differ by up to 5% at default sampling and 7% greedy, so smaller differences are not
established.

## Did not start

| what | what happened | evidence |
|---|---|---|
| The stock recipe with `--max-model-len auto` | 38.31 GiB of weights and non-torch memory, 1.26 GiB of activations and 2.8 GiB of CUDA graphs, with 43.86 GiB free on the card: "not enough GPU memory available to serve even a single token". It starts with a 32k limit. | [log](../results/stock-fp8-mtp3-auto-FAILED/server.log) |
| Output head (`lm_head`) as NVFP4 weights at load time | Refused by design: "Nvfp4WeightOnlyOnlineLinearMethod does not support the lm_head". Only the drafter's copy of the head can take this format (`draft_lm_head_quantization`). | [error](../results/p02-FAILED-nvfp4-head/error.txt) |
| DFlash2 without `--block-size` | The first launch failed with a block size of 2,240; it starts with `--block-size 2304`, which is what `recipes/single-user.env` sets. | [log](../results/try_dflash2.log) |

## Failed first, fixed since

| what | what happened | now |
|---|---|---|
| Output head as int4 at load time (`int4_per_group_32_asym`) | An `AssertionError` in Marlin's `transform_w_s`: the load-time head hands Marlin a plain tensor where it expects a vLLM parameter. The traceback was not kept in the repository; the folder holds the [configuration](../results/p01-FAILED-int4-head/env.txt) only. | Fixed by [lm-head-int4-sm89.patch](../patches/lm-head-int4-sm89.patch). The int4 head runs in [p10](../results/p10-fast4bit-head-int4/bench.txt) and every later run. |

## A 24 GB budget: not shown to fit

Emulated on the 48 GB card with `--gpu-memory-utilization`. This tests memory only, on the same sm_89 code
paths as an RTX 4090. No 24 GB card has been tried.

| budget | settings | result | evidence |
|---|---|---|---|
| 23.0 GiB | `fast-4bit.env`, 32k context, default slots, vision on | "No available memory for the cache blocks" | [error](../results/p07-FAILED-24gb-budget/error.txt) |
| 23.0 GiB | the same at 16k context (a) | 0.2 GiB left for the KV cache, 0.53 GiB needed | [error](../results/p08-FAILED-24gb/error.txt) |
| 23.7 GiB | the same at 8k context (a) | 0.41 GiB left, 0.47 GiB needed | [error](../results/p09-FAILED-24gb/error.txt) |
| 23.0 GiB | `fast-24gb.env`: int4 head, 16k context, 4 slots, text only | starts, 256.6 / 277.2 tok/s (screening), with a KV pool of 21,005 tokens: one 16k request, not four | [p11](../results/p11-head-int4-24gb-budget/server.log) |
| 23.0 GiB | the same through the built image, plus the calibrated head and fused kernels | starts, 274.7 / 297.8 tok/s (screening), KV pool 21,425 tokens; memory traced | [j01](../results/j01-24gb-patched-image/server.log), [trace](../results/j01-24gb-memtrace.txt) |

(a) These folders hold only the error message. That the runs also used 4 request slots and text only is
from the notes of the day, not from a committed file.

The int4 head brings "Model loading took" from 22.55 GiB ([p05](../results/p05-dense4bit-experts-mxfp4/server.log))
to 21.61 GiB ([p10](../results/p10-fast4bit-head-int4/server.log)); part of that is the drafter's separate
4-bit copy of the head, which the int4-head recipes no longer load. Text only brings it to 20.76 GiB
(p11). That was enough to start under the 23.01 GiB setting, but not to show a fit:

- After warm-up vLLM sized the KV cache in p11 to 50 blocks, 0.68 GiB, 21,005 tokens, which it reports as
  fitting the 23.01 GiB setting (its first estimate of 1.15 GiB was cut back). That is 1.28 requests of
  16,384 tokens: one request, not four. j01 has 51 blocks, 0.69 GiB, 21,425 tokens.
- The setting limits what vLLM plans to use, not what the process takes from the card. After the runs
  `nvidia-smi` showed 26,969 MiB (p11) and 26,951 MiB (j01) in use. With the 3,142 MiB that other processes
  held around the j01 run (assumed for p11, whose folder does not record it) that is about 23.3 GiB for
  the server, against 23.99 GiB on a 24,564 MiB card before anything else uses it.
- The j01 trace is 982 bare numbers with no header or timestamps, and no script in the repository writes
  it. Read as `nvidia-smi` used memory in MiB during the j01 run (first and last value 3,142, last level
  equal to j01's `gpu_after.txt`), it reaches 28,593 for one sample early in the run, then moves between
  24,405 and 27,205 and ends at 26,887-26,951. Above the baseline that is a peak of 24.9 GiB, a later
  maximum of 23.5 GiB and a final 23.2-23.3 GiB. Which start-up phase the peak belongs to cannot be read
  from the file, and whether the server gets by with less when the limit is physical is not known.

Not tried: a smaller KV cache set with `--kv-cache-memory`, a context below 16k together with the int4
head, `embed_tokens` kept in host memory (0.95 GiB in the [weight audit](../results/audit_fp8.txt)), and
the DFlash2 recipe, which loads 23.1 GiB.

## Ran, and lost or made no difference

| what | result | reading |
|---|---|---|
| A third MTP draft, the stock recipe's default | Official weights: 139.2-142.1 / 153.1-153.2 with MTP-3 ([stock](../results/stock-fp8-mtp3-ctx32k/bench.txt)) against 156.3 / 161.8 with MTP-2 ([q03](../results/q03-mtp2/bench.txt)). With a 4-bit draft head: 170.5 / 178.7 ([q04](../results/q04-mtp3-drafthead-nvfp4/bench.txt)) against 174.9 / 183.1 ([q05](../results/q05-mtp2-drafthead-nvfp4/bench.txt)). On the 4-bit trunk with the draft vocabulary: 209.2 / 217.7 against 210.3 / 227.8 (p04, below). | Tokens per step rise by 0.0 to 0.16 and every step pays one more draft pass. MTP-2 is ahead by 10-12% at default sampling on the stock weights (6% greedy) and by 0.5-5% in the other two pairs, which is inside the spread. It is never behind. |
| Draft vocabulary of 40,978 rows for the MTP drafter | 210.3 / 227.8 ([p04](../results/p04-dense4bit-mtp2-draftvocab41k/bench.txt)) against 206.8-208.2 / 222.7-223.2 without it ([p03](../results/p03-dense4bit-mtp2-drafthead4bit/bench.txt), [p03b](../results/p03b-dense4bit-longctx/bench.txt)) | +1.0 to +1.7% at default sampling and +2.1 to +2.3% greedy, inside the spread; p04 is a screening run with one kept pass. The draft head was already 4-bit, so the slice saves little. The id list (`draft_vocab_hyperqwen38_40k.json` in the run's `env.txt`, 40,978 rows per its server log) was derived from HyperQwen's count on Qwen3.8 output, not counted on Qwen4 output. It is not in this repository, so the p04 runs cannot be repeated from it. A list counted on Qwen4 output with `prepare/build_draft_vocab.py` has not been measured. |
| DFlash2 for several streams | At 8 streams 782.5 tok/s ([f01](../results/f01-dflash2-4bit-head-full/bench.txt)) against 902.5 with MTP-2 on the same weights ([e03](../results/e03-mtp2-4bit-head-full/bench.txt)); with the 16-bit head 743.2 ([e02](../results/e02-dflash2-4bit-full/bench.txt)). | Against MTP-2 on the same weights DFlash2 leads at 1 and 2 streams (282.7 and 433.8 against 252.2 and 411.5) and is behind at 4 and 8 (595.1 against 652.4 at 4). It also leaves half the KV pool (423k against 860k tokens). |
| The MTP schedule at 64 streams | `multi-user.env` 2,263.6 tok/s ([i04](../results/i04-mtp-schedule-all-full/bench.txt)) against 2,421.3 with fixed MTP-1 ([g03](../results/g03-mtp1-head-gptq-c64/bench.txt)) | 6.5% lower, one pass each. The runs also differ in the fused kernels (on in i04). Which of the two costs the 6.5% was not measured. At 16 and 32 streams the schedule is within about 1% of the better fixed depth (0.7% and 1.1% below). |
| `multi-user.env` at 8 streams | 803.8 tok/s with a mean time to first token of 1,244 ms in that cohort (i04) against 902.5 for MTP-2 with the round-to-nearest head and default slots (e03) | 11% lower, one pass each, three differences between the runs (head calibration, 64 slots, fused kernels). Not looked into. |
| Fused hyper-connection kernels at 16 positions | Cold bench, ms per pass: 1.45 with both kernels fused against 1.37 unfused; 1.24 with only the up kernel fused ([h01](../results/h01-hc-fused-coldbench.txt)) | The fully fused pair still wins at 8 positions (1.06 against 1.35) and loses at 16, so the fused down kernel is limited to small batches (`VLLM_QWEN4_HC_FUSED_SM89_DOWN_MAX_M`, default 4). |
| Fused hyper-connection kernels with DFlash2 | 311.6-313.8 / 336.4-361.6 with them ([i03](../results/i03-dflash2-all-full/bench.txt)) against 315.3 / 326.4 without ([h03](../results/h03-dflash2-draft4bit-head-gptq/bench.txt)) | No gain at default sampling; the greedy difference is inside the spread of i03's own two passes. With MTP-2 and without speculation the same kernels gain 4-9% and 7%. |
| 4-bit weights for the small matrices | Timed in a CUDA graph with `experimental/gemm_coldbench.py`. The output was not saved under `results/`, so no figures are given here. | The 4-bit kernel has a fixed cost per call that small matrices do not earn back, so hyper-connections, routers and shared experts stay 16-bit. The profile in the README shows what that leaves. |

## Measurements that misled

| what | why it was wrong |
|---|---|
| Decode rate (streams x 1000 / mean time per token) for several streams on the stock recipe | It reads 415.7 and 857.6 tok/s at 4 and 8 streams while the server delivers 267.3 and 270.0 end to end: the KV pool holds 1.96 requests of 32k tokens and the rest wait (mean time to first token 2,690 ms and 9,323 ms). Several streams are quoted end to end. ([stock](../results/stock-fp8-mtp3-ctx32k/bench.txt)) |
| Concurrency levels above 8 in the first ladder | The prompt file has 8 prompts, so "16", "32" and "64" streams ran 8 at a time: 809.3, 827.1 and 820.3 tok/s, the 8-stream number (808.1). `scripts/run_experiment.sh` now repeats the prompt set. ([p06](../results/p06-fast4bit-full/bench.txt)) |
| A screening run quoted as the result | `fast-4bit.env` read 238.2 / 257.1 in a screening run ([p05](../results/p05-dense4bit-experts-mxfp4/bench.txt)) and 228.8-240.9 / 246.1-249.9 over the two kept passes of the full run (p06). Ranges over all kept passes are quoted now. |
| Pass 1 quoted in a range | Earlier versions of the README took the upper end of three ranges from pass 1, which the protocol discards. |
| Two different memory lines compared | "38.3 GiB to 35.7 GiB" set the stock recipe's "consumed memory" against the trunk run's "Model loading took". On one line the 4-bit trunk saves 1.5-1.7 GiB (37.16 with the stock recipe, 37.43 with a 4-bit draft head, to 35.69 GiB), not 2.6. |
| Timing one matrix in a loop (`experimental/gemm_microbench.py`) | A matrix timed repeatedly stays in the GPU's cache and 16-bit looks as fast as 4-bit. A decode step reads each matrix once. The cold version, replayed as one CUDA graph, is the one to trust. Its output was not saved either. |
| "Greedy output with a drafter equals greedy output without" as a health check | 0 of 8 prompts identical in every such pair, on official and on 4-bit weights, with a common prefix of 4-7% ([README](../README.md#is-greedy-output-reproducible)). The texts part into equivalent wording at a near-tie. On the official weights and the stock image, two server starts did reproduce each other 8 of 8; with 4-bit weights restarts gave 0 to 2 of 8. So an exact match cannot be the test. A broken rollback has to be caught by the quality battery run with the drafter on. |

## Tooling

| what | what happened |
|---|---|
| `hf download` on release day | It stalled on the checkpoint. `prepare/hf_fetch.py` splits every file into ranges over many connections and was much faster on the day. No log of the transfer rates was kept. |
| Editing a shell script while it runs | bash reads a running script from disk by offset; an edit in place shifted it and broke a queue. Scripts are now replaced atomically. |
