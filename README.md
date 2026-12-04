# qwen4-fast: Qwen4-35B-A3B at twice the stock vLLM speed on one GPU

**Qwen4-35B-A3B served with vLLM on a single RTX 6000 Ada (48 GB, sm_89): 139 → 290 tok/s for one user,
270 → 2,421 tok/s for 64 concurrent users, from the official checkpoint.** No new model download: the
weights are requantized to 4-bit when the server loads them. A patch series for vLLM, launch recipes, and
benchmarks you can rerun on your own card.

| one RTX 6000 Ada, 300 W | stock vLLM recipe | this repo | |
|---|---|---|---|
| single stream, default sampling | 139 tok/s | **290 tok/s** | 2.1x |
| single stream, greedy | 153 tok/s | **318-326 tok/s** | 2.1x |
| fastest prompt (maths, greedy) | ~180 tok/s | 470 tok/s | |
| 8 concurrent streams | 270 tok/s (queues for memory) | 903 tok/s | 3.3x |
| 64 concurrent streams | does not fit | 2,421 tok/s | |
| weights on the GPU | 38.3 GiB | 20.8-22.6 GiB | |
| KV cache left on a 48 GB card | 64k tokens | 811k-860k tokens | |
| perplexity (lower is better) | 7.195 | 7.403-7.454 | +2.9-3.6% |

What it costs: perplexity rises by about 3% (4-bit weights), and nothing here is bit-exact. Every row is
measured on this one card with the raw output in [results/](results/); what failed is in
[docs/what-did-not-work.md](docs/what-did-not-work.md). Speed depends on the prompt: 225-260 tok/s on
prose, 300-375 on code and structured output, 430-470 on maths.

**How:** (1) 4-bit weights at load time for the parts the official FP8 checkpoint leaves in 16-bit: the
dense trunk, the routed experts and the output head, run through Marlin kernels; (2) speculative decoding
tuned for this card: the DFlash2 drafter for one user, one or two MTP drafts for many; (3) a calibrated
(GPTQ) output head; (4) fused hyper-connection kernels for sm_89. The approach is
[HyperQwen](https://github.com/syv-ai/HyperQwen)'s, ported to Qwen4; this is an independent project, not
affiliated with syv-ai.

**Status:** work in progress, started 2026-12-04, the day after the model was released. Only this card
has been measured. Have an RTX 4090, 3090, 5090 or L40S? [A 30-minute run](docs/field-tests.md) of
`bench/field_report.sh` on your card is the most useful contribution right now.

## Quick start

```bash
git clone https://github.com/extra2byte/qwen4-fast && cd qwen4-fast
python3 prepare/hf_fetch.py Qwen/Qwen4-35B-A3B-FP8 models/Qwen4-35B-A3B-FP8 --verify   # 60 GB
# no patch needed: stock vllm/vllm-openai:qwen4 image, 4-bit at load time, MTP-2 (229-241 tok/s)
scripts/serve_recipe.sh recipes/fast-4bit.env
curl http://127.0.0.1:18040/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}]}'
```

The faster rows need the patched image (`docker build -t qwen4-fast:dev .`), see
[The patched image](#the-patched-image). The server is OpenAI-compatible and binds to localhost.

## Measured so far

One RTX 6000 Ada at 300 W, shared with a 3 GB tenant. Protocol: HyperQwen's 8 real prompts, 1,024 output
tokens, thinking on, second pass after a restart ([bench/q4bench.py](bench/q4bench.py)).

| setup | default sampling | greedy | tokens/step | GSM8K (200) | PPL |
|---|---|---|---|---|---|
| no speculation | 114 tok/s | 115 tok/s | 1 | 98.5% | 7.195 |
| stock: official FP8 checkpoint, MTP-3 | 139 tok/s | 153 tok/s | 2.13 / 2.34 | 98.5% | 7.195 |
| MTP-2 | 156 tok/s | 162 tok/s | 2.12 / 2.20 | same weights | same weights |
| MTP-2 + 4-bit draft head (two flags, no patch) | 175 tok/s | 183 tok/s | 2.09 / 2.19 | same weights | same weights |
| + 4-bit dense trunk at load time (one flag) | 207 tok/s | 223 tok/s | 2.03 / 2.20 | 98.0% | 7.273 |
| + 4-bit routed experts at load time (`recipes/fast-4bit.env`) | **229-241 tok/s** | **246-257 tok/s** | 2.0-2.1 / 2.1-2.2 | 98.5% | 7.345 |
| + int4 target `lm_head` (`recipes/fast-4bit-head.env`, needs two patches) | **255-265 tok/s** | **277-280 tok/s** | 2.0-2.1 / 2.2 | 97.5% | 7.463 |
| same, head calibrated with GPTQ (`prepare/gptq_lm_head.py`) | 265 tok/s | 277-287 tok/s | 2.0-2.1 / 2.2 | 99.0% | 7.403 |
| 4-bit, no speculation, calibrated int4 head (reference) | 182 tok/s | 186 tok/s | 1 | | |
| 4-bit + DFlash2 drafter, BF16 head (needs `qwen4-dflash2-taps.patch`) | 249-256 tok/s | 265-285 tok/s | 2.8-2.9 / 3.0-3.1 | | |
| 4-bit + DFlash2 + int4 head (round-to-nearest) | **289-290 tok/s** | **318-326 tok/s** | 2.7-2.8 / 3.0-3.1 | 97.5% | 7.454 |

All rows: 32k context, single stream. The rows below the stock recipe are screening runs (one kept pass
after one discarded pass); run-to-run spread is about 2%, so differences under 5% are not established.
The third MTP draft costs more than it returns on this card. The 4-bit trunk moves perplexity by +1.1%;
GSM8K differs by one question in 200. Greedy output is not reproducible here in any configuration:
the stock recipe diverges from its own no-speculation run within the first 4% of the text, and the same
configuration started twice diverges as early (`bench/compare_outputs.py`,
[details](docs/what-did-not-work.md)). Every emitted token is checked by the target model, but nothing
here is called lossless or bit-exact.

DFlash2 depends on the prompt far more than MTP does (greedy, one pass): 446 tok/s on the maths prompt,
300-350 on code, JSON and a summary that quotes its input, 225-260 on prose. The quality battery run with DFlash2 on gives the same numbers as
with MTP-2 on the same weights (GSM8K 97.5%, needle 15/15, PPL 7.454 against 7.463), which is the check that
its 8-position rollback works. At 8 concurrent streams DFlash2 is behind MTP-2 (783 against 903 tok/s):
DFlash2 is the single-user setting, MTP-2 the multi-user one.

The trunk row is this flag on the stock image, with the Gated DeltaNet and attention projections
quantized to NVFP4 weights at load time and run through Marlin:

```
--quantization-config '{"targets": {
  "re:.*\\.linear_attn\\.(in_proj_qkvz|in_proj_qkv|in_proj_z|out_proj)$": "nvfp4_weight_only",
  "re:.*\\.self_attn\\.(qkv_proj|q_proj|k_proj|v_proj|o_proj)$": "nvfp4_weight_only",
  "re:.*\\.self_attn\\.indexer\\.index_qk_proj$": "nvfp4_weight_only"}}'
--speculative-config '{"method":"mtp","num_speculative_tokens":2,"index_share_for_mtp_iteration":true,"draft_lm_head_quantization":"nvfp4"}'
```

It also frees memory: weights 38.3 -> 35.7 GiB, KV pool 64k -> 137k tokens.

The last row adds `"re:.*\\.mlp\\.experts.*": {"weight": "mxfp4", "activation": null}` to the targets: the FP8
experts are requantized to MXFP4 weights at load time and run through Marlin. Weights drop to 22.6 GiB and
the KV pool grows to 811k tokens. No patch and no new checkpoint: the stock image and the official FP8
download.

Concurrency, same recipe at a 131k context (end-to-end output rate; the stock recipe stops at 270 tok/s
because requests queue for memory):

| streams | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| stock recipe | 137 | 218 | 267 | 270 | - | - | - |
| 4-bit + calibrated int4 head, no speculation | 181 | | | | 1,094 | 1,564 | 2,114 |
| same, MTP-1 | 246 | | | | 1,225 | **1,885** | **2,421** |
| same, MTP-2 | **253** | 412 | 652 | 903 | **1,290** | 1,702 | 2,172 |

MTP-2 wins up to 16 streams, MTP-1 from 32 up (one pass each at 16-64; a schedule that switches at 16 is
being measured). The 2/4/8 columns of the MTP-2 row are from the run with the round-to-nearest head.

## Where a step goes

One no-speculation decode step on the 4-bit model with the int4 head, profiled on the running server
(`bench/profile_step.py`, [output](results/h02-profile-nospec.txt)): 5.54 ms, the GPU busy for 97.3% of
it, 1,346 kernel launches. The server's Python is not the cost; rewriting it would buy at most the 2.7%
the GPU idles.

| kernels | calls per step | ms per step |
|---|---|---|
| Marlin, 4-bit dense trunk and head | 81 | 1.53 |
| cuBLAS small BF16 GEMV (shared experts, routers, ...) | 191 | 1.08 |
| Marlin MoE, 4-bit experts | 80 | 0.96 |
| hyper-connection down and up GEMMs, BF16 | 162 | 1.16 |
| cuBLAS split-K reduce | 121 | 0.58 |
| everything else (GDN, routing, attention, sampling) | ~700 | ~0.9 |

About 470 small BF16 GEMMs of 5-8 us each are what is left; they are bound by per-kernel cost, not by
bytes, so quantizing them does not help and fusing them does.
[patches/hc-fused-sm89.patch](patches/hc-fused-sm89.patch) turns on fused hyper-connection kernels for
sm_89 (off by default): 1.40 -> 1.01 ms per pass in a cold bench
([output](results/h01-hc-fused-coldbench.txt)); the server A/B is running.

Quality of the three weight sets, same battery ([bench/quality.py](bench/quality.py),
[bench/longctx.py](bench/longctx.py)):

| weights | PPL (short windows) | PPL past token 2,048 | needle at ~19.8k tokens | GSM8K (200) |
|---|---|---|---|---|
| official FP8 | 7.195 - 7.202 | 4.916 | 15/15 | 97.0 - 98.5% |
| + 4-bit dense trunk | 7.266 - 7.273 (+1.0%) | 4.990 (+1.5%) | 14/15 | 98.0% |
| + 4-bit experts | 7.345 (+2.1%) | 5.049 (+2.7%) | 15/15 | 98.5% |
| + int4 `lm_head` | 7.463 (+3.7%) | 5.115 (+4.0%) | 15/15 | 97.5% |
| + int4 `lm_head`, GPTQ on 340k of the model's own hidden states | 7.403 (+2.9%) | 5.062 (+3.0%) | 15/15 | 99.0% |

GSM8K moved by 1.5 points between two runs of the same weights, so it only says "not broken". The one
needle miss was a refusal, not a retrieval failure: the model quoted the planted line and declined to
repeat it as a suspected prompt injection.

Two things the stock recipe shows on this card:

- It does not start with `--max-model-len auto`: weights take 38.3 GiB, CUDA graphs 2.8 GiB, and nothing
  is left for the KV cache ([log](results/stock-fp8-mtp3-auto-FAILED/server.log)). With a 32k limit it
  starts, and concurrency stops paying at 4 streams (270 tok/s aggregate) because requests queue for memory.
- The official FP8 checkpoint quantizes only the routed experts. Of the 5.64 GB one decode step reads,
  4.63 GB is still BF16: Gated DeltaNet and attention projections, `lm_head`, hyper-connections
  ([audit](results/audit_fp8.txt), `prepare/audit_weights.py`). On this card a 34 MB projection costs
  39.7 µs in BF16 and 13.2 µs in int4 through Marlin (`experimental/gemm_coldbench.py`).

Everything that failed, lost or made no difference is in
[docs/what-did-not-work.md](docs/what-did-not-work.md).

## What is being built

- A quantized target `lm_head` ([patches/qwen4-lm-head-quant.patch](patches/qwen4-lm-head-quant.patch)); the int4
  head path currently asserts on sm_89 ([log](results/p01-FAILED-int4-head/server.log)).
- A draft vocabulary for the MTP drafter: it scores a counted slice of the head instead of all 248,320
  rows ([patches/mtp-draft-vocab.patch](patches/mtp-draft-vocab.patch), `prepare/build_draft_vocab.py`).
- DFlash2 drafting ([patches/qwen4-dflash2-taps.patch](patches/qwen4-dflash2-taps.patch), written and reviewed,
  not yet run on the GPU; the taps follow tonyd2wild's diff, see NOTICE), context lookup, kernel choices for sm_89.

The draft vocabulary measured +2% with a borrowed id list, inside the noise; it is being re-counted on
Qwen4's own outputs before it gets a row.

## Run it

```bash
python3 prepare/hf_fetch.py Qwen/Qwen4-35B-A3B-FP8 models/Qwen4-35B-A3B-FP8 --verify
bench/field_report.sh recipes/stock.env          # or recipes/fast-flags.env
```

## 24 GB

`recipes/fast-24gb.env` (the int4-head recipe, text only, 4 slots, 16k context) starts inside a 23.0 GiB
budget on this card and runs at 257 / 277 tok/s with a 21k-token KV pool. That is a memory test on a 48 GB
card with the same sm_89 code paths as an RTX 4090, not a run on a 4090: nobody has done that yet. Without
the int4 head the same budget is short by 60-330 MiB ([attempts](docs/what-did-not-work.md)).

## Other cards

Only this one card has been measured. If you have another, [docs/field-tests.md](docs/field-tests.md) is a
30-minute protocol (`bench/field_report.sh`) that writes a report you can paste into an issue.

## The patched image

Recipes that name a patch need the series in [patches/](patches/) applied to the base image:

```bash
docker build -t qwen4-fast:dev .
IMAGE=qwen4-fast:dev bench/field_report.sh recipes/fast-4bit-head.env
```

## Licence

Apache-2.0. See [NOTICE](NOTICE) for what comes from HyperQwen and vLLM.
