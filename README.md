# qwen4-fast

Qwen4-35B-A3B served fast on one RTX 6000 Ada (48 GB, sm_89) with vLLM: a patch series, model
preparation and benchmarks you can rerun. It ports the approach of
[HyperQwen](https://github.com/syv-ai/HyperQwen) to Qwen4. It is an independent project, not affiliated
with syv-ai.

**Work in progress, started 2026-12-04.** Every number here was measured on this one card and its raw
rows are in [results/](results/). Nothing is claimed that is not in that folder.

## Measured so far

One RTX 6000 Ada at 300 W, shared with a 3 GB tenant. Protocol: HyperQwen's 8 real prompts, 1,024 output
tokens, thinking on, second pass after a restart ([bench/q4bench.py](bench/q4bench.py)).

| setup | default sampling | greedy | tokens/step | GSM8K (200) | PPL |
|---|---|---|---|---|---|
| stock: official FP8 checkpoint, MTP-3, 32k context | 139 tok/s | 153 tok/s | 2.13 / 2.34 | 98.5% | 7.195 |

Two things the stock recipe shows on this card:

- It does not start with `--max-model-len auto`: weights take 38.3 GiB, CUDA graphs 2.8 GiB, and nothing
  is left for the KV cache ([log](results/stock-fp8-mtp3-auto-FAILED/server.log)). With a 32k limit it
  starts, and concurrency stops paying at 4 streams (270 tok/s aggregate) because requests queue for memory.
- The official FP8 checkpoint quantizes only the routed experts. Of the 5.64 GB one decode step reads,
  4.63 GB is still BF16: Gated DeltaNet and attention projections, `lm_head`, hyper-connections
  ([audit](results/audit_fp8.txt), `prepare/audit_weights.py`). On this card a 34 MB projection costs
  39.7 µs in BF16 and 13.2 µs in int4 through Marlin (`experimental/gemm_coldbench.py`).

## What is being built

- 4-bit dense trunk and `lm_head` at load time, through vLLM's online quantization
  ([patches/qwen4-lm-head-quant.patch](patches/qwen4-lm-head-quant.patch)).
- A draft vocabulary for the MTP drafter: it scores a counted slice of the head instead of all 248,320
  rows ([patches/mtp-draft-vocab.patch](patches/mtp-draft-vocab.patch), `prepare/build_draft_vocab.py`).
- DFlash2 drafting, context lookup, MTP depth and kernel choices for sm_89.

None of these has a published number yet.

## Run it

```bash
python3 prepare/hf_fetch.py Qwen/Qwen4-35B-A3B-FP8 models/Qwen4-35B-A3B-FP8 --verify
MODELS_DIR=$PWD/models MAX_LEN=32768 scripts/run_experiment.sh stock
```

## Licence

Apache-2.0. See [NOTICE](NOTICE) for what comes from HyperQwen and vLLM.
