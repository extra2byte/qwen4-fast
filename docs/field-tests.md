# Field tests

Every number in the README is from one RTX 6000 Ada (48 GB, sm_89, 300 W power limit) that other processes
shared. What these recipes do on any other card is unknown until someone runs them there. This page is the
protocol for doing that, so that two reports can be compared.

## The run

Needs Docker with the NVIDIA runtime, and on the host `python3` (standard library only), `curl` and
`nvidia-smi`. About 15 minutes per recipe, most of it unattended. Run on an
otherwise idle GPU, or say in the report what else was using it.

```bash
git clone https://github.com/extra2byte/qwen4-fast && cd qwen4-fast
python3 prepare/hf_fetch.py Qwen/Qwen4-35B-A3B-FP8 models/Qwen4-35B-A3B-FP8 --verify   # about 60 GB

bench/field_report.sh recipes/stock.env        # the reference
bench/field_report.sh recipes/fast-4bit.env    # 4-bit at load time, stock image, no patch
```

Each run writes `field-reports/<gpu>-<recipe>-<date>/report.md`. Open a "Field report" issue and paste the
reports. A run that fails to start is a result too: the report then holds the last lines of the server
log.

The script records the card, power limit, driver, OS, container image, commit and recipe. Add what it
cannot know: what else used the GPU, and whether you changed anything.

`stock.env` at a 32k context was only measured with 43.86 GiB free, where it left a 64k-token KV pool;
treat it as needing a 48 GB card. If yours is smaller, run `fast-4bit.env` alone and say so. On a 24 GB
card `fast-4bit.env` is not expected to start either (it found no room for a KV cache under a 23.0 GiB
setting, see [what did not work](what-did-not-work.md#a-24-gb-budget-what-failed-on-the-way)): go to
[24 GB cards](#24-gb-cards-does-it-fit).

### The patched recipes (optional)

```bash
docker build -t qwen4-fast:dev .
prepare/calibrate_head.sh                                    # calibrated int4 head, on the CPU (untested, see below)
bench/field_report.sh recipes/multi-user.env
IMAGE=qwen4-fast:dev bench/field_report.sh recipes/fast-4bit-head.env

python3 prepare/hf_fetch.py RadixArk/Qwen4-35B-A3B-Dflash2 models/Qwen4-35B-A3B-Dflash2 --verify
bench/field_report.sh recipes/single-user.env
```

`multi-user.env`, `single-user.env`, `fast-24gb.env` and `fast-24gb-text.env` name the patched image
themselves. `fast-4bit-head.env` does not, so pass `IMAGE=qwen4-fast:dev`. A recipe line wins over the
environment: the four recipes with an `IMAGE` line always use the tag `qwen4-fast:dev`, whatever `IMAGE`
is set to.

`prepare/calibrate_head.sh` has not been run end to end; the head used in our runs was built from the same
Hessian on the GPU ([log](../results/f03-gptq.log)). If the script fails for you, please report that.

The numbers on our card for these recipes were measured with the patch series mounted over the stock
image. Three runs went through the built image: one screening run
([results/j01-24gb-patched-image](../results/j01-24gb-patched-image/bench.txt)) and the two fit checks of
the 24 GB recipes below. If the build or a patched recipe fails for you, that is worth an issue by itself.

### 24 GB cards: does it fit?

**No 24 GB card has run these recipes.** `recipes/fast-24gb.env` (vision on, 16k context, 2 request slots)
and `recipes/fast-24gb-text.env` (text only, 32k context, 4 slots) were measured on the 48 GB card only.
There the device memory, sampled every 250 ms from before the start, peaked at 23.21 GiB and 23.24 GiB
above what the card held before
([vision](../results/n01-fit-check-fast-24gb/fit.md), [text](../results/n02-fit-check-fast-24gb-text/fit.md)).
A 24 GB card reports 24,564 MiB, which is 23.99 GiB, so that leaves about 0.75 GiB. Whether a real 24 GB
card, its driver and its kernels take the same amount is not measured. Whether these recipes start on
your card is the most useful thing a 24 GB owner can report.

Requirements, beyond those of the run above:

- **Nothing else on the card.** A desktop session or a browser on the same GPU can take the 0.75 GiB
  that is left. Drive the display from another GPU or the integrated graphics, or run from a text
  console or over SSH. If that is not possible, run anyway: `fit.md` records what was in use before
  the start, and a failure with a desktop on the card is still a data point.
- The patched image and the calibrated head. Both recipes set `IMAGE=qwen4-fast:dev` themselves.

```bash
docker build -t qwen4-fast:dev .
prepare/calibrate_head.sh                        # calibrated int4 head, on the CPU (untested, see above)

bench/fit_check.sh recipes/fast-24gb.env         # about 3 minutes on our card
bench/fit_check.sh recipes/fast-24gb-text.env
```

`bench/fit_check.sh` starts the recipe and samples `nvidia-smi` used memory every 250 ms from before the
start, because the peak can be during load and not while serving. After the start it sends a 448x448
image and two 2048x1536 images (skipped when the recipe turns images off), two concurrent 512-token
answers, and one prompt that fills about 85% of the context with a line to find in it
(`bench/fit_check.py`). It writes `field-reports/fit-<gpu>-<recipe>-<date>/fit.md` with the peak while
loading, the peak while serving, the free memory at the peak and the KV pool size, plus `memtrace.txt` and
`server.log`. Open a "Field report" issue, paste `fit.md` for each recipe and fill in its last line (what
else used the GPU). If the start dies, `fit.md` holds the error lines of the server log; paste it all the
same.

If it fits, measure the speed with the usual protocol and paste those reports too:

```bash
bench/field_report.sh recipes/fast-24gb.env
bench/field_report.sh recipes/fast-24gb-text.env
```

The KV pool of both recipes is given in bytes (`--kv-cache-memory-bytes`), so the pool is the same size
on any card and no `--gpu-memory-utilization` setting is needed to imitate a small one. Whether the rest
of the process takes the same memory on a 24 GB card is what the check on your card answers.

With several NVIDIA GPUs in the machine the check watches GPU 0 and pins the server to it; set `GPU_ID`
for another index. `fit.md` names the index. That path was not exercised: our machine has one GPU.

What the pools hold: 18,484 tokens in the vision recipe, which is one 16k request or two that share it;
56,472 tokens in the text recipe, with at most 32,768 per request (both from the `fit.md` files above).
With 4 or 8 streams the default ladder of `field_report.sh` fills the pool sooner than the slots, so read
`e2e=` and the time to first token there.

What we measured for speed, one stream, screening protocol (one kept pass), with the patch series mounted
and not through the built image: 275.2 / 291.8 tok/s for the vision recipe's settings
([m05](../results/m05-fit24-vision/bench.txt)) and 274.2 / 290.3 for the text recipe's flags at 16k context with a
KV pool of 47,051 tokens ([m01](../results/m01-fit24-load-patches/bench.txt)). Neither recipe has
been through `field_report.sh`, the full protocol or the quality battery; the two-stream figures in the
`fit.md` files are a single 512-token burst, not a benchmark.

### More streams

The default ladder is 1, 2, 4 and 8 streams. For 16 to 64:

```bash
CONCS="1 16 32 64" bench/field_report.sh recipes/multi-user.env
CONCS="1 16 32 64" EXTRA_ARGS="--max-num-seqs 64" bench/field_report.sh recipes/fast-4bit.env
```

`multi-user.env` already sets 64 request slots. Other recipes need `--max-num-seqs 64`, or the extra
requests wait in the queue. A recipe line wins over the environment, so `EXTRA_ARGS` passed this way only
reaches recipes that have no `EXTRA_ARGS` line of their own. `single-user.env`, `fast-24gb.env` and
`fast-24gb-text.env` have one, and the value from the environment is dropped without a message: copy the
recipe and append to that line instead. On a 24 GB card more slots do not add KV cache: the pool stays
at the recipe's size.

### Quality (optional, about 10 minutes more per recipe)

```bash
python3 bench/fetch_quality_data.py --code-dir <a directory of Python source>
QUALITY=1 bench/field_report.sh recipes/fast-4bit.env
```

This adds GSM8K (200 questions), perplexity and the long-context check. Run it at least once for every
recipe that changes weights, which is every recipe except `stock.env`.

Half of the perplexity text is Python source taken from `--code-dir`. **Use the same directory for all
your runs.** A perplexity from other source text cannot be compared with the README's numbers, only with
your own stock run. Ours used the `vllm/v1/core` directory of vLLM at the image's version. To use the same
text, copy it out of the image (no GPU needed; the path is the one the image's tracebacks show):

```bash
docker create --name q4src vllm/vllm-openai:qwen4
docker cp q4src:/usr/local/lib/python3.14/dist-packages/vllm/v1/core /tmp/vllm-core
docker rm q4src
python3 bench/fetch_quality_data.py --code-dir /tmp/vllm-core
```

## What we measured, for comparison

One RTX 6000 Ada, 32k context, one stream, decode rate in tok/s at default sampling / greedy, range over
the kept passes. The run folders are named in the [README](../README.md#one-stream).

| recipe | tok/s | perplexity |
|---|---|---|
| `stock.env` | 139-142 / 153 | 7.195 |
| `fast-flags.env` | 207-208 / 223 | 7.266-7.273 |
| `fast-4bit.env` | 229-241 / 246-257 | 7.345 |
| `fast-4bit-head.env` | 255-262 / 277-280 | 7.463 |
| `multi-user.env` | 263-270 / 285-291; 2,264 summed over 64 streams | 7.407 |
| `single-user.env` | 312-314 / 336-362 | 7.394 |

`fast-4bit.env` has been through this script once on our card, on the stock image:
[report](../results/field-report-rtx6000ada-fast-4bit/report.md) (231-234 / 249-253 at one stream, 1,986
tok/s summed over 64 streams).

## What is worth your GPU hour

| card | what to run | why |
|---|---|---|
| RTX 4090 and other 24 GB sm_89 cards | `bench/fit_check.sh recipes/fast-24gb.env` and `recipes/fast-24gb-text.env`, then `bench/field_report.sh` with the same two recipes ([above](#24-gb-cards-does-it-fit)) | Not yet run on a 24 GB card. On our 48 GB card, with the same settings, memory peaked at 23.21 GiB (vision, KV pool 18,484 tokens) and 23.24 GiB (text only, 56,472 tokens), load included ([n01](../results/n01-fit-check-fast-24gb/fit.md), [n02](../results/n02-fit-check-fast-24gb-text/fit.md)). A 24 GB card has 23.99 GiB. Whether that margin of about 0.75 GiB holds on a real card is the open question. A failed start is the answer too. |
| L40S, RTX 6000 Ada (48 GB, sm_89) | `stock.env` and `fast-4bit.env`, then the patched recipes | The same code paths as ours. Does the gain over the stock recipe hold on an idle card, at another power limit, with another driver? |
| RTX 3090, A5000, A6000 (sm_86) | `fast-4bit.env` on a 48 GB card; on 24 GB the fit check and reports of the 4090 row | Different kernels. Whether the load-time 4-bit formats run there at all is untested, and so is the memory they take: the 23.2 GiB was measured on sm_89. The fused-kernel patch only acts on capability 8.9, so `VLLM_QWEN4_HC_FUSED_SM89=1` in the 24 GB recipes should change nothing there. |
| RTX 5090, RTX PRO 6000 (sm_120) | `stock.env` and `fast-4bit.env`; on a 32 GB card, where `stock.env` is not expected to fit, `fast-4bit.env` and the fit check of the 4090 row | These cards have native 4-bit paths; this repository's flags may be slower than the stock recipe there. A measured loss is as useful as a win. The fused-kernel patch only acts on capability 8.9. No memory figure on this page was measured on sm_120. |
| 80 GB and larger | a copy of `stock.env` with its `MAX_LEN` line changed to `auto` | The stock recipe as published, which does not start on our card. |

Reports are listed with their raw rows and credit. Numbers from another client or another protocol are
welcome too and are listed as independent reports, not as table rows.

## Reading a report

- Pass 1 after a start includes kernel compilation; the script discards it. Passes 2 and 3 are kept, and
  the spread between them is part of the result: ours differ by up to 5% at default sampling and 7%
  greedy.
- At one stream read `decode(C/meanTPOT)`. For several streams read `e2e=`: the decode rate ignores
  requests that wait in the queue. A mean time to first token of seconds means they did.
- Compare your fast recipe with your own stock run before comparing with ours.
- The server keeps compiled kernels in `cache/` next to `models/` (or in `CACHE_DIR`); the container writes
  there as root.
