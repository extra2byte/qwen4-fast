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
treat it as needing a 48 GB card. If yours is smaller, run `fast-4bit.env` alone and say so.

### The patched recipes (optional)

```bash
docker build -t qwen4-fast:dev .
prepare/calibrate_head.sh                                    # calibrated int4 head, on the CPU (untested, see below)
bench/field_report.sh recipes/multi-user.env
IMAGE=qwen4-fast:dev bench/field_report.sh recipes/fast-4bit-head.env

python3 prepare/hf_fetch.py RadixArk/Qwen4-35B-A3B-Dflash2 models/Qwen4-35B-A3B-Dflash2 --verify
bench/field_report.sh recipes/single-user.env
```

`multi-user.env` and `single-user.env` name the patched image themselves. `fast-4bit-head.env` and
`fast-24gb.env` do not, so pass `IMAGE=qwen4-fast:dev`. A recipe line wins over the environment:
`multi-user.env` and `single-user.env` always use the tag `qwen4-fast:dev`, whatever `IMAGE` is set to.

`prepare/calibrate_head.sh` has not been run end to end; the head used in our runs was built from the same
Hessian on the GPU ([log](../results/f03-gptq.log)). If the script fails for you, please report that.

The numbers on our card for these recipes were measured with the patch series mounted over the stock
image. Only one screening run went through the built image
([results/j01-24gb-patched-image](../results/j01-24gb-patched-image/bench.txt)). If the build or a patched
recipe fails for you, that is worth an issue by itself.

### More streams

The default ladder is 1, 2, 4 and 8 streams. For 16 to 64:

```bash
CONCS="1 16 32 64" bench/field_report.sh recipes/multi-user.env
CONCS="1 16 32 64" EXTRA_ARGS="--max-num-seqs 64" bench/field_report.sh recipes/fast-4bit.env
```

`multi-user.env` already sets 64 request slots. Other recipes need `--max-num-seqs 64`, or the extra
requests wait in the queue. A recipe line wins over the environment, so `EXTRA_ARGS` passed this way only
reaches recipes that have no `EXTRA_ARGS` line of their own. `single-user.env` and `fast-24gb.env` have
one, and the value from the environment is dropped without a message: copy the recipe and append to that
line instead.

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
| RTX 4090 and other 24 GB sm_89 cards | `IMAGE=qwen4-fast:dev bench/field_report.sh recipes/fast-24gb.env` | It has not been shown to fit. On our card under an emulated 23.0 GiB setting it started with a KV pool of 21k tokens (one 16k request, not four), `nvidia-smi` showed about 23.3 GiB for the server afterwards, and a memory trace of a second run peaked at 24.9 GiB ([README](../README.md#24-gb-cards)). Whether it starts on a real 24 GB card, and how many tokens of KV cache are left, is the open question. A failed start is the answer too. |
| L40S, RTX 6000 Ada (48 GB, sm_89) | `stock.env` and `fast-4bit.env`, then the patched recipes | The same code paths as ours. Does the gain over the stock recipe hold on an idle card, at another power limit, with another driver? |
| RTX 3090, A5000, A6000 (sm_86) | `fast-4bit.env` on a 48 GB card; on 24 GB the same as the 4090 row | Different kernels. Whether the load-time 4-bit formats run there at all is untested. |
| RTX 5090, RTX PRO 6000 (sm_120) | `stock.env` and `fast-4bit.env` | These cards have native 4-bit paths; this repository's flags may be slower than the stock recipe there. A measured loss is as useful as a win. The fused-kernel patch only acts on capability 8.9. |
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
