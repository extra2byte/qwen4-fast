# Field tests

Every number in the README is one RTX 6000 Ada (48 GB, sm_89, 300 W). What these recipes do on any other
card is unknown until someone runs them there, so this is a protocol, not "try it and tell us".

```bash
python3 prepare/hf_fetch.py Qwen/Qwen4-35B-A3B-FP8 models/Qwen4-35B-A3B-FP8 --verify   # 60 GB
python3 bench/fetch_quality_data.py --code-dir "$(python3 -c 'import json; print(json.__path__[0])')"
bench/field_report.sh recipes/stock.env        # the reference, ~15 min
bench/field_report.sh recipes/fast-flags.env   # the configuration under test, ~15 min
```

Then open a "Field report" issue and paste the two `report.md` files. The script records the six things
that make two runs comparable (card, power limit, driver, OS or container, commit, recipe); say what it
cannot know: what else used the GPU, and whether you changed anything.

## What is worth your GPU hour

| card | why |
|---|---|
| RTX 4090, L40S (sm_89, same code paths as ours) | The closest match. Does the +45-49% over the stock recipe hold at a different bandwidth and power limit? The official checkpoint does not fit 24 GB, so a 4090 needs the 4-bit-expert recipe that is not written yet: say so in an issue if you want it first. |
| RTX 3090, A5000 (sm_86) | Different kernels. Whether load-time NVFP4 weights run through Marlin there at all is untested. |
| RTX 5090, RTX PRO 6000 (sm_120) | Native 4-bit paths exist there; this repo's flags may be slower than the stock recipe. A measured "it loses" is as useful as a win. |
| H100, H200, anything with 80 GB | The stock recipe at its intended context, which we cannot run. |

A report is listed with its raw rows and credit. Numbers from another client or another protocol are
welcome too and are listed as independent reports, not as table rows.

## Reading a report

- Quote the end-to-end rate for concurrency levels where requests queue (first token after seconds).
- Pass 1 after a start includes kernel compilation and reads low; the script discards it.
- `QUALITY=1` adds GSM8K (200), perplexity and the long-context check; run it at least once per recipe
  that changes weights (`fast-flags` does).
