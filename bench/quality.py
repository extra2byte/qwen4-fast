#!/usr/bin/env python3
"""Quality battery against the running server: a fast server that emits garbage is worth nothing.

    quality.py <tag> [--url http://127.0.0.1:18040] [--gsm-n 200] [--ppl-only | --gsm-only] [--out results/x]

1. Perplexity over 1,200-character windows of held-out text: English (wikitext-2 test) and Python source
   (a pinned vLLM tree). Uses vLLM's prompt_logprobs, so it measures the weights that are loaded:
   a requantized trunk or head moves this number, speculation does not.
2. GSM8K exact match on the first N test questions, greedy, thinking off, 768 tokens. Same question
   wording and answer extraction as HyperQwen's bench/quality_battery.py, so the rows compare.

The GSM8K prompt, answer extraction and the perplexity request are adapted from HyperQwen's
bench/quality_battery.py (https://github.com/syv-ai/HyperQwen, Apache-2.0).

Data: bench/fetch_quality_data.py writes it to $QUALITY_DATA (default bench/quality-data). Stdlib only.
"""
import argparse
import json
import math
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))


def post(url, path, payload, timeout=1200):
    key = os.environ.get("OPENAI_API_KEY") or os.environ.get("VLLM_API_KEY") or "EMPTY"
    req = urllib.request.Request(url + path, data=json.dumps(payload).encode(),
                                 headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def windows(q):
    out = []
    txt = open(os.path.join(q, "wikitext2_test_head.txt"), encoding="utf-8").read()
    out += [("en", txt[i:i + 1200]) for i in range(0, min(len(txt), 40 * 1200), 1200)]
    code = json.load(open(os.path.join(q, "code_windows.json"), encoding="utf-8"))
    out += [("code", w) for w in code["windows"][:40]]
    return out, code.get("source", "?")


def ppl_one(url, model, item):
    lang, text = item
    r = post(url, "/v1/completions", {"model": model, "prompt": text, "max_tokens": 1, "temperature": 0,
                                      "prompt_logprobs": 0, "echo": False})
    lps = []
    for e in r["choices"][0]["prompt_logprobs"][1:]:  # the first position has no prediction
        if e is None:
            continue
        v = list(e.values())[0]  # prompt_logprobs=0: only the actual token is listed
        lps.append(v["logprob"] if isinstance(v, dict) else v)
    if any(lp != lp for lp in lps):
        raise RuntimeError("NaN in prompt_logprobs")
    return lang, sum(lps), len(lps)


def run_ppl(url, model, q):
    items, source = windows(q)
    with ThreadPoolExecutor(2) as ex:
        res = list(ex.map(lambda it: ppl_one(url, model, it), items))
    agg = {}
    for lang, s, n in res:
        a = agg.setdefault(lang, [0.0, 0])
        a[0] += s
        a[1] += n
    out = {lang: {"ppl": math.exp(-s / n), "tokens": n} for lang, (s, n) in agg.items()}
    ts, tn = sum(s for s, _ in agg.values()), sum(n for _, n in agg.values())
    out["all"] = {"ppl": math.exp(-ts / tn), "tokens": tn}
    out["code_source"] = source
    return out


def extract_num(s):
    m = re.findall(r"-?\d[\d,]*\.?\d*", s.replace("$", ""))
    return m[-1].replace(",", "") if m else None


def gsm_one(url, model, row):
    gold = row["answer"].split("####")[-1].strip().replace(",", "")
    r = post(url, "/v1/chat/completions", {
        "model": model,
        "messages": [{"role": "user", "content": row["question"] +
                      "\n\nSolve step by step, then give the final answer as 'Final answer: <number>'."}],
        "max_tokens": 768, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
    txt = r["choices"][0]["message"]["content"] or ""
    m = re.search(r"Final answer:\s*\**\s*\$?(-?[\d,]*\.?\d+)", txt)
    pred = m.group(1).replace(",", "") if m else extract_num(txt)
    try:
        ok = abs(float(pred) - float(gold)) < 1e-6
    except (TypeError, ValueError):
        ok = False
    return ok, r["usage"]["completion_tokens"], txt


def run_gsm(url, model, q, n, conc):
    rows = json.load(open(os.path.join(q, "gsm8k_test_300.json"), encoding="utf-8"))[:n]
    if not rows:
        sys.exit("no GSM8K questions; invalid quality run")
    with ThreadPoolExecutor(conc) as ex:
        res = list(ex.map(lambda r: gsm_one(url, model, r), rows))
    return {"acc": sum(ok for ok, _, _ in res) / len(res), "n": len(res),
            "mean_tokens": sum(t for _, t, _ in res) / len(res),
            "correct": [bool(ok) for ok, _, _ in res]}, [t for _, _, t in res]


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("tag")
    ap.add_argument("--url", default=os.environ.get("Q4_URL", "http://127.0.0.1:18040"))
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--ppl-only", action="store_true")
    mode.add_argument("--gsm-only", action="store_true")
    ap.add_argument("--gsm-n", type=int, default=200)
    ap.add_argument("--gsm-conc", type=int, default=16)
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    a = ap.parse_args()
    q = os.environ.get("QUALITY_DATA", os.path.join(HERE, "quality-data"))
    key = os.environ.get("OPENAI_API_KEY") or os.environ.get("VLLM_API_KEY") or "EMPTY"
    req = urllib.request.Request(a.url + "/v1/models", headers={"Authorization": "Bearer " + key})
    model = os.environ.get("Q4_MODEL") or json.load(urllib.request.urlopen(req, timeout=30))["data"][0]["id"]

    t0 = time.perf_counter()
    result = {"tag": a.tag, "model": model, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    if not a.gsm_only:
        result["ppl"] = run_ppl(a.url, model, q)
        p = result["ppl"]
        print(f"PPL en={p['en']['ppl']:.3f} code={p['code']['ppl']:.3f} all={p['all']['ppl']:.4f} "
              f"({p['all']['tokens']} tokens)", flush=True)
    answers = None
    if not a.ppl_only:
        result["gsm8k"], answers = run_gsm(a.url, model, q, a.gsm_n, a.gsm_conc)
        g = result["gsm8k"]
        print(f"GSM8K {100 * g['acc']:.1f}% of {g['n']} (mean {g['mean_tokens']:.0f} tokens)", flush=True)
    result["seconds"] = time.perf_counter() - t0
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"quality_{a.tag}.json"), "w") as f:
        json.dump(result, f, indent=1)
    if answers is not None:
        with open(os.path.join(a.out, f"quality_{a.tag}.gsm8k_answers.json"), "w") as f:
            json.dump(answers, f)
    print(f"wrote {os.path.join(a.out, f'quality_{a.tag}.json')} in {result['seconds']:.0f}s")


if __name__ == "__main__":
    main()
