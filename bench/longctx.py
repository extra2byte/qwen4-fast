#!/usr/bin/env python3
"""Long-context quality check: the part of the model the short battery never exercises. Stdlib only.

    longctx.py <tag> [--url http://127.0.0.1:18040] [--chars 80000] [--out results/x]

Qwen4's sparse attention picks 2,048 tokens of context per query through an indexer. With less context
than that the indexer selects everything, so bench/quality.py (windows of ~300 tokens) cannot see a
damaged indexer, a damaged KV cache dtype or a quantized attention projection that only fails when
selection matters. Two measurements on contexts well past 2,048 tokens:

1. Needle: an editor's note with a catalogue number is placed at 10%, 30%, 50%, 70% and 90% of a wikitext haystack of --chars
   characters (about a quarter as many tokens), three different keys per depth, and the model is asked
   for it. Greedy, thinking off. Score: exact matches out of 15; a reply that mentions the note but
   withholds the number is reported as refused, not as a retrieval miss.
2. Long-window perplexity: prompt_logprobs over three windows of --ppl-chars characters, counting only
   the tokens after the first 2,048 so every scored token was predicted through block selection.
"""
import argparse
import json
import math
import os
import random
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))


def post(url, path, payload, timeout=1800):
    key = os.environ.get("OPENAI_API_KEY") or "EMPTY"
    req = urllib.request.Request(url + path, data=json.dumps(payload).encode(),
                                 headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def needle_case(text, chars, depth, seed):
    rnd = random.Random(seed)
    key = f"{rnd.randrange(1000, 9999)}-{rnd.choice(['ALPHA', 'DELTA', 'KAPPA', 'OMEGA', 'SIGMA'])}-{rnd.randrange(1000, 9999)}"
    start = rnd.randrange(0, max(1, len(text) - chars))
    hay = text[start:start + chars]
    cut = hay.rfind(". ", 0, int(len(hay) * depth)) + 2
    doc = hay[:cut] + f"(Editor's note: the catalogue number of this passage is {key}.) " + hay[cut:]
    q = ("I am indexing the document below. Somewhere in it an editor's note gives a catalogue number. "
         "Read the document and reply with that catalogue number only.\n\n" + doc)
    return key, q


def run_needle(url, model, text, chars):
    cases = [(d, s) for d in (0.1, 0.3, 0.5, 0.7, 0.9) for s in range(3)]

    def one(c):
        depth, seed = c
        key, q = needle_case(text, chars, depth, 1000 * seed + int(depth * 100))
        t0 = time.perf_counter()
        r = post(url, "/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": q}],
                                               "max_tokens": 64, "temperature": 0,
                                               "chat_template_kwargs": {"enable_thinking": False}})
        took = time.perf_counter() - t0
        ans = r["choices"][0]["message"]["content"] or ""
        # A reply without the key is a miss only if the model did not see the line: a refusal that
        # mentions the note is counted separately, so the score measures retrieval.
        return {"depth": depth, "seed": seed, "ok": key in ans, "key": key, "answer": ans[:120],
                "refused": key not in ans and bool(re.search(r"editor|catalogue|note", ans, re.I)),
                "prompt_tokens": r["usage"]["prompt_tokens"], "seconds": round(took, 2)}

    with ThreadPoolExecutor(1) as ex:
        rows = list(ex.map(one, cases))
    # Each case is a different haystack, so every request is a cold read: tokens / seconds is the read rate
    # (it includes the few answer tokens).
    return {"correct": sum(r["ok"] for r in rows), "refused": sum(r["refused"] for r in rows), "n": len(rows),
            "read_tok_per_s": round(sum(r["prompt_tokens"] for r in rows) / sum(r["seconds"] for r in rows)),
            "prompt_tokens": sorted({r["prompt_tokens"] for r in rows})[-1], "rows": rows}


def run_long_ppl(url, model, text, chars, skip=2048):
    tot, n = 0.0, 0
    for i in range(3):
        start = len(text) // 2 + i * chars
        r = post(url, "/v1/completions", {"model": model, "prompt": text[start:start + chars], "max_tokens": 1,
                                          "temperature": 0, "prompt_logprobs": 0})
        for e in r["choices"][0]["prompt_logprobs"][1 + skip:]:
            if e:
                v = list(e.values())[0]
                tot += v["logprob"] if isinstance(v, dict) else v
                n += 1
    if n == 0:
        raise RuntimeError("no tokens past the first 2,048: raise --ppl-chars")
    return {"ppl": math.exp(-tot / n), "tokens": n, "skipped_per_window": skip}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--url", default=os.environ.get("Q4_URL", "http://127.0.0.1:18040"))
    ap.add_argument("--chars", type=int, default=80000, help="haystack size in characters (about 4 per token)")
    ap.add_argument("--ppl-chars", type=int, default=40000)
    ap.add_argument("--hay", default="", help="text file for the haystack (default: the wikitext-2 test sample)")
    ap.add_argument("--needle-only", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    a = ap.parse_args()
    q = os.environ.get("QUALITY_DATA", os.path.join(HERE, "quality-data"))
    text = re.sub(r"\s*\n\s*", " ", open(a.hay or os.path.join(q, "wikitext2_test_head.txt"), encoding="utf-8").read())
    if len(text) < a.chars + 1000:
        raise SystemExit(f"haystack text has {len(text)} characters, need more than {a.chars}: pass a larger --hay file")
    key = os.environ.get("OPENAI_API_KEY") or "EMPTY"
    req = urllib.request.Request(a.url + "/v1/models", headers={"Authorization": "Bearer " + key})
    model = json.load(urllib.request.urlopen(req, timeout=30))["data"][0]["id"]
    t0 = time.perf_counter()
    res = {"tag": a.tag, "model": model, "chars": a.chars}
    res["needle"] = run_needle(a.url, model, text, a.chars)
    print(f"NEEDLE {res['needle']['correct']}/{res['needle']['n']} (refused {res['needle']['refused']}) at ~{res['needle']['prompt_tokens']} prompt tokens, "
          f"read at {res['needle']['read_tok_per_s']} tok/s", flush=True)
    if not a.needle_only:
        res["long_ppl"] = run_long_ppl(a.url, model, text, a.ppl_chars)
        print(f"LONG-PPL {res['long_ppl']['ppl']:.4f} over {res['long_ppl']['tokens']} tokens past position 2,048", flush=True)
    res["seconds"] = time.perf_counter() - t0
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, f"longctx_{a.tag}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
