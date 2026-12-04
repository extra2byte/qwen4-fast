#!/usr/bin/env python3
"""Count a draft vocabulary over the model's own outputs. Stdlib only.

    build_draft_vocab.py generate --url http://127.0.0.1:18040 --out corpus.jsonl [--conc 32] [--max-tokens 1024]
    build_draft_vocab.py count corpus.jsonl --rows 40960 --out draft_vocab_ids.json [--base other_ids.json]

generate sends a mix of prompts (GSM8K questions, summaries and continuations of wikitext passages, the
bench prompts, code tasks; thinking on for half of them) to a running server and stores the generated
token ids, which vLLM returns with `return_token_ids`. count ranks ids by frequency and writes the top
--rows of them, always keeping the control tokens (ids >= 248044), and prints the coverage: the share of
generated tokens that the list contains. A token outside the list can never be drafted, so coverage is
the ceiling on acceptance. --base fills the tail with ids from another list (most frequent first is not
known there, so they are only used once the counted ids run out).

The idea and the method follow HyperQwen's prepare/build_draft_vocab.py
(https://github.com/syv-ai/HyperQwen, Apache-2.0); this file is written for Qwen4.
"""
import argparse
import collections
import json
import os
import random
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
CONTROL_START = 248044
CODE_TASKS = [
    "Write a Python function that parses an ISO 8601 duration string into seconds, with tests.",
    "Implement a thread-safe bounded queue in C++17 and explain the design.",
    "Write a SQL query that returns the top 3 customers by revenue per month, and explain the window functions.",
    "Write a Rust function that merges overlapping intervals; include unit tests.",
    "Write a bash script that rotates log files older than 7 days and compresses them.",
    "Implement binary search over a rotated sorted array in TypeScript with edge cases covered.",
    "Write a Go HTTP middleware that rate-limits per client IP using a token bucket.",
    "Explain and fix the bug: `for i in range(len(xs)): if xs[i] % 2 == 0: del xs[i]`.",
]


def prompts(n, seed):
    rnd = random.Random(seed)
    q = os.path.join(os.path.dirname(HERE), "bench", "quality-data")
    out = []
    gsm = json.load(open(os.path.join(q, "gsm8k_test_300.json")))[200:]  # the first 200 are the quality battery
    out += [g["question"] for g in gsm]
    text = open(os.path.join(q, "wikitext2_test_head.txt"), encoding="utf-8").read()[40 * 1200:]
    for i in range(0, len(text) - 1500, 1500):
        p = text[i:i + 1500]
        out.append(rnd.choice(["Summarize the following text in detail:\n\n", "Continue this text in the same style:\n\n",
                               "List and explain the key facts in this text:\n\n",
                               "Translate this text into German, then into Turkish:\n\n"]) + p)
    out += [json.loads(line)["prompt"] for line in open(os.path.join(os.path.dirname(HERE), "bench", "prompts_real.jsonl"))]
    out += CODE_TASKS
    rnd.shuffle(out)
    return (out * (n // len(out) + 1))[:n]


def generate(a):
    key = os.environ.get("OPENAI_API_KEY") or "EMPTY"
    ps = prompts(a.num, a.seed)

    def one(item):
        i, p = item
        body = {"messages": [{"role": "user", "content": p}], "max_tokens": a.max_tokens, "seed": a.seed + i,
                "return_token_ids": True}
        if i % 2:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        req = urllib.request.Request(a.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                c = json.load(r)["choices"][0]
            return c.get("token_ids") or []
        except OSError as e:
            print("request failed:", e, file=sys.stderr)
            return []

    total = 0
    with ThreadPoolExecutor(a.conc) as ex, open(a.out, "a") as f:
        for ids in ex.map(one, enumerate(ps)):
            if ids:
                f.write(json.dumps(ids) + "\n")
                total += len(ids)
    print(f"{total} generated tokens appended to {a.out}")
    if not total:
        sys.exit("no token ids returned: the server must support return_token_ids")


def count(a):
    c = collections.Counter()
    for line in open(a.corpus):
        c.update(json.loads(line))
    total = sum(c.values())
    control = set(range(CONTROL_START, CONTROL_START + 34))
    ranked = [t for t, _ in c.most_common() if t not in control]
    keep = list(control) + ranked[:max(0, a.rows - len(control))]
    if a.base and len(keep) < a.rows:
        have = set(keep)
        keep += [t for t in json.load(open(a.base)) if t not in have][:a.rows - len(keep)]
    kept = set(keep)
    cov = sum(n for t, n in c.items() if t in kept) / total
    json.dump(sorted(kept), open(a.out, "w"))
    print(f"{total} tokens, {len(c)} distinct; kept {len(kept)} ids, coverage {100 * cov:.2f}% -> {a.out}")
    for rows in (16384, 32768, 40960, 65536, 98304):
        k = set(list(control) + ranked[:rows - len(control)])
        print(f"  counted-only coverage at {rows:6d} rows: {100 * sum(n for t, n in c.items() if t in k) / total:.2f}%")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--url", default="http://127.0.0.1:18040")
    g.add_argument("--out", required=True)
    g.add_argument("--num", type=int, default=2000)
    g.add_argument("--conc", type=int, default=32)
    g.add_argument("--max-tokens", type=int, default=1024)
    g.add_argument("--seed", type=int, default=0)
    c = sub.add_parser("count")
    c.add_argument("corpus")
    c.add_argument("--rows", type=int, default=40960)
    c.add_argument("--out", required=True)
    c.add_argument("--base", default="")
    a = ap.parse_args()
    generate(a) if a.cmd == "generate" else count(a)


if __name__ == "__main__":
    main()
