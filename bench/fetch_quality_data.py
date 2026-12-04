#!/usr/bin/env python3
"""Fetch the quality battery's data into bench/quality-data (or $QUALITY_DATA). Stdlib only.

    fetch_quality_data.py [--code-dir /path/to/vllm/v1/core]

- gsm8k_test_300.json      first 300 rows of openai/gsm8k main/test (MIT)
- wikitext2_test_head.txt  first 1,500 rows of Salesforce/wikitext wikitext-2-raw-v1 test (CC BY-SA)
- code_windows.json        up to 40 windows of 1,200 characters of Python source from --code-dir, at most
                           four per file, files in sorted order. Use one fixed tree for every arm you
                           compare: a different tree is a different perplexity.
The datasets come from the Hub's rows API as JSON, so no parquet reader is needed. Nothing here is
committed to the repo.
"""
import argparse
import glob
import json
import os
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))


def rows(dataset, config, split, n):
    out, off = [], 0
    while len(out) < n:
        url = (f"https://datasets-server.huggingface.co/rows?dataset={dataset}&config={config}"
               f"&split={split}&offset={off}&length=100")
        for attempt in range(6):
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    page = json.load(r)["rows"]
                break
            except OSError:
                time.sleep(2 + 2 * attempt)
        else:
            raise SystemExit(f"could not fetch {url}")
        if not page:
            break
        out += [x["row"] for x in page]
        off += 100
    return out[:n]


def code_windows(code_dir):
    out = []
    for path in sorted(glob.glob(os.path.join(code_dir, "**", "*.py"), recursive=True)):
        s = open(path, encoding="utf-8").read()
        for i in range(0, min(len(s), 4 * 1200), 1200):
            if len(s[i:i + 1200]) > 800:
                out.append(s[i:i + 1200])
        if len(out) >= 40:
            break
    return out[:40]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code-dir", default="")
    a = ap.parse_args()
    q = os.environ.get("QUALITY_DATA", os.path.join(HERE, "quality-data"))
    os.makedirs(q, exist_ok=True)
    gsm = os.path.join(q, "gsm8k_test_300.json")
    if not os.path.exists(gsm):
        json.dump(rows("openai/gsm8k", "main", "test", 300), open(gsm, "w"))
    wiki = os.path.join(q, "wikitext2_test_head.txt")
    if not os.path.exists(wiki):
        text = "".join(x["text"] for x in rows("Salesforce/wikitext", "wikitext-2-raw-v1", "test", 1500))
        open(wiki, "w", encoding="utf-8").write(text)
    if a.code_dir:
        w = code_windows(a.code_dir)
        if not w:
            raise SystemExit(f"no Python windows under {a.code_dir}")
        json.dump({"source": a.code_dir, "windows": w}, open(os.path.join(q, "code_windows.json"), "w"))
    print("quality data in", q, sorted(os.listdir(q)))


if __name__ == "__main__":
    main()
