#!/usr/bin/env python3
"""Requests that push a running server to its memory peak. Used by bench/fit_check.sh. Stdlib only.

    fit_check.py [--url http://127.0.0.1:18040] [--max-len 16384] [--no-image]

In order: a small image, a large image (2048x1536, twice), two concurrent 512-token answers, and one prompt
that fills about 85% of the context with a line to find in the middle. Prints one line per step and exits
non-zero if any request fails, so the caller can tell "fits" from "fits until somebody uses it".
"""
import argparse
import base64
import json
import os
import struct
import sys
import time
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor

COLOURS = [(220, 40, 40), (40, 160, 60), (40, 80, 220), (240, 200, 40), (150, 60, 200), (240, 130, 30)]


def post(url, path, payload, timeout=900):
    key = os.environ.get("OPENAI_API_KEY") or "EMPTY"
    req = urllib.request.Request(url + path, data=json.dumps(payload).encode(),
                                 headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def png_grid(w, h, cols, rows):
    """A PNG of cols x rows coloured rectangles, written with zlib only."""
    lines = []
    for r in range(rows):
        line = b"".join(bytes(COLOURS[(r * cols + c) % len(COLOURS)]) * (w // cols) for c in range(cols))
        line += bytes(line[-3:]) * (w - len(line) // 3)
        lines.append(line)
    raw = b"".join(b"\x00" + lines[min(rows - 1, y * rows // h)] for y in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def chat(url, model, content, max_tokens):
    t0 = time.perf_counter()
    r = post(url, "/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": content}],
                                           "max_tokens": max_tokens, "temperature": 0,
                                           "chat_template_kwargs": {"enable_thinking": False}})
    m = r["choices"][0]["message"]
    return (m.get("content") or m.get("reasoning_content") or ""), r["usage"], time.perf_counter() - t0


def image_step(url, model, w, h, cols, rows):
    data = "data:image/png;base64," + base64.b64encode(png_grid(w, h, cols, rows)).decode()
    text, usage, took = chat(url, model, [{"type": "image_url", "image_url": {"url": data}},
                                           {"type": "text", "text": "How many coloured rectangles are in this image? "
                                            "Answer as rows x columns."}], 96)
    print(f"STEP image {w}x{h}: {usage['prompt_tokens']} prompt tokens, {took:.1f}s | {' '.join(text.split())[:80]}", flush=True)


def long_step(url, model, max_len):
    key = "7341-KAPPA-2096"
    line = "Entry {i}: the shipment left the depot on schedule and was signed for at the receiving dock. "
    target = int(max_len * 0.85)
    n = target // 12
    for _ in range(4):  # size the prompt with the server's own tokenizer
        body = [line.format(i=i) for i in range(n)]
        body.insert(n // 2, f"(Editor's note: the catalogue number of this ledger is {key}.) ")
        q = ("I am indexing the ledger below. Somewhere in it an editor's note gives a catalogue number. "
             "Reply with that catalogue number only.\n\n" + "".join(body))
        count = post(url, "/tokenize", {"model": model, "prompt": q})["count"]
        if 0.8 * max_len <= count <= 0.9 * max_len:
            break
        n = max(1, int(n * target / count))
    text, usage, took = chat(url, model, q, 48)
    ok = key in text
    print(f"STEP long prompt: {usage['prompt_tokens']} prompt tokens of {max_len}, {took:.1f}s, "
          f"line {'found' if ok else 'NOT found'} | {' '.join(text.split())[:60]}", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=os.environ.get("Q4_URL", "http://127.0.0.1:18040"))
    ap.add_argument("--max-len", type=int, default=16384)
    ap.add_argument("--no-image", action="store_true")
    a = ap.parse_args()
    key = os.environ.get("OPENAI_API_KEY") or "EMPTY"
    req = urllib.request.Request(a.url + "/v1/models", headers={"Authorization": "Bearer " + key})
    model = json.load(urllib.request.urlopen(req, timeout=30))["data"][0]["id"]
    if not a.no_image:
        image_step(a.url, model, 448, 448, 2, 2)
        image_step(a.url, model, 2048, 1536, 4, 3)
        image_step(a.url, model, 2048, 1536, 5, 4)
    prompts = ["Explain how a B-tree keeps itself balanced on insert, with a worked example.",
               "Write a Python function that merges overlapping intervals, then explain its complexity."]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(2) as ex:
        res = list(ex.map(lambda p: chat(a.url, model, p, 512), prompts))
    toks = sum(u["completion_tokens"] for _, u, _ in res)
    print(f"STEP two streams: {toks} tokens in {time.perf_counter() - t0:.1f}s "
          f"({toks / (time.perf_counter() - t0):.0f} tok/s together)", flush=True)
    ok = long_step(a.url, model, a.max_len)
    sys.exit(0 if ok else 3)


if __name__ == "__main__":
    main()
