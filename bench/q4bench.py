#!/usr/bin/env python3
"""Engine-agnostic streaming benchmark for an OpenAI-compatible chat endpoint. Stdlib only.

    q4bench.py --url http://127.0.0.1:8000 --prompts bench/prompts_real.jsonl -c 1 --max-tokens 1024
    q4bench.py ... --temperature 0                      # greedy
    q4bench.py ... --thinking off                       # default: leave the model's default (thinking on)
    q4bench.py ... -c 1 -c 2 -c 4 -c 8 --out results/x  # one cohort per concurrency, raw rows in results/x/

The protocol is HyperQwen's real-prompt cohort (bench/run_benchmarks.sh there): the prompts in
prompts_real.jsonl, 1,024 output tokens, the model's default sampling unless --temperature is given, EOS not
ignored. What differs is the client: this one times the SSE stream itself, so the same file measures vLLM,
SGLang and llama.cpp, and it is a second clock beside `vllm bench serve`.

Per request, from the stream:
    ttft        first frame that carries text (answer or reasoning), from the moment the request was sent
    tokens      usage.completion_tokens of the final frame (reasoning tokens included); a server that sends
                no usage is counted by frames and the row says usage=frames
    tpot        (t_last - t_first) / (tokens - 1)            same definition as vllm bench serve
Per cohort:
    e2e         sum(tokens) / wall time of the cohort
    decode      C * 1000 / mean TPOT [ms]                    HyperQwen's "decode(C/meanTPOT)"
    tok/step    1 + accepted / drafts over the cohort, from /metrics when the server exposes vLLM's
                spec_decode counters ("-" otherwise)

A request that ends before [DONE], returns an error frame, or produces no tokens fails the cohort: a number
from an incomplete stream is not a measurement.
"""
import argparse
import hashlib
import http.client
import json
import os
import statistics
import sys
import threading
import time
import urllib.parse

SPEC_DRAFTS = "vllm:spec_decode_num_drafts_total"
SPEC_ACCEPTED = "vllm:spec_decode_num_accepted_tokens_total"
SPEC_DRAFT_TOKENS = "vllm:spec_decode_num_draft_tokens_total"
GEN_TOKENS = "vllm:generation_tokens_total"


def conn(url, timeout):
    u = urllib.parse.urlparse(url)
    cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
    return cls(u.hostname, u.port or (443 if u.scheme == "https" else 80), timeout=timeout)


def get(url, path, key, timeout=30):
    c = conn(url, timeout)
    c.request("GET", path, headers={"Authorization": "Bearer " + key})
    r = c.getresponse()
    body = r.read().decode(errors="replace")
    c.close()
    if r.status != 200:
        raise RuntimeError(f"GET {path}: HTTP {r.status}")
    return body


def metrics(url, key):
    """{name: value summed over label sets}; {} when the server has no /metrics."""
    try:
        text = get(url, "/metrics", key)
    except Exception:
        return {}
    out = {}
    for line in text.splitlines():
        if not line or line[0] == "#":
            continue
        head, _, rest = line.rpartition("} ") if "}" in line else line.partition(" ")
        name = head.split("{", 1)[0]
        try:
            out[name] = out.get(name, 0.0) + float(rest.split()[0])
        except (ValueError, IndexError):
            pass
    return out


def one(url, key, payload, timeout):
    """Stream one chat completion; returns the measured row or raises."""
    body = json.dumps(payload).encode()
    c = conn(url, timeout)
    t0 = time.perf_counter()
    c.request("POST", "/v1/chat/completions", body=body,
              headers={"Authorization": "Bearer " + key, "Content-Type": "application/json",
                       "Accept": "text/event-stream"})
    r = c.getresponse()
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {r.read(600).decode(errors='replace')}")
    t_first = t_last = None
    frames = 0
    usage = None
    finish = None
    answer, reasoning = [], []
    done = False
    while True:
        raw = r.readline()
        if not raw:
            break
        line = raw.strip()
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            done = True
            break
        f = json.loads(data)
        if "error" in f:
            raise RuntimeError(f"error frame: {f['error']}")
        if f.get("usage"):
            usage = f["usage"]
        for ch in f.get("choices") or []:
            d = ch.get("delta") or {}
            a = d.get("content") or ""
            th = d.get("reasoning_content") or d.get("reasoning") or ""
            if a or th:
                now = time.perf_counter()
                if t_first is None:
                    t_first = now
                t_last = now
                frames += 1
                answer.append(a)
                reasoning.append(th)
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
    c.close()
    if not done:
        raise RuntimeError("stream closed before [DONE]")
    if t_first is None:
        raise RuntimeError("no tokens produced")
    tokens = (usage or {}).get("completion_tokens")
    counted = "usage"
    if not tokens:
        tokens, counted = frames, "frames"
    text, think = "".join(answer), "".join(reasoning)
    tpot = (t_last - t_first) / (tokens - 1) if tokens > 1 else float("nan")
    return {
        "ttft_s": t_first - t0, "total_s": t_last - t0, "tokens": tokens, "counted": counted,
        "prompt_tokens": (usage or {}).get("prompt_tokens"), "frames": frames, "finish": finish,
        "tpot_ms": tpot * 1000, "stream_tps": 1 / tpot if tpot == tpot and tpot > 0 else float("nan"),
        "answer_chars": len(text), "reasoning_chars": len(think),
        "sha": hashlib.sha256((think + "\x00" + text).encode()).hexdigest()[:16],
        "_text": text, "_reasoning": think,
    }


def cohort(a, prompts, c, key, model):
    rows = [None] * len(prompts)
    errs = []
    it = iter(range(len(prompts)))
    lock = threading.Lock()

    def worker():
        while True:
            with lock:
                i = next(it, None)
            if i is None:
                return
            p = {"messages": [{"role": "user", "content": prompts[i]}], "max_tokens": a.max_tokens,
                 "stream": True, "stream_options": {"include_usage": True}}
            if model:
                p["model"] = model
            if a.temperature is not None:
                p["temperature"] = a.temperature
            if a.seed is not None:
                p["seed"] = a.seed + i
            if a.thinking != "default":
                p["chat_template_kwargs"] = ({"enable_thinking": False} if a.thinking == "off"
                                             else {"reasoning_effort": a.thinking})
            if a.ignore_eos:
                p["ignore_eos"] = True
            try:
                rows[i] = one(a.url, key, p, a.timeout)
                rows[i]["i"] = i
            except Exception as e:  # noqa: BLE001  one failure fails the cohort, with its reason
                errs.append(f"prompt {i}: {e}")

    m0 = metrics(a.url, key)
    t0 = time.perf_counter()
    ts = [threading.Thread(target=worker) for _ in range(c)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    wall = time.perf_counter() - t0
    m1 = metrics(a.url, key)
    if errs:
        raise RuntimeError("; ".join(errs))
    toks = sum(r["tokens"] for r in rows)
    tpots = [r["tpot_ms"] for r in rows if r["tpot_ms"] == r["tpot_ms"]]
    drafts = m1.get(SPEC_DRAFTS, 0) - m0.get(SPEC_DRAFTS, 0)
    acc = m1.get(SPEC_ACCEPTED, 0) - m0.get(SPEC_ACCEPTED, 0)
    dtok = m1.get(SPEC_DRAFT_TOKENS, 0) - m0.get(SPEC_DRAFT_TOKENS, 0)
    s = {
        "c": c, "n": len(rows), "wall_s": wall, "tokens": toks, "e2e_tps": toks / wall,
        "mean_tpot_ms": statistics.mean(tpots), "median_tpot_ms": statistics.median(tpots),
        "decode_tps": c * 1000 / statistics.mean(tpots),
        "stream_tps_min": min(r["stream_tps"] for r in rows), "stream_tps_max": max(r["stream_tps"] for r in rows),
        "mean_ttft_ms": 1000 * statistics.mean(r["ttft_s"] for r in rows),
        "tok_per_step": (1 + acc / drafts) if drafts > 0 else None,
        "draft_accept_rate": (acc / dtok) if dtok > 0 else None,
        "finish": sorted({str(r["finish"]) for r in rows}), "counted": sorted({r["counted"] for r in rows}),
    }
    return s, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=os.environ.get("Q4_URL", "http://127.0.0.1:8000"))
    ap.add_argument("--prompts", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts_real.jsonl"))
    ap.add_argument("-c", "--concurrency", type=int, action="append")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=None, help="omit to use the server's default sampling")
    ap.add_argument("--seed", type=int, default=None, help="request i is sent with seed+i")
    ap.add_argument("--thinking", default="default", choices=["default", "off", "low", "high", "xhigh"])
    ap.add_argument("--ignore-eos", action="store_true")
    ap.add_argument("--repeat", type=int, default=1, help="send the prompt set this many times per cohort")
    ap.add_argument("--warmup", type=int, default=0, help="unmeasured requests before the first cohort")
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default="", help="directory for raw rows (jsonl) and the cohort summaries")
    ap.add_argument("--save-text", action="store_true", help="keep the generated text in the raw rows")
    a = ap.parse_args()

    key = os.environ.get("OPENAI_API_KEY") or os.environ.get("VLLM_API_KEY") or "EMPTY"
    model = os.environ.get("Q4_MODEL") or json.loads(get(a.url, "/v1/models", key))["data"][0]["id"]
    prompts = [json.loads(line)["prompt"] for line in open(a.prompts) if line.strip()] * a.repeat
    tsel = "default" if a.temperature is None else f"{a.temperature:g}"
    tag = f"T={tsel} thinking={a.thinking} max_tokens={a.max_tokens}"
    print(f"# {time.strftime('%Y-%m-%d %H:%M:%S')} {a.url} model={model} {tag} prompts={len(prompts)} {a.label}", flush=True)
    for i in range(a.warmup):
        p = {"model": model, "messages": [{"role": "user", "content": prompts[i % len(prompts)]}],
             "max_tokens": min(256, a.max_tokens), "stream": True, "stream_options": {"include_usage": True}}
        one(a.url, key, p, a.timeout)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
    for c in a.concurrency or [1]:
        s, rows = cohort(a, prompts, c, key, model)
        tps = "-" if s["tok_per_step"] is None else f"{s['tok_per_step']:.2f}"
        print(f"ROW C{c} {tag} | e2e={s['e2e_tps']:.1f} tok/s | decode(C/meanTPOT)={s['decode_tps']:.1f} | "
              f"per-stream {s['stream_tps_min']:.1f}-{s['stream_tps_max']:.1f} | tok/step={tps} | "
              f"meanTTFT={s['mean_ttft_ms']:.0f} ms | tokens={s['tokens']} finish={','.join(s['finish'])} "
              f"count={','.join(s['counted'])}", flush=True)
        if a.out:
            name = f"cohort_T{tsel}_think-{a.thinking}_c{c}"
            with open(os.path.join(a.out, name + ".jsonl"), "w") as f:
                for r in rows:
                    f.write(json.dumps({k: v for k, v in r.items() if a.save_text or not k.startswith("_")}) + "\n")
            with open(os.path.join(a.out, name + ".summary.json"), "w") as f:
                json.dump({"label": a.label, "model": model, "url_path": "/v1/chat/completions",
                           "temperature": tsel, "thinking": a.thinking, "max_tokens": a.max_tokens,
                           "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **s}, f, indent=1)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, KeyError, ValueError) as e:
        sys.exit(f"q4bench: {e}")
