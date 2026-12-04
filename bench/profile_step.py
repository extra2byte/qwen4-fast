#!/usr/bin/env python3
"""Take one torch-profiler trace of a decode on a running vLLM server. Stdlib only.

    profile_step.py --url http://127.0.0.1:18040 --trace-dir /path/on/host/traces
    profile_step.py ... --tokens 200 --prefix mtp2 --analyze       # then run analyze_trace.py on the trace
    profile_step.py ... --stop-only                                # a session was left open

The server must have been started with the profiler configured (the routes do not exist otherwise):
    EXTRA_ARGS="--profiler-config.profiler=torch --profiler-config.torch_profiler_dir=/traces \\
                --profiler-config.torch_profiler_with_stack=false"
    EXTRA_DOCKER="-v /path/on/host/traces:/traces"
    scripts/serve_vllm.sh

What it does, in order:
    1. warm: --warmup unprofiled requests with the very prompt and parameters of the profiled one. They
       compile what is still cold, fill the prefix cache (so the profiled request has almost no prefill),
       and the last one is the unprofiled reference for tok/s.
    2. POST /start_profile  {"profile_prefix": <prefix>, ...}
    3. ONE greedy (temperature 0) streaming request of --tokens tokens, concurrency 1.
    4. POST /stop_profile (always, also after an error). The server writes the trace while this call is
       open; it can take a while.
    5. prints profiled against unprofiled tok/s. The ratio is the price of the profiler (CUPTI records every
       kernel); absolute times in the trace are inflated by about that much.

The trace lands in the server's torch_profiler_dir as <prefix>_dp0_pp0_tp0_dcp0_ep0_rank0.<ns>.pt.trace.json.gz
(next to it <prefix>_...profiler_out.txt, torch's own table). With --trace-dir (the host side of that mount)
the script names the new file.
"""
import argparse
import glob
import http.client
import json
import os
import subprocess
import sys
import time
import urllib.parse

SPEC_DRAFTS = "vllm:spec_decode_num_drafts_total"
SPEC_ACCEPTED = "vllm:spec_decode_num_accepted_tokens_total"
FALLBACK_PROMPT = ("Explain how a modern SSD's flash translation layer works: mapping tables, garbage "
                   "collection, wear leveling, write amplification, and TRIM. Use headers and be thorough "
                   "but precise.")


def conn(url, timeout):
    u = urllib.parse.urlparse(url)
    cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
    return cls(u.hostname, u.port or (443 if u.scheme == "https" else 80), timeout=timeout)


def call(url, method, path, key, body=None, timeout=60):
    """(status, text) of one request; body is a JSON-able object or None."""
    c = conn(url, timeout)
    headers = {"Authorization": "Bearer " + key}
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    c.request(method, path, body=data, headers=headers)
    r = c.getresponse()
    text = r.read().decode(errors="replace")
    c.close()
    return r.status, text


def metrics(url, key):
    """{name: value summed over label sets}; {} when the server has no /metrics."""
    try:
        status, text = call(url, "GET", "/metrics", key)
    except OSError:
        return {}
    if status != 200:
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
    """Stream one chat completion and time it on the client (same definitions as bench/q4bench.py)."""
    c = conn(url, timeout)
    t0 = time.perf_counter()
    c.request("POST", "/v1/chat/completions", body=json.dumps(payload).encode(),
              headers={"Authorization": "Bearer " + key, "Content-Type": "application/json",
                       "Accept": "text/event-stream"})
    r = c.getresponse()
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {r.read(600).decode(errors='replace')}")
    t_first = t_last = None
    frames, usage, finish, done = 0, None, None, False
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
            if d.get("content") or d.get("reasoning_content") or d.get("reasoning"):
                now = time.perf_counter()
                if t_first is None:
                    t_first = now
                t_last = now
                frames += 1
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
    c.close()
    if not done:
        raise RuntimeError("stream closed before [DONE]")
    if t_first is None:
        raise RuntimeError("no tokens produced")
    tokens = (usage or {}).get("completion_tokens") or frames
    tpot = (t_last - t_first) / (tokens - 1) if tokens > 1 else float("nan")
    return {"tokens": tokens, "prompt_tokens": (usage or {}).get("prompt_tokens"), "finish": finish,
            "ttft_ms": (t_first - t0) * 1000, "decode_s": t_last - t_first, "tpot_ms": tpot * 1000,
            "tps": 1 / tpot if tpot == tpot and tpot > 0 else float("nan")}


def measured(url, key, payload, timeout):
    """one() plus the speculative-decoding counters around it: tokens per engine step, engine steps."""
    m0 = metrics(url, key)
    row = one(url, key, payload, timeout)
    m1 = metrics(url, key)
    drafts = m1.get(SPEC_DRAFTS, 0) - m0.get(SPEC_DRAFTS, 0)
    acc = m1.get(SPEC_ACCEPTED, 0) - m0.get(SPEC_ACCEPTED, 0)
    row["tok_per_step"] = (1 + acc / drafts) if drafts > 0 else None
    return row


def show(tag, r):
    tps = "-" if r["tok_per_step"] is None else f"{r['tok_per_step']:.2f}"
    step = "" if r["tok_per_step"] is None else f" | {r['tpot_ms'] * r['tok_per_step']:.2f} ms/step"
    print(f"{tag:10s} {r['tps']:7.1f} tok/s | TPOT {r['tpot_ms']:.3f} ms | tok/step={tps}{step} | "
          f"tokens={r['tokens']} prompt={r['prompt_tokens']} finish={r['finish']} TTFT={r['ttft_ms']:.0f} ms",
          flush=True)


def stop(url, key, timeout):
    t = time.perf_counter()
    status, text = call(url, "POST", "/stop_profile", key, timeout=timeout)
    if status != 200:
        raise RuntimeError(f"/stop_profile: HTTP {status}: {text[:300]}")
    return time.perf_counter() - t


def newest_trace(trace_dir, prefix, since, wait_s):
    """The trace this run wrote: a worker trace with our prefix, modified after `since`, size settled."""
    deadline = time.time() + wait_s
    last = None
    while True:
        files = [f for f in glob.glob(os.path.join(trace_dir, f"{prefix}_*.pt.trace.json*"))
                 if "async_llm" not in os.path.basename(f) and os.path.getmtime(f) >= since - 1]
        if files:
            f = max(files, key=os.path.getmtime)
            size = os.path.getsize(f)
            if last == (f, size) and size > 0:
                return f
            last = (f, size)
        if time.time() > deadline:
            return last[0] if last else None
        time.sleep(1.0)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:18040")
    ap.add_argument("--tokens", type=int, default=200, help="max_tokens of the profiled request")
    ap.add_argument("--prompts", default=os.path.join(here, "prompts_real.jsonl"))
    ap.add_argument("--prompt-index", type=int, default=1, help="line of --prompts to use (0-based)")
    ap.add_argument("--prompt", default="", help="use this text instead of a line of --prompts")
    ap.add_argument("--thinking", default="default", choices=["default", "off", "low", "high", "xhigh"])
    ap.add_argument("--ignore-eos", action="store_true", help="always produce exactly --tokens tokens")
    ap.add_argument("--warmup", type=int, default=2, help="unprofiled identical requests first (>= 1)")
    ap.add_argument("--prefix", default="step", help="profile_prefix: the trace file name starts with it")
    ap.add_argument("--max-iterations", type=int, default=None,
                    help="let the worker stop recording after this many engine steps (bounds the trace size)")
    ap.add_argument("--delay-iterations", type=int, default=None, help="skip this many engine steps first")
    ap.add_argument("--profiler-kwargs", default="",
                    help='JSON overrides for torch.profiler.profile, e.g. \'{"with_stack": true}\'')
    ap.add_argument("--trace-dir", default="", help="host directory mounted as the server's torch_profiler_dir")
    ap.add_argument("--analyze", action="store_true", help="run analyze_trace.py (beside this script) on the trace")
    ap.add_argument("--stop-only", action="store_true", help="only POST /stop_profile and exit")
    ap.add_argument("--timeout", type=float, default=1800)
    a = ap.parse_args()
    if a.warmup < 1:
        ap.error("--warmup must be at least 1: the last warm request is the unprofiled reference")

    key = os.environ.get("OPENAI_API_KEY") or os.environ.get("VLLM_API_KEY") or "EMPTY"
    if a.stop_only:
        print(f"/stop_profile returned after {stop(a.url, key, a.timeout):.1f} s")
        return
    status, _ = call(a.url, "GET", "/health", key, timeout=10)
    if status != 200:
        raise RuntimeError(f"GET /health: HTTP {status}")
    model = os.environ.get("Q4_MODEL") or json.loads(call(a.url, "GET", "/v1/models", key)[1])["data"][0]["id"]
    if a.prompt:
        prompt = a.prompt
    elif os.path.isfile(a.prompts):
        lines = [json.loads(x)["prompt"] for x in open(a.prompts) if x.strip()]
        prompt = lines[a.prompt_index % len(lines)]
    else:
        prompt = FALLBACK_PROMPT
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": a.tokens,
               "temperature": 0, "stream": True, "stream_options": {"include_usage": True}}
    if a.thinking != "default":
        payload["chat_template_kwargs"] = ({"enable_thinking": False} if a.thinking == "off"
                                           else {"reasoning_effort": a.thinking})
    if a.ignore_eos:
        payload["ignore_eos"] = True
    print(f"# {time.strftime('%Y-%m-%d %H:%M:%S')} {a.url} model={model} T=0 max_tokens={a.tokens} "
          f"thinking={a.thinking} prompt={prompt[:50]!r}...", flush=True)

    ref = None
    for i in range(a.warmup):
        ref = measured(a.url, key, payload, a.timeout)
        show(f"warm {i + 1}", ref)

    body = {"profile_prefix": a.prefix}
    if a.max_iterations is not None:
        body["max_iterations"] = a.max_iterations
    if a.delay_iterations is not None:
        body["delay_iterations"] = a.delay_iterations
    if a.profiler_kwargs:
        body["profiler_kwargs"] = json.loads(a.profiler_kwargs)
    t_start = time.time()
    status, text = call(a.url, "POST", "/start_profile", key, body=body, timeout=120)
    if status == 404:
        raise RuntimeError("POST /start_profile: 404. The server was started without a profiler; add "
                           "--profiler-config.profiler=torch --profiler-config.torch_profiler_dir=/traces "
                           "to EXTRA_ARGS and mount the directory (see the top of this file)")
    if status != 200:
        raise RuntimeError(f"POST /start_profile: HTTP {status}: {text[:400]}"
                           + ("  (a session left open? run with --stop-only)" if "already active" in text else ""))
    prof = err = None
    try:
        prof = measured(a.url, key, payload, a.timeout)
    except Exception as e:  # noqa: BLE001  the profiler must be stopped whatever happened
        err = e
    finally:
        stop_s = stop(a.url, key, a.timeout)
    if err is not None:
        raise RuntimeError(f"profiled request failed (profiler stopped): {err}")
    show("profiled", prof)
    slow = ref["tps"] / prof["tps"] if prof["tps"] == prof["tps"] and prof["tps"] > 0 else float("nan")
    print(f"profiler cost: x{slow:.2f} on TPOT ({ref['tps']:.1f} -> {prof['tps']:.1f} tok/s); "
          f"/stop_profile took {stop_s:.1f} s", flush=True)
    if prof["tokens"] != ref["tokens"] or (prof["tok_per_step"] or 0) != (ref["tok_per_step"] or 0):
        print("note: the profiled request did not take the same path as the warm one (tokens or tok/step "
              "differ); greedy output is not reproducible on this server, compare shares rather than totals")
    if slow == slow and slow > 1.3:
        print("note: the profiler slowed decoding by more than 30%. Kernel durations are still usable; gap "
              "sizes and the idle total are upper bounds.")

    trace = None
    if a.trace_dir:
        trace = newest_trace(a.trace_dir, a.prefix, t_start, 120)
        if trace is None:
            raise RuntimeError(f"no new {a.prefix}_*.pt.trace.json* in {a.trace_dir}: is it the host side of "
                               "the server's torch_profiler_dir mount?")
        print(f"trace: {trace}  ({os.path.getsize(trace) / 1e6:.1f} MB)")
    else:
        print(f"trace: in the server's torch_profiler_dir, named {a.prefix}_*rank0.<ns>.pt.trace.json.gz")
    analyzer = os.path.join(here, "analyze_trace.py")
    if a.analyze and trace:
        sys.stdout.flush()
        sys.exit(subprocess.call([sys.executable, analyzer, trace, "--json", trace.split(".pt.trace")[0] + ".steps.json"]))
    print(f"next: python3 {analyzer} {trace or a.trace_dir or '<trace dir>'}")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, KeyError, ValueError) as e:
        sys.exit(f"profile_step: {e}")
