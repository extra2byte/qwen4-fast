#!/usr/bin/env python3
"""Where does a decode step go? Reads the Chrome trace the torch profiler (Kineto) writes for a vLLM worker
and accounts every engine step: wall time, time the GPU ran a kernel, time it did not, and which kernels and
which gaps make up each part. Stdlib only.

    analyze_trace.py <trace.json | trace.json.gz | directory>      # a directory: the newest worker trace in it
    analyze_trace.py traces/ --step-rows 20 --top 40 --json out.json
    analyze_trace.py traces/ --all-steps                           # include prefill and mixed steps
    analyze_trace.py traces/ --full-names                          # keep template arguments in kernel names

How a step is found. vLLM's worker wraps `execute_model` of every engine step in one
`torch.profiler.record_function` whose name starts with "execute_" (gpu_worker.annotate_profile:
"execute_context_<reqs>(<tokens>)_generation_<reqs>(<tokens>)"). Kineto writes it as a `user_annotation`
event. Step k is everything launched on the host between the start of annotation k and the start of
annotation k+1: the target forward (inside the annotation) and, after it, sampling, the output copy and the
drafter (`sample_tokens`, which the annotation does not cover).

How a kernel is given to a step. By its launch, not by its start time: a GPU activity carries the CUDA
correlation id of the runtime call that launched it (cudaLaunchKernel, or cudaGraphLaunch for every kernel of
a replayed graph), and that call has a host timestamp. This matters because vLLM schedules asynchronously:
the host can start step k+1 while the GPU still runs step k. A kernel whose launch call is not in the trace
(an "orphan") is given to the step whose host window contains its start, and the report says how many there
were.

Per step (times in ms):
    period   start of this step's first kernel to the start of the next step's first kernel: the step's wall
             time as the GPU sees it. Undefined for the last step, which is left out of the means.
    busy     length of the union of all kernel/memcpy/memset intervals of the step
    sumdur   plain sum of their durations (larger than busy when streams overlap)
    idle     period - busy = intra + tail
    intra    gaps between kernels inside the step (first kernel start to last kernel end, minus busy)
    tail     end of the step's last kernel to the start of the next step's first kernel: host-side time
             (output handling, scheduling, input preparation of the next step) during which the GPU has no
             work from this stream of steps
    launches GPU activities in the step; "graph" of them were replayed from a CUDA graph
    host     duration of the execute_ annotation on the host (the launch side of the target forward)

What the profiler cannot show inside a replayed CUDA graph: see the note printed with the report, or
CUDA_GRAPH_NOTE below.
"""
import argparse
import bisect
import collections
import glob
import gzip
import json
import os
import re
import statistics
import sys

GPU_CATS = {"kernel", "gpu_memcpy", "gpu_memset", "memcpy", "memset"}
RUNTIME_CATS = {"cuda_runtime", "cuda_driver", "runtime"}
HOST_CATS = {"cpu_op", "user_annotation", "cuda_runtime", "cuda_driver", "runtime", "python_function", "cuda_sync"}
ANNOT_CATS = {"user_annotation"}

CUDA_GRAPH_NOTE = """\
CUDA graphs. A replayed graph is one host call (cudaGraphLaunch); the kernels in it have no aten/Python
parent in the trace, only the graph launch. So for replayed kernels this report can say which kernel ran,
when, for how long, and what gap separated it from its neighbours, but not:
  - which module or layer launched it (no Python stack, no cpu_op): identical kernels from 81 layers are one
    name. Order within the step and `graph node id` (when Kineto writes it) are the only handles. To map a
    kernel to a layer, take a second trace with the graphs off (--compilation-config.cudagraph_mode=NONE),
    where every kernel has its cpu_op parent, and match by position in the step. That second trace is for
    names only: its timings are host-driven and say nothing about the replayed step.
  - why a gap between two replayed kernels exists. The host is not involved inside a replay, so an
    intra-graph gap is launch latency of the graph executor, a dependency edge, or a stream switch, not
    Python. The trace shows the gap, never its cause.
  - the true size of small gaps and of very short kernels. Kernel start/end come from CUPTI, which adds
    per-kernel bookkeeping; gaps of a few microseconds are at the resolution of the measurement, and CUPTI
    is known to slow graph replays down. Compare profile_step.py's profiled and unprofiled tok/s before
    reading absolute numbers; shares are more robust than totals.
  - weight traffic versus arithmetic inside a kernel: a kernel is one interval."""


def die(msg):
    sys.exit(f"analyze_trace: {msg}")


def pick_trace(path):
    """A file as given; for a directory the newest *.pt.trace.json[.gz], preferring worker traces."""
    if os.path.isfile(path):
        return path
    if not os.path.isdir(path):
        die(f"no such file or directory: {path}")
    files = [f for pat in ("*.pt.trace.json", "*.pt.trace.json.gz", "*.json", "*.json.gz")
             for f in glob.glob(os.path.join(path, pat))]
    if not files:
        die(f"no trace (*.pt.trace.json[.gz]) in {path}")
    # The Python frontend writes its own CPU-only trace (<host>_<pid>.async_llm...): never the one we want.
    worker = [f for f in files if "async_llm" not in os.path.basename(f)] or files
    return max(set(worker), key=os.path.getmtime)


def load(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        try:
            doc = json.load(f)
        except json.JSONDecodeError as e:
            die(f"{path} is not complete JSON ({e}); was the profiler stopped (/stop_profile) before reading?")
    events = doc.get("traceEvents") if isinstance(doc, dict) else doc
    if not isinstance(events, list):
        die(f"{path} has no traceEvents list")
    return doc if isinstance(doc, dict) else {}, events


# Same two special cases as vllm/benchmarks/forward/profile.py (short_name): a kernel named after a generic
# launcher keeps its first template argument, and CuTe DSL names drop their per-shape layout suffix.
GENERIC = re.compile(r"(^|::)(device_kernel|Kernel\d*|kernel|KernelWrapper)$")
CUTE_DSL_SUFFIX = re.compile(r"_object_at_|_tensorptr")


def _open_of(text, end, open_ch, close_ch):
    """Index of the bracket that opens the one closing at `end`; '<' matching skips parenthesised parts."""
    depth = parens = 0
    for i in range(end, -1, -1):
        ch = text[i]
        if open_ch == "<" and ch in "()":
            parens += 1 if ch == ")" else -1
            continue
        if parens:
            continue
        if ch == close_ch and not (ch == ">" and i > 0 and text[i - 1] == "-"):
            depth += 1
        elif ch == open_ch:
            depth -= 1
            if depth == 0:
                return i
    return -1


def first_template_arg(name):
    head = name.strip()
    if head.endswith(")"):
        head = head[: max(_open_of(head, len(head) - 1, "(", ")"), 0)].rstrip()
    if not head.endswith(">"):
        return ""
    start = _open_of(head, len(head) - 1, "<", ">")
    if start <= 0:
        return ""
    return re.split(r"[<>(,]", head[start + 1:-1], maxsplit=1)[0].strip().removeprefix("void ")


def strip_name(name):
    """'void ns::(anonymous namespace)::kern<int, Foo<3> >(int, float*)' -> 'ns::(anonymous namespace)::kern'."""
    if name.startswith("kernel_cutlass_"):
        return CUTE_DSL_SUFFIX.split(name, maxsplit=1)[0]
    base = _strip_name(name)
    if GENERIC.search(base):
        arg = first_template_arg(name)
        if arg:
            return f"{base}<{arg}>"
    return base


def _strip_name(name):
    out, depth, i, n = [], 0, 0, len(name)
    while i < n:
        c = name[i]
        if c == "<":
            # operator<, operator<<, operator<= are names, not template brackets
            head = "".join(out).rstrip()
            if depth == 0 and (head.endswith("operator") or head.endswith("operator<")):
                out.append(c)
            else:
                depth += 1
        elif c == ">":
            if depth > 0 and not (i > 0 and name[i - 1] == "-"):
                depth -= 1
            elif depth == 0:
                out.append(c)
        elif depth == 0:
            out.append(c)
        i += 1
    s = "".join(out).strip()
    # trailing parameter list, and a trailing cv/ref qualifier after it
    s = re.sub(r"\)\s*(const|volatile|&|&&|\s)*$", ")", s)
    if s.endswith(")"):
        d = 0
        for j in range(len(s) - 1, -1, -1):
            if s[j] == ")":
                d += 1
            elif s[j] == "(":
                d -= 1
                if d == 0:
                    if not s[:j].rstrip().endswith("operator"):
                        s = s[:j].rstrip()
                    break
    # leading return type: everything before the last space outside parentheses
    d, cut = 0, -1
    for j, c in enumerate(s):
        if c == "(":
            d += 1
        elif c == ")":
            d -= 1
        elif c == " " and d == 0:
            cut = j
    if cut >= 0 and not s[:cut].rstrip().endswith("operator"):
        s = s[cut + 1:]
    return s or name


def union_len(iv):
    """Length of the union of (start, end) intervals, and the merged list."""
    merged = []
    for a, b in sorted(iv):
        if merged and a <= merged[-1][1]:
            if b > merged[-1][1]:
                merged[-1][1] = b
        else:
            merged.append([a, b])
    return sum(b - a for a, b in merged), merged


def parse_annotation(name):
    """execute_context_1(27)_generation_0(0) or the detailed execute_<n>_context_1(sq..)_generation_1(sq..)."""
    m = re.search(r"context_(\d+)\((?:sq)?(\d+)[^)]*\)_generation_(\d+)\((?:sq)?(\d+)", name)
    if not m:
        return None
    c, ct, g, gt = map(int, m.groups())
    return {"ctx_reqs": c, "ctx_tokens": ct, "gen_reqs": g, "gen_tokens": gt}


def kind_of(info):
    if info is None:
        return "?"
    if info["ctx_reqs"] == 0 and info["gen_reqs"] > 0:
        return "decode"
    if info["gen_reqs"] == 0 and info["ctx_reqs"] > 0:
        return "prefill"
    if info["ctx_reqs"] == 0 and info["gen_reqs"] == 0:
        return "empty"
    return "mixed"


def num(v, default=0):
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


class Trace:
    def __init__(self, events, step_regex):
        self.gpu, self.runtime, self.host, self.annots, self.python = [], {}, [], [], []
        self.cats = collections.Counter()
        rx = re.compile(step_regex)
        for e in events:
            if not isinstance(e, dict) or e.get("ph") != "X":
                continue
            cat = str(e.get("cat", "")).lower()
            self.cats[cat] += 1
            ts, dur = e.get("ts"), e.get("dur", 0)
            if ts is None:
                continue
            ts, dur = float(ts), float(dur or 0)
            args = e.get("args") or {}
            name = str(e.get("name", ""))
            if cat in GPU_CATS:
                self.gpu.append({
                    "name": name, "cat": cat, "ts": ts, "end": ts + dur, "dur": dur,
                    "corr": args.get("correlation"), "stream": args.get("stream"),
                    "graph_node": num(args.get("graph node id")), "graph_id": num(args.get("graph id")),
                })
                continue
            if cat in HOST_CATS:
                h = {"name": name, "cat": cat, "ts": ts, "end": ts + dur, "dur": dur,
                     "pid": e.get("pid"), "tid": e.get("tid")}
                (self.python if cat == "python_function" else self.host).append(h)
                if cat in RUNTIME_CATS and args.get("correlation") is not None:
                    # the first event with a correlation id is the API call; keep the earliest
                    c = args["correlation"]
                    if c not in self.runtime or ts < self.runtime[c]["ts"]:
                        self.runtime[c] = h
                if cat in ANNOT_CATS and rx.search(name):
                    self.annots.append(h)
        self.gpu.sort(key=lambda k: (k["ts"], k["end"]))
        self.host.sort(key=lambda h: h["ts"])
        self.annots.sort(key=lambda h: h["ts"])


def build_steps(tr, gap_split_us):
    """Returns (steps, info): each step has its annotation (or None) and its GPU activities."""
    info = {"mode": "annotation", "orphans": 0, "before_first": 0, "by_launch": 0}
    steps = []
    if tr.annots:
        # Annotations can nest or repeat per thread only in exotic setups; keep the ones of the thread
        # that has the most, so a second process thread cannot double the step count.
        tids = collections.Counter((a["pid"], a["tid"]) for a in tr.annots)
        main = tids.most_common(1)[0][0]
        annots = [a for a in tr.annots if (a["pid"], a["tid"]) == main]
        info["annot_threads"] = len(tids)
        starts = [a["ts"] for a in annots]
        for a in annots:
            p = parse_annotation(a["name"])
            steps.append({"annot": a, "sig": a["name"], "parsed": p, "kind": kind_of(p), "k": [],
                          "host_start": a["ts"]})
        for k in tr.gpu:
            launch = tr.runtime.get(k["corr"]) if k["corr"] is not None else None
            if launch is not None:
                when, k["launch"] = launch["ts"], launch
                info["by_launch"] += 1
            else:
                when, k["launch"] = k["ts"], None
                info["orphans"] += 1
            i = bisect.bisect_right(starts, when) - 1
            if i < 0:
                info["before_first"] += 1
                continue
            steps[i]["k"].append(k)
    else:
        info["mode"] = "gap"
        cur, end = None, None
        for k in tr.gpu:
            k["launch"] = tr.runtime.get(k["corr"]) if k["corr"] is not None else None
            if cur is None or k["ts"] - end > gap_split_us:
                cur = {"annot": None, "sig": "(inferred)", "parsed": None, "kind": "?", "k": [],
                       "host_start": k["ts"]}
                steps.append(cur)
                end = k["end"]
            cur["k"].append(k)
            end = max(end, k["end"])
    for i, s in enumerate(steps):
        ks = s["k"]
        s["i"] = i
        s["n"] = len(ks)
        if not ks:
            s.update(first=None, last_end=None, busy=0.0, sumdur=0.0, span=0.0, merged=[])
            continue
        s["first"] = min(k["ts"] for k in ks)
        s["last_end"] = max(k["end"] for k in ks)
        s["busy"], s["merged"] = union_len([(k["ts"], k["end"]) for k in ks])
        s["sumdur"] = sum(k["dur"] for k in ks)
        s["span"] = s["last_end"] - s["first"]
        s["n_graph"] = sum(1 for k in ks if is_replayed(k))
        s["n_orphan"] = sum(1 for k in ks if k["launch"] is None)
        s["n_copy"] = sum(1 for k in ks if k["cat"] != "kernel")
        s["launch_calls"] = len({k["corr"] for k in ks if k["launch"] is not None})
        s["graph_launches"] = len({k["corr"] for k in ks
                                   if k["launch"] is not None and "GraphLaunch" in k["launch"]["name"]})
    # period / tail need the next step that has kernels
    for i, s in enumerate(steps):
        s["period"] = s["tail"] = s["host_period"] = None
        if s["n"] == 0:
            continue
        nxt = next((t for t in steps[i + 1:] if t["n"]), None)
        if nxt is not None and nxt is steps[i + 1]:
            s["period"] = nxt["first"] - s["first"]
            s["tail"] = nxt["first"] - s["last_end"]
            s["next_kind"] = nxt["kind"]
        if i + 1 < len(steps):
            s["host_period"] = steps[i + 1]["host_start"] - s["host_start"]
    return steps, info


def is_replayed(k):
    launch = k.get("launch")
    if launch is not None:
        return "GraphLaunch" in launch["name"]
    return True  # no launch call in the trace: nothing but a graph replay launches without one


def fmt_ms(us):
    return "     -" if us is None else f"{us / 1000:6.3f}"


def table(rows, header, aligns):
    widths = [max(len(str(r[i])) for r in [header] + rows) for i in range(len(header))]
    def line(r):
        return "  ".join(str(c).ljust(w) if a == "l" else str(c).rjust(w) for c, w, a in zip(r, widths, aligns))
    return "\n".join([line(header), "  ".join("-" * w for w in widths)] + [line(r) for r in rows])


def cut(s, n):
    return s if len(s) <= n else s[: n - 1] + "~"


def host_cover(host, gaps):
    """For each (g0, g1) gap, the shortest non-Python host event that covers most of it; sweep over time."""
    out = [None] * len(gaps)
    order = sorted(range(len(gaps)), key=lambda i: gaps[i][0])
    active, j = [], 0
    for gi in order:
        g0, g1 = gaps[gi]
        while j < len(host) and host[j]["ts"] < g1:
            active.append(host[j])
            j += 1
        active = [h for h in active if h["end"] > g0]
        best = None
        for h in active:
            if h["ts"] >= g1:
                continue
            ov = min(h["end"], g1) - max(h["ts"], g0)
            if ov >= 0.5 * (g1 - g0) and (best is None or h["dur"] < best["dur"]):
                best = h
        out[gi] = best
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("trace", help="trace .json / .json.gz, or the profiler's output directory")
    ap.add_argument("--step-regex", default=r"^execute_", help="user_annotation names that mark an engine step")
    ap.add_argument("--all-steps", action="store_true", help="tables over every step, not only decode steps")
    ap.add_argument("--skip", type=int, default=2, help="leave the first N selected steps out of the tables")
    ap.add_argument("--step-rows", type=int, default=0, help="print at most N per-step rows (0: all)")
    ap.add_argument("--top", type=int, default=30, help="rows of the kernel table")
    ap.add_argument("--top-gaps", type=int, default=20, help="rows of the gap table")
    ap.add_argument("--min-gap-us", type=float, default=0.0, help="ignore gaps at or below this in the gap table")
    ap.add_argument("--host-gap-us", type=float, default=20.0,
                    help="name the host event under gaps of at least this size")
    ap.add_argument("--gap-split-us", type=float, default=300.0,
                    help="without step annotations: a GPU-idle gap longer than this starts a new step")
    ap.add_argument("--python-frames", action="store_true",
                    help="name Python frames under gaps too (needs a trace taken with torch_profiler_with_stack)")
    ap.add_argument("--full-names", action="store_true", help="do not strip template arguments and parameters")
    ap.add_argument("--name-width", type=int, default=64)
    ap.add_argument("--json", default="", help="also write the numbers to this file")
    a = ap.parse_args()

    path = pick_trace(a.trace)
    doc, events = load(path)
    tr = Trace(events, a.step_regex)
    cache = {}

    def norm(name):
        if a.full_names:
            return name
        if name not in cache:
            cache[name] = strip_name(name)
        return cache[name]
    print(f"# trace {path}")
    meta = {k: doc[k] for k in ("vllm_version", "cuda_runtime_version", "cuda_driver_version", "cupti_version")
            if k in doc}
    devs = doc.get("deviceProperties") or []
    if devs:
        meta["gpu"] = devs[0].get("name")
    if meta:
        print("# " + "  ".join(f"{k}={v}" for k, v in meta.items()))
    print("# events by category: " + ", ".join(f"{c or '(none)'}={n}" for c, n in sorted(tr.cats.items())))
    if not tr.gpu:
        die("no GPU activity (cat kernel/gpu_memcpy/gpu_memset) in the trace: the profiler ran without the "
            "CUDA activity, or this is the frontend's CPU trace")

    steps, info = build_steps(tr, a.gap_split_us)
    if info["mode"] == "gap":
        print(f"WARNING: no user_annotation matches {a.step_regex!r} (CPU activity off?). Steps are INFERRED "
              f"from GPU-idle gaps > {a.gap_split_us:g} us; treat step boundaries as a guess.")
    print(f"engine steps found: {len(steps)}   GPU activities: {len(tr.gpu)}  "
          f"(given to a step by launch call: {info['by_launch']}, by start time: {info['orphans']}, "
          f"before the first step: {info['before_first']})")
    if info.get("annot_threads", 1) > 1:
        print(f"note: step annotations on {info['annot_threads']} threads; used the thread with the most")
    if info["mode"] == "annotation" and info["orphans"]:
        print(f"note: {info['orphans']} GPU activities have no launch call in the trace and were placed by "
              "their start time. With async scheduling a late kernel of step k can then be booked on step k+1.")

    sigs = collections.OrderedDict()
    for s in steps:
        d = sigs.setdefault((s["kind"], s["sig"]), [])
        d.append(s)
    print("\nstep kinds (annotation name: count, mean period ms, mean launches)")
    for (kind, sig), ss in sigs.items():
        per = [s["period"] for s in ss if s["period"] is not None]
        print(f"  {kind:7s} {cut(sig, 70):70s} x{len(ss):<4d} "
              f"{(statistics.mean(per) / 1000 if per else float('nan')):7.3f}  {statistics.mean(s['n'] for s in ss):8.1f}")

    def selected(s):
        if s["n"] == 0 or s["period"] is None:
            return False
        if a.all_steps or info["mode"] == "gap":
            return True
        return s["kind"] == "decode" and s.get("next_kind") == "decode"
    sel = [s for s in steps if selected(s)][a.skip:]
    if not sel:
        sel = [s for s in steps if s["n"] and s["period"] is not None]
        print("\nWARNING: no decode step with a decode successor after --skip; using every step with a period")
    if not sel:
        die("fewer than two steps with GPU activity: nothing to measure")

    # ---- per step -------------------------------------------------------------------------------------
    print(f"\nper step (ms). * = in the tables below ({len(sel)} steps: "
          f"{'all kinds' if a.all_steps else 'decode followed by decode'}, first {a.skip} skipped)")
    rows = []
    selset = {id(s) for s in sel}
    shown = steps if not a.step_rows else steps[: a.step_rows]
    for s in shown:
        if s["n"] == 0:
            rows.append([s["i"], s["kind"], "-", "-", "-", "-", "-", "-", 0, 0, 0,
                         fmt_ms(s["annot"]["dur"]) if s["annot"] else "-", ""])
            continue
        idle = None if s["period"] is None else s["period"] - s["busy"]
        rows.append([
            s["i"], s["kind"] + ("" if s["parsed"] is None else f"/{s['parsed']['gen_tokens'] or s['parsed']['ctx_tokens']}"),
            fmt_ms(s["period"]), fmt_ms(s["busy"]), fmt_ms(s["sumdur"]), fmt_ms(idle),
            fmt_ms(s["span"] - s["busy"]), fmt_ms(s["tail"]), s["n"], s["n_graph"], s["launch_calls"],
            fmt_ms(s["annot"]["dur"]) if s["annot"] else "-", "*" if id(s) in selset else "",
        ])
    print(table(rows, ["step", "kind/tok", "period", "busy", "sumdur", "idle", "intra", "tail", "launches",
                       "graph", "calls", "host", ""], "rlrrrrrrrrrrl"))
    if a.step_rows and len(steps) > a.step_rows:
        print(f"  ... {len(steps) - a.step_rows} more steps (--step-rows 0 prints all)")

    def stat(vals):
        vals = sorted(vals)
        q = lambda p: vals[min(len(vals) - 1, int(p * len(vals)))]
        return statistics.mean(vals), q(0.5), q(0.1), q(0.9)
    N = len(sel)
    period = statistics.mean(s["period"] for s in sel)
    busy = statistics.mean(s["busy"] for s in sel)
    summary = collections.OrderedDict()
    print(f"\nsummary over the {N} selected steps (ms: mean / median / p10 / p90)")
    for label, f in (
        ("period (wall)", lambda s: s["period"]),
        ("busy (union of kernels)", lambda s: s["busy"]),
        ("sum of kernel durations", lambda s: s["sumdur"]),
        ("idle = period - busy", lambda s: s["period"] - s["busy"]),
        ("  intra-step gaps", lambda s: s["span"] - s["busy"]),
        ("  tail: last kernel end -> next step's first kernel", lambda s: s["tail"]),
        ("host: execute_ annotation", lambda s: s["annot"]["dur"] if s["annot"] else 0.0),
        ("host period (annotation start to next)", lambda s: s["host_period"] or 0.0),
    ):
        m, med, p10, p90 = stat([f(s) for s in sel])
        summary[label.strip()] = {"mean_ms": m / 1000, "median_ms": med / 1000, "p10_ms": p10 / 1000, "p90_ms": p90 / 1000}
        share = f"{100 * m / period:5.1f}% of period" if period > 0 else ""
        print(f"  {label:52s} {m / 1000:7.3f} / {med / 1000:7.3f} / {p10 / 1000:7.3f} / {p90 / 1000:7.3f}   {share}")
    for label, f in (
        ("GPU activities (launches) per step", lambda s: s["n"]),
        ("  replayed from a CUDA graph", lambda s: s["n_graph"]),
        ("  memcpy/memset", lambda s: s["n_copy"]),
        ("host launch calls per step (a graph replay is one)", lambda s: s["launch_calls"]),
        ("  of which cudaGraphLaunch", lambda s: s["graph_launches"]),
    ):
        m = statistics.mean(f(s) for s in sel)
        summary[label.strip()] = m
        print(f"  {label:52s} {m:9.1f}")
    if period > 0:
        print(f"  steps/s = {1e6 / period:.1f}; tok/s = steps/s x tokens per step (profile_step.py prints that)")

    # ---- kernels --------------------------------------------------------------------------------------
    def label(k):
        return norm(k["name"]) if k["cat"] == "kernel" else f"[{k['cat']}] {k['name']}"
    agg = collections.defaultdict(lambda: [0, 0.0, 0, 0.0])  # calls, total dur, replayed, max dur
    streams = collections.Counter()
    for s in sel:
        for k in s["k"]:
            g = agg[label(k)]
            g[0] += 1
            g[1] += k["dur"]
            g[2] += is_replayed(k)
            g[3] = max(g[3], k["dur"])
            streams[k["stream"]] += k["dur"]
    print(f"\nkernels by total time, per step over {N} steps (names {'full' if a.full_names else 'without template arguments'})")
    rows, kjson = [], []
    order = sorted(agg.items(), key=lambda kv: -kv[1][1])
    cum = 0.0
    for name, (calls, tot, rep, mx) in order[: a.top]:
        cum += tot
        rows.append([cut(name, a.name_width), f"{calls / N:.1f}", f"{tot / calls:.1f}", f"{mx:.0f}",
                     f"{tot / N / 1000:.3f}", f"{100 * tot / N / period:.1f}", f"{100 * tot / N / busy:.1f}" if busy else "-",
                     f"{100 * cum / N / period:.1f}", f"{100 * rep / calls:.0f}"])
    for name, (calls, tot, rep, mx) in order:
        kjson.append({"name": name, "calls_per_step": calls / N, "mean_us": tot / calls, "max_us": mx,
                      "ms_per_step": tot / N / 1000, "share_of_period": tot / N / period, "replayed": rep / calls})
    print(table(rows, ["kernel", "calls/step", "mean us", "max us", "ms/step", "% period", "% busy", "cum %", "graph %"],
                "lrrrrrrrr"))
    if len(order) > a.top:
        rest = sum(v[1] for _, v in order[a.top:])
        print(f"  ... {len(order) - a.top} more names, {rest / N / 1000:.3f} ms/step together (--top)")
    if len(streams) > 1:
        print("  GPU time by stream: " + ", ".join(f"stream {st}: {d / N / 1000:.3f} ms/step"
                                                    for st, d in streams.most_common()))

    # ---- gaps -----------------------------------------------------------------------------------------
    gaps = []  # (g0, g1, prev name, next name, step)
    hist = collections.Counter()
    bounds = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
    for s in sel:
        ks = s["k"]
        cur_end, cur_name = None, None
        for k in ks:  # sorted by start
            if cur_end is not None and k["ts"] > cur_end:
                gaps.append((cur_end, k["ts"], cur_name, label(k), s))
            if cur_end is None or k["end"] >= cur_end:
                cur_end, cur_name = k["end"], label(k)
        if s["tail"] is not None and s["tail"] > 0:
            gaps.append((s["last_end"], s["last_end"] + s["tail"], cur_name, "<next step's first kernel>", s))
    for g0, g1, *_ in gaps:
        hist[bisect.bisect_left(bounds, g1 - g0)] += g1 - g0
    cnt = collections.Counter(bisect.bisect_left(bounds, g1 - g0) for g0, g1, *_ in gaps)
    print(f"\nidle time by gap size (GPU has no kernel running), per step; tail gaps included")
    rows = []
    for b in range(len(bounds) + 1):
        if not cnt[b]:
            continue
        lo = 0 if b == 0 else bounds[b - 1]
        label = f"{lo}-{bounds[b]} us" if b < len(bounds) else f">{bounds[-1]} us"
        rows.append([label, f"{cnt[b] / N:.1f}", f"{hist[b] / N / 1000:.3f}", f"{100 * hist[b] / N / period:.1f}"])
    print(table(rows, ["gap", "count/step", "ms/step", "% period"], "lrrr"))

    big = [(i, g) for i, g in enumerate(gaps) if g[1] - g[0] >= a.host_gap_us]
    hosts_for_gaps = sorted(tr.host + tr.python, key=lambda h: h["ts"]) if a.python_frames else tr.host
    cover = dict(zip([i for i, _ in big], host_cover(hosts_for_gaps, [(g[0], g[1]) for _, g in big])))
    gagg = collections.defaultdict(lambda: [0, 0.0, 0.0, collections.Counter()])
    for i, (g0, g1, p, nx, s) in enumerate(gaps):
        if g1 - g0 <= a.min_gap_us:
            continue
        key = (p or "?", nx)
        g = gagg[key]
        g[0] += 1
        g[1] += g1 - g0
        g[2] = max(g[2], g1 - g0)
        if i in cover:
            h = cover[i]
            g[3]["(no host event)" if h is None else f"{h['cat']}:{norm(h['name'])}"] += 1
    print(f"\ngaps by the kernels around them, per step (host event named for gaps >= {a.host_gap_us:g} us)")
    rows, gjson = [], []
    gorder = sorted(gagg.items(), key=lambda kv: -kv[1][1])
    w = max(20, a.name_width // 2)
    for (p, nx), (c, tot, mx, hosts) in gorder[: a.top_gaps]:
        host = hosts.most_common(1)[0][0] if hosts else ""
        rows.append([cut(p, w), cut(nx, w), f"{c / N:.1f}", f"{tot / c:.1f}", f"{mx:.0f}", f"{tot / N / 1000:.3f}",
                     f"{100 * tot / N / period:.1f}", cut(host, 40)])
    for (p, nx), (c, tot, mx, hosts) in gorder:
        gjson.append({"after": p, "before": nx, "count_per_step": c / N, "mean_us": tot / c, "max_us": mx,
                      "ms_per_step": tot / N / 1000, "host": hosts.most_common(1)[0][0] if hosts else None})
    print(table(rows, ["after kernel", "before kernel", "n/step", "mean us", "max us", "ms/step", "% period",
                       "host during the gap"], "llrrrrrl"))
    if len(gorder) > a.top_gaps:
        rest = sum(v[1] for _, v in gorder[a.top_gaps:])
        print(f"  ... {len(gorder) - a.top_gaps} more pairs, {rest / N / 1000:.3f} ms/step together (--top-gaps)")

    # ---- host -----------------------------------------------------------------------------------------
    # CUDA API calls on the host, per step: what the host spends launching and waiting.
    starts = [s["host_start"] for s in steps]
    sel_idx = {s["i"] for s in sel}
    hagg = collections.defaultdict(lambda: [0, 0.0])
    for h in tr.host:
        if h["cat"] not in RUNTIME_CATS and h["cat"] != "cuda_sync":
            continue
        i = bisect.bisect_right(starts, h["ts"]) - 1
        if i in sel_idx:
            g = hagg[f"{h['cat']}:{h['name']}"]
            g[0] += 1
            g[1] += h["dur"]
    hjson = []
    if hagg and info["mode"] == "annotation":
        print(f"\nCUDA API calls on the host, per step (by host window: annotation start to the next)")
        rows = []
        for name, (c, tot) in sorted(hagg.items(), key=lambda kv: -kv[1][1])[:15]:
            rows.append([cut(name, a.name_width), f"{c / N:.1f}", f"{tot / c:.1f}", f"{tot / N / 1000:.3f}"])
            hjson.append({"name": name, "calls_per_step": c / N, "mean_us": tot / c, "ms_per_step": tot / N / 1000})
        print(table(rows, ["call", "calls/step", "mean us", "ms/step"], "lrrr"))
        print("  A long cudaStreamSynchronize / cudaEventSynchronize / cudaMemcpy is the host waiting for the "
              "GPU, not host work.")

    replayed = statistics.mean(s["n_graph"] for s in sel)
    print()
    print(f"{replayed:.0f} of {statistics.mean(s['n'] for s in sel):.0f} GPU activities per step were replayed "
          "from CUDA graphs." if replayed else "No GPU activity in the selected steps came from a CUDA graph replay.")
    print(CUDA_GRAPH_NOTE)

    if a.json:
        with open(a.json, "w") as f:
            json.dump({"trace": path, "meta": meta, "mode": info["mode"], "steps_found": len(steps),
                       "steps_selected": N, "assignment": info, "summary": summary, "kernels": kjson,
                       "gaps": gjson, "host_calls": hjson,
                       "steps": [{"i": s["i"], "kind": s["kind"], "annotation": s["sig"],
                                  "period_us": s["period"], "busy_us": s["busy"], "sumdur_us": s["sumdur"],
                                  "intra_us": s["span"] - s["busy"], "tail_us": s["tail"], "launches": s["n"],
                                  "replayed": s.get("n_graph", 0), "launch_calls": s.get("launch_calls", 0),
                                  "host_us": s["annot"]["dur"] if s["annot"] else None,
                                  "selected": id(s) in selset} for s in steps]}, f, indent=1)
        print(f"\nwrote {a.json}")


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        pass
