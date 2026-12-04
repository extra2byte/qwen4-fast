#!/usr/bin/env python3
"""Compare greedy outputs of two runs prompt by prompt. Stdlib only.

    compare_outputs.py results/<reference> results/<candidate>

Reads cohort_T0_*_c1.jsonl of both (written by q4bench.py --save-text) and reports, per prompt, whether
the text is identical and how far the common prefix runs. Speculative decoding verifies every token with
the target, so a greedy run with a drafter should reproduce the run without one. It does not do so bit for
bit: verifying several positions in one batch rounds differently from one position at a time, and a
near-tie can flip. One flip changes everything after it, so the measure of health is where the first
difference falls, not how much text differs: flips are spread anywhere in the output, a broken rollback
diverges early and on every prompt, into text that stops making sense.
"""
import glob
import json
import sys


def load(d):
    f = sorted(glob.glob(d.rstrip("/") + "/cohort_T0_*_c1.jsonl"))
    if not f:
        sys.exit(f"no greedy C1 rows in {d}")
    return {r["i"]: (r.get("_reasoning") or "") + "\x00" + (r.get("_text") or "") for r in map(json.loads, open(f[0]))}


def main():
    a, b = load(sys.argv[1]), load(sys.argv[2])
    same, fracs = 0, []
    for i in sorted(a):
        x, y = a[i], b.get(i, "")
        n = next((k for k, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))
        ident = x == y
        same += ident
        fracs.append(n / max(len(x), 1))
        print(f"prompt {i}: {'identical' if ident else f'first difference at char {n} of {len(x)} ({100 * n / max(len(x), 1):.0f}%)'}")
        if not ident and n < min(len(x), len(y)):
            print(f"    ref: ...{x[max(0, n - 40):n]!r} | {x[n:n + 40]!r}\n    new: ...{y[max(0, n - 40):n]!r} | {y[n:n + 40]!r}")
    print(f"SAME {same}/{len(a)} prompts identical; common prefix: mean {100 * sum(fracs) / len(fracs):.0f}%, min {100 * min(fracs):.0f}%")


if __name__ == "__main__":
    main()
