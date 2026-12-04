#!/bin/bash
# Queue C: the 4-bit recipe under the full protocol with a concurrency ladder, then inside a 24 GB budget.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(dirname "$HERE")"
load() { while IFS='=' read -r k v; do [ -n "$k" ] && export "$k=$v"; done < <(grep -vE '^\s*(#|$)' "$1"); }
load "$REPO/recipes/fast-4bit.env"
run() { local label=$1; shift; echo "== $label $(date +%H:%M:%S)"; env "$@" "$HERE/run_experiment.sh" "$label" > "$REPO/results/$label.run.log" 2>&1; echo "   exit $? $(grep -E '^ROW' "$REPO/results/$label.run.log" | tail -9 | cut -c1-110 | tr '\n' ' ')"; }
run p06-fast4bit-full MAX_LEN=131072 CONCS="1 2 4 8 16 32 64" EXTRA_ARGS="--max-num-seqs 64"
run p07-fast4bit-24gb-budget SCREEN=1 GPU_UTIL=0.485 MAX_LEN=32768
echo "queue C done $(date +%H:%M:%S)"
