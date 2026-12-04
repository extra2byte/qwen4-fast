#!/bin/bash
# Screening queue A: flag-only variants of the stock recipe on the official FP8 checkpoint (32k context).
# One server at a time; each line is one run_experiment.sh call. Waits for a baseline run to finish first.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$HERE")"
WAIT_FOR=${WAIT_FOR:-}
if [ -n "$WAIT_FOR" ]; then until grep -q '^exit ' "$WAIT_FOR" 2>/dev/null; do sleep 5; done; fi
export MAX_LEN=32768 SCREEN=1
MTP() { echo "{\"method\":\"mtp\",\"num_speculative_tokens\":$1,\"index_share_for_mtp_iteration\":true$2}"; }
run() { local label=$1; shift; echo "== $label $(date +%H:%M:%S)"; env "$@" "$HERE/run_experiment.sh" "$label" > "$REPO/results/$label.run.log" 2>&1; echo "   exit $? $(grep -E '^ROW' "$REPO/results/$label/bench.txt" 2>/dev/null | tail -2 | cut -c1-150 | tr '\n' ' ')"; }
run q01-nospec SPEC=off
run q04-mtp3-drafthead-nvfp4 SPEC="$(MTP 3 ',"draft_lm_head_quantization":"nvfp4"')"
run q03-mtp2 SPEC="$(MTP 2 '')"
run q05-mtp2-drafthead-nvfp4 SPEC="$(MTP 2 ',"draft_lm_head_quantization":"nvfp4"')"
echo "queue A done $(date +%H:%M:%S)"
