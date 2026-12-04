#!/bin/bash
# One measured configuration, start to finish: start the server, warm it, run the cohorts, keep every log.
#
#   scripts/run_experiment.sh <label>                 # environment selects the configuration, see serve_vllm.sh
#   SPEC=off scripts/run_experiment.sh nospec
#   QUALITY=1 scripts/run_experiment.sh stock-mtp3    # also bench/quality.py (GSM8K 200 + perplexity)
#   KEEP=1 ...                                        # leave the server running afterwards
#
# Writes results/<label>/: env.txt (the configuration), server.log, bench.txt (the ROW lines) and the raw
# rows of every cohort. The first pass after a start is discarded: it includes kernel compilation and reads
# low. The numbers to quote are the ones of pass 2.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$HERE")"
LABEL=${1:?usage: run_experiment.sh <label>}
OUT=${OUT:-$REPO/results/$LABEL}
PORT=${PORT:-18040}
URL="http://127.0.0.1:$PORT"
CONCS=${CONCS:-"1 2 4 8"}
QUALITY=${QUALITY:-0}
KEEP=${KEEP:-0}
mkdir -p "$OUT"

{
  echo "label=$LABEL"
  echo "date=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "gpu=$(nvidia-smi --query-gpu=name,driver_version,power.limit --format=csv,noheader | head -1)"
  for v in IMAGE MODEL SPEC MTP_K KV_DTYPE INDEXER_KV_DTYPE MAX_LEN GPU_UTIL RUST_FRONTEND QUANT_CONFIG VLLM_TREE EXTRA_ARGS EXTRA_ENV EXTRA_DOCKER; do
    echo "$v=${!v-<default>}"
  done
} | sed -E -e 's#^VLLM_TREE=[^<].*#VLLM_TREE=patched tree (patches/series)#' -e 's#-v [^ ]*/([A-Za-z0-9_.-]+):/#-v <host>/\1:/#g' -e "s#$HOME#~#g" > "$OUT/env.txt"   # no machine paths in published results

# REUSE=1 measures a server that is already up instead of starting one.
if [ "${REUSE:-0}" = 1 ] && curl -sf -m 5 "$URL/health" >/dev/null 2>&1; then
  echo "reusing the server on :$PORT"
else
  PORT=$PORT "$HERE/serve_vllm.sh" start
fi
finish() {
  docker logs q4fast-vllm > "$OUT/server.log" 2>&1 || true
  [ "$KEEP" = 1 ] || "$HERE/serve_vllm.sh" stop
}
trap finish EXIT

B=(python3 "$REPO/bench/q4bench.py" --url "$URL")
if [ "${SCREEN:-0}" = 1 ]; then
  # Screening: one discarded cohort, then one kept cohort per sampling mode. Enough to rank configurations;
  # anything that gets published is re-run with the full protocol below.
  {
    echo "# $LABEL  $(date -u +%Y-%m-%dT%H:%M:%SZ)  (screening protocol)"
    echo "# pass 1 (discard: includes compilation)"
    "${B[@]}" -c 1 --temperature 0 --label "$LABEL pass1"
    echo "# pass 2 (keep)"
    "${B[@]}" -c 1 --out "$OUT" --save-text --label "$LABEL"
    "${B[@]}" -c 1 --temperature 0 --out "$OUT" --save-text --label "$LABEL"
  } 2>&1 | tee "$OUT/bench.txt"
else
  {
    echo "# $LABEL  $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "# pass 1 (discard: includes compilation)"
    "${B[@]}" -c 1 --label "$LABEL pass1"
    "${B[@]}" -c 1 --temperature 0 --label "$LABEL pass1"
    echo "# pass 2 (keep)"
    "${B[@]}" -c 1 --out "$OUT" --save-text --label "$LABEL"
    "${B[@]}" -c 1 --temperature 0 --out "$OUT" --save-text --label "$LABEL"
    for c in $CONCS; do
      [ "$c" = 1 ] && continue
      # 8 prompts: repeat the set so that c streams really run at once.
      "${B[@]}" -c "$c" --repeat $(( (c + 7) / 8 )) --out "$OUT" --label "$LABEL"
    done
    echo "# pass 3 (repeat of C1, to show the spread)"
    "${B[@]}" -c 1 --label "$LABEL pass3"
    "${B[@]}" -c 1 --temperature 0 --label "$LABEL pass3"
  } 2>&1 | tee "$OUT/bench.txt"
fi

nvidia-smi --query-gpu=memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader > "$OUT/gpu_after.txt"
if [ "$QUALITY" = 1 ]; then
  python3 "$REPO/bench/quality.py" "$LABEL" --url "$URL" --out "$OUT" 2>&1 | tee "$OUT/quality.txt"
  # The haystack must fit the context: about 4 characters per token, so 3 per token of MAX_LEN leaves room.
  LC=(); case "${MAX_LEN:-}" in ''|*[!0-9]*) ;; *) [ $((MAX_LEN * 3)) -lt 80000 ] && LC=(--chars $((MAX_LEN * 3)) --ppl-chars $((MAX_LEN * 2))) ;; esac
  python3 "$REPO/bench/longctx.py" "$LABEL" --url "$URL" --out "$OUT" "${LC[@]}" 2>&1 | tee "$OUT/longctx.txt"
fi
echo "results in $OUT"
