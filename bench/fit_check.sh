#!/bin/bash
# Does this recipe fit this card? Start it, use it, and report the peak of device memory from before the
# start to the end, sampled every 250 ms: the peak is often during load, not while serving.
#
#   IMAGE=qwen4-fast:dev bench/fit_check.sh recipes/fast-24gb.env
#
# After the start it sends a small and a large image (skipped when the recipe turns images off), two
# concurrent answers and one prompt that fills 85% of the context (bench/fit_check.py). About 3 minutes on
# our card. With several NVIDIA GPUs it watches GPU_ID (default 0) and pins the server to that index; that
# path was not exercised, our machine has one GPU.
# Writes field-reports/fit-<gpu>-<recipe>-<date>/: fit.md (paste it into an issue), memtrace.txt, server.log.
# A start that dies with an out-of-memory error is a result too: fit.md then says where it died.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(dirname "$HERE")"
RECIPE=${1:?usage: fit_check.sh recipes/<name>.env}
[ -f "$RECIPE" ] || { echo "no such recipe: $RECIPE"; exit 2; }
while IFS='=' read -r k v; do [ -n "$k" ] && export "$k=$v"; done < <(grep -vE '^\s*(#|$)' "$RECIPE")
PORT=${PORT:-18040}; export PORT

GPU_ID=${GPU_ID:-0}
q() { nvidia-smi -i "$GPU_ID" --query-gpu="$1" --format=csv,noheader,nounits | head -1 | sed 's/^ *//'; }
if [ "$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)" -gt 1 ]; then
  export EXTRA_ENV="${EXTRA_ENV:-} CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU_ID"
fi
CNAME=${NAME:-q4fast-vllm}   # the container serve_vllm.sh starts
GPU=$(q name); SLUG=$(echo "$GPU" | tr -c 'A-Za-z0-9' '-' | sed 's/-\+/-/g; s/^-//; s/-$//')
RNAME=$(basename "$RECIPE" .env)
OUT="$REPO/field-reports/fit-$SLUG-$RNAME-$(date +%Y%m%d-%H%M)"; mkdir -p "$OUT"
BASE=$(q memory.used); TOTAL=$(q memory.total)
nvidia-smi -i "$GPU_ID" --query-gpu=memory.used --format=csv,noheader,nounits -lms 250 > "$OUT/memtrace.txt" 2>/dev/null & SMI=$!
trap 'kill $SMI 2>/dev/null; "$REPO/scripts/serve_vllm.sh" stop >/dev/null' EXIT

"$REPO/scripts/serve_vllm.sh" start > "$OUT/start.log" 2>&1; START_RC=$?
LOADED=$(wc -l < "$OUT/memtrace.txt")
USE_RC=-1
if [ $START_RC -eq 0 ]; then
  NOIMG=(); case "${EXTRA_ARGS:-}" in *'"image":0'*) NOIMG=(--no-image) ;; esac
  python3 "$HERE/fit_check.py" --url "http://127.0.0.1:$PORT" --max-len "${MAX_LEN:-16384}" "${NOIMG[@]}" 2>&1 | tee "$OUT/use.txt"
  USE_RC=${PIPESTATUS[0]}
fi
kill $SMI 2>/dev/null; docker logs "$CNAME" > "$OUT/server.log" 2>&1

{
  echo "## Fit check: $GPU ($TOTAL MiB, GPU $GPU_ID), recipe \`$RNAME\`"
  echo
  python3 - "$OUT/memtrace.txt" "$BASE" "$TOTAL" "$LOADED" <<'PY'
import sys
v = [int(x) for x in open(sys.argv[1]) if x.strip().isdigit()]
base, total, loaded = int(sys.argv[2]), int(sys.argv[3]), max(1, min(int(sys.argv[4]), len(v)))
g = lambda mib: f"{mib / 1024:.2f} GiB"
load, use = max(v[:loaded]) - base, (max(v[loaded:]) - base if v[loaded:] else 0)
print(f"- In use on the card before the start: {base} MiB")
print(f"- Peak while loading: **{g(load)}** above that")
print(f"- Peak while serving the test requests: **{g(use)}** above that")
print(f"- Highest reading on the card: {g(max(v))} of {g(total)} (free at the peak: {g(total - max(v))})")
PY
  case "$START_RC/$USE_RC" in
    0/0) echo "- Result: **started and served every test request**" ;;
    0/*) echo "- Result: **started, but a test request failed** (see below)" ;;
    *)   echo "- Result: **did not start**" ;;
  esac
  echo "- Image / repo commit: ${IMAGE:-vllm/vllm-openai:qwen4} / $(git -C "$REPO" describe --always --dirty 2>/dev/null)"
  echo "- Driver / OS: $(q driver_version) / $(. /etc/os-release 2>/dev/null; echo "${PRETTY_NAME:-?}")$(grep -qi microsoft /proc/version 2>/dev/null && echo ', WSL2')"
  grep -hE 'Model loading took|GPU KV cache size' "$OUT/server.log" 2>/dev/null | sed 's/.*\] /- /'
  echo; echo '```'
  if [ $START_RC -eq 0 ]; then cut -c1-220 "$OUT/use.txt"; else grep -iE 'out of memory|OOM|Error' "$OUT/server.log" | tail -8 | cut -c1-300; tail -5 "$OUT/start.log" | cut -c1-300; fi
  echo '```'
  echo
  echo "Anything else using the GPU (a desktop, a browser, another container): (fill in)"
} > "$OUT/fit.md"
sed -i "s#$HOME#~#g" "$OUT/fit.md" "$OUT"/*.log "$OUT"/*.txt 2>/dev/null
cat "$OUT/fit.md"; echo "report: $OUT/fit.md"
[ $START_RC -eq 0 ] && [ "$USE_RC" -eq 0 ]
