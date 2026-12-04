#!/bin/bash
# Measure one recipe on your card and write a report you can paste into an issue.
#
#   bench/field_report.sh recipes/stock.env            # the reference
#   bench/field_report.sh recipes/fast-4bit.env   # the configuration under test
#   QUALITY=1 bench/field_report.sh recipes/fast-4bit.env   # + GSM8K, perplexity, long-context check (~10 min more)
#
# About 15 minutes per recipe, most of it unattended. Needs Docker with the NVIDIA runtime, the image
# vllm/vllm-openai:qwen4 and the checkpoint under MODELS_DIR (see README, "Quick start"); the patched recipes
# also need `docker build -t qwen4-fast:dev .` and prepare/calibrate_head.sh. Run each recipe on an
# otherwise idle GPU and say in the report if it was not.
#
# Writes field-reports/<gpu>-<recipe>-<date>/: report.md, the raw rows of every cohort and the server log.
# A run that fails to start is a result too: the report then holds the last lines of the server log.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(dirname "$HERE")"
RECIPE=${1:?usage: field_report.sh recipes/<name>.env}
[ -f "$RECIPE" ] || { echo "no such recipe: $RECIPE"; exit 2; }
while IFS='=' read -r k v; do [ -n "$k" ] && export "$k=$v"; done < <(grep -vE '^\s*(#|$)' "$RECIPE")

q() { nvidia-smi --query-gpu="$1" --format=csv,noheader,nounits | head -1 | sed 's/^ *//'; }
GPU=$(q name); SLUG=$(echo "$GPU" | tr -c 'A-Za-z0-9' '-' | sed 's/-\+/-/g; s/^-//; s/-$//')
NAME=$(basename "$RECIPE" .env); LABEL="$SLUG-$NAME-$(date +%Y%m%d-%H%M)"
OUT="$REPO/field-reports/$LABEL"; mkdir -p "$OUT"
USED_BEFORE=$(q memory.used)

OUT="$OUT" CONCS="${CONCS:-1 2 4 8}" "$REPO/scripts/run_experiment.sh" "$LABEL" > "$OUT/run.log" 2>&1
RC=$?

{
  echo "## Field report: $GPU, recipe \`$NAME\`"
  echo
  echo "| | |"
  echo "|---|---|"
  echo "| GPU | $GPU, $(q memory.total) MiB, compute capability $(q compute_cap 2>/dev/null || echo '?') |"
  echo "| GPUs in the box | $(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l) (this recipe uses the first) |"
  echo "| Power limit / driver | $(q power.limit) W / $(q driver_version) |"
  echo "| VRAM in use before the run | $USED_BEFORE MiB |"
  echo "| CPU / RAM | $(lscpu | sed -n 's/^Model name: *//p' | head -1), $(nproc) threads / $(free -g | awk '/^Mem:/{print $2}') GiB |"
  echo "| OS / container | $(. /etc/os-release 2>/dev/null; echo "${PRETTY_NAME:-?}")$(grep -qi microsoft /proc/version 2>/dev/null && echo ', WSL2') / $(docker --version 2>/dev/null | cut -d, -f1) |"
  echo "| Image | ${IMAGE:-vllm/vllm-openai:qwen4} $(docker image inspect -f '{{index .RepoDigests 0}}' "${IMAGE:-vllm/vllm-openai:qwen4}" 2>/dev/null | sed 's/.*@//' | cut -c1-19) |"
  echo "| Repo commit | $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null) |"
  echo "| Recipe | $(grep -vE '^\s*(#|$)' "$RECIPE" | tr '\n' ' ' | cut -c1-400) |"
  echo
  if [ $RC -ne 0 ]; then
    echo "**The run failed (exit $RC).** Last lines:"; echo; echo '```'; tail -25 "$OUT/run.log" | cut -c1-300; echo '```'
  else
    echo "Kept rows (pass 2 and the concurrency ladder; pass 1 is discarded, pass 3 shows the spread):"
    echo; echo '```'; grep -E '^# pass|^ROW' "$OUT/bench.txt" | cut -c1-200; echo '```'
    grep -hE '^PPL|^GSM8K|^NEEDLE|^LONG-PPL' "$OUT"/quality.txt "$OUT"/longctx.txt 2>/dev/null | sed 's/^/- /'
    grep -hE 'Model loading took|GPU KV cache size' "$OUT/server.log" 2>/dev/null | sed 's/.*\] /- /'
  fi
  echo
  echo "Anything else running on the GPU or the box during the run: (fill in)"
} > "$OUT/report.md"
sed -i "s#$HOME#~#g" "$OUT/report.md" "$OUT"/*.txt 2>/dev/null
echo "report: $OUT/report.md"; exit $RC
