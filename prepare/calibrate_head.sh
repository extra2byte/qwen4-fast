#!/bin/bash
# Build the GPTQ-calibrated int4 lm_head from the Hessian in calib/ (340k of the model's own hidden states).
#   prepare/calibrate_head.sh            # writes $MODELS_DIR/q4fast/lm_head_int4_gptq.safetensors (294 MB)
# About a minute on the CPU; the recipes that use the calibrated head read it from that path.
# To capture your own Hessian instead, see the docstring of prepare/gptq_lm_head.py.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$REPO/local.env" ] && while IFS='=' read -r k v; do [ -n "$k" ] && [ -z "${!k:-}" ] && export "$k=$v"; done < <(grep -vE '^\s*(#|$)' "$REPO/local.env")
MODELS_DIR=${MODELS_DIR:-$REPO/models}; MODEL=${MODEL:-Qwen4-35B-A3B-FP8}; IMAGE=${IMAGE:-vllm/vllm-openai:qwen4}
[ -d "$MODELS_DIR/$MODEL" ] || { echo "no checkpoint at $MODELS_DIR/$MODEL"; exit 1; }
mkdir -p "$MODELS_DIR/q4fast"
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e CUDA_VISIBLE_DEVICES= --entrypoint python3 \
  -v "$REPO:/repo:ro" -v "$MODELS_DIR:/models" "$IMAGE" /repo/prepare/gptq_lm_head.py \
  --model "/models/$MODEL" --hessian /repo/calib --out /models/q4fast/lm_head_int4_gptq.safetensors
