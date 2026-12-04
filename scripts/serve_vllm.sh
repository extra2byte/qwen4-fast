#!/bin/bash
# Start one vLLM server for Qwen4-35B-A3B in Docker and wait until it answers.
#
#   scripts/serve_vllm.sh                    # stock recipe: FP8 checkpoint, MTP-3 (the day-0 vLLM blog command)
#   SPEC=off scripts/serve_vllm.sh           # no speculation
#   IMAGE=qwen4-fast:dev scripts/serve_vllm.sh   # the patched image (docker build -t qwen4-fast:dev .)
#   scripts/serve_vllm.sh stop | logs | status
#
# OpenAI clients send reasoning_effort medium/minimal/max/none; Qwen4's chat template knows only xhigh/high/low/off
# and the server rejects anything else with a 400 before the model runs. --reasoning-effort-map rewrites them;
# medium -> high is what the template uses when no effort is given.
# One GPU runs one server: starting replaces a server this script started before (container $NAME).
# The port is published on loopback only. Docker publishes past the host firewall, so 0.0.0.0 would
# put an unauthenticated server on the network.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Machine-local settings (not committed), e.g. MODELS_DIR=/data/models. The environment still wins.
if [ -f "$REPO/local.env" ]; then
  while IFS='=' read -r k v; do [ -n "$k" ] && [ -z "${!k:-}" ] && export "$k=$v"; done < <(grep -vE '^\s*(#|$)' "$REPO/local.env")
fi
NAME=${NAME:-q4fast-vllm}
IMAGE=${IMAGE:-vllm/vllm-openai:qwen4}
MODELS_DIR=${MODELS_DIR:-$REPO/models}
MODEL=${MODEL:-Qwen4-35B-A3B-FP8}             # a directory under MODELS_DIR
SERVED=${SERVED:-Qwen/Qwen4-35B-A3B}
PORT=${PORT:-18040}
SPEC=${SPEC:-mtp}                             # mtp | off | a raw --speculative-config JSON
MTP_K=${MTP_K:-3}
KV_DTYPE=${KV_DTYPE:-nvfp4}
INDEXER_KV_DTYPE=${INDEXER_KV_DTYPE:-fp8}
MAX_LEN=${MAX_LEN:-auto}
GPU_UTIL=${GPU_UTIL:-}                        # empty: vLLM's default
RUST_FRONTEND=${RUST_FRONTEND:-1}
QUANT_CONFIG=${QUANT_CONFIG:-}                # JSON for --quantization-config (online targets), passed as one argument
VLLM_TREE=${VLLM_TREE:-}                      # a patched vllm package directory, mounted over the image's (development)
EXTRA_ARGS=${EXTRA_ARGS:-}                    # appended verbatim to `vllm serve`
EXTRA_ENV=${EXTRA_ENV:-}                      # "A=1 B=2": extra container environment
EXTRA_DOCKER=${EXTRA_DOCKER:-}                # extra `docker run` arguments (mounts for patched files)
CACHE_DIR=${CACHE_DIR:-$(dirname "$MODELS_DIR")/cache}   # /root/.cache in the container: compiled kernels survive a restart
WAIT_S=${WAIT_S:-1800}

case "${1:-start}" in
  stop)   docker rm -f "$NAME" >/dev/null 2>&1 || true; echo "stopped $NAME"; exit 0 ;;
  logs)   exec docker logs "${@:2}" "$NAME" ;;
  status) docker ps -a --filter "name=^${NAME}$" --format '{{.Names}}\t{{.Status}}'
          curl -sf -m 5 "http://127.0.0.1:$PORT/health" >/dev/null && echo "healthy on :$PORT" || echo "not answering on :$PORT"
          exit 0 ;;
  start)  ;;
  *)      echo "usage: $0 [start|stop|logs|status]"; exit 2 ;;
esac

[ -d "$MODELS_DIR/$MODEL" ] || { echo "no model directory $MODELS_DIR/$MODEL"; exit 1; }

case "$SPEC" in
  off) SPEC_ARGS=() ;;
  mtp) SPEC_ARGS=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP_K,\"index_share_for_mtp_iteration\":true}") ;;
  *)   SPEC_ARGS=(--speculative-config "$SPEC") ;;
esac

ENV_ARGS=(-e "VLLM_USE_RUST_FRONTEND=$RUST_FRONTEND")
for kv in $EXTRA_ENV; do ENV_ARGS+=(-e "$kv"); done
UTIL_ARGS=(); [ -n "$GPU_UTIL" ] && UTIL_ARGS=(--gpu-memory-utilization "$GPU_UTIL")
QUANT_ARGS=(); [ -n "$QUANT_CONFIG" ] && QUANT_ARGS=(--quantization-config "$QUANT_CONFIG")
TREE_ARGS=()
if [ -n "$VLLM_TREE" ]; then
  [ -f "$VLLM_TREE/__init__.py" ] || { echo "VLLM_TREE=$VLLM_TREE is not a vllm package directory"; exit 1; }
  PKG=$(docker run --rm --entrypoint python3 "$IMAGE" -c 'import os, vllm; print(os.path.dirname(vllm.__file__))' 2>/dev/null | tail -1)
  # Read-only, with the bytecode cache redirected: the container runs as root and must not write into the tree.
  TREE_ARGS=(-v "$VLLM_TREE:$PKG:ro" -e PYTHONPYCACHEPREFIX=/root/.cache/pycache)
fi

mkdir -p "$CACHE_DIR"
docker rm -f "$NAME" >/dev/null 2>&1 || true
# shellcheck disable=SC2086  # EXTRA_DOCKER and EXTRA_ARGS are word lists on purpose
docker run -d --name "$NAME" --gpus all --ipc=host --ulimit memlock=-1:-1 \
  -p "127.0.0.1:$PORT:8000" \
  -v "$MODELS_DIR:/models:ro" -v "$CACHE_DIR:/root/.cache" \
  "${ENV_ARGS[@]}" "${TREE_ARGS[@]}" $EXTRA_DOCKER \
  "$IMAGE" "/models/$MODEL" \
  --served-model-name "$SERVED" --host 0.0.0.0 --port 8000 \
  --trust-remote-code --enable-prefix-caching --max-model-len "$MAX_LEN" --disable-flashinfer-autotune \
  --kv-cache-dtype "$KV_DTYPE" --attention-config.indexer_kv_dtype "$INDEXER_KV_DTYPE" \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 \
  --reasoning-effort-map '{"medium":"high","minimal":"low","max":"xhigh","none":"off"}' \
  "${UTIL_ARGS[@]}" "${SPEC_ARGS[@]}" "${QUANT_ARGS[@]}" $EXTRA_ARGS >/dev/null

echo "started $NAME ($IMAGE, $MODEL, SPEC=$SPEC); waiting for :$PORT (up to ${WAIT_S}s)"
t0=$SECONDS
until curl -sf -m 5 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; do
  if [ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" != "true" ]; then
    echo "server exited during start; last log lines:"; docker logs --tail 60 "$NAME" 2>&1; exit 1
  fi
  [ $((SECONDS - t0)) -lt "$WAIT_S" ] || { echo "not healthy after ${WAIT_S}s"; docker logs --tail 40 "$NAME" 2>&1; exit 1; }
  sleep 5
done
echo "healthy after $((SECONDS - t0))s"
