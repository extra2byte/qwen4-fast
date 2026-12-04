#!/bin/bash
# Queue F: DFlash2 + int4 head under the full protocol with the quality battery (a broken rollback would show
# as collapsed GSM8K / needle scores); then calibrate the int4 lm_head with GPTQ and measure it.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(dirname "$HERE")"
export VLLM_TREE=${VLLM_TREE:?} MODEL=Qwen4-35B-A3B-FP8 MAX_LEN=32768
CALIB=${CALIB:-/data/hyperqwen/qwen4/calib}; MODELS=$(grep ^MODELS_DIR= "$REPO/local.env" | cut -d= -f2)
Q4='"re:.*\\.linear_attn\\.(in_proj_qkvz|in_proj_qkv|in_proj_z|out_proj)$": "nvfp4_weight_only", "re:.*\\.self_attn\\.(qkv_proj|q_proj|k_proj|v_proj|o_proj)$": "nvfp4_weight_only", "re:.*\\.self_attn\\.indexer\\.index_qk_proj$": "nvfp4_weight_only", "re:.*\\.mlp\\.experts.*": {"weight": "mxfp4", "activation": null}'
HEAD=', "re:.*lm_head$": {"weight": "int4_per_group_32_asym"}'
DF='{"method":"dflash","model":"/models/Qwen4-35B-A3B-Dflash2","num_speculative_tokens":7,"kv_cache_dtype":"bfloat16","rejection_sample_method":"block","draft_sample_method":"probabilistic"}'
M2='{"method":"mtp","num_speculative_tokens":2,"index_share_for_mtp_iteration":true}'
run() { local label=$1; shift; echo "== $label $(date +%H:%M:%S)"; env "$@" "$HERE/run_experiment.sh" "$label" > "$REPO/results/$label.run.log" 2>&1; echo "   exit $? $(grep -E '^ROW|^PPL|^GSM|^NEEDLE|^LONG' "$REPO/results/$label.run.log" | tail -12 | cut -c1-105 | tr '\n' ' ')"; }
run f01-dflash2-4bit-head-full QUALITY=1 SPEC="$DF" EXTRA_ARGS="--block-size 2304" QUANT_CONFIG="{\"targets\": {$Q4$HEAD}}"

echo "== capture $(date +%H:%M:%S)"
SPEC=off QUANT_CONFIG="{\"targets\": {$Q4}}" EXTRA_DOCKER="-v $CALIB:/calib" EXTRA_ENV="VLLM_LM_HEAD_CAPTURE_DIR=/calib/hessian" "$HERE/serve_vllm.sh" start > "$REPO/results/f02-capture.run.log" 2>&1 \
  && python3 "$REPO/prepare/build_draft_vocab.py" generate --url http://127.0.0.1:18040 --out "$CALIB/corpus.jsonl" --num 600 --conc 32 >> "$REPO/results/f02-capture.run.log" 2>&1
docker logs q4fast-vllm 2>&1 | grep -E "lm_head capture" | tail -2 | cut -c1-200
docker stop -t 120 q4fast-vllm >/dev/null 2>&1; docker logs q4fast-vllm 2>&1 | grep -E "lm_head capture" | tail -1 | cut -c1-200; docker rm -f q4fast-vllm >/dev/null 2>&1
echo "== gptq $(date +%H:%M:%S)"
docker run --rm --gpus all --entrypoint python3 -v "$REPO:/repo:ro" -v "$MODELS:/models:ro" -v "$CALIB:/calib" vllm/vllm-openai:qwen4 /repo/prepare/gptq_lm_head.py --model /models/Qwen4-35B-A3B-FP8 --hessian /calib/hessian --out /calib/lm_head_int4_gptq.safetensors > "$REPO/results/f03-gptq.log" 2>&1; echo "   gptq exit $?"; grep -vE "^\s*$|Warning|warn" "$REPO/results/f03-gptq.log" | tail -12 | cut -c1-200
run f04-mtp2-4bit-head-gptq SCREEN=1 QUALITY=1 SPEC="$M2" QUANT_CONFIG="{\"targets\": {$Q4$HEAD}}" EXTRA_DOCKER="-v $CALIB:/calib:ro" EXTRA_ENV="VLLM_LM_HEAD_INT4_FILE=/calib/lm_head_int4_gptq.safetensors"
grep -h "Loaded the .* int4 lm_head" "$REPO/results/f04-mtp2-4bit-head-gptq/server.log" | sed 's/.*\] //' | cut -c1-160
echo "queue F done $(date +%H:%M:%S)"
