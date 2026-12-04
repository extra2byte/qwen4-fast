#!/bin/bash
# Queue G: high concurrency with and without speculation on the 4-bit model with the calibrated int4 head.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(dirname "$HERE")"
export VLLM_TREE=${VLLM_TREE:?} CALIB=${CALIB:?} MODEL=Qwen4-35B-A3B-FP8 MAX_LEN=32768 CONCS="1 16 32 64" EXTRA_ARGS="--max-num-seqs 64"
export EXTRA_DOCKER="-v $CALIB:/calib:ro" EXTRA_ENV="VLLM_LM_HEAD_INT4_FILE=/calib/lm_head_int4_gptq.safetensors"
export QUANT_CONFIG='{"targets": {"re:.*\\.linear_attn\\.(in_proj_qkvz|in_proj_qkv|in_proj_z|out_proj)$": "nvfp4_weight_only", "re:.*\\.self_attn\\.(qkv_proj|q_proj|k_proj|v_proj|o_proj)$": "nvfp4_weight_only", "re:.*\\.self_attn\\.indexer\\.index_qk_proj$": "nvfp4_weight_only", "re:.*\\.mlp\\.experts.*": {"weight": "mxfp4", "activation": null}, "re:.*lm_head$": {"weight": "int4_per_group_32_asym"}}}'
run() { local label=$1; shift; echo "== $label $(date +%H:%M:%S)"; env "$@" "$HERE/run_experiment.sh" "$label" > "$REPO/results/$label.run.log" 2>&1; echo "   exit $? $(grep -E '^ROW C(16|32|64)' "$REPO/results/$label.run.log" | cut -c1-70 | tr '\n' ' ')"; }
run g01-nospec-head-gptq-c64 SPEC=off
run g02-mtp2-head-gptq-c64 SPEC='{"method":"mtp","num_speculative_tokens":2,"index_share_for_mtp_iteration":true}'
run g03-mtp1-head-gptq-c64 SPEC='{"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true}'
echo "queue G done $(date +%H:%M:%S)"
