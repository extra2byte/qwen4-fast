#!/bin/bash
# Queue I: fused hyper-connection kernels on the server (A/B), then the two candidate recipes under the full protocol.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(dirname "$HERE")"
export VLLM_TREE=${VLLM_TREE:?} CALIB=${CALIB:?} MODEL=Qwen4-35B-A3B-FP8 MAX_LEN=32768
export EXTRA_DOCKER="-v $CALIB:/calib:ro"
HEADFILE="VLLM_LM_HEAD_INT4_FILE=/calib/lm_head_int4_gptq.safetensors"
export QUANT_CONFIG='{"targets": {"re:.*\\.linear_attn\\.(in_proj_qkvz|in_proj_qkv|in_proj_z|out_proj)$": "nvfp4_weight_only", "re:.*\\.self_attn\\.(qkv_proj|q_proj|k_proj|v_proj|o_proj)$": "nvfp4_weight_only", "re:.*\\.self_attn\\.indexer\\.index_qk_proj$": "nvfp4_weight_only", "re:.*\\.mlp\\.experts.*": {"weight": "mxfp4", "activation": null}, "re:.*lm_head$": {"weight": "int4_per_group_32_asym"}}}'
M2='{"method":"mtp","num_speculative_tokens":2,"index_share_for_mtp_iteration":true}'
MS='{"method":"mtp","num_speculative_tokens":2,"index_share_for_mtp_iteration":true,"num_speculative_tokens_per_batch_size":[[1,16,2],[17,1024,1]]}'
DF='{"method":"dflash","model":"/models/Qwen4-35B-A3B-Dflash2","num_speculative_tokens":7,"kv_cache_dtype":"bfloat16","rejection_sample_method":"block","draft_sample_method":"probabilistic","quantization_config":{"targets":{"re:^model\\.layers\\.\\d+\\.mlp\\.(gate_up_proj|gate_proj|up_proj|down_proj)$":"nvfp4_weight_only","re:^model\\.fc$":"nvfp4_weight_only"}}}'
run() { local label=$1; shift; echo "== $label $(date +%H:%M:%S)"; env "$@" "$HERE/run_experiment.sh" "$label" > "$REPO/results/$label.run.log" 2>&1; echo "   exit $? $(grep -E '^ROW|^PPL|^GSM|^NEEDLE|^LONG' "$REPO/results/$label.run.log" | tail -${TAILN:-2} | cut -c1-112 | tr '\n' ' ')"; }
run i01-nospec-hcfused SCREEN=1 SPEC=off EXTRA_ENV="$HEADFILE VLLM_QWEN4_HC_FUSED_SM89=1"
run i02-mtp2-hcfused SCREEN=1 SPEC="$M2" EXTRA_ENV="$HEADFILE VLLM_QWEN4_HC_FUSED_SM89=1"
TAILN=12
run i03-dflash2-all-full QUALITY=1 SPEC="$DF" EXTRA_ARGS="--block-size 2304" EXTRA_ENV="$HEADFILE VLLM_QWEN4_HC_FUSED_SM89=1 VLLM_QWEN4_HC_FUSED_SM89_DOWN_MAX_M=8"
run i04-mtp-schedule-all-full QUALITY=1 CONCS="1 2 4 8 16 32 64" SPEC="$MS" EXTRA_ARGS="--max-num-seqs 64" EXTRA_ENV="$HEADFILE VLLM_QWEN4_HC_FUSED_SM89=1"
echo "queue I done $(date +%H:%M:%S)"
