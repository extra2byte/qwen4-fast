#!/bin/bash
# Queue E: close the gaps. No-speculation reference on the 4-bit weights (twice, to see how far two runs of
# the SAME configuration agree), then the full protocol for DFlash2 and for MTP-2 with the int4 head.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(dirname "$HERE")"
[ -n "${WAIT_FOR:-}" ] && until grep -q '^exit ' "$WAIT_FOR" 2>/dev/null; do sleep 5; done
export VLLM_TREE=${VLLM_TREE:?} MODEL=Qwen4-35B-A3B-FP8 MAX_LEN=32768
Q4='"re:.*\\.linear_attn\\.(in_proj_qkvz|in_proj_qkv|in_proj_z|out_proj)$": "nvfp4_weight_only", "re:.*\\.self_attn\\.(qkv_proj|q_proj|k_proj|v_proj|o_proj)$": "nvfp4_weight_only", "re:.*\\.self_attn\\.indexer\\.index_qk_proj$": "nvfp4_weight_only", "re:.*\\.mlp\\.experts.*": {"weight": "mxfp4", "activation": null}'
HEAD=', "re:.*lm_head$": {"weight": "int4_per_group_32_asym"}'
DF='{"method":"dflash","model":"/models/Qwen4-35B-A3B-Dflash2","num_speculative_tokens":7,"kv_cache_dtype":"bfloat16","rejection_sample_method":"block","draft_sample_method":"probabilistic"}'
M2='{"method":"mtp","num_speculative_tokens":2,"index_share_for_mtp_iteration":true}'
run() { local label=$1; shift; echo "== $label $(date +%H:%M:%S)"; env "$@" "$HERE/run_experiment.sh" "$label" > "$REPO/results/$label.run.log" 2>&1; echo "   exit $? $(grep -E '^ROW' "$REPO/results/$label.run.log" | tail -8 | cut -c1-105 | tr '\n' ' ')"; }
run e01-nospec-4bit SPEC=off QUANT_CONFIG="{\"targets\": {$Q4}}"
run e02-dflash2-4bit-full SPEC="$DF" EXTRA_ARGS="--block-size 2304" QUANT_CONFIG="{\"targets\": {$Q4}}"
run e03-mtp2-4bit-head-full SPEC="$M2" QUANT_CONFIG="{\"targets\": {$Q4$HEAD}}"
echo "queue E done $(date +%H:%M:%S)"
