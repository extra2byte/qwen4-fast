#!/bin/bash
# Queue D: int4 target lm_head on top of the 4-bit recipe; then the same inside a 24 GB budget.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(dirname "$HERE")"
[ -n "${WAIT_FOR:-}" ] && until grep -q '^exit ' "$WAIT_FOR" 2>/dev/null; do sleep 5; done
export VLLM_TREE=${VLLM_TREE:?} MODEL=Qwen4-35B-A3B-FP8
export SPEC='{"method":"mtp","num_speculative_tokens":2,"index_share_for_mtp_iteration":true}'
export QUANT_CONFIG='{"targets": {"re:.*\\.linear_attn\\.(in_proj_qkvz|in_proj_qkv|in_proj_z|out_proj)$": "nvfp4_weight_only", "re:.*\\.self_attn\\.(qkv_proj|q_proj|k_proj|v_proj|o_proj)$": "nvfp4_weight_only", "re:.*\\.self_attn\\.indexer\\.index_qk_proj$": "nvfp4_weight_only", "re:.*\\.mlp\\.experts.*": {"weight": "mxfp4", "activation": null}, "re:.*lm_head$": {"weight": "int4_per_group_32_asym"}}}'
run() { local label=$1; shift; echo "== $label $(date +%H:%M:%S)"; env "$@" "$HERE/run_experiment.sh" "$label" > "$REPO/results/$label.run.log" 2>&1; echo "   exit $? $(grep -E '^ROW|PPL|GSM|NEEDLE|ValueError|Error:' "$REPO/results/$label.run.log" | tail -6 | cut -c1-130 | tr '\n' ' ')"; }
run p10-fast4bit-head-int4 SCREEN=1 QUALITY=1 MAX_LEN=32768
run p11-head-int4-24gb-budget SCREEN=1 GPU_UTIL=0.485 MAX_LEN=16384 EXTRA_ARGS='--max-num-seqs 4 --limit-mm-per-prompt {"image":0,"video":0}'
echo "queue D done $(date +%H:%M:%S)"
