#!/bin/bash
# First DFlash2 launch on the 4-bit trunk + experts (target lm_head left BF16): find the block size, then measure.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(dirname "$HERE")"
export VLLM_TREE=${VLLM_TREE:?} MODEL=Qwen4-35B-A3B-FP8 MAX_LEN=32768 SCREEN=1
export QUANT_CONFIG='{"targets": {"re:.*\\.linear_attn\\.(in_proj_qkvz|in_proj_qkv|in_proj_z|out_proj)$": "nvfp4_weight_only", "re:.*\\.self_attn\\.(qkv_proj|q_proj|k_proj|v_proj|o_proj)$": "nvfp4_weight_only", "re:.*\\.self_attn\\.indexer\\.index_qk_proj$": "nvfp4_weight_only", "re:.*\\.mlp\\.experts.*": {"weight": "mxfp4", "activation": null}, "re:.*lm_head$": {"weight": "int4_per_group_32_asym"}}}'
export SPEC='{"method":"dflash","model":"/models/Qwen4-35B-A3B-Dflash2","num_speculative_tokens":7,"kv_cache_dtype":"bfloat16","rejection_sample_method":"block","draft_sample_method":"probabilistic"}'
L=d02-dflash2-k7-head-int4
EXTRA_ARGS="--block-size 2304" "$HERE/run_experiment.sh" $L > "$REPO/results/$L.run.log" 2>&1; rc=$?
if [ $rc -ne 0 ]; then
  N=$(grep -oE "Setting attention block size to [0-9]+" "$REPO/results/$L.run.log" | tail -1 | grep -oE "[0-9]+$")
  [ -z "$N" ] && N=$(grep -oE "attention block size [0-9]+" "$REPO/results/$L.run.log" | tail -1 | grep -oE "[0-9]+$")
  echo "first launch failed (exit $rc), block size N=${N:-?}"; grep -vE "^\s*$" "$REPO/results/$L.run.log" | grep -E "Error|must divide" | sed 's/.*\] //' | tail -2 | cut -c1-300
  if [ -n "$N" ]; then M=$(( (N + 191) / 192 * 192 )); echo "retry with --block-size $M"; mv "$REPO/results/$L.run.log" "$REPO/results/$L.first.run.log"
    EXTRA_ARGS="--block-size $M" "$HERE/run_experiment.sh" $L > "$REPO/results/$L.run.log" 2>&1; rc=$?; fi
fi
echo "exit $rc"; grep -E "^ROW" "$REPO/results/$L.run.log" | cut -c1-170; grep -vE "^\s*$" "$REPO/results/$L.run.log" | grep -E "Error" | sed 's/.*\] //' | tail -3 | cut -c1-400
