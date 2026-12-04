#!/bin/bash
# Queue B: long-context reference on unquantized weights, then 4-bit experts on top of the 4-bit trunk.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(dirname "$HERE")"
[ -n "${WAIT_FOR:-}" ] && until grep -q '^exit ' "$WAIT_FOR" 2>/dev/null; do sleep 5; done
export MAX_LEN=32768 SCREEN=1 QUALITY=1 VLLM_TREE=${VLLM_TREE:?}
SPEC2='{"method":"mtp","num_speculative_tokens":2,"index_share_for_mtp_iteration":true,"draft_lm_head_quantization":"nvfp4"}'
TRUNK='"re:.*\\.linear_attn\\.(in_proj_qkvz|in_proj_qkv|in_proj_z|out_proj)$": "nvfp4_weight_only", "re:.*\\.self_attn\\.(qkv_proj|q_proj|k_proj|v_proj|o_proj)$": "nvfp4_weight_only", "re:.*\\.self_attn\\.indexer\\.index_qk_proj$": "nvfp4_weight_only"'
run() { local label=$1; shift; echo "== $label $(date +%H:%M:%S)"; env "$@" "$HERE/run_experiment.sh" "$label" > "$REPO/results/$label.run.log" 2>&1; echo "   exit $? $(grep -E '^ROW|PPL|GSM|NEEDLE' "$REPO/results/$label.run.log" | tail -6 | cut -c1-120 | tr '\n' ' ')"; }
run r01-ref-fp8-mtp2-drafthead4bit SPEC="$SPEC2"
run p03b-dense4bit-longctx SPEC="$SPEC2" QUANT_CONFIG="{\"targets\": {$TRUNK}}"
run p05-dense4bit-experts-mxfp4 SPEC="$SPEC2" QUANT_CONFIG="{\"targets\": {$TRUNK, \"re:.*\\\\.mlp\\\\.experts.*\": {\"weight\": \"mxfp4\", \"activation\": null}}}"
echo "queue B done $(date +%H:%M:%S)"
