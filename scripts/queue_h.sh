#!/bin/bash
# Queue H: fused hyper-connection cold bench (no server), one profiled no-speculation step, DFlash2 with a 4-bit drafter.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(dirname "$HERE")"
[ -n "${WAIT_FOR:-}" ] && until grep -q 'queue G done' "$WAIT_FOR" 2>/dev/null; do sleep 5; done
export VLLM_TREE=${VLLM_TREE:?} CALIB=${CALIB:?} TRACES=${TRACES:?} HC_TREE=${HC_TREE:?} MODEL=Qwen4-35B-A3B-FP8 MAX_LEN=32768
export QUANT_CONFIG='{"targets": {"re:.*\\.linear_attn\\.(in_proj_qkvz|in_proj_qkv|in_proj_z|out_proj)$": "nvfp4_weight_only", "re:.*\\.self_attn\\.(qkv_proj|q_proj|k_proj|v_proj|o_proj)$": "nvfp4_weight_only", "re:.*\\.self_attn\\.indexer\\.index_qk_proj$": "nvfp4_weight_only", "re:.*\\.mlp\\.experts.*": {"weight": "mxfp4", "activation": null}, "re:.*lm_head$": {"weight": "int4_per_group_32_asym"}}}'
echo "== hc cold bench $(date +%H:%M:%S)"
docker run --rm -i --gpus all --ipc=host --entrypoint python3 -e PYTHONPYCACHEPREFIX=/tmp/pyc -v "$HC_TREE:/usr/local/lib/python3.14/dist-packages/vllm:ro" vllm/vllm-openai:qwen4 - < "$REPO/experimental/hc_fused_coldbench.py" > "$REPO/results/h01-hc-fused-coldbench.txt" 2>&1; echo "   exit $?"; grep -vE "^\s*$|Warning|warn" "$REPO/results/h01-hc-fused-coldbench.txt" | tail -22 | cut -c1-170
echo "== profile $(date +%H:%M:%S)"
SPEC=off EXTRA_ARGS="--profiler-config.profiler=torch --profiler-config.torch_profiler_dir=/traces --profiler-config.torch_profiler_with_stack=false --profiler-config.torch_profiler_dump_cuda_time_total=false" EXTRA_DOCKER="-v $TRACES:/traces -v $CALIB:/calib:ro" EXTRA_ENV="VLLM_LM_HEAD_INT4_FILE=/calib/lm_head_int4_gptq.safetensors" "$HERE/serve_vllm.sh" start > "$REPO/results/h02-profile.run.log" 2>&1 \
 && python3 "$REPO/bench/q4bench.py" --url http://127.0.0.1:18040 -c 1 --temperature 0 --max-tokens 256 >> "$REPO/results/h02-profile.run.log" 2>&1 \
 && python3 "$REPO/bench/profile_step.py" --url http://127.0.0.1:18040 --trace-dir "$TRACES" --prefix nospec --tokens 200 --analyze > "$REPO/results/h02-profile-nospec.txt" 2>&1; echo "   exit $?"; "$HERE/serve_vllm.sh" stop >/dev/null
head -70 "$REPO/results/h02-profile-nospec.txt" | cut -c1-170
run() { local label=$1; shift; echo "== $label $(date +%H:%M:%S)"; env "$@" "$HERE/run_experiment.sh" "$label" > "$REPO/results/$label.run.log" 2>&1; echo "   exit $? $(grep -E '^ROW' "$REPO/results/$label.run.log" | tail -2 | cut -c1-150 | tr '\n' ' ')"; }
run h03-dflash2-draft4bit-head-gptq SCREEN=1 EXTRA_ARGS="--block-size 2304" EXTRA_DOCKER="-v $CALIB:/calib:ro" EXTRA_ENV="VLLM_LM_HEAD_INT4_FILE=/calib/lm_head_int4_gptq.safetensors" SPEC='{"method":"dflash","model":"/models/Qwen4-35B-A3B-Dflash2","num_speculative_tokens":7,"kv_cache_dtype":"bfloat16","rejection_sample_method":"block","draft_sample_method":"probabilistic","quantization_config":{"targets":{"re:^model\\.layers\\.\\d+\\.mlp\\.(gate_up_proj|gate_proj|up_proj|down_proj)$":"nvfp4_weight_only","re:^model\\.fc$":"nvfp4_weight_only"}}}'
grep -E "utils.py:418.*(DFlash|MarlinNvFp4)" "$REPO/results/h03-dflash2-draft4bit-head-gptq/server.log" 2>/dev/null | sed 's/.*418\] //' | cut -c1-150 | tail -4
echo "queue H done $(date +%H:%M:%S)"
