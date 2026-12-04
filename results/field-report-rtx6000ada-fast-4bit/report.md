## Field report: NVIDIA RTX 6000 Ada Generation, recipe `fast-4bit`

| | |
|---|---|
| GPU | NVIDIA RTX 6000 Ada Generation, 49140 MiB, compute capability 8.9 |
| GPUs in the box | 1 (this recipe uses the first) |
| Power limit / driver | 300.00 W / 615.71.09 |
| VRAM in use before the run | 3142 MiB |
| CPU / RAM | Intel(R) Xeon(R) Gold 5412U, 48 threads / 251 GiB |
| OS / container | Debian GNU/Linux 13 (trixie) / Docker version 29.8.1 |
| Image | vllm/vllm-openai:qwen4 sha256:63a160daa7b2 |
| Repo commit | 1154b2f |
| Recipe | MODEL=Qwen4-35B-A3B-FP8 MAX_LEN=32768 SPEC={"method":"mtp","num_speculative_tokens":2,"index_share_for_mtp_iteration":true,"draft_lm_head_quantization":"nvfp4"} QUANT_CONFIG={"targets": {"re:.*\\.linear_attn\\.(in_proj_qkvz|in_proj_qkv|in_proj_z|out_proj)$": "nvfp4_weight_only", "re:.*\\.self_attn\\.(qkv_proj|q_proj|k_proj|v_proj|o_proj)$": "nvfp4_weight_only", "re:.*\\.self_attn\\.indexer\\.index |

Kept rows (pass 2 and the concurrency ladder; pass 1 is discarded, pass 3 shows the spread):

```
# pass 1 (discard: includes compilation)
ROW C1 T=default thinking=default max_tokens=1024 | e2e=236.3 tok/s | decode(C/meanTPOT)=239.9 | per-stream 204.7-275.1 | tok/step=2.06 | meanTTFT=44 ms | tokens=7865 finish=length,stop count=usage
ROW C1 T=0 thinking=default max_tokens=1024 | e2e=250.4 tok/s | decode(C/meanTPOT)=253.5 | per-stream 221.6-278.6 | tok/step=2.19 | meanTTFT=38 ms | tokens=7876 finish=length,stop count=usage
# pass 2 (keep)
ROW C1 T=default thinking=default max_tokens=1024 | e2e=226.7 tok/s | decode(C/meanTPOT)=231.3 | per-stream 198.2-272.7 | tok/step=1.99 | meanTTFT=39 ms | tokens=7620 finish=length,stop count=usage
ROW C1 T=0 thinking=default max_tokens=1024 | e2e=244.6 tok/s | decode(C/meanTPOT)=248.7 | per-stream 201.2-279.4 | tok/step=2.15 | meanTTFT=38 ms | tokens=7682 finish=length,stop count=usage
ROW C16 T=default thinking=default max_tokens=1024 | e2e=1198.0 tok/s | decode(C/meanTPOT)=1420.7 | per-stream 80.3-106.2 | tok/step=2.00 | meanTTFT=203 ms | tokens=15520 finish=length,stop count=usag
ROW C32 T=default thinking=default max_tokens=1024 | e2e=1667.6 tok/s | decode(C/meanTPOT)=1942.3 | per-stream 55.1-69.8 | tok/step=2.05 | meanTTFT=269 ms | tokens=31184 finish=length,stop count=usage
ROW C64 T=default thinking=default max_tokens=1024 | e2e=1986.2 tok/s | decode(C/meanTPOT)=2589.1 | per-stream 35.8-70.2 | tok/step=2.03 | meanTTFT=1311 ms | tokens=62995 finish=length,stop count=usag
# pass 3 (repeat of C1, to show the spread)
ROW C1 T=default thinking=default max_tokens=1024 | e2e=231.2 tok/s | decode(C/meanTPOT)=234.2 | per-stream 203.4-269.1 | tok/step=2.04 | meanTTFT=40 ms | tokens=7916 finish=length,stop count=usage
ROW C1 T=0 thinking=default max_tokens=1024 | e2e=248.6 tok/s | decode(C/meanTPOT)=252.6 | per-stream 220.7-283.5 | tok/step=2.18 | meanTTFT=37 ms | tokens=7679 finish=length,stop count=usage
```
- Model loading took 22.55 GiB memory and 29.716807 seconds
- GPU KV cache size: 843,601 tokens, Maximum concurrency for 32,768 tokens per request: 25.74x

Anything else running on the GPU or the box during the run: (fill in)
