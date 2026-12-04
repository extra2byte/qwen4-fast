#!/usr/bin/env python3
"""Micro-benchmark: what a small-M GEMM costs on this GPU per weight format.

Run inside the vLLM image (it uses vLLM's compiled kernels):
    docker run --rm -i --gpus all --ipc=host --entrypoint python3 vllm/vllm-openai:qwen4 - < experimental/gemm_microbench.py

A batch-1 decode step of Qwen4-35B-A3B is a few hundred GEMMs with 1-8 rows. This prints, for the matrix
shapes that occur in the model, the time of one call in bf16 (torch), Marlin int4 and Marlin int8, so the
question "does a requantized dense trunk pay on this card" has a number before any model code is touched.
Weights are random: only the time is meaningful.
"""
import time

import torch

from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    marlin_make_workspace_new, marlin_permute_scales)
from vllm.scalar_type import scalar_types

dev = torch.device("cuda:0")
print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), flush=True)


def bench(fn, iters):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    best = 1e9
    for _ in range(5):
        t = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        best = min(best, (time.perf_counter() - t) / iters)
    return best


def marlin(K, N, bits, group, adtype):
    pack = 32 // bits
    q = torch.randint(-2**31, 2**31 - 1, (K // pack, N), dtype=torch.int32, device=dev)
    w = ops.gptq_marlin_repack(q, K, N, bits)
    s = (torch.rand(K // group, N, device=dev) * 0.01 + 0.001).to(adtype)
    s = marlin_permute_scales(s, K, N, group)
    ws = marlin_make_workspace_new(dev)
    wtype = scalar_types.uint4b8 if bits == 4 else scalar_types.uint8b128
    zp = torch.empty(0, dtype=torch.int, device=dev)

    def call(a):
        return ops.marlin_gemm(a, None, w, None, s, None, zp, ws, wtype, a.shape[0], N, K, False, True, False)
    return call, w.numel() * 4 + s.numel() * 2


shapes = [("lm_head 2048->248320", 2048, 248320), ("GDN in_proj_qkv 2048->8192", 2048, 8192),
          ("proj 2048->4096", 2048, 4096), ("out_proj 4096->2048", 4096, 2048), ("small 2048->512", 2048, 512)]
for name, K, N in shapes:
    iters = 20 if N > 100000 else 300
    for adtype in (torch.bfloat16, torch.float16):
        W = torch.randn(N, K, dtype=adtype, device=dev) * 0.02
        rows = []
        for M in (1, 4, 8):
            a = torch.randn(M, K, dtype=adtype, device=dev)
            t_dense = bench(lambda: torch.nn.functional.linear(a, W), iters)
            cell = [f"M={M}: {str(adtype).split('.')[-1]} {t_dense * 1e6:8.1f} us"]
            for bits in (4, 8):
                try:
                    call, nbytes = marlin(K, N, bits, 128, adtype)
                    t = bench(lambda: call(a), iters)
                    cell.append(f"marlin-int{bits} {t * 1e6:8.1f} us ({nbytes / 1e6:.0f} MB)")
                except Exception as e:  # noqa: BLE001
                    cell.append(f"marlin-int{bits} failed: {str(e)[:60]}")
            rows.append(" | ".join(cell))
        print(f"{name}  [{W.numel() * 2 / 1e6:.0f} MB dense]")
        for r in rows:
            print("   ", r, flush=True)
        del W
        torch.cuda.empty_cache()
