#!/usr/bin/env python3
"""Cold-cache small-M GEMM cost per weight format, replayed as one CUDA graph.

    docker run --rm -i --gpus all --ipc=host --entrypoint python3 vllm/vllm-openai:qwen4 - < experimental/gemm_coldbench.py

gemm_microbench.py calls one matrix in a loop, so a 17-34 MB matrix sits in the GPU's L2 cache and the
number says nothing about a decode step, where ~400 different matrices (4.6 GB in bf16) are each read once.
Here every shape gets enough distinct matrices to total ~3 GB, a sweep touches each once, and the sweep is
captured in a CUDA graph so host launch overhead is out of the picture (as it is in the server).
"""
import math
import time

import torch

from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    marlin_make_workspace_new, marlin_permute_scales)
from vllm.scalar_type import scalar_types

dev = torch.device("cuda:0")
print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), flush=True)
TOTAL = 3e9


def replay_time(build, reps=20):
    """build() runs the sweep once; capture it and time the replay."""
    build()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        build()
    torch.cuda.synchronize()
    best = 1e9
    for _ in range(reps):
        t = time.perf_counter()
        g.replay()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t)
    return best


def marlin_pack(K, N, bits, group, adtype):
    pack = 32 // bits
    q = torch.randint(-2**31, 2**31 - 1, (K // pack, N), dtype=torch.int32, device=dev)
    w = ops.gptq_marlin_repack(q, K, N, bits)
    del q
    s = marlin_permute_scales((torch.rand(K // group, N, device=dev) * 0.01 + 0.001).to(adtype), K, N, group)
    return w, s


adtype = torch.bfloat16
ws = marlin_make_workspace_new(dev)
zp = torch.empty(0, dtype=torch.int, device=dev)
shapes = [("GDN in_proj_qkv 2048->8192", 2048, 8192), ("proj 2048->4096", 2048, 4096),
          ("out_proj 4096->2048", 4096, 2048), ("HC/small 2048->512", 2048, 512), ("expert 2048->512 x3 (as 2048->1024)", 2048, 1024)]
print(f"{'shape':38s} {'M':>2s} {'n':>4s} | {'bf16 us':>8s} {'GB/s':>6s} | {'int8 us':>8s} {'int4 us':>8s}   per matrix, cold")
for name, K, N in shapes:
    dense_bytes = K * N * 2
    count = max(8, math.ceil(TOTAL / dense_bytes))
    Ws = [torch.randn(N, K, dtype=adtype, device=dev) * 0.02 for _ in range(count)]
    for M in (1, 4, 8):
        a = torch.randn(M, K, dtype=adtype, device=dev)
        outs = [None] * count

        def dense():
            for i in range(count):
                outs[i] = torch.nn.functional.linear(a, Ws[i])
        t_dense = replay_time(dense) / count
        res = {}
        for bits in (8, 4):
            packed = [marlin_pack(K, N, bits, 128, adtype) for _ in range(count)]
            wtype = scalar_types.uint4b8 if bits == 4 else scalar_types.uint8b128

            def mar():
                for i in range(count):
                    w, s = packed[i]
                    outs[i] = ops.marlin_gemm(a, None, w, None, s, None, zp, ws, wtype, M, N, K, False, True, False)
            try:
                res[bits] = replay_time(mar) / count
            except Exception as e:  # noqa: BLE001
                res[bits] = float("nan")
                print("   marlin", bits, "failed:", str(e)[:100])
            del packed
            torch.cuda.empty_cache()
        print(f"{name:38s} {M:2d} {count:4d} | {t_dense * 1e6:8.1f} {dense_bytes / t_dense / 1e9:6.0f} | "
              f"{res[8] * 1e6:8.1f} {res[4] * 1e6:8.1f}", flush=True)
    del Ws
    torch.cuda.empty_cache()
