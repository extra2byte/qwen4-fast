#!/usr/bin/env python3
"""Hyper-connection mix chain, unfused against the fused CuTe DSL kernels, cold and replayed as one CUDA graph.

    docker run --rm -i --gpus all --ipc=host --entrypoint python3 -e PYTHONPYCACHEPREFIX=/tmp/pyc \
      -v <patched vllm tree>/vllm:/usr/local/lib/python3.14/dist-packages/vllm:ro \
      vllm/vllm-openai:qwen4 - < experimental/hc_fused_coldbench.py

Needs the hc-fused-sm89 patch (the SM89 build of the down kernel) and a free GPU. It calls the kernels
directly, so VLLM_QWEN4_HC_FUSED_SM89 does not matter here.

One decode pass of Qwen4-35B-A3B runs 81 hyper-connection modules, each with its own down (272 x 8192) and up
(8192 x 256) BF16 matrix: 0.70 GB read once per pass. The sweep below does the same with 81 distinct weight
sets, so no matrix is in the L2 cache when its kernel runs, and it is captured in a CUDA graph as the server
does. Three chains per module, all starting from the normalised state xn [M, 8192]:

    unfused     F.linear(down) -> hc_silu -> F.linear(up) -> hc_gate_mix          4 launches (SM89 today)
    up fused    F.linear(down) -> hc_silu -> hc_up_gate_mix_small_m               3 launches
    both fused  hc_down_silu (FMA, SM89 build) -> hc_up_gate_mix_small_m          2 launches

The fifth launch of a module (combine + RMSNorm) is the same in all three and is left out. The last columns
say how far the fused results are from the unfused ones: the up kernel keeps the gate in FP32 where F.linear
rounds it to BF16, and both use an approximate reciprocal in the sigmoid, so a few BF16 ulps are expected and
a large number is a bug.
"""
import os
import time

import torch
import torch.nn.functional as F

from vllm.models.qwen4_exp.nvidia.ops.cute_dsl.hc_down_silu import hc_down_silu
from vllm.models.qwen4_exp.nvidia.ops.cute_dsl.hc_up_gate_mix_small_m import hc_up_gate_mix_small_m
from vllm.models.qwen4_exp.nvidia.ops.hc import hc_gate_mix, hc_silu

HIDDEN, RANK, HC, MODULES = 2048, 256, 4, 81
K = HC * HIDDEN
ROWS = RANK + HC + (-(RANK + HC)) % 16  # the merged down+inject weight is padded to 16 rows
if os.environ.get("DRY") == "1":
    raise SystemExit(f"imports ok; K={K} rows={ROWS}")

dev = torch.device("cuda:0")
print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), flush=True)
torch.manual_seed(0)
# Scales near the checkpoint's: activations of order 1 into the SiLU and the gate.
w_down = [torch.randn(ROWS, K, dtype=torch.bfloat16, device=dev) * 0.02 for _ in range(MODULES)]
w_up = [torch.randn(K, RANK, dtype=torch.bfloat16, device=dev) * 0.1 for _ in range(MODULES)]


def replay_time(build, reps=30):
    """build() runs the sweep once; capture it and time the replay."""
    build()  # compiles on first use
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


print(f"{'M':>3s} | {'unfused us':>10s} {'up fused':>9s} {'both fused':>10s}   per module, cold | "
      f"{'per pass ms':>11s} {'':>6s} {'':>6s} | max |diff| / mean |out|: up, both, inject logits")
for M in (1, 2, 3, 4, 8, 16):
    xn = torch.randn(M, K, dtype=torch.bfloat16, device=dev)
    out = {name: [None] * MODULES for name in ("unfused", "up", "both")}
    inj = {name: [None] * MODULES for name in ("unfused", "both")}

    def unfused():
        for i in range(MODULES):
            d = F.linear(xn, w_down[i])
            inj["unfused"][i] = d[:, RANK:RANK + HC]
            low = hc_silu(d[:, :RANK], HC)
            out["unfused"][i] = hc_gate_mix(xn, F.linear(low, w_up[i]), HC)

    def up_fused():
        for i in range(MODULES):
            low = hc_silu(F.linear(xn, w_down[i])[:, :RANK], HC)
            out["up"][i] = hc_up_gate_mix_small_m(low, xn, w_up[i])

    def both_fused():
        for i in range(MODULES):
            low, inj["both"][i] = hc_down_silu(xn, w_down[i], RANK, HC, sm90=False)
            out["both"][i] = hc_up_gate_mix_small_m(low, xn, w_up[i])

    t = {}
    for name, fn in (("unfused", unfused), ("up", up_fused), ("both", both_fused)):
        try:
            t[name] = replay_time(fn)
        except Exception as e:  # noqa: BLE001
            t[name] = float("nan")
            print(f"    {name} failed at M={M}: {type(e).__name__}: {str(e)[:300]}")
    ref = torch.stack(out["unfused"]).float()
    scale = ref.abs().mean().item()

    def err(a, b):
        if a[0] is None or b[0] is None:
            return float("nan")
        return (torch.stack(a).float() - torch.stack(b).float()).abs().max().item()

    e_up = err(out["up"], out["unfused"]) / scale
    e_both = err(out["both"], out["unfused"]) / scale
    e_inj = err(inj["both"], inj["unfused"]) / max(torch.stack(inj["unfused"]).float().abs().mean().item(), 1e-9)
    print(f"{M:3d} | {t['unfused'] / MODULES * 1e6:10.1f} {t['up'] / MODULES * 1e6:9.1f} {t['both'] / MODULES * 1e6:10.1f}"
          f"                    | {t['unfused'] * 1e3:11.2f} {t['up'] * 1e3:6.2f} {t['both'] * 1e3:6.2f} | "
          f"{e_up:.4f} {e_both:.4f} {e_inj:.4f}", flush=True)
print("weights per pass: %.2f GB; at 890 GB/s that alone is %.2f ms" % (
    MODULES * (ROWS * K + K * RANK) * 2 / 1e9, MODULES * (ROWS * K + K * RANK) * 2 / 890e9 * 1e3))
