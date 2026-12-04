#!/usr/bin/env python3
"""GPTQ-calibrate the int4 lm_head offline, in the layout vLLM's online int4 method produces. Needs torch and safetensors.

What: reads lm_head.weight (bf16, 248,320 x 2,048) from the checkpoint and the second moment H = X^T X of the lm_head
inputs, quantizes the head to asymmetric uint4 with one scale and zero point per 32 input channels, and writes
weight_packed (int32 [N, K/8], codes packed along K), weight_scale ([N, K/32], the weight's dtype) and weight_zero_point
(int32 [N/8, K/32], uint4 packed along N). Those are the tensors Int4PerGroup32AsymLMHeadMethod.quantize returns, so the
patched vLLM (patches/lm-head-capture-and-load.patch) loads the file with VLLM_LM_HEAD_INT4_FILE and Marlin runs it
unchanged.

Why: the online method rounds to nearest, which minimizes the error of the weights. What the model feels is the error of
the logits, E|x (W - Q)^T|^2 = trace((W - Q) H (W - Q)^T). GPTQ (Frantar et al., 2022) quantizes one input channel at a
time and moves the error it made onto the channels not yet quantized, weighted by the inverse of H. Measured before
this script: round-to-nearest int4 raises perplexity 7.345 -> 7.463.

The algorithm follows HyperQwen's drafter/gptq_utils.py and drafter/gptq_lm_head.py (syv-ai/HyperQwen, Apache-2.0):
fixed column order, one GPTQ block per quantization group, the group's range taken from the error-compensated weights
when the group starts, 1% damping, rows in chunks. Different here: the quantizer is asymmetric uint4 over 32 channels
(range widened to include 0, scale rounded to the weight dtype before use, exactly like vLLM's
quantize_int4_per_group_asym), and H comes from a file that vLLM accumulated instead of from stored hidden states.

How to run (three steps, the first and the last need the GPU):

  1. Capture H while the model generates. Any prompt mix that looks like the traffic; ~300k hidden states is what
     HyperQwen used. The head's own format does not matter for this step, the rest of the model should be the serving one.
       mkdir -p $CALIB/hessian
       EXTRA_DOCKER="-v $CALIB:/calib" EXTRA_ENV="VLLM_LM_HEAD_CAPTURE_DIR=/calib/hessian" SPEC=off \
         VLLM_TREE=<patched vllm> scripts/serve_vllm.sh
       prepare/build_draft_vocab.py generate --url http://127.0.0.1:18040 --out /tmp/corpus.jsonl --num 600 --conc 32
       docker stop -t 120 q4fast-vllm   # not `serve_vllm.sh stop`: that kills, and loses the rows since the last write
     Each server process writes one lm_head_hessian-*.safetensors; this script sums every file in the directory.
  2. Quantize (GPU if there is one, else CPU):
       prepare/gptq_lm_head.py --model $MODELS_DIR/Qwen4-35B-A3B-FP8 --hessian $CALIB/hessian \
         --out $CALIB/lm_head_int4_gptq.safetensors
     It prints, for round-to-nearest and for GPTQ, the relative Frobenius error |W - Q| / |W| and the Hessian-weighted
     error trace((W - Q) H (W - Q)^T) / trace(W H W^T). GPTQ must be lower on the second and is usually higher on the
     first. --eval-hessian takes a second capture (other prompts) and reports the weighted error on it too: the number
     on the calibration H itself is in-sample.
  3. Serve with recipes/fast-4bit-head.env plus
       EXTRA_DOCKER="-v $CALIB:/calib:ro" EXTRA_ENV="VLLM_LM_HEAD_INT4_FILE=/calib/lm_head_int4_gptq.safetensors"
     and measure perplexity. Without the variable the head is round-to-nearest as before.

--method rtn writes the round-to-nearest head through the same code path; vLLM's online tensors are bit-identical to
it, which is how the layout of this script is tested.
"""
import argparse
import glob
import json
import os
import sys
import time

import torch

GROUP = 32
UINT4_MAX = 15
PACK = 8  # uint4 values per int32 word


def quant_params(w_min, w_max, scale_dtype):
    """Scale and zero point of groups with the given extrema (fp32 [...]), as vLLM's quantize_int4_per_group_asym:
    the range includes 0, and codes are rounded against the scale as it is stored. Returns fp32 tensors."""
    w_min = w_min.clamp(max=0)
    w_max = w_max.clamp(min=0)
    scale = ((w_max - w_min) / UINT4_MAX).clamp(min=torch.finfo(scale_dtype).tiny).to(scale_dtype).float()
    zero_point = (-w_min / scale).round().clamp(0, UINT4_MAX)
    return scale, zero_point


@torch.no_grad()
def rtn_quantize(weight, scale_dtype):
    """Round-to-nearest. weight [N, K] -> codes uint8 [N, K], scale fp32 [N, K/32], zero point uint8 [N, K/32]."""
    n, k = weight.shape
    groups = weight.float().view(n, k // GROUP, GROUP)
    scale, zero_point = quant_params(groups.amin(dim=-1), groups.amax(dim=-1), scale_dtype)
    codes = ((groups / scale.unsqueeze(-1)).round() + zero_point.unsqueeze(-1)).clamp(0, UINT4_MAX)
    return codes.to(torch.uint8).view(n, k), scale, zero_point.to(torch.uint8)


@torch.no_grad()
def gptq_factor(hessian, damp=0.01):
    """The upper Cholesky factor U of the inverse of the damped H (fp64 [K, K]), which GPTQ walks row by row, and
    the mask of dead input channels (never active in the calibration data)."""
    h = hessian.double().clone()
    dead = torch.diag(h) == 0
    h[dead, dead] = 1
    h += torch.eye(h.shape[0], dtype=h.dtype, device=h.device) * (damp * torch.mean(torch.diag(h)))
    h_inv = torch.cholesky_inverse(torch.linalg.cholesky(h))
    return torch.linalg.cholesky(h_inv, upper=True), dead


@torch.no_grad()
def gptq_quantize(weight, factor, dead, scale_dtype):
    """GPTQ for asymmetric uint4 group-32. weight [N, K], factor from gptq_factor (fp32, same device).
    Returns like rtn_quantize. Rows are independent, so callers may pass any slice of rows."""
    w = weight.float().clone()
    n, k = w.shape
    w[:, dead] = 0
    codes = torch.empty(n, k, dtype=torch.uint8, device=w.device)
    scales = torch.empty(n, k // GROUP, device=w.device)
    zero_points = torch.empty(n, k // GROUP, dtype=torch.uint8, device=w.device)
    for i1 in range(0, k, GROUP):
        i2 = i1 + GROUP
        w1 = w[:, i1:i2].clone()
        err1 = torch.empty_like(w1)
        u1 = factor[i1:i2, i1:i2]
        # The group's range is fixed here, from weights that already carry the error of the groups before.
        scale, zp = quant_params(w1.amin(dim=1), w1.amax(dim=1), scale_dtype)
        scales[:, i1 // GROUP] = scale
        zero_points[:, i1 // GROUP] = zp.to(torch.uint8)
        for i in range(GROUP):
            col = w1[:, i]
            code = ((col / scale).round() + zp).clamp(0, UINT4_MAX)
            codes[:, i1 + i] = code.to(torch.uint8)
            err = (col - (code - zp) * scale) / u1[i, i]
            w1[:, i:] -= err.unsqueeze(1) * u1[i, i:].unsqueeze(0)
            err1[:, i] = err
        w[:, i2:] -= err1 @ factor[i1:i2, i2:]
    return codes, scales, zero_points


def dequantize(codes, scale, zero_point):
    """(code - zero point) * scale, fp32 [N, K]."""
    n, k = codes.shape
    groups = codes.float().view(n, k // GROUP, GROUP) - zero_point.float().unsqueeze(-1)
    return (groups * scale.float().unsqueeze(-1)).view(n, k)


def pack_uint4(values, dim):
    """Pack uint4 values 8 per int32 word along `dim`, value i of a word in bits 4i..4i+3 (vLLM's
    pack_quantized_values_into_int32)."""
    v = values.to(torch.int32).movedim(dim, -1)
    assert v.shape[-1] % PACK == 0
    out = torch.zeros(*v.shape[:-1], v.shape[-1] // PACK, dtype=torch.int32, device=v.device)
    for i in range(PACK):
        out |= (v[..., i::PACK] & 0xF) << (4 * i)
    return out.movedim(-1, dim).contiguous()


def unpack_uint4(words, dim):
    w = words.movedim(dim, -1)
    out = torch.empty(*w.shape[:-1], w.shape[-1] * PACK, dtype=torch.uint8, device=w.device)
    for i in range(PACK):
        out[..., i::PACK] = ((w >> (4 * i)) & 0xF).to(torch.uint8)
    return out.movedim(-1, dim).contiguous()


def load_hessian(path):
    """Sum of the captures in `path` (one file, or a directory of lm_head_hessian-*.safetensors): H fp64, rows."""
    from safetensors.torch import load_file

    files = sorted(glob.glob(os.path.join(path, "lm_head_hessian-*.safetensors"))) if os.path.isdir(path) else [path]
    if not files:
        sys.exit(f"{path}: no lm_head_hessian-*.safetensors files")
    hessian, rows = None, 0
    for f in files:
        t = load_file(f)
        h, n = t["H"].double(), int(t["n"].item())
        if h.dim() != 2 or h.shape[0] != h.shape[1]:
            sys.exit(f"{f}: H must be square, got {tuple(h.shape)}")
        if hessian is not None and h.shape != hessian.shape:
            sys.exit(f"{f}: H is {tuple(h.shape)}, the files before are {tuple(hessian.shape)}")
        hessian = h if hessian is None else hessian + h
        rows += n
        print(f"  {f}: {n} rows")
    return (hessian + hessian.T) / 2, rows


def load_weight(model_dir, name):
    from safetensors import safe_open

    index = os.path.join(model_dir, "model.safetensors.index.json")
    shard = json.load(open(index))["weight_map"][name] if os.path.isfile(index) else "model.safetensors"
    with safe_open(os.path.join(model_dir, shard), framework="pt") as f:
        return f.get_tensor(name)


class ErrorMeter:
    """Accumulates |W - Q|^2, |W|^2 and their H-weighted forms over row chunks, in fp64."""

    def __init__(self, hessians):
        self.hessians = hessians  # {label: fp64 [K, K] on the work device}
        self.sq = 0.0
        self.weighted = dict.fromkeys(hessians, 0.0)

    def add(self, delta):
        d = delta.double()
        self.sq += d.pow(2).sum().item()
        for label, h in self.hessians.items():
            self.weighted[label] += ((d @ h) * d).sum().item()


@torch.no_grad()
def quantize_head(weight, hessian, method="gptq", damp=0.01, chunk_rows=16384, device="cpu", eval_hessians=None,
                  log=print):
    """Quantize weight [N, K] with `method`, also measuring round-to-nearest. Returns (tensors, report): the three
    tensors of the online layout on the CPU, and {"rtn": {...}, "gptq": {...}} with frobenius and weighted errors."""
    n, k = weight.shape
    if k % GROUP or n % PACK:
        sys.exit(f"the layout needs K divisible by {GROUP} and N by {PACK}, got {n} x {k}")
    if hessian.shape != (k, k):
        sys.exit(f"H is {tuple(hessian.shape)}, the weight has {k} input channels")
    # Only ratios of H matter, to GPTQ and to the reported errors; unit mean diagonal keeps the sums well scaled.
    norm = torch.diag(hessian).mean()
    hessians = {"calibration": (hessian / norm).to(device)}
    for label, h in (eval_hessians or {}).items():
        hessians[label] = (h / torch.diag(h).mean()).to(device)
    factor, dead = gptq_factor(hessians["calibration"], damp)
    factor = factor.float()
    if dead.any():
        log(f"{int(dead.sum())} input channels are never active in the calibration data; their weights become 0")
    scale_dtype = weight.dtype
    packed = torch.empty(n, k // PACK, dtype=torch.int32)
    scales = torch.empty(n, k // GROUP, dtype=scale_dtype)
    zero_points = torch.empty(n, k // GROUP, dtype=torch.uint8)
    ref = ErrorMeter(hessians)
    meters = {"rtn": ErrorMeter(hessians)}
    if method == "gptq":
        meters["gptq"] = ErrorMeter(hessians)
    t0 = time.time()
    for start in range(0, n, chunk_rows):
        rows = slice(start, min(start + chunk_rows, n))
        w = weight[rows].to(device).float()
        ref.add(w)
        out = rtn_quantize(w, scale_dtype)
        meters["rtn"].add(w - dequantize(*out))
        if method == "gptq":
            out = gptq_quantize(w, factor, dead, scale_dtype)
            meters["gptq"].add(w - dequantize(*out))
        codes, scale, zp = out
        packed[rows] = pack_uint4(codes, dim=1).cpu()
        scales[rows] = scale.to(scale_dtype).cpu()
        zero_points[rows] = zp.cpu()
        log(f"  rows {rows.stop}/{n}  {time.time() - t0:.0f}s")
    report = {}
    for name, m in meters.items():
        report[name] = {"frobenius": (m.sq / ref.sq) ** 0.5}
        for label in hessians:
            report[name]["weighted_" + label] = m.weighted[label] / ref.weighted[label]
    tensors = {"weight_packed": packed, "weight_scale": scales, "weight_zero_point": pack_uint4(zero_points, dim=0)}
    return tensors, report


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="checkpoint directory (safetensors, with lm_head.weight)")
    ap.add_argument("--hessian", required=True, help="capture file, or the VLLM_LM_HEAD_CAPTURE_DIR directory")
    ap.add_argument("--out", required=True, help="safetensors file to write")
    ap.add_argument("--eval-hessian", help="a second capture, only to report the weighted error out of sample")
    ap.add_argument("--method", choices=["gptq", "rtn"], default="gptq")
    ap.add_argument("--damp", type=float, default=0.01, help="damping, as a fraction of the mean diagonal of H")
    ap.add_argument("--chunk-rows", type=int, default=16384, help="rows quantized at a time (bounds memory)")
    ap.add_argument("--weight-name", default="lm_head.weight")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    from safetensors.torch import save_file

    print(f"H from {a.hessian}:")
    hessian, rows = load_hessian(a.hessian)
    k = hessian.shape[0]
    print(f"  total {rows} rows, {k} channels")
    if rows < 20 * k:
        print(f"WARNING: {rows} rows for {k} channels is thin calibration data (HyperQwen used ~300k for its head); "
              "H is close to singular and the in-sample gain below will not carry over.")
    eval_hessians = None
    if a.eval_hessian:
        print(f"evaluation H from {a.eval_hessian}:")
        eval_hessians = {"held_out": load_hessian(a.eval_hessian)[0]}
    weight = load_weight(a.model, a.weight_name)
    print(f"{a.weight_name}: {tuple(weight.shape)} {weight.dtype}; {a.method} on {a.device}")
    if weight.dtype not in (torch.bfloat16, torch.float16):
        sys.exit(f"vLLM's online lm_head needs an fp16/bf16 weight, got {weight.dtype}")
    tensors, report = quantize_head(weight, hessian, a.method, a.damp, a.chunk_rows, a.device, eval_hessians)

    print("\nerror relative to the unquantized head (lower is better):")
    labels = [x for x in next(iter(report.values())) if x != "frobenius"]
    print(f"  {'':5} {'frobenius':>10} " + " ".join(f"{'H-' + x:>22}" for x in labels))
    for name, r in report.items():
        print(f"  {name:5} {r['frobenius']:10.5f} " + " ".join(f"{r[x]:22.3e}" for x in labels))
    if "gptq" in report:
        for x in labels:
            ratio = report["gptq"][x] / report["rtn"][x]
            print(f"  GPTQ / RTN {x}: {ratio:.3f}" + ("" if ratio < 1 else "   <-- WORSE than round-to-nearest"))
        worst = max(report["gptq"][x] / report["rtn"][x] for x in labels)
        if worst >= 1:
            print("WARNING: GPTQ did not lower the Hessian-weighted error. Do not serve this file; check the capture "
                  "(row count, prompt mix) first.")

    meta = {"format": "pt", "method": a.method, "group_size": str(GROUP), "damp": str(a.damp),
            "calibration_rows": str(rows), "source": os.path.abspath(a.model), "report": json.dumps(report)}
    tmp = a.out + ".tmp"
    save_file(tensors, tmp, metadata=meta)
    os.replace(tmp, a.out)
    print(f"\nwrote {a.out}: " + ", ".join(f"{n} {t.dtype} {tuple(t.shape)}" for n, t in tensors.items()))
    print(f"serve with VLLM_LM_HEAD_INT4_FILE={a.out} and the int4_per_group_32_asym lm_head target")


if __name__ == "__main__":
    main()
