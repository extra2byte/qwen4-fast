#!/usr/bin/env python3
"""Byte audit of a Qwen4-35B-A3B checkpoint: what one decode step has to read. Stdlib only.

    audit_weights.py /path/to/Qwen4-35B-A3B-FP8

Reads only the safetensors headers. Groups every tensor of the language model and the MTP head by role
and dtype, then prints the bytes a batch-1 decode step touches: every dense matrix once, 8 of 256 routed
experts per layer, a few rows of the embedding tables. At batch 1 the step is bound by how fast those
bytes cross the memory bus, so this table is the map of where a requantization pays.
"""
import collections
import glob
import json
import os
import re
import struct
import sys

BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "F8_E4M3": 1, "F8_E5M2": 1, "I64": 8, "I32": 4, "I16": 2,
         "I8": 1, "U8": 1, "BOOL": 1, "U16": 2, "U32": 4, "U64": 8}


def headers(model_dir):
    for shard in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
        with open(shard, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            h = json.loads(f.read(n))
        for name, t in h.items():
            if name != "__metadata__":
                yield name, t["dtype"], t["shape"]


def role(name):
    """(group, role, kind): kind is dense | routed | gather | small | offstep."""
    if name.startswith("model.visual."):
        return "vision", "vision tower", "offstep"
    grp = "mtp" if name.startswith("mtp.") else "trunk"
    if name == "lm_head.weight":
        return "trunk", "lm_head", "dense"
    if name.endswith("embed_tokens.weight"):
        return "trunk", "embed_tokens", "gather"
    if ".ple_embedding." in name:
        return "trunk", "n-gram table", "gather"
    if ".experts." in name:
        return grp, "routed experts", "routed"
    for pat, r in ((r"\.linear_attn\.", "GDN projections"), (r"\.self_attn\.indexer\.", "QSA indexer"),
                   (r"\.self_attn\.", "QSA projections"), (r"\.shared_expert\.", "shared expert"),
                   (r"\.mlp\.gate\.", "MoE router"), (r"hyper_connection", "hyper-connections"),
                   (r"\.ple\.", "PLE projections"), (r"^mtp\.fc_", "MTP fc")):
        if re.search(pat, name):
            return grp, r, "dense"
    return grp, "norms and scalars", "small"


def main():
    model_dir = sys.argv[1]
    cfg = json.load(open(os.path.join(model_dir, "config.json")))["text_config"]
    n_exp, top_k = cfg["num_experts"], cfg["num_experts_per_tok"]
    tot = collections.defaultdict(lambda: [0, 0])  # (group, role, kind, dtype) -> [params, bytes]
    for name, dtype, shape in headers(model_dir):
        if name.endswith("weight_scale_inv") or name.endswith("weight_scale"):
            key = (*role(name.rsplit(".", 1)[0] + ".weight"), dtype + " scales")
        else:
            key = (*role(name), dtype)
        n = 1
        for s in shape:
            n *= s
        tot[key][0] += n
        tot[key][1] += n * BYTES[dtype]

    print(f"{'group':6s} {'role':20s} {'kind':8s} {'dtype':16s} {'params':>10s} {'GiB':>8s} {'step MB':>9s}")
    step = collections.defaultdict(float)
    for (grp, r, kind, dtype), (params, nbytes) in sorted(tot.items()):
        frac = {"dense": 1.0, "small": 1.0, "routed": top_k / n_exp, "gather": 0.0, "offstep": 0.0}[kind]
        active = nbytes * frac / 1e6
        if grp != "vision":
            step[(grp, "BF16/F32" if dtype in ("BF16", "F16", "F32") else "8-bit" if "F8" in dtype else "other")] += active
        print(f"{grp:6s} {r:20s} {kind:8s} {dtype:16s} {params / 1e9:9.3f}B {nbytes / 2**30:8.2f} {active:9.1f}")
    print()
    for grp in ("trunk", "mtp"):
        parts = {k[1]: v for k, v in step.items() if k[0] == grp}
        print(f"{grp}: one pass reads {sum(parts.values()) / 1e3:.2f} GB  (" +
              ", ".join(f"{k} {v / 1e3:.2f} GB" for k, v in sorted(parts.items())) + ")")
    print("\nA verify step is one trunk pass. Each MTP draft token is one mtp pass plus one lm_head pass "
          "(the head is shared); a draft vocabulary shrinks that second term.")


if __name__ == "__main__":
    main()
