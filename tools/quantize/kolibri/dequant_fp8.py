#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""Stage `bf16` of tools/quantize_bienenelfe11.sh: Aleph-Alpha/Bienenelfe-1.1 (FP8) -> a bf16 snapshot.

    dequant_fp8.py --model <FP8 snapshot or HF id> --out <dir> [--revision R]

The release is block-scaled FP8 (quantization_config: quant_method fp8, weight_block_size [128, 128],
activation_scheme dynamic): every quantised linear's `.weight` is F8_E4M3 [N, K] with a
`.weight_scale_inv` F32 [ceil(N/128), ceil(K/128)], and the weight is `w = fp8 x scale` per 128 x 128
block (scale_inv is the multiplier, as vLLM's block-FP8 linear applies it). Written here as
bf16(fp32(fp8) x scale) - the product in fp32, rounded once to bf16 (round to nearest even). The
`modules_to_not_convert` (lm_head, every layer's attention projections, the routers) and every
other unscaled tensor (norms, expert_bias, embed_tokens) are copied byte for byte; a tensor that is
neither FP8-with-scale nor in a dtype it can be copied as (BF16, F32 for nothing but scales) stops
the stage.

Exactness: fp8 has 4 significant bits and the scales are fp32 (amax / 448, most with 23-24
significant bits), so a product needs up to 28 bits and bf16 holds 8 - most are rounded. The
stage measures it, per tensor kind, against the exact product (float64 holds 4 + 24 bits): the
count of rounded weights and the largest error relative to the weight's own magnitude (bf16's
bound: 2^-8, half a unit of its 8-bit significand) and to its 128 x 128 block's largest weight.
dequant_fp8.json records it, with the source's revision, every shard's sha256 and the tensor counts.

One source shard at a time (~2.5 GB in, ~5 GB out; a few GB of RAM). config.json loses
quantization_config and gets dtype bfloat16; the tokenizer and generation files are copied. Output:
~155 GB in as many shards as the source. A shard already written is kept (a rerun resumes).
"""
import argparse
import json
import os
import shutil
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

BLOCK = 128


def dequant(w: torch.Tensor, s: torch.Tensor, block=(BLOCK, BLOCK)) -> torch.Tensor:
    """fp8 [N, K] x scale [ceil(N/bn), ceil(K/bk)] -> fp32 [N, K]: each block times its scale."""
    N, K = w.shape
    bn, bk = block
    full = s.float().repeat_interleave(bn, 0)[:N].repeat_interleave(bk, 1)[:, :K]
    return w.float() * full


def exactness(w: torch.Tensor, s: torch.Tensor, out: torch.Tensor, block=(BLOCK, BLOCK)) -> dict:
    """The bf16 result `out` against the exact product (float64): rounded count, worst error
    relative to the weight itself, and relative to the largest |w| of its block."""
    N, K = w.shape
    bn, bk = block
    exact = w.double() * s.double().repeat_interleave(bn, 0)[:N].repeat_interleave(bk, 1)[:, :K]
    err = (out.double() - exact).abs()
    nz = exact != 0
    rel = torch.where(nz, err / exact.abs().clamp(min=1e-300), torch.zeros_like(err))
    pad = (-N % bn, -K % bk)
    amax = torch.nn.functional.pad(exact.abs(), (0, pad[1], 0, pad[0]))
    amax = amax.view((N + pad[0]) // bn, bn, (K + pad[1]) // bk, bk).amax((1, 3))
    amax = amax.repeat_interleave(bn, 0)[:N].repeat_interleave(bk, 1)[:, :K]
    rel_block = torch.where(amax > 0, err / amax.clamp(min=1e-300), torch.zeros_like(err))
    return {"n": w.numel(), "rounded": int((err != 0).sum()), "max_rel": float(rel.max()),
            "max_rel_block": float(rel_block.max()), "max_abs": float(err.max())}


def kind(name: str) -> str:
    if ".mlp.experts." in name:
        return "experts"
    if ".mlp.shared_experts." in name:
        return "shared_experts"
    return "dense_mlp" if ".mlp." in name else "other"


def merge(acc: dict, st: dict) -> None:
    acc["tensors"] = acc.get("tensors", 0) + 1
    for k in ("n", "rounded"):
        acc[k] = acc.get(k, 0) + st[k]
    for k in ("max_rel", "max_rel_block", "max_abs"):
        acc[k] = max(acc.get(k, 0.0), st[k])


def convert_shard(src: str, dst: str, block, not_converted: list, report: dict) -> dict:
    """One shard: returns {name: dtype} of what was written."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    out, written = {}, {}
    with safe_open(src, framework="pt") as h:
        names = list(h.keys())
        md = h.metadata() or {}
        scales = {n[:-len("_scale_inv")] for n in names if n.endswith(".weight_scale_inv")}
        for n in names:
            if n.endswith(".weight_scale_inv"):
                if n[:-len("_scale_inv")] not in names:
                    raise SystemExit(f"{src}: {n} has no weight in the same shard")
                continue
            t = h.get_tensor(n)
            mod = n.rsplit(".", 1)[0]
            if n in scales:
                if t.dtype != torch.float8_e4m3fn:
                    raise SystemExit(f"{n}: has a weight_scale_inv but is {t.dtype}")
                if any(mod == m or mod.startswith(m + ".") for m in not_converted):
                    raise SystemExit(f"{n}: FP8 although {mod} is in modules_to_not_convert")
                s = h.get_tensor(n + "_scale_inv")
                want = (-(-t.shape[0] // block[0]), -(-t.shape[1] // block[1]))
                if s.dtype != torch.float32 or tuple(s.shape) != want:
                    raise SystemExit(f"{n}: scale {s.dtype} {tuple(s.shape)}, expected F32 {want}")
                o = dequant(t, s, block).to(torch.bfloat16)
                merge(report.setdefault(kind(n), {}), exactness(t, s, o, block))
                out[n] = o
            else:
                if t.dtype not in (torch.bfloat16,):
                    raise SystemExit(f"{n}: {t.dtype} without a scale - not a tensor this stage knows how to copy")
                out[n] = t
                report["copied"] = report.get("copied", 0) + 1
            written[n] = str(out[n].dtype)
    save_file(out, dst + ".tmp", metadata=md)
    os.replace(dst + ".tmp", dst)
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="the FP8 release: HF id or snapshot directory")
    ap.add_argument("--revision")
    ap.add_argument("--out", required=True, help="the bf16 snapshot directory to write")
    a = ap.parse_args()
    from safetensors import safe_open
    snap = C.resolve_model(a.model, a.revision)
    cfg = C.read_json(os.path.join(snap, "config.json"))
    q = cfg.get("quantization_config") or {}
    if q.get("quant_method") != "fp8":
        raise SystemExit(f"{snap}: quantization_config.quant_method {q.get('quant_method')!r}, expected fp8")
    block = tuple(q.get("weight_block_size") or ())
    if len(block) != 2:
        raise SystemExit(f"{snap}: weight_block_size {q.get('weight_block_size')!r}, expected [rows, cols]")
    not_converted = list(q.get("modules_to_not_convert") or [])
    wm = C.read_json(os.path.join(snap, "model.safetensors.index.json"))["weight_map"]
    os.makedirs(a.out, exist_ok=True)
    report, new_map, shards = {}, {}, {}
    for fn in sorted(set(wm.values())):
        src, dst = os.path.join(snap, fn), os.path.join(a.out, fn)
        shards[fn] = C.sha256_file(src)
        if os.path.exists(dst):
            with safe_open(dst, framework="pt") as h:
                new_map.update({n: fn for n in h.keys()})
            C.log(f"{fn}: already written, kept (its exactness is not in this run's report)")
            report["resumed_shards"] = report.get("resumed_shards", 0) + 1
            continue
        new_map.update({n: fn for n in convert_shard(src, dst, block, not_converted, report)})
        C.log(f"{fn}: written ({sum(v.get('tensors', 0) for v in report.values() if isinstance(v, dict))} "
              f"FP8 tensors so far)")
    want = {n for n in wm if not n.endswith(".weight_scale_inv")}
    if set(new_map) != want:
        raise SystemExit(f"written names differ from the source's: missing {sorted(want - set(new_map))[:5]}, "
                         f"extra {sorted(set(new_map) - want)[:5]}")
    total = 0
    for fn in sorted(set(new_map.values())):
        total += os.path.getsize(os.path.join(a.out, fn))
    C.write_json(os.path.join(a.out, "model.safetensors.index.json"),
                 {"metadata": {"total_size": total}, "weight_map": dict(sorted(new_map.items()))})
    cfg.pop("quantization_config")
    cfg.pop("torch_dtype", None)
    cfg["dtype"] = "bfloat16"
    C.write_json(os.path.join(a.out, "config.json"), cfg)
    for fn in sorted(os.listdir(snap)):
        if fn.endswith(".safetensors") or fn in ("config.json", "model.safetensors.index.json") or \
                os.path.isdir(os.path.join(snap, fn)):
            continue
        shutil.copy(os.path.join(snap, fn), os.path.join(a.out, fn))
    fp8 = {k: v for k, v in report.items() if isinstance(v, dict)}
    summary = {"model": a.model, "revision": a.revision, "snapshot": snap, "block": list(block),
               "rule": "bf16(fp32(fp8) * weight_scale_inv), per block, round to nearest even",
               "modules_to_not_convert": len(not_converted), "copied_tensors": report.get("copied", 0),
               "resumed_shards": report.get("resumed_shards", 0), "fp8": fp8,
               "exact": all(v["rounded"] == 0 for v in fp8.values()), "source_shards_sha256": shards}
    C.write_json(os.path.join(a.out, "dequant_fp8.json"), summary)
    for k, v in sorted(fp8.items()):
        C.log(f"{k}: {v['tensors']} tensors, {v['rounded']} of {v['n']} weights rounded "
              f"({v['rounded'] / max(v['n'], 1):.1%}); max error {v['max_rel']:.2e} of the weight, "
              f"{v['max_rel_block']:.2e} of its block's largest")
    C.log(f"{a.out}: {len(new_map)} tensors, {total / 1e9:.1f} GB; "
          f"{'exact' if summary['exact'] else 'rounded to bf16'} (dequant_fp8.json)")


if __name__ == "__main__":
    main()
