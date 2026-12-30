# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""nemochonk_ref.py held to the makers' own code, on the CPU: github.com/mistral/Mistral5-NemoChonk-Preview at 16916ca8d880.

    PYTHONPATH=.:<the fork> python -m tools.oracle.nemochonk_fork_probe modules
    PYTHONPATH=.:<the fork> python -m tools.oracle.nemochonk_fork_probe parts
    PYTHONPATH=.:<the fork> python -m tools.oracle.nemochonk_fork_probe dequant SNAPSHOT
    PYTHONPATH=.:<the fork> python -m tools.oracle.nemochonk_fork_probe names SNAPSHOT

modules  every piece the reference restates: whether it runs on a CPU, imports only, or needs CUDA
parts    each piece that runs, on random inputs with the cases that matter planted: the elements where the two differ (EXPECTED
         says where they do: the reference follows the kernel that serves, not its torch form)
dequant  real weights, three blocks and the MTP layer: an expert, and a tensor of each FP8 kind, bit for bit
names    the fork's name maps over a checkpoint's names: each text and MTP tensor taken, none twice

Its environment: Python 3.12, CPU torch, the fork's requirements/common.txt, triton (nemochonk_requirements.txt).
"""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from . import nemochonk_ref as R
from .dequant import fp8_decode, fp8_round, mxfp4_unpack

ML5 = "vllm.models.mistral.mistral_large5.nvidia."
# (the piece, its module, its name, kernel: it exists as a GPU kernel only)
PIECES = (
    ("streams: read, write (torch form)", ML5 + "wide_residual", "WideResidualConnection", False),
    ("streams: the fused write, read, norm, rounding", ML5 + "wide_residual", "_fused_wide_write_read_rms_norm", True),
    ("router (torch form)", ML5 + "moe", "sigmoid_bias_routing", False),
    ("router (kernel, ties to the lower id)", ML5 + "moe", "sigmoid_bias_topk", True),
    ("squared ReLU of the experts", ML5 + "moe", "clamped_relu2", False),
    ("squared ReLU of the dense layers", ML5 + "mlp", "_clamped_relu2", True),
    ("gated delta: decay", ML5 + "gdp", "compute_log_decay", False),
    ("gated delta: the three steps of a token", ML5 + "gdp", "_expand_householder_updates", False),
    ("gated delta: the chunked rule", ML5 + "gdp", "gated_delta_net_prefill", True),
    ("gated delta: the gated norm", "vllm.model_executor.layers.layernorm", "RMSNormGated", False),
    ("norms that stand alone", "vllm.ir.ops.layernorm", "rms_norm", False),
    ("a sum and its norm (MTP)", "vllm.ir.ops.layernorm", "fused_add_rms_norm", False),
    ("FP8 weights at load", ML5 + "model", "quantize_weight_to_mxfp8", False),
    ("MXFP4 experts", "vllm.model_executor.layers.quantization.utils.mxfp4_utils", "dequantize_mxfp4_e8m0", False),
    ("activations to E4M3", "vllm.model_executor.layers.quantization.utils.mxfp8_utils", "_mxfp8_e4m3_quantize_torch", False),
    ("K/V rows of the cache", ML5 + "sparse_mqa_fp8_cache", "write_fp8_rows", True),
    ("selection: the scores (torch form)", "vllm.v1.attention.ops.rocm_aiter_mla_sparse", "fp8_paged_mqa_logits_torch", False),
    ("selection: norms and rounding of its keys and queries", ML5 + "indexer", "_ml5_indexer_k_norm_cache_write", True),
    ("sparse attention over the selected rows", ML5 + "sparse_mqa_triton", "triton_sparse_mqa_fwd", True),
    ("the experts' product", ML5 + "flashinfer_cutedsl_mxfp4_moe", "", True),
    ("MTP layer (needs an engine's configuration to build)", ML5 + "mtp", "MistralLarge5MTPDecoderLayer", True),
)


EXPECTED = {
    "streams: write": "the kernel adds in fp32 and rounds once, the torch form rounds its factors and both products",
    "norm behind a read": "the kernel rounds once behind the weight, the norm that stands alone in front of it too",
    "selection: scores": "the scale of a key inside or behind the sum of the heads",
}


def modules() -> int:
    for what, module, name, kernel in PIECES:
        try:
            found = importlib.import_module(module)
            state = "missing" if name and not hasattr(found, name) else "imports only" if kernel else "runs on a CPU"
        except Exception as e:  # noqa: BLE001 - the table says why
            state = f"does not import ({type(e).__name__}: {str(e)[:60]})"
        print(f"| {what} | `{module.rsplit('.', 1)[-1]}.{name}` | {state} |")
    return 0


def get(module: str, name: str):
    return getattr(importlib.import_module(module), name)


def scaled(x: torch.Tensor):
    q, s = get("vllm.model_executor.layers.quantization.utils.mxfp8_utils", "_mxfp8_e4m3_quantize_torch")(x)
    return (q.float().view(*x.shape[:-1], -1, 32) * torch.exp2(s.float() - 127)[..., None]).view(x.shape).to(x.dtype)


def parts(eps: float = 1e-5) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """{piece: (ours, the fork's)}."""
    g = torch.Generator().manual_seed(11)
    rn = lambda *s: torch.randn(*s, generator=g)
    bf, out = torch.bfloat16, {}
    t, d = 48, 256
    wide = get(ML5 + "wide_residual", "WideResidualConnection")(3, 0.1)
    x, up, norm = rn(t, 3 * d).to(bf), rn(t, d).to(bf), (1 + 0.1 * rn(d)).to(bf)
    r, w, f = rn(3), rn(3) - 1, rn(3) + 5
    wide.read_logit.data, wide.write_logit.data, wide.retention_logit.data = r, w, f
    with torch.no_grad():
        out["streams: read"] = R.mix(x, r), wide.read(x)
        out["streams: write"] = R.write(x, up.float(), w, f, 0.1), wide.write(x, up)
    rms = get("vllm.ir.ops.layernorm", "rms_norm")
    out["norm behind a read"] = R.rms_norm(up, norm, eps).to(bf), rms(up, norm, eps)
    out["norm that stands alone"] = R.rms_norm_twice(up, norm, eps, bf), rms(up, norm, eps)
    both, kept = get("vllm.ir.ops.layernorm", "fused_add_rms_norm")(up, x[:, :d], norm, eps)
    total = up.float() + x[:, :d].float()
    out["a sum's norm"] = R.rms_norm_twice(total, norm, eps, bf), both
    out["the sum itself"] = total.to(bf), kept
    logits = rn(t, 32)
    logits[:, 11] = logits[:, 3]
    bias = rn(32) * 0.01
    bias[11] = bias[3]
    router = SimpleNamespace(c=SimpleNamespace(moe={"num_experts_per_tok": 4, "routed_scale": 3.16}))
    ids, weight = R.Model.route(router, logits, {"gate": torch.eye(32), "router_biases": bias})
    theirs_w, theirs = get(ML5 + "moe", "sigmoid_bias_routing")(None, logits, 4, True, router_biases=bias, routed_scale=3.16,
                                                               bias_space="score")
    # its torch form breaks a tie by torch.topk's order: experts 3 and 11 are one
    same = lambda i: i.long().masked_fill(i == 11, 3).sort(-1).values
    out["router: ids"] = same(ids), same(theirs)
    out["router: weights"] = weight.sort(-1).values, theirs_w.sort(-1).values
    h = (rn(t, d) * 20).to(bf)
    out["squared ReLU of the experts"] = R.relu2(h, 16.0, True), get(ML5 + "moe", "clamped_relu2")(h, 16.0)
    a = (rn(t, d) * torch.exp2(rn(t, d) * 4)).to(bf)
    out["activations to E4M3"] = R.act_fp8(a), scaled(a)
    a_log, dt, decay = rn(24), rn(24) - 2, rn(t, 24).to(bf)
    out["gated delta: decay"] = (-torch.exp(a_log) * F.softplus(decay.float() + dt),
                                 get(ML5 + "gdp", "compute_log_decay")(a_log, decay, dt, None))
    out["gated delta: a token's steps"] = delta_steps(rn)
    gate, on = rn(t, 96).to(bf), (1 + 0.1 * rn(96)).to(bf)
    y = rn(t, 96).to(bf)
    z = (y.float() * F.silu(gate.float())).unflatten(-1, (-1, 16))
    ours = ((z * torch.rsqrt(z.square().mean(-1, keepdim=True) + eps)).flatten(-2) * on.float()).to(bf)
    out["gated delta: the gated norm"] = ours, get("vllm.model_executor.layers.layernorm", "RMSNormGated").forward_static(
        y, gate, on, eps, bf, 16, False, "silu")
    out["selection: scores"] = scores(rn)
    weights = (rn(64, d) * 0.05).to(bf)
    scale = torch.exp2(torch.ceil(torch.log2(weights.float().view(64, -1, 32).abs().amax(-1) / 448)))
    out["FP8 weights at load"] = fp8_decode(*fp8_round(weights, scale)).to(bf), fork_fp8(weights, scale)
    codes = torch.randint(0, 256, (16, 64), generator=g, dtype=torch.uint8)
    exps = torch.randint(100, 140, (16, 4), generator=g, dtype=torch.uint8)
    out["MXFP4 experts"] = mxfp4_unpack(codes, exps).to(bf), fork_mxfp4(codes, exps)
    return out


def delta_steps(rn) -> tuple[torch.Tensor, torch.Tensor]:
    """Our recurrence, against the plain delta rule over the steps the fork lays a token out in."""
    t, h, n, dk, dv = 9, 2, 3, 32, 16
    q, k, v = rn(t, h, dk), rn(t, h, n, dk), rn(t, h, n, dv)
    q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
    decay, beta = -rn(t, h).abs(), torch.sigmoid(rn(t, h, n))
    ours = R.Model.scan(R.DeltaState(torch.zeros(h, dv, dk), torch.zeros(0)), q, k, v, torch.exp(decay), beta)
    qs, ks, vs, gs, bs = (z[0] for z in get(ML5 + "gdp", "_expand_householder_updates")(q, k, v, decay, beta))
    s, read = torch.zeros(h, dv, dk), []
    for i in range(t * n):
        s = s * torch.exp(gs[i])[:, None, None]
        u = (vs[i][..., None] - torch.bmm(s, ks[i][..., None])) * bs[i][:, None, None]
        s = s + torch.bmm(u, ks[i][:, None])
        if i % n == n - 1:
            read.append(torch.bmm(s, qs[i][..., None])[..., 0])
    return ours, torch.stack(read)


def scores(rn) -> tuple[torch.Tensor, torch.Tensor]:
    """Every row's scores over its past, through the fork's paged cache: E4M3 values, then their scales, in pages of 64."""
    t, heads, page = 130, 4, 64
    q, keys, weight = rn(t, heads, 128).to(torch.bfloat16), rn(t, 128).to(torch.bfloat16), rn(t, heads)
    q8, k8 = R.cache_row(q).float(), R.cache_row(keys).float()
    ours = R.Model.score(q8, weight, k8).masked_fill(torch.arange(t) > torch.arange(t)[:, None], -torch.inf)
    q_scale, k_scale = (R.row_scale(x.float().abs().amax(-1, keepdim=True)) for x in (q, keys))
    pages = -(-t // page)
    cache = torch.zeros(pages, page * 132, dtype=torch.uint8)
    values = F.pad((k8 / k_scale).to(torch.float8_e4m3fn).view(torch.uint8), (0, 0, 0, pages * page - t))
    cache[:, :page * 128] = values.reshape(pages, -1)
    cache[:, page * 128:] = F.pad(k_scale[:, 0], (0, pages * page - t)).view(pages, page).contiguous().view(torch.uint8)
    theirs = get("vllm.v1.attention.ops.rocm_aiter_mla_sparse", "fp8_paged_mqa_logits_torch")(
        (q8 / q_scale).to(torch.float8_e4m3fn)[:, None], cache.view(pages, page, 132), weight * q_scale[..., 0],
        torch.arange(1, t + 1)[:, None], torch.arange(pages).expand(t, -1), t)
    return ours, theirs


def fork_fp8(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    q, s = get(ML5 + "model", "quantize_weight_to_mxfp8")(weight, scale)
    return get(ML5 + "model", "dequantize_fp8_weight_to_bf16")(q, s)


def fork_mxfp4(codes: torch.Tensor, exps: torch.Tensor) -> torch.Tensor:
    return get("vllm.model_executor.layers.quantization.utils.mxfp4_utils", "dequantize_mxfp4_e8m0")(codes, exps, torch.bfloat16)


def bits_differ(a: torch.Tensor, b: torch.Tensor) -> int:
    kind = {1: torch.uint8, 2: torch.int16, 4: torch.int32}[a.element_size()]
    return int((a.contiguous().view(kind) != b.contiguous().view(kind)).sum())


def dequant(snapshot: Path) -> int:
    t, bad = R.Tensors(snapshot), 0
    c = R.Config(json.loads((snapshot / "params.json").read_text()))
    mixtures = [f"layers.{m}." for kind, m, _ in c.blocks if kind[1:] == "E"]
    for i, p in enumerate((mixtures[0], mixtures[len(mixtures) // 2], mixtures[-1], "mtp_layers.0.")):
        e = 37 * i + 5
        for w in ("w1", "w2"):
            n = f"{p}experts.{e}.{w}.weight"
            codes, exps = t[n].clone(), t[n + "_scale"].clone()
            differ = bits_differ(mxfp4_unpack(codes, exps).to(torch.bfloat16), fork_mxfp4(codes, exps))
            print(f"{n}: {differ} of {codes.numel() * 2} differ")
            bad += differ
    sparse, dense = (next(b for b in c.blocks if b[0][i:i + 1] == s) for i, s in ((0, "*"), (1, "-")))
    names = [f"layers.{sparse[1]}.attention.{n}" for n in ("wq", "wk", "wv", "wo", "indexer.wq_b")]
    names += [f"{mixtures[0]}shared_experts.{n}" for n in ("w1", "w2")] + [f"layers.{dense[2]}.ffn.ffn.{n}" for n in ("w1", "w2")]
    for n in (*names, "mtp_linear"):
        weight, scale = t[n + ".weight"].clone(), t[n + ".qscale_weight"].clone()
        differ = bits_differ(fp8_decode(*fp8_round(weight, scale)).to(torch.bfloat16), fork_fp8(weight, scale))
        print(f"{n}: {differ} of {weight.numel()} differ")
        bad += differ
    return int(bad != 0)


def names(snapshot: Path) -> int:
    p, head = json.loads((snapshot / "params.json").read_text()), R.Tensors(snapshot).head
    sub = get("vllm.models.mistral.common.layer_pattern", "blocks_of_sublayers")(p["hybrid_layer_pattern"])
    text, mtp = get(ML5 + "model", "map_ml5_weight_name"), get(ML5 + "mtp", "map_ml5_mtp_weight_name")
    taken, left = {}, []
    for n in head:
        head_of = n.startswith("mtp_")   # the layer is a model of its own there, with names of its own
        to = head_of, mtp(n, 1000, latent_moe_shortcut=True) if head_of else text(n, sub)
        if to[1] is None or to in taken:
            left.append(n)
        else:
            taken[to] = n
    left = [n for n in left if not n.startswith(("vision_", "patch_merger", "pre_mm_"))]
    print(f"{len(taken)} names taken, {len(left)} left or twice {left[:5]}")
    return int(bool(left))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("modules", "parts", "dequant", "names"))
    ap.add_argument("snapshot", type=Path, nargs="?")
    a = ap.parse_args()
    if a.mode == "modules":
        return modules()
    if a.mode == "parts":
        for what, (ours, theirs) in parts().items():
            gap = (ours.float() - theirs.float()).nan_to_num(0.0).abs()
            print(f"{what:34s} {int((ours != theirs).sum()):6d} of {ours.numel():6d} differ, at most {float(gap.max()):.2e}"
                  + (f"  ({EXPECTED[what]})" if what in EXPECTED else ""))
        return 0
    return dequant(a.snapshot) if a.mode == "dequant" else names(a.snapshot)


if __name__ == "__main__":
    raise SystemExit(main())
