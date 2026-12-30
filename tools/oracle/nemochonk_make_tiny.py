# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""A small Mistral 5 Nano with random weights, in the release's layout: params.json, two consolidated shards with their index,
the cut-down tekken.json of tests/tokenizer.

    python3 -m tools.oracle.nemochonk_make_tiny OUT [--seed 0]

Every block kind (M-, M, *E, ME) with two sparse mixers, whose selection keeps 64 positions, and an MTP layer. Experts 3 and
11 of every mixture share a router row and a bias, so their keys tie. The selection's scores tie at zero by themselves: a
key no head's query points to scores exactly 0.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

from .nemochonk_facts import expected

PATTERN = "M-M*EMEM*EM-"
TEKKEN = Path(__file__).resolve().parents[2] / "tests" / "tokenizer" / "mistral5_tekken.json"
TOPK = 64


def params(vocab: int) -> dict:
    dsa = {"topk": TOPK, "n_heads": 2, "head_dim": 128, "rope_head_dim": 0, "match_nope": True, "norm_eps": 1e-6,
           "fp8_indexer": True}
    return {
        "dim": 256, "n_layers": len(PATTERN), "head_dim": 128, "hidden_dim": 512, "n_heads": 2, "n_kv_heads": 1,
        "norm_eps": 1e-5, "vocab_size": vocab, "tied_embeddings": False, "nope": "nope",
        "dsa": {**dsa, "sharing": ",".join("full" if s == "*" else "off" for s in PATTERN), "fp8_kv_cache": True},
        "moe": {"num_experts": 16, "num_experts_per_tok": 4, "routed_scale": 3.16, "expert_hidden_dim": 128,
                "num_shared_experts": 1, "expert_latent_dim": 64, "expert_latent_rms_norm": True,
                "shortcut_moe_pos1": True, "experts_fake_quant": "mxfp4", "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": True, "router_bias_space": "score"},
        "mtp": {"n_layers": 1, "depth": 3, "target_activation_layers": "-1", "norm_strategy": "megatron", "is_moe": True,
                "nope": "nope", "shortcut_moe": True, "dsa": {**dsa, "sharing": None, "fp8_kv_cache": False}},
        "hybrid_layer_pattern": PATTERN, "layer_naming_convention": "megatron", "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0, "unemb_logits_in_fp32": True,
        "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 32, "v_head_dim": 16, "conv_kernel_size": 4,
                "output_gate": "mamba2", "decay": {"activation": "softplus", "lower_bound": None}, "num_householder": 3},
        "residual": {"residual_discount": None, "wide_residual": {
            "num_residuals": 3, "wide_embedding": False, "write_init_scale": 0.01,
            "retention": {"init": 0.999, "max_forget": 0.1}}},
        "converted": {"PackMxfp4RoutedExperts": True},
    }


def make(out: Path, seed: int = 0) -> Path:
    g = torch.Generator().manual_seed(seed)
    p = params(json.loads(TEKKEN.read_text())["config"]["default_vocab_size"])
    t, want = {}, expected(p)
    for name, (dtype, shape) in want.items():
        if name.endswith("qscale_weight"):
            continue
        if dtype == "U8":
            lo, hi = (122, 126) if name.endswith("scale") else (0, 256)
            t[name] = torch.randint(lo, hi, shape, generator=g, dtype=torch.uint8)
            continue
        x = torch.randn(shape, generator=g)
        if len(shape) == 2:
            x *= 0.5 if "conv1d" in name or name.startswith("tok_") else shape[1] ** -0.5
        elif name.endswith("norm.weight") or "norm_" in name:
            x = 1 + 0.1 * x
        elif name.endswith("bias"):
            x = 0.1 * x - (2 if "dt_bias" in name else 0)
        elif name.endswith("write_logit"):
            x -= 1
        elif name.endswith("retention_logit"):
            x += 5
        elif name.endswith("A_log"):
            x = torch.log(torch.rand(shape, generator=g) * 7 + 1)
        elif name.endswith("router_biases"):
            x *= 0.01
        if "gate.weight" in name and "wo_gate" not in name or name.endswith("router_biases"):
            x[11] = x[3]
        t[name] = x if dtype == "F32" else x.to(torch.bfloat16)
        scale = name.removesuffix("weight") + "qscale_weight"
        if scale in want:
            amax = t[name].float().view(*want[scale][1], -1).abs().amax(-1)
            t[scale] = torch.exp2(torch.ceil(torch.log2(amax / 448)))
    out.mkdir(parents=True, exist_ok=True)
    names, half = sorted(t), len(t) // 2
    shards = {f"consolidated-0000{i + 1}-of-00002.safetensors": part for i, part in enumerate((names[:half], names[half:]))}
    for file, part in shards.items():
        save_file({n: t[n].contiguous() for n in part}, out / file)
    index = {"metadata": {}, "weight_map": {n: file for file, part in shards.items() for n in part}}
    (out / "consolidated.safetensors.index.json").write_text(json.dumps(index))
    (out / "params.json").write_text(json.dumps(p, indent=1))
    shutil.copy(TEKKEN, out / "tekken.json")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print(make(a.out, a.seed))
