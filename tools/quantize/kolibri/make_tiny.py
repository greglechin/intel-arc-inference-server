#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""A tiny random Kolibri-1 (or Bienenelfe 1.1) checkpoint for testing tools/quantize_kolibri1.sh
(tools/quantize_bienenelfe11.sh) end to end.

    make_tiny.py <out-dir> --tokenizer <dir with tokenizer.json + tokenizer_config.json> [--seed 0]
                 [--model-type kolibri1 | kolibri1_1] [--fp8]

The real config.json's structure (third_party/kolibri1/config.json) at toy size - hidden 128, 5
layers (4 sliding + 1 full), 4 x 32 heads / 2 kv heads, 16 experts top 6 of width 128, a shared
expert of 128 - with the real vocabulary size (128000), so the real tokenizer and chat template
work. Every in-feature is a multiple of 64 (the int4 group). Weights are random bf16, written as two
safetensors shards plus an index, as the real snapshot is laid out; the tokenizer files are copied.

--model-type kolibri1_1: third_party/kolibri1_1/config.json at the same widths, 10 layers - a dense
MLP (width 128) on layer 0, sparse layers 4 (index layer, owns its K/V) and 9 (reads layer 4's K/V
and pool, no k/v_proj), the rest sliding - with the sparse attention's sizes scaled down so every
rule binds within 64 tokens (top-k 8, pool 32 in blocks of 16, 4 local, 2 sink tokens; 2 routing
heads = the query heads of K/V head 0). --fp8 writes it as the release is laid out instead: every
expert, shared-expert and dense-MLP weight F8_E4M3 with a 128 x 128 block `weight_scale_inv` (F32,
amax / 448 per block) and quantization_config fp8 with modules_to_not_convert - the bf16 stage's input.
"""
import argparse
import json
import math
import os
import shutil
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

TINY = dict(hidden_size=128, num_hidden_layers=5, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
            num_experts=16, num_experts_per_tok=6, moe_intermediate_size=128, shared_expert_intermediate_size=128,
            sliding_window=33, max_position_embeddings=8192,
            layer_types=["sliding_attention"] * 4 + ["full_attention"])
TINY_1_1 = dict(TINY, num_hidden_layers=10, layer_types=(["sliding_attention"] * 4 + ["indexed_attention"]) * 2,
                mlp_only_layers=[0], mlp_only_intermediate_size=128, index_layers=[4],
                kv_source_layers=[0, 1, 2, 3, 4, 5, 6, 7, 8, 4], index_topk=8, index_pool_size=32,
                index_compression=16, index_num_local_tokens=4, index_num_sink_tokens=2, index_num_heads=2)


def to_fp8(w: torch.Tensor, block: int = 128):
    """bf16 [N, K] -> (F8_E4M3 [N, K], F32 scale_inv [ceil(N/b), ceil(K/b)]): per block amax / 448."""
    N, K = w.shape
    wp = torch.nn.functional.pad(w.float(), (0, -K % block, 0, -N % block))
    blocks = wp.view(wp.shape[0] // block, block, wp.shape[1] // block, block)
    s = (blocks.abs().amax((1, 3)) / 448.0).clamp(min=1e-12)
    full = s.repeat_interleave(block, 0)[:N].repeat_interleave(block, 1)[:, :K]
    return (w.float() / full).to(torch.float8_e4m3fn), s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model-type", choices=sorted(C.VARIANTS), default="kolibri1")
    ap.add_argument("--fp8", action="store_true", help="kolibri1_1: the FP8 release's layout")
    a = ap.parse_args()
    from safetensors.torch import save_file
    ref = C.kolibri_ref()
    port = C.VARIANTS[a.model_type]["port"]
    d = C.read_json(os.path.join(port, "config.json"))
    d.update(TINY if a.model_type == "kolibri1" else TINY_1_1)
    c = ref.KConfig.from_dict(d)
    g = torch.Generator().manual_seed(a.seed)
    sd = {}
    for name in ref.expected_names(c):
        D = c.hidden_size
        if name.endswith("expert_bias"):
            t = 0.5 * torch.randn(c.num_experts, generator=g)
        elif name.endswith(("q_norm.weight", "k_norm.weight")):
            t = 1 + 0.2 * torch.randn(c.head_dim, generator=g)
        elif name.endswith("norm.weight"):
            t = 1 + 0.2 * torch.randn(D, generator=g)
        elif name in ("model.embed_tokens.weight", "lm_head.weight"):
            t = torch.randn(c.vocab_size, D, generator=g) * (1.0 if "embed" in name else D ** -0.5)
        else:
            tail = name.split(".", 3)[-1]
            hd = c.num_attention_heads * c.head_dim
            kv = c.num_key_value_heads * c.head_dim
            shp = {"self_attn.q_proj.weight": (hd, D), "self_attn.k_proj.weight": (kv, D),
                   "self_attn.v_proj.weight": (kv, D), "self_attn.o_proj.weight": (D, hd),
                   "mlp.gate.weight": (c.num_experts, D)}.get(tail)
            if tail in ("mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"):
                w = c.mlp_only_intermediate_size
                shp = (D, w) if tail == "mlp.down_proj.weight" else (w, D)
            if shp is None:
                w = c.shared_expert_intermediate_size if "shared_experts" in name else c.moe_intermediate_size
                shp = (D, w) if name.endswith("down_proj.weight") else (w, D)
            s = 3.0 if tail == "mlp.gate.weight" else 1.0
            t = torch.randn(shp, generator=g) * (s / math.sqrt(shp[1]))
        sd[name] = t.to(torch.bfloat16).contiguous()
    if a.fp8:
        if a.model_type != "kolibri1_1":
            raise SystemExit("--fp8 is Bienenelfe 1.1's release layout (--model-type kolibri1_1)")
        for name in [n for n in sd if ".mlp." in n and n.endswith("_proj.weight")]:
            sd[name], sd[name + "_scale_inv"] = to_fp8(sd[name])
        keep = ["lm_head"] + [f"model.layers.{i}.self_attn.{n}" for i in range(c.num_hidden_layers)
                              for n in ("q_proj", "k_proj", "v_proj", "o_proj") if c.owns_kv(i) or n in ("q_proj", "o_proj")]
        keep += [f"model.layers.{i}.mlp.gate" for i in range(c.num_hidden_layers) if not c.is_dense(i)]
        d["quantization_config"] = {"quant_method": "fp8", "activation_scheme": "dynamic",
                                    "weight_block_size": [128, 128], "modules_to_not_convert": keep}
    os.makedirs(a.out, exist_ok=True)
    names = sorted(sd)
    wm = {}
    for k, part in enumerate((names[: len(names) // 2], names[len(names) // 2:])):
        fn = f"model-{k + 1:05d}-of-00002.safetensors"
        save_file({n: sd[n] for n in part}, os.path.join(a.out, fn), metadata={"format": "pt"})
        wm.update({n: fn for n in part})
    C.write_json(os.path.join(a.out, "model.safetensors.index.json"),
                 {"metadata": {"total_size": sum(t.numel() * t.element_size() for t in sd.values())}, "weight_map": wm})
    C.write_json(os.path.join(a.out, "config.json"), d)
    for fn in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"):
        src = os.path.join(a.tokenizer, fn)
        if not os.path.exists(src):                  # 1.1's tokenizer is Kolibri-1's
            src = os.path.join(port if os.path.exists(os.path.join(port, fn)) else C.PORT_DIR, fn)
        shutil.copy(src, os.path.join(a.out, fn))
    print(f"wrote {a.out}: {len(sd)} tensors, {sum(t.numel() for t in sd.values()) / 1e6:.1f}M parameters")


if __name__ == "__main__":
    main()
