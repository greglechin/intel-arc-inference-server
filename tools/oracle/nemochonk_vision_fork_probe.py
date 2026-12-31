#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""The tower of nemochonk_vision_ref.py against the makers' own encoder classes, on the CPU and both in fp64, where no
rounding hides a difference.

    nemochonk_vision_fork_probe.py --weights <snapshot dir> [--image FILE ...]

The classes are those of vllm/model_executor/models/pixtral.py in the makers' vLLM fork (Apache-2.0,
github.com/mistral/Mistral5-NemoChonk-Preview at COMMIT). The file is fetched at every run, held to its sha256 and run
from memory; nothing of it is stored in this tree. Its fp32 (`.float()`, torch.float32) is read as fp64, and what it
takes from the rest of vLLM is stood in for by the plain form of one process (stand_ins). The order around the classes
(encoder, norm, merger, adapter) is that of the file's _process_image_input.

Needs what nemochonk_vision_ref.py needs, and the network. The pictures are --image's files, or eight that
tools/bench/vision_check.py draws: seven codes of 512 x 208 pixels and one on a page of 1,920 x 1,080. A line each:

    the largest difference between the two in a value of the image tokens; more than MOST fails. Both sides compute the
        tanh GELU params.json asks for
    what the exact GELU moves, which the fork's adapter computes: 1 - cosine of an image token, mean / median / worst
    how far the reference's fp32 and bf16 runs lie from fp64, in the same measure
"""
from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != _HERE]   # tools/oracle/tokenize.py

import argparse  # noqa: E402
import ast  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import types  # noqa: E402
import typing  # noqa: E402
import urllib.request  # noqa: E402
from collections.abc import Sequence  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

COMMIT = "16916ca8d880553d3fa46e40715654c1b6d2f2c3"
FILE = ("https://raw.githubusercontent.com/mistral/Mistral5-NemoChonk-Preview/" + COMMIT +
        "/vllm/model_executor/models/pixtral.py")
SHA256 = "c30bcfe3fd238a23bb48f27de872655dee46ceda1f0ad4a25b891ab3b9dbfda3"
TAKEN = {   # the definitions of the file that run here
    "pack_image_patches", "_patch_grid_positions", "PackedAttentionMetadata", "_make_packed_sequence_metadata",
    "VisionEncoderArgs", "precompute_freqs_cis_2d", "_apply_rotary_emb_vit_complex", "apply_rotary_emb_vit",
    "FeedForward", "Attention", "TransformerBlock", "Transformer", "VisionTransformer", "VisionLanguageAdapter",
    "PatchMerger", "get_sub_grids",
}
MOST = 1e-10
CODES = ("7882", "0281", "0578", "9003", "8590", "3700", "1585")
PAGE = "5908"


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_HERE, path))
    made = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(made)
    return made


def stand_ins(wide):
    """What the definitions name: vLLM's parts and the file's imports. `wide(name)`: a tensor of the release in fp64."""

    class Linear(nn.Module):   # a product whose weight is read when it runs: the whole tower in fp64 is 13 GB
        def __init__(self, names=(), pair=True):
            super().__init__()
            self.names, self.pair = names, pair

        def forward(self, x):
            y = x @ torch.cat([wide(n) for n in self.names]).T
            return (y, None) if self.pair else y   # the parallel ones hand on their bias

    def parallel(prefix, **shape):   # Merged-, QKV- and RowParallelLinear, by the names they are built with
        at, _, name = prefix.rpartition(".")
        return Linear([f"{at}.{n}" for n in {"w13": ("w1", "w3"), "wqkv": ("wq", "wk", "wv")}.get(name, (name,))])

    class RMSNorm(nn.Module):
        def __init__(self, width, eps):
            super().__init__()
            self.eps, self.name = eps, None

        def forward(self, x):
            return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps) * wide(self.name)

    class SiluAndMul(nn.Module):
        def forward(self, x):
            gate, up = x.chunk(2, -1)
            return F.silu(gate) * up

    class MMEncoderAttention(nn.Module):   # one picture, one sequence: a softmax over all of it
        attn_backend = None

        def __init__(self, **shape):
            super().__init__()

        def forward(self, q, k, v, **lengths):
            return F.scaled_dot_product_attention(*(t.transpose(1, 2) for t in (q, k, v))).transpose(1, 2)

        maybe_compute_seq_lens = staticmethod(lambda backend, ends, device: None)
        compute_max_seqlen = staticmethod(lambda backend, ends: int(ends[-1]))
        maybe_recompute_cu_seqlens = staticmethod(lambda backend, ends, *shape, **padded: torch.from_numpy(ends))

    return {
        "torch": torch, "nn": nn, "F": F, "np": np, "dataclass": dataclass, "Sequence": Sequence, "cast": typing.cast,
        "TypedDict": typing.TypedDict,
        "MergedColumnParallelLinear": parallel, "QKVParallelLinear": parallel, "RowParallelLinear": parallel,
        "ReplicatedLinear": lambda inputs, outputs, bias, return_bias: Linear(pair=return_bias),
        "MMEncoderAttention": MMEncoderAttention, "RMSNorm": RMSNorm, "SiluAndMul": SiluAndMul,
        "Conv2dLayer": nn.Conv2d,
        "maybe_fused_act_quant": lambda act, x, then: act(x), "async_tensor_h2d": lambda a, device: torch.from_numpy(a),
        "get_tensor_model_parallel_world_size": lambda: 1, "divide": lambda a, b: a // b,
        "is_vit_use_data_parallel": lambda: False, "get_fp8_padded_hidden_size": lambda heads, head: None,
        "support_torch_compile": lambda **how: lambda made: made, "should_torch_compile_mm_encoder": None,
    }


def makers(wide):
    """The file's definitions, as a module."""
    text = urllib.request.urlopen(FILE, timeout=120).read()
    if (found := hashlib.sha256(text).hexdigest()) != SHA256:
        sys.exit(f"{FILE}: sha256 {found}, not {SHA256}")
    tree = ast.parse(text.decode().replace(".float()", ".double()").replace("torch.float32", "torch.float64"))
    tree.body = [node for node in tree.body if getattr(node, "name", None) in TAKEN]
    made = sys.modules["pixtral"] = types.ModuleType("pixtral")   # dataclass looks its module up
    vars(made).update(stand_ins(wide))
    exec(compile(tree, "pixtral.py", "exec"), vars(made))   # its annotations stay text, as in this file
    return made


def encoder(fork, config, wide):
    """The classes over the release's tensors: f(pixels, h, w), the merged rows of h x w patches; and the adapter."""
    fields = fork.VisionEncoderArgs.__dataclass_fields__
    args = fork.VisionEncoderArgs(**{k: v for k, v in config.items() if k in fields})
    tower = fork.VisionTransformer(args, prefix="vision_encoder")
    tower.patch_conv.weight = nn.Parameter(wide("vision_encoder.patch_conv"))
    tower.ln_pre.name = "vision_encoder.ln_pre"
    for i, block in enumerate(tower.transformer.layers):
        block.attention_norm.name = f"vision_encoder.transformer.layers.{i}.attention_norm"
        block.ffn_norm.name = f"vision_encoder.transformer.layers.{i}.ffn_norm"
    norm = fork.RMSNorm(args.hidden_size, eps=1e-5)
    norm.name = "pre_mm_projector_norm"
    merger = fork.PatchMerger(args.hidden_size, args.spatial_merge_size)
    merger.merging_layer.names = ["patch_merger.merging_layer"]
    adapter = fork.VisionLanguageAdapter(args, dim=wide("vision_language_adapter.w_out").shape[0])
    adapter.w_in.names, adapter.w_out.names = ["vision_language_adapter.w_in"], ["vision_language_adapter.w_out"]
    return lambda pixels, h, w: merger(norm(tower([pixels])[0]), [(h, w)]), adapter


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--image", action="append", default=[])
    args = parser.parse_args()
    ref = module("nemochonk_vision_ref", "nemochonk_vision_ref.py")
    config = json.loads((Path(args.weights) / "params.json").read_text())["vision_encoder"]
    weights = ref.Weights(args.weights)
    wide = lambda name: weights(name).double()   # noqa: E731
    merged, adapter = encoder(makers(wide), config, wide)
    gelus = adapter.gelu, nn.GELU(approximate="tanh")
    pictures = {Path(path).stem: ref.load(path) for path in args.image}
    if not pictures:
        draw = module("vision_check", "../bench/vision_check.py").digits_image
        drawn = {code: draw(code) for code in CODES} | {PAGE: draw(PAGE, scale=20, size=(1920, 1080))}
        pictures = {code: ref.load(io.BytesIO(png)) for code, (png, _, _) in drawn.items()}
    ok = True
    for name, picture in pictures.items():
        _, pixels, patches, h, w = ref.prepare(picture, config)
        rows = merged(pixels.double(), h, w)
        exact, theirs = (adapter(rows) for adapter.gelu in gelus)
        ours, fp32, bf16 = (ref.tower(patches, h, w, weights, config, dtype, lambda stage, x: None)
                            for dtype in (torch.float64, torch.float32, torch.bfloat16))
        most = (ours - theirs).abs().max().item()
        ok &= most <= MOST
        print(f"{name}: {picture.width} x {picture.height}, {h} x {w} patches; largest difference {most:.1e} of "
              f"{theirs.abs().max():.2f} {'ok' if most <= MOST else '**DIFFERENT**'}; "
              f"1 - cosine, mean / median / worst: exact GELU {ref.distance(exact, theirs)}, "
              f"fp32 {ref.distance(fp32, theirs)}, bf16 {ref.distance(bf16, theirs)}", flush=True)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
