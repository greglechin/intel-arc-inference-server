# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""What a Mistral 5 Nano checkpoint holds, from its params.json and the headers of its consolidated*.safetensors.

    python3 -m tools.oracle.nemochonk_facts SNAPSHOT [--check | --check-layout | --grid]

Prints the widths, the blocks, a line a group of tensors (how many, dtype, shape, bytes), the byte sums and the cache's
bytes a position. The unit is the block: a mixer (M gated delta, * sparse attention) and at most one feed-forward (- dense,
E mixture of experts) right behind it. A feed-forward's tensors stand under its mixer's sublayer number, a dense one's
`ffn.ffn.*` alone under its own.

--check         the release: exits 1 unless the counts and bytes are those of its files
--check-layout  any checkpoint of this layout (the tiny one of nemochonk_make_tiny.py): every block has exactly the tensors
                its kind reads, in the shapes params.json gives, and nothing is left over
--grid          reads the FP8 linears' weights: the tensors whose block scale is no power of two or whose largest
                |weight / scale| passes 448 (none in the release), and the share of elements already on the E4M3 grid
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

RELEASE = {"tensors": 60861, "bytes": 63_283_851_710, "kinds": {"ME": 20, "*E": 8, "M-": 4, "M": 8},
           "experts": 14336, "mtp_experts": 512, "expert_bytes": 3_342_336}
SIZE = {"U8": 1, "BF16": 2, "F32": 4}


def headers(snapshot: Path) -> dict[str, dict]:
    """{tensor: {dtype, shape, data_offsets, file, base}} over every consolidated*.safetensors (base: its data's offset)."""
    out = {}
    for path in sorted(snapshot.glob("consolidated*.safetensors")):
        with open(path, "rb") as f:
            size = struct.unpack("<Q", f.read(8))[0]
            head = json.loads(f.read(size))
        for name, t in head.items():
            if name == "__metadata__":
                continue
            if name in out:
                raise ValueError(f"{name} is in two files")
            out[name] = {**t, "file": path, "base": 8 + size}
    return out


def blocks(pattern: str) -> list[tuple[str, int, int | None]]:
    """[(kind, the mixer's sublayer, the feed-forward's or None)]; kind: the mixer's letter and the feed-forward's."""
    out: list[tuple[str, int, int | None]] = []
    for i, s in enumerate(pattern):
        if s in "M*":
            out.append((s, i, None))
        elif s in "-E" and out and out[-1][2] is None:
            out[-1] = (out[-1][0] + s, out[-1][1], i)
        else:
            raise ValueError(f"sublayer {i} of {pattern!r}: {s!r} has no mixer before it")
    return out


def fp8(name: str, rows: int, cols: int) -> dict:
    return {f"{name}.weight": ("BF16", [rows, cols]), f"{name}.qscale_weight": ("F32", [rows, cols // 32])}


def connection(name: str) -> dict:
    return {f"{name}.{t}": ("BF16", [3]) for t in ("reader.read_logit", "writer.write_logit",
                                                  "writer.discount.retention_logit")}


def attention(p: dict, dsa: dict) -> dict:
    d, h = p["dim"], p["head_dim"]
    n, k = dsa["n_heads"], dsa["head_dim"]
    return {**fp8("attention.wq", p["n_heads"] * h, d), **fp8("attention.wk", p["n_kv_heads"] * h, d),
            **fp8("attention.wv", p["n_kv_heads"] * h, d), **fp8("attention.wo", d, p["n_heads"] * h),
            **fp8("attention.indexer.wq_b", n * k, d),
            "attention.indexer.wk.weight": ("BF16", [k, d]), "attention.indexer.weights_proj.weight": ("BF16", [n, d]),
            "attention.indexer.q_input_norm.weight": ("BF16", [d]), "attention.indexer.q_input_norm.bias": ("BF16", [d]),
            "attention.indexer.k_norm.weight": ("BF16", [k]), "attention.indexer.k_norm.bias": ("BF16", [k])}


def moe(p: dict) -> dict:
    d, m = p["dim"], p["moe"]
    e, lat, inter = m["num_experts"], m["expert_latent_dim"], m["expert_hidden_dim"]
    out = {"gate.weight": ("BF16", [e, d]), "router_biases": ("F32", [e]),
           "routed_expert_down_proj.weight": ("BF16", [lat, d]), "routed_expert_up_proj.weight": ("BF16", [d, lat]),
           "routed_expert_norm.weight": ("BF16", [lat]), "shortcut_moe_pre_norm.weight": ("BF16", [d]),
           **fp8("shared_experts.w1", inter, d), **fp8("shared_experts.w2", d, inter)}
    for i in range(e):
        for n, rows, cols in (("w1", inter, lat), ("w2", lat, inter)):
            out[f"experts.{i}.{n}.weight"] = ("U8", [rows, cols // 2])
            out[f"experts.{i}.{n}.weight_scale"] = ("U8", [rows, cols // 32])
    return out


def expected(p: dict) -> dict[str, tuple[str, list[int]]]:
    """Every text and MTP tensor of a checkpoint with these params: {name: (dtype, shape)}."""
    d, g = p["dim"], p["gdp"]
    qk, v, n = g["n_qk_heads"] * g["qk_head_dim"], g["n_v_heads"] * g["v_head_dim"], g["num_householder"]
    out = {"tok_embeddings.weight": ("BF16", [p["vocab_size"], d]), "output.weight": ("BF16", [p["vocab_size"], d]),
           "norm.weight": ("BF16", [d]), "wide_residual_readout.read_logit": ("BF16", [3])}
    for kind, mixer, ffn in blocks(p["hybrid_layer_pattern"]):
        t = {"attention_norm.weight": ("BF16", [d]), **connection("attention_connection")}
        if kind[0] == "M":
            t.update({f"attention.{w}.weight": ("BF16", [rows, d]) for w, rows in
                      (("wq", qk), ("wk", n * qk), ("wv", n * v), ("wo_gate", v), ("w_beta", g["n_v_heads"] * n),
                       ("w_decay", g["n_v_heads"]))})
            t.update({f"attention.{c}_conv1d.weight": ("BF16", [rows, g["conv_kernel_size"]]) for c, rows in
                      (("q", qk), ("k", n * qk), ("v", n * v))})
            t.update({"attention.wo.weight": ("BF16", [d, v]), "attention.o_norm.weight": ("BF16", [v]),
                      "attention.decay.A_log": ("BF16", [g["n_v_heads"]]),
                      "attention.decay.dt_bias": ("BF16", [g["n_v_heads"]])})
        else:
            t.update(attention(p, p["dsa"]))
        if ffn is not None:
            t.update({"ffn_norm.weight": ("BF16", [d]), **connection("ffn_connection")})
        if kind[1:] == "E":
            t.update({**moe(p), "shortcut_moe_reader.read_logit": ("BF16", [3])})
        out.update({f"layers.{mixer}.{k}": v_ for k, v_ in t.items()})
        if kind[1:] == "-":
            dense = {**fp8("ffn.ffn.w1", p["hidden_dim"], d), **fp8("ffn.ffn.w2", d, p["hidden_dim"])}
            for k in ("ffn_norm.weight", *connection("ffn_connection")):   # a dense one keeps its own under its own number
                dense[k] = out.pop(f"layers.{mixer}.{k}")
            out.update({f"layers.{ffn}.{k}": v_ for k, v_ in dense.items()})
    if p.get("mtp"):
        out.update({**fp8("mtp_linear", d, 2 * d), **{f"mtp_norm{s}.weight": ("BF16", [d]) for s in ("", "_e", "_h")}})
        layer = {**attention(p, p["mtp"].get("dsa", p["dsa"])), **moe(p), "attention_norm.weight": ("BF16", [d]),
                 "ffn_norm.weight": ("BF16", [d])}
        for i in range(p["mtp"].get("n_layers", 1)):
            out.update({f"mtp_layers.{i}.{k}": v_ for k, v_ in layer.items()})
    return out


def cache_bytes(p: dict) -> dict[str, int]:
    """Bytes a position of what a chat keeps: the FP8 K/V rows, the selection's keys, the MTP layer's bf16 K/V and key."""
    n = p["hybrid_layer_pattern"].count("*")
    kv, key = 2 * p["head_dim"] * p["n_kv_heads"], p["dsa"]["head_dim"]
    out = {"kv": n * (kv + 4 * (kv // 128)), "keys": n * (key + 4)}
    if p.get("mtp"):
        out["mtp"] = p["mtp"].get("n_layers", 1) * (2 * kv + key + 4)
    return out


def group(name: str) -> str:
    return re.sub(r"\.\d+\.", ".N.", re.sub(r"\.\d+\.", ".N.", name))


def bytes_of(t: dict) -> int:
    a, b = t["data_offsets"]
    return b - a


def layout_errors(p: dict, head: dict) -> list[str]:
    want = expected(p)
    rest = [n for n in head if n not in want and not re.match(r"vision_|patch_merger|pre_mm_projector_norm", n)]
    bad = [f"missing {n}" for n in want if n not in head] + [f"unknown {n}" for n in rest]
    return bad + [f"{n}: {head[n]['dtype']} {head[n]['shape']}, expected {d} {s}" for n, (d, s) in want.items()
                  if n in head and (head[n]["dtype"], head[n]["shape"]) != (d, s)]


def release_errors(p: dict, head: dict) -> list[str]:
    got = {"tensors": len(head), "bytes": sum(map(bytes_of, head.values())),
           "kinds": dict(Counter(k for k, _, _ in blocks(p["hybrid_layer_pattern"])))}
    experts = defaultdict(int)
    for n, t in head.items():
        if m := re.match(r"((?:mtp_)?layers\.\d+\.experts\.\d+)\.", n):
            experts[m[1]] += bytes_of(t)
    got["experts"] = sum(k.startswith("layers.") for k in experts)
    got["mtp_experts"] = len(experts) - got["experts"]
    sizes = set(experts.values())
    got["expert_bytes"] = sizes.pop() if len(sizes) == 1 else sorted(sizes | {0})
    return [f"{k}: {got[k]}, the release has {v}" for k, v in RELEASE.items() if got[k] != v]


def grid(snapshot: Path, head: dict) -> int:
    import torch
    bad, on, total = [], 0, 0
    for name in sorted(n[: -len(".qscale_weight")] for n in head if n.endswith(".qscale_weight")):
        w, s = (read(head[f"{name}.{t}"]) for t in ("weight", "qscale_weight"))
        s = s.repeat_interleave(w.shape[1] // s.shape[1], 1)
        r = w.float() / s
        if not torch.equal(torch.frexp(s).mantissa, torch.full_like(s, 0.5)) or r.abs().max() > 448:
            bad.append(name)
        on += int((r.to(torch.float8_e4m3fn).float() == r).sum())
        total += r.numel()
    print(f"grid: {len(bad)} tensors with a scale that is no power of two or a value past 448; "
          f"{100 * on / total:.2f} % of {total} elements on the E4M3 grid")
    for n in bad:
        print(f"  {n}")
    return len(bad)


def read(t: dict):
    """A tensor's values from its header entry."""
    import torch
    a, b = t["data_offsets"]
    with open(t["file"], "rb") as f:
        f.seek(t["base"] + a)
        raw = bytearray(f.read(b - a))
    return torch.frombuffer(raw, dtype={"U8": torch.uint8, "BF16": torch.bfloat16, "F32": torch.float32}[t["dtype"]]).view(t["shape"])


def served(snapshot: Path, names: list[str], out: Path) -> None:
    """The weights as a kernel multiplies by them, fp32 [rows, columns]: an expert's MXFP4 codes and an FP8 linear's rounded
    values by their scales, a bf16 matrix as it is."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    from .dequant import fp8_decode, fp8_round, mxfp4_unpack
    where = json.loads((snapshot / "consolidated.safetensors.index.json").read_text())["weight_map"]

    def tensor(n: str) -> torch.Tensor:
        with safe_open(snapshot / where[n], "pt") as f:
            return f.get_tensor(n)
    made = {}
    for n in names:
        w = tensor(n + ".weight")
        if n + ".weight_scale" in where:
            made[n] = mxfp4_unpack(w, tensor(n + ".weight_scale"))
        elif n + ".qscale_weight" in where:
            made[n] = fp8_decode(*fp8_round(w, tensor(n + ".qscale_weight")))
        else:
            made[n] = w.float()
    save_file({n: w.contiguous() for n, w in made.items()}, out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("snapshot", type=Path)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--check-layout", action="store_true")
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--served", nargs="+", metavar=("OUT", "NAME"), help="write matrices as they are multiplied by, fp32")
    a = ap.parse_args()
    if a.served:
        served(a.snapshot, a.served[1:], Path(a.served[0]))
        return 0
    p, head = json.loads((a.snapshot / "params.json").read_text()), headers(a.snapshot)
    for n, t in head.items():
        shape = 1
        for s in t["shape"]:
            shape *= s
        if bytes_of(t) != shape * SIZE[t["dtype"]]:
            raise SystemExit(f"{n}: {bytes_of(t)} bytes for {t['dtype']} {t['shape']}")
    if a.grid:
        return int(grid(a.snapshot, head) != 0)
    errors = layout_errors(p, head) + (release_errors(p, head) if a.check else [])
    if a.check or a.check_layout:
        for e in errors[:20]:
            print(e)
        print(f"{len(head)} tensors, {sum(map(bytes_of, head.values()))} B: "
              + (f"{len(errors)} differ from what params.json says" if errors else "every one as params.json says"))
        return int(bool(errors))
    print(f"width {p['dim']}, {p['n_heads']} query heads on {p['n_kv_heads']} x {p['head_dim']}, vocabulary {p['vocab_size']}")
    kinds = blocks(p["hybrid_layer_pattern"])
    print(f"{len(p['hybrid_layer_pattern'])} sublayers, {len(kinds)} blocks: {dict(Counter(k for k, _, _ in kinds))}")
    for b, (kind, mixer, ffn) in enumerate(kinds):
        print(f"  block {b:2d} {kind:2s} sublayers {mixer}" + (f", {ffn}" if ffn is not None else ""))
    groups = defaultdict(list)
    for n, t in head.items():
        groups[group(n), t["dtype"], tuple(t["shape"])].append(bytes_of(t))
    for (n, dtype, shape), sizes in sorted(groups.items()):
        print(f"  {len(sizes):6d} x {n:58s} {dtype:4s} {str(list(shape)):18s} {sum(sizes):>14d} B")
    print(f"{len(head)} tensors, {sum(map(bytes_of, head.values()))} B; layout: {len(errors)} differences")
    per = cache_bytes(p)
    print(f"a position: {per} = {sum(per.values())} B")
    return 0


if __name__ == "__main__":
    sys.exit(main())
