#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""Checks for heretic_export.py (tools/quantize/qwen4exp/). CPU, torch + safetensors, no model download.

    test_heretic_export.py [test_name ...]

A synthetic Qwen4-35B-A3B base export (three shards, int4 g64 with signed AutoRound-style scales, a symlinked ple-int8
directory), the official BF16 weights it was made from and an edit (a rank-1 change of a quarter of the weight's norm on
two of the three writer linears, nothing on the third):

  test_pack_unpack      the nibble order (k = 8r + j in nibble j of word r, low first) and the sign of word 31
  test_requantise       a group on the base's grid keeps its scale and rounds on it; one with an outlier 30 steps out
                        and one whose scale is 0 take the engine's RTN scale; an all-zero group stays scale 0 and q 8;
                        no group has a larger squared error than either scale alone would give
  test_build            the output: untouched files hardlinked, the symlink kept, only the two shards with an edited
                        linear rewritten, the unedited linear's bytes the base's, the edit kept (measured here
                        independently), the provenance's hashes equal the files', the base unchanged
  test_hf_source        HfSource reads the same tensors as the safetensors files from range reads of an index + shard
  test_refuses          wrong base config or model_type, g_idx, another model's official or edited weights, f32 /
                        reshaped / missing / non-finite tensors, no edit, --expect-edited off by one, an existing
                        output, a short revision: exit with a message
  test_flash_next_build a Qwen3.8-Flash-Next-shaped base (qwen4_exp): a 3% full-rank edit and a rank-1 edit on two
                        int4 linears requantised, two changed BF16 tensors (A_log, the MTP layer's o_proj) copied as
                        they are, the unchanged linear, norm and shard hardlinked, a routed expert whose edited copy
                        differs left alone, the n-gram table and an I64 tensor (base only) never read, the tokenizer,
                        sampling defaults and template compared with the edit's and kept (--keep-routed-experts)
  test_flash_next_refuses  a BF16 tensor that is f32, reshaped or missing in the edit, a base whose BF16 tensor is not
                        the official's bytes, --expect-edited counting both kinds
  test_routed_experts   routed experts (4 a layer, a main and the MTP layer) from stacked BF16 gate_up_proj / down_proj
                        of local dirs, the official ones from --official-experts: the down_proj of two experts and the
                        up_proj (rows I..2I) of a third requantised with the edit kept, every other expert linear and
                        the MTP layer's shard the base's
  test_routed_windows   the same edit from hf: sources: only the two changed stacks read in full, the MTP layer's only
                        in windows, the same output; an edit in rows no window touches is not seen
  test_routed_refuses   official stacks missing (an --official with int4 experts), missing in the edit, F16, transposed;
                        gate and up the other way round; --keep-routed-experts with an edit only in the experts
"""
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

import heretic_export as HE  # noqa: E402

N, K = 32, 256
P = "model.language_model.layers."
NAMES = [P + "0.mlp.shared_expert.down_proj", P + "0.linear_attn.out_proj", P + "1.self_attn.o_proj"]
SHARDS = [f"model-0000{i + 1}-of-00003.safetensors" for i in range(3)]
QC = {"quant_method": "auto-round", "bits": 4, "group_size": 64, "sym": True, "packing_format": "auto_round:auto_gptq"}
CONFIG = {"model_type": "qwen4_moe", "quantization_config": QC}


def autoround_like(w, seed):
    """w [N, K] -> (qweight, scales F16 [K/64, N], qzeros) with a random-signed scale amax / 8, as AutoRound writes."""
    g = torch.Generator().manual_seed(seed)
    n, k = w.shape
    wf = w.float().reshape(n, k // 64, 64)
    sign = torch.where(torch.rand(n, k // 64, generator=g) < 0.5, -1.0, 1.0)
    s = (sign * wf.abs().amax(-1) / 8.0).to(torch.float16)
    q = (torch.round(wf / s.float().unsqueeze(-1)) + 8).clamp(0, 15).reshape(n, k).to(torch.int64)
    return HE.pack(q), s.t().contiguous(), torch.full((k // 64, n // 8), HE.QZ, dtype=torch.int32)


def make_world(root):
    """base, edited and official under root. Returns the paths, the official and the edited tensors."""
    g = torch.Generator().manual_seed(1)
    official = {n + ".weight": (torch.randn(N, K, generator=g) / 16).to(torch.bfloat16) for n in NAMES}
    edited = dict(official)
    b = torch.randn(N, 1, generator=g)
    for n in NAMES[:2]:
        w = official[n + ".weight"].float()
        d = b @ torch.randn(1, K, generator=g)
        edited[n + ".weight"] = (w + d * (0.25 * w.norm() / d.norm())).to(torch.bfloat16)
    base = os.path.join(root, "base")
    os.makedirs(os.path.join(base, "tok"))
    wm = {}
    for i, (fn, n) in enumerate(zip(SHARDS, NAMES)):
        qw, sc, qz = autoround_like(official[n + ".weight"], 10 + i)
        tensors = {n + ".qweight": qw, n + ".scales": sc, n + ".qzeros": qz,
                   f"{P}{i}.input_layernorm.weight": torch.full((N,), float(i + 1), dtype=torch.bfloat16)}
        save_file(tensors, os.path.join(base, fn), metadata={"format": "pt"})
        wm.update({t: fn for t in tensors})
    with open(os.path.join(base, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": wm}, f)
    with open(os.path.join(base, "config.json"), "w") as f:
        json.dump(CONFIG, f)
    with open(os.path.join(base, "tok", "tokenizer.json"), "w") as f:
        f.write("{}")
    os.makedirs(os.path.join(root, "elsewhere", "ple"))
    os.symlink(os.path.join(root, "elsewhere", "ple"), os.path.join(base, "ple-int8"))
    for name, tensors in (("edited", edited), ("official", official)):
        os.makedirs(os.path.join(root, name))
        save_file({**tensors, "model.embed_tokens.weight": torch.zeros(4, 4, dtype=torch.bfloat16)},
                  os.path.join(root, name, "model.safetensors"))
    paths = {"base": base, "edited": os.path.join(root, "edited"), "official": os.path.join(root, "official"),
             "out": os.path.join(root, "out")}
    return paths, official, edited


def run(w, *extra, **over):
    a = {**w, **over}
    return HE.main(["--base", a["base"], "--edited", a["edited"], "--official", a["official"], "--out", a["out"],
                    *extra])


def tree_hashes(d):
    return {os.path.relpath(os.path.join(r, f), d): hashlib.sha256(open(os.path.join(r, f), "rb").read()).hexdigest()
            for r, _, fs in os.walk(d) for f in fs if not os.path.islink(os.path.join(r, f))}


def refused(w, what, *extra, **over):
    """run must exit with a message holding `what` and leave no output directory."""
    try:
        run(w, *extra, **over)
    except SystemExit as e:
        assert isinstance(e.code, str) and what in e.code, (what, e.code)
        assert over.get("out") or not os.path.exists(w["out"]), "an output was left behind"
        return
    raise AssertionError(f"not refused: {what}")


def test_pack_unpack():
    q = torch.randint(0, 16, (16, 64), generator=torch.Generator().manual_seed(2))
    assert torch.equal(HE.unpack(HE.pack(q)), q.to(torch.int32))
    one = torch.zeros(8, 64, dtype=torch.int64)
    one[0, 3] = 5              # column 0, k = 3: nibble 3 of word 0
    one[0, 7] = 15             # k = 7: nibble 7, the word's sign bit
    assert HE.pack(one)[0, 0].item() == (5 << 12) + (15 << 28) - (1 << 32)


def test_requantise():
    w = torch.randn(8, 256, generator=torch.Generator().manual_seed(4)) * 0.05
    s_base = torch.full((8, 4), -0.01)
    s_base[0, 1] = 0.0                                  # a zero scale with nonzero weights
    w[1, :64] = 0.0                                     # a zero scale and an all-zero group
    s_base[1, 0] = 0.0
    w[3, 128:192] = torch.round(w[3, 128:192] / 0.01).clamp(-7, 7) * 0.01   # on the base's grid: no error there
    w[4, 192:256] = w[4, 192:256].clamp(-0.07, 0.07)
    w[4, 200] = -0.3                                    # 30 steps: clipped to 8 on the base's scale
    q, s, fresh = HE.requantise(w, s_base)
    assert s[0, 1] > 0 and s[4, 3] > 0
    assert s[1, 0] == 0 and (q[1, :64] == 8).all()
    assert s[3, 2] == s_base[3, 2]
    want = (torch.round(w[3, 128:192] / s_base[3, 2]) + 8).clamp(0, 15)
    assert torch.equal(q[3, 128:192].float(), want)
    assert s[4, 3] == (2 * w[4, 192:256].abs().max() / 15).to(torch.float16).float()
    assert 0 < fresh < 1 and q.min() >= 0 and q.max() <= 15
    rtn = (2 * w.reshape(8, 4, 64).abs().amax(-1) / 15).to(torch.float16).float()
    for s_other in (s_base, rtn):                       # each group no worse than either scale alone
        q_o = (torch.where(s_other.repeat_interleave(64, 1) != 0,
                           torch.round(w / s_other.repeat_interleave(64, 1)), torch.zeros_like(w)) + 8).clamp(0, 15)
        err = (HE.dequant(q, s) - w).square().reshape(8, 4, 64).sum(-1)
        err_o = (HE.dequant(q_o.to(torch.int64), s_other) - w).square().reshape(8, 4, 64).sum(-1)
        assert (err <= err_o + 1e-12).all()


def test_build():
    root = tempfile.mkdtemp(prefix="heretic_export_")
    try:
        w, official, edited = make_world(root)
        before = tree_hashes(w["base"])
        run(w, "--expect-edited", "2")
        assert tree_hashes(w["base"]) == before, "the base changed"
        out, base = w["out"], w["base"]
        prov = json.load(open(os.path.join(out, "heretic_export.json")))
        assert prov["edited_linears"] == 2 and prov["linears"] == 3 and prov["bf16_tensors"] == 0
        for fn in ("model.safetensors.index.json", "config.json", SHARDS[2], "tok/tokenizer.json"):
            assert os.path.samefile(os.path.join(out, fn), os.path.join(base, fn)), fn
        assert os.readlink(os.path.join(out, "ple-int8")) == os.path.join(root, "elsewhere", "ple")
        assert sorted(prov["files_rewritten"]) == SHARDS[:2]
        for fn, rec in prov["files_rewritten"].items():
            assert not os.path.samefile(os.path.join(out, fn), os.path.join(base, fn))
            assert rec["sha256"] == hashlib.sha256(open(os.path.join(out, fn), "rb").read()).hexdigest()
            with safe_open(os.path.join(out, fn), "pt") as a, safe_open(os.path.join(base, fn), "pt") as b:
                assert set(a.keys()) == set(b.keys()) and a.metadata() == b.metadata()
                for n in b.keys():
                    if n not in rec["tensors_replaced"]:
                        assert torch.equal(a.get_tensor(n), b.get_tensor(n)), n
        by = {r["name"]: r for r in prov["tensors"]}
        assert sorted(by) == sorted(NAMES[:2])
        for n, shard in zip(NAMES, SHARDS):
            with safe_open(os.path.join(out, shard), "pt") as a, safe_open(os.path.join(base, shard), "pt") as b:
                qw, sc = a.get_tensor(n + ".qweight"), a.get_tensor(n + ".scales")
                qw0, sc0 = b.get_tensor(n + ".qweight"), b.get_tensor(n + ".scales")
            if n == NAMES[2]:
                assert torch.equal(qw, qw0) and torch.equal(sc, sc0)
                continue
            assert sc.dtype == torch.float16 and qw.dtype == torch.int32
            assert HE.sha256_bytes(HE.tensor_bytes(qw)) == by[n]["qweight_sha256"]
            assert HE.sha256_bytes(HE.tensor_bytes(sc)) == by[n]["scales_sha256"]
            assert by[n]["edited"]["sha256"] == HE.sha256_bytes(HE.tensor_bytes(edited[n + ".weight"]))
            got, was = HE.dequant(HE.unpack(qw), sc.float().t()), HE.dequant(HE.unpack(qw0), sc0.float().t())
            we, wo = edited[n + ".weight"].float(), official[n + ".weight"].float()
            delta = we - wo
            kept = ((got - was) * delta).sum() / (delta * delta).sum()
            assert kept > 0.95 and abs(kept.item() - by[n]["edit_kept"]) < 1e-4, (n, kept)
            err_new, err_old = (got - we).norm() / we.norm(), (was - wo).norm() / wo.norm()
            assert err_new < 1.3 * err_old, (err_new, err_old)
        print("  edit kept", {n.split("layers.")[1]: round(r["edit_kept"], 4) for n, r in by.items()})
    finally:
        shutil.rmtree(root)


def test_kept_floor():
    """The kept-share floor refuses an edit of EDIT_RESOLVED of |W| or more that the requantised linear loses; a
    smaller edit is requantised and counted (with the floor above anything reachable, so it decides alone)."""
    root = tempfile.mkdtemp(prefix="heretic_export_")
    floor = HE.KEPT_MIN
    try:
        w, official, _ = make_world(root)
        HE.KEPT_MIN = 2.0
        refused(w, "of the edit (at least 2.0)")
        n = NAMES[0] + ".weight"
        wo = official[n].float()
        d = torch.zeros_like(wo)
        d[0, :64] = wo.norm() * 0.001 / 8   # one group of one row: 0.001 of |W|
        tiny = os.path.join(root, "tiny")
        os.makedirs(tiny)
        save_file({**official, n: (wo + d).to(torch.bfloat16)}, os.path.join(tiny, "model.safetensors"))
        run(w, edited=tiny)
        prov = json.load(open(os.path.join(w["out"], "heretic_export.json")))
        (rec,) = prov["tensors"]
        assert 0 < rec["edit_over_weight"] < HE.EDIT_RESOLVED and prov["edits_under_resolution"] == 1, rec
    finally:
        HE.KEPT_MIN = floor
        shutil.rmtree(root)


def test_hf_source():
    root = tempfile.mkdtemp(prefix="heretic_export_")
    try:
        _, official, _ = make_world(root)
        d = os.path.join(root, "hf")
        os.makedirs(d)
        a, b = NAMES[0] + ".weight", NAMES[1] + ".weight"
        save_file({a: official[a]}, os.path.join(d, "s1.safetensors"))
        save_file({b: official[b], "x.weight": torch.zeros(2)}, os.path.join(d, "s2.safetensors"))
        with open(os.path.join(d, "model.safetensors.index.json"), "w") as f:
            json.dump({"weight_map": {a: "s1.safetensors", b: "s2.safetensors", "x.weight": "s2.safetensors"}}, f)
        asked = []

        class Local(HE.HfSource):
            def read(self, file, start, end):
                asked.append((file, start, end))
                data = open(os.path.join(d, file), "rb").read()
                return data if end is None else data[start:end]

        src = Local("a/b", "0" * 40)
        for n in (a, b):
            t, at = src.get(n)
            assert torch.equal(t, official[n]) and at["end"] - at["start"] == official[n].numel() * 2
        assert src.get("nope.weight") is None
        try:
            src.get("x.weight")
        except SystemExit as e:
            assert "not BF16" in str(e)
        else:
            raise AssertionError("an f32 tensor was read as BF16")
        assert asked.count(("s2.safetensors", 0, 8)) == 1, "the header was read twice"
        assert isinstance(HE.open_source("hf:a/b@" + "1" * 40), HE.HfSource)

        blob, ranges = os.urandom(2 * HE.CHUNK + 5), []

        class Ranges(HE.HfSource):
            def __init__(self):
                self.pool = HE.concurrent.futures.ThreadPoolExecutor(HE.CONNECTIONS)

            def range(self, file, start, end):
                ranges.append((start, end))
                return blob[start:end]

        r = Ranges()
        assert r.read("f", 3, len(blob)) == blob[3:] and len(ranges) == 3, ranges   # cut into CHUNK ranges, in order
        assert r.read("f", 0, 8) == blob[:8] and ranges[-1] == (0, 8)                  # a small read is one request
    finally:
        shutil.rmtree(root)


def test_refuses():
    root = tempfile.mkdtemp(prefix="heretic_export_")
    try:
        w, official, edited = make_world(root)
        cfg = os.path.join(w["base"], "config.json")
        with open(cfg, "w") as f:
            json.dump({**CONFIG, "quantization_config": {**QC, "group_size": 128}}, f)
        refused(w, "AutoRound int4 g64")
        with open(cfg, "w") as f:
            json.dump({**CONFIG, "model_type": "qwen4"}, f)
        refused(w, "model_type is 'qwen4'")
        with open(cfg, "w") as f:
            json.dump(CONFIG, f)

        ix = os.path.join(w["base"], "model.safetensors.index.json")
        good = open(ix).read()
        wm = json.loads(good)
        wm["weight_map"][NAMES[0] + ".g_idx"] = SHARDS[0]
        with open(ix, "w") as f:
            json.dump(wm, f)
        refused(w, "g_idx")
        with open(ix, "w") as f:
            f.write(good)

        def variant(tensors, change):
            """a directory of `tensors` with the changes (name -> tensor, None drops it)."""
            p = tempfile.mkdtemp(dir=root)
            kept = {k: v for k, v in {**tensors, **change}.items() if v is not None}
            save_file(kept, os.path.join(p, "model.safetensors"))
            return p

        n0, n1, n2 = (n + ".weight" for n in NAMES)
        refused(w, "BF16", edited=variant(edited, {n0: edited[n0].float()}))
        refused(w, "[16, 256] (finite", edited=variant(edited, {n0: edited[n0][:16]}))
        refused(w, "finite: False", edited=variant(edited, {n0: torch.full((N, K), float("nan")).to(torch.bfloat16)}))
        refused(w, "no " + n2, edited=variant(edited, {n2: None}))
        refused(w, "not made from it", official=variant(official, {n1: (torch.randn(N, K) / 16).to(torch.bfloat16)}))
        refused(w, "not an edit of that model", edited=variant(edited, {n1: (torch.randn(N, K) / 16).to(torch.bfloat16)}))
        refused(w, "changes 0 of the 3", edited=w["official"])
        refused(w, "2 of the 3 int4 linears and 0 of the 0 BF16 tensors looked at, 3 expected", "--expect-edited", "3")
        refused(w, "40-hex", edited="hf:a/b@abc123")
        os.makedirs(w["out"])
        refused(w, "exists", out=w["out"])
        refused(w, "is inside", out=os.path.join(w["base"], "inner"))
        assert not os.path.exists(os.path.join(w["base"], "inner"))
    finally:
        shutil.rmtree(root)


FN, FK = 128, 512   # large enough that the measured share kept of a 3% edit varies by well under 0.01
FLASH = {   # shard -> tensor names; ".qweight" names are int4 linears (qweight, scales, qzeros)
    "model-00001-of-00004.safetensors": [P + "0.linear_attn.in_proj_qkv.qweight", P + "0.linear_attn.A_log"],
    "model-00002-of-00004.safetensors": [P + "3.self_attn.q_proj.qweight"],
    "model-00003-of-00004.safetensors": [P + "0.mlp.shared_expert.gate_proj.qweight",
                                         P + "0.mlp.experts.0.gate_proj.qweight", P + "0.input_layernorm.weight"],
    "model-00004-of-00004.safetensors": ["mtp.layers.0.self_attn.o_proj.weight",
                                         P + "1.ple.ple_embedding.ngram_embedding.shard_0.weight",
                                         P + "1.ple.ple_embedding.layer_multipliers"],
}
QKV, QP, SHARED, ROUTED = (P + s for s in ("0.linear_attn.in_proj_qkv", "3.self_attn.q_proj",
                                            "0.mlp.shared_expert.gate_proj", "0.mlp.experts.0.gate_proj"))
A_LOG, NORM, MTP_O = P + "0.linear_attn.A_log", P + "0.input_layernorm.weight", "mtp.layers.0.self_attn.o_proj.weight"
TABLE = P + "1.ple.ple_embedding.ngram_embedding.shard_0.weight"


def make_flash_world(root):
    """A Qwen3.8-Flash-Next-shaped base (model_type qwen4_exp) with its BF16 sources, and an edit like Swift 1.5's
    heretic: a small full-rank change of 3% on in_proj_qkv, a rank-1 change of a quarter on q_proj, the BF16 A_log and
    the MTP layer's BF16 o_proj changed; the shared expert, the norm and a routed expert (whose edited BF16 copy
    differs, as a converter's may) left. The n-gram table and the I64 tensor are in the base only."""
    g = torch.Generator().manual_seed(7)
    official = {n + ".weight": (torch.randn(FN, FK, generator=g) / 16).to(torch.bfloat16)
                for n in (QKV, QP, SHARED, ROUTED)}
    official[A_LOG] = torch.randn(8, generator=g).to(torch.bfloat16)
    official[NORM] = torch.ones(FK, dtype=torch.bfloat16)
    official[MTP_O] = (torch.randn(FN, FK, generator=g) / 16).to(torch.bfloat16)
    edited = dict(official)
    w = official[QKV + ".weight"].float()
    d = torch.randn(FN, FK, generator=g)
    edited[QKV + ".weight"] = (w + d * (0.03 * w.norm() / d.norm())).to(torch.bfloat16)
    w = official[QP + ".weight"].float()
    d = torch.randn(FN, 1, generator=g) @ torch.randn(1, FK, generator=g)
    edited[QP + ".weight"] = (w + d * (0.25 * w.norm() / d.norm())).to(torch.bfloat16)
    edited[ROUTED + ".weight"] = (official[ROUTED + ".weight"].float() + 0.01).to(torch.bfloat16)
    edited[A_LOG] = (official[A_LOG].float() + 0.5).to(torch.bfloat16)
    edited[MTP_O] = (official[MTP_O].float() * 1.1).to(torch.bfloat16)
    base = os.path.join(root, "base")
    os.makedirs(base)
    wm = {}
    for i, (fn, names) in enumerate(FLASH.items()):
        tensors = {}
        for n in names:
            if n.endswith(".qweight"):
                p = n[:-len(".qweight")]
                qw, sc, qz = autoround_like(official[p + ".weight"], 20 + len(tensors) + i)
                tensors.update({p + ".qweight": qw, p + ".scales": sc, p + ".qzeros": qz})
            elif n == TABLE:
                tensors[n] = torch.randn(64, 16, generator=g).to(torch.bfloat16)
            elif n.endswith("layer_multipliers"):
                tensors[n] = torch.tensor([1, 2, 3], dtype=torch.int64)
            else:
                tensors[n] = official[n]
        save_file(tensors, os.path.join(base, fn), metadata={"format": "pt"})
        wm.update({t: fn for t in tensors})
    with open(os.path.join(base, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": wm}, f)
    with open(os.path.join(base, "config.json"), "w") as f:
        json.dump({**CONFIG, "model_type": "qwen4_exp"}, f)
    small = {"tokenizer.json": '{"pre_tokenizer": {"pattern": "[\\\\p{L}\\\\p{M}]+"}}',
             "generation_config.json": '{"temperature": 1.0, "top_k": 20}', "chat_template.jinja": "{{ messages }}"}
    for fn, text in small.items():
        with open(os.path.join(base, fn), "w") as f:
            f.write(text)
    for name, tensors in (("edited", edited), ("official", official)):
        os.makedirs(os.path.join(root, name))
        save_file(tensors, os.path.join(root, name, "model.safetensors"))
    with open(os.path.join(root, "edited", "tokenizer.json"), "w") as f:
        f.write('{"pre_tokenizer": {"pattern": "\\\\p{L}+"}}')
    with open(os.path.join(root, "edited", "generation_config.json"), "w") as f:
        f.write('{\n  "top_k": 20,\n  "temperature": 1.0\n}\n')
    paths = {"base": base, "edited": os.path.join(root, "edited"), "official": os.path.join(root, "official"),
             "out": os.path.join(root, "out")}
    return paths, official, edited


def test_flash_next_build():
    root = tempfile.mkdtemp(prefix="heretic_export_")
    try:
        w, official, edited = make_flash_world(root)
        before = tree_hashes(w["base"])
        run(w, "--expect-edited", "4", "--keep-routed-experts")
        assert tree_hashes(w["base"]) == before, "the base changed"
        out, base = w["out"], w["base"]
        prov = json.load(open(os.path.join(out, "heretic_export.json")))
        assert prov["model"] == "Qwen3.8-Flash-Next"
        assert prov["routed_experts"] == "kept, not read (--keep-routed-experts)"
        assert (prov["linears"], prov["edited_linears"], prov["bf16_tensors"], prov["copied_bf16_tensors"]) == \
            (3, 2, 3, 2)
        assert prov["families"] == {
            "requantised": {"model.language_model.layers.N.linear_attn.in_proj_qkv": 1,
                            "model.language_model.layers.N.self_attn.q_proj": 1},
            "copied": {"model.language_model.layers.N.linear_attn.A_log": 1, "mtp.layers.N.self_attn.o_proj.weight": 1}}
        shards = list(FLASH)
        assert sorted(prov["files_rewritten"]) == [shards[0], shards[1], shards[3]]
        assert os.path.samefile(os.path.join(out, shards[2]), os.path.join(base, shards[2]))   # routed expert untouched
        with safe_open(os.path.join(out, shards[0]), "pt") as a:
            assert torch.equal(a.get_tensor(A_LOG), edited[A_LOG])
        with safe_open(os.path.join(out, shards[3]), "pt") as a, safe_open(os.path.join(base, shards[3]), "pt") as b:
            assert torch.equal(a.get_tensor(MTP_O), edited[MTP_O])
            for n in (TABLE, P + "1.ple.ple_embedding.layer_multipliers"):
                assert torch.equal(a.get_tensor(n), b.get_tensor(n)), n
        by = {r["name"]: r for r in prov["tensors"]}
        for n, shard in ((QKV, shards[0]), (QP, shards[1])):
            with safe_open(os.path.join(out, shard), "pt") as a, safe_open(os.path.join(base, shard), "pt") as b:
                got = HE.dequant(HE.unpack(a.get_tensor(n + ".qweight")), a.get_tensor(n + ".scales").float().t())
                was = HE.dequant(HE.unpack(b.get_tensor(n + ".qweight")), b.get_tensor(n + ".scales").float().t())
            delta = edited[n + ".weight"].float() - official[n + ".weight"].float()
            kept = ((got - was) * delta).sum() / (delta * delta).sum()
            assert kept > HE.KEPT_MIN and abs(kept.item() - by[n]["edit_kept"]) < 1e-4, (n, kept)
        assert {r["name"] for r in prov["tensors_copied"]} == {A_LOG, MTP_O}
        assert {fn: r["edited"] for fn, r in prov["small_files"].items()} == {
            "tokenizer.json": "differs", "generation_config.json": "same", "chat_template.jinja": "absent"}
        for fn in prov["small_files"]:
            assert os.path.samefile(os.path.join(out, fn), os.path.join(base, fn)), fn
        print("  edit kept", {n.split("layers.")[1]: round(r["edit_kept"], 4) for n, r in by.items()})
    finally:
        shutil.rmtree(root)


def test_flash_next_windows():
    """hf: sources (served from the world's files): the dense linears and BF16 tensors are compared in windows first,
    and the export is byte for byte the local run's."""
    root = tempfile.mkdtemp(prefix="heretic_export_")
    read = HE.HfSource.read

    def local(self, file, start, end):
        path = os.path.join(root, self.repo.split("/")[1], file)
        if not os.path.exists(path):
            raise HE.urllib.error.HTTPError(path, 404, "Not Found", {}, None)
        data = open(path, "rb").read()
        return data if end is None else data[start:end]

    try:
        w, _, _ = make_flash_world(root)
        run(w, "--expect-edited", "4", "--keep-routed-experts")
        want = json.load(open(os.path.join(w["out"], "heretic_export.json")))
        assert want["compared"] == "in full"
        shutil.rmtree(w["out"])
        HE.HfSource.read = local
        run(w, "--expect-edited", "4", "--keep-routed-experts", edited="hf:t/edited@" + "0" * 40,
            official="hf:t/official@" + "1" * 40)
        got = json.load(open(os.path.join(w["out"], "heretic_export.json")))
        assert got["compared"].startswith(f"{HE.TENSOR_WINDOWS} windows"), got["compared"]
        assert {fn: r["sha256"] for fn, r in got["files_rewritten"].items()} == \
            {fn: r["sha256"] for fn, r in want["files_rewritten"].items()}
        assert (got["edited_linears"], got["copied_bf16_tensors"]) == (want["edited_linears"], 2)
        assert HE.spread(10) == [(0, 10)] and len(HE.spread(1 << 30)) == HE.TENSOR_WINDOWS
        assert HE.spread(1 << 30)[-1][1] == 1 << 30, "the last window ends at the tensor's last byte"
    finally:
        HE.HfSource.read = read
        shutil.rmtree(root)


def test_flash_next_refuses():
    root = tempfile.mkdtemp(prefix="heretic_export_")
    try:
        w, official, edited = make_flash_world(root)

        def variant(tensors, change):
            p = tempfile.mkdtemp(dir=root)
            kept = {k: v for k, v in {**tensors, **change}.items() if v is not None}
            save_file(kept, os.path.join(p, "model.safetensors"))
            return p

        keep = "--keep-routed-experts"
        refused(w, "is F32, the base has it BF16", keep,
                edited=variant(edited, {A_LOG: edited[A_LOG].float()}))
        refused(w, "[4] (finite: True), the base has [8]", keep, edited=variant(edited, {A_LOG: edited[A_LOG][:4]}))
        refused(w, "no " + NORM, keep, edited=variant(edited, {NORM: None}))
        other = (official[A_LOG].float() - 1).to(torch.bfloat16)
        refused(w, "the base was not made from it", keep, official=variant(official, {A_LOG: other}))
        refused(w, "2 of the 3 int4 linears and 2 of the 3 BF16 tensors looked at, 3 expected",
                "--expect-edited", "3", keep)
    finally:
        shutil.rmtree(root)


RE, RH, RI = 4, 192, 128   # experts, hidden, expert width: gate_up_proj [4, 256, 192], down_proj [4, 192, 128]
X0, XM = P + "0.mlp.experts", "mtp.layers.0.mlp.experts"
OUT_PROJ = P + "0.linear_attn.out_proj"
RSHARDS = [f"model-0000{i + 1}-of-00003.safetensors" for i in range(3)]


def make_routed_world(root):
    """A Qwen3.8-Flash-Next-shaped base whose routed experts (4 a layer, layer 0 and the MTP layer's) are int4 linears,
    made from the official stacked BF16 `gate_up_proj` (gate rows first) and `down_proj`; one dense linear. The edit, a
    rank-1 change of a tenth of |W| like Heretic's: layer 0's down_proj of experts 1 and 2 and up_proj (rows 128..256
    of gate_up_proj) of expert 3. `official` holds the dense linear only (as a vLLM checkpoint with int4 experts would,
    for this tool), `experts` the official stacks, `edited` both."""
    g = torch.Generator().manual_seed(11)
    official = {OUT_PROJ + ".weight": (torch.randn(RI, RH, generator=g) / 16).to(torch.bfloat16)}
    for x in (X0, XM):
        official[x + ".gate_up_proj"] = (torch.randn(RE, 2 * RI, RH, generator=g) / 16).to(torch.bfloat16)
        official[x + ".down_proj"] = (torch.randn(RE, RH, RI, generator=g) / 16).to(torch.bfloat16)

    def rank1(w):
        w = w.float()
        d = torch.randn(w.shape[0], 1, generator=g) @ torch.randn(1, w.shape[1], generator=g)
        return (w + d * (0.1 * w.norm() / d.norm())).to(torch.bfloat16)

    edited = dict(official)
    edited[X0 + ".down_proj"] = official[X0 + ".down_proj"].clone()
    edited[X0 + ".gate_up_proj"] = official[X0 + ".gate_up_proj"].clone()
    for e in (1, 2):
        edited[X0 + ".down_proj"][e] = rank1(official[X0 + ".down_proj"][e])
    edited[X0 + ".gate_up_proj"][3, RI:] = rank1(official[X0 + ".gate_up_proj"][3, RI:])
    base = os.path.join(root, "base")
    os.makedirs(base)
    wm = {}
    for i, (fn, x) in enumerate(zip(RSHARDS, (X0, XM, None))):
        tensors = {}
        linears = {OUT_PROJ: official[OUT_PROJ + ".weight"]} if x is None else {}
        for e in range(RE if x else 0):
            gu = official[x + ".gate_up_proj"][e]
            linears.update({f"{x}.{e}.gate_proj": gu[:RI], f"{x}.{e}.up_proj": gu[RI:],
                            f"{x}.{e}.down_proj": official[x + ".down_proj"][e]})
        for j, (p, w) in enumerate(linears.items()):
            qw, sc, qz = autoround_like(w, 100 * i + j)
            tensors.update({p + ".qweight": qw, p + ".scales": sc, p + ".qzeros": qz})
        save_file(tensors, os.path.join(base, fn), metadata={"format": "pt"})
        wm.update({t: fn for t in tensors})
    with open(os.path.join(base, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": wm}, f)
    with open(os.path.join(base, "config.json"), "w") as f:
        json.dump({**CONFIG, "model_type": "qwen4_exp"}, f)
    dense = OUT_PROJ + ".weight"
    for name, tensors in (("edited", edited), ("official", {dense: official[dense]}),
                          ("experts", {n: t for n, t in official.items() if n != dense})):
        os.makedirs(os.path.join(root, name))
        save_file(tensors, os.path.join(root, name, "model.safetensors"))
    paths = {"base": base, "edited": os.path.join(root, "edited"), "official": os.path.join(root, "official"),
             "experts": os.path.join(root, "experts"), "out": os.path.join(root, "out")}
    return paths, official, edited


def expert_linear(d, shard, p):
    with safe_open(os.path.join(d, shard), "pt") as f:
        return f.get_tensor(p + ".qweight"), f.get_tensor(p + ".scales")


CHANGED = {f"{X0}.1.down_proj", f"{X0}.2.down_proj", f"{X0}.3.up_proj"}


def check_routed_out(w, official, edited):
    """The output of the routed world's edit: the three changed expert linears requantised (the edit kept, measured
    here), every other expert linear the base's bytes, only layer 0's shard rewritten. Returns the provenance."""
    out, base = w["out"], w["base"]
    prov = json.load(open(os.path.join(out, "heretic_export.json")))
    assert prov["families"]["requantised"] == {"model.language_model.layers.N.mlp.experts.N.down_proj": 2,
                                               "model.language_model.layers.N.mlp.experts.N.up_proj": 1}
    assert {r["name"] for r in prov["tensors_routed"]} == CHANGED and prov["tensors"] == []
    assert sorted(prov["files_rewritten"]) == RSHARDS[:1]
    for fn in RSHARDS[1:]:
        assert os.path.samefile(os.path.join(out, fn), os.path.join(base, fn)), fn
    by = {r["name"]: r for r in prov["tensors_routed"]}
    for e in range(RE):
        for part, src, rows in (("gate_proj", "gate_up_proj", slice(0, RI)), ("up_proj", "gate_up_proj",
                                                                              slice(RI, 2 * RI)),
                                ("down_proj", "down_proj", slice(None))):
            p = f"{X0}.{e}.{part}"
            (qw, sc), (qw0, sc0) = expert_linear(out, RSHARDS[0], p), expert_linear(base, RSHARDS[0], p)
            if p not in CHANGED:
                assert torch.equal(qw, qw0) and torch.equal(sc, sc0), p
                continue
            got, was = HE.dequant(HE.unpack(qw), sc.float().t()), HE.dequant(HE.unpack(qw0), sc0.float().t())
            delta = edited[f"{X0}.{src}"][e][rows].float() - official[f"{X0}.{src}"][e][rows].float()
            kept = ((got - was) * delta).sum() / (delta * delta).sum()
            assert kept > HE.KEPT_MIN and abs(kept.item() - by[p]["edit_kept"]) < 1e-4, (p, kept)
            assert by[p]["edited"]["expert"] == e and by[p]["edited"]["tensor"] == f"{X0}.{src}"
    return prov


def test_routed_experts():
    root = tempfile.mkdtemp(prefix="heretic_export_")
    try:
        w, official, edited = make_routed_world(root)
        before = tree_hashes(w["base"])
        run(w, "--expect-edited", "3", "--official-experts", w["experts"])
        assert tree_hashes(w["base"]) == before, "the base changed"
        prov = check_routed_out(w, official, edited)
        info = prov["routed_experts"]
        assert info["official"] == w["experts"] and info["compared"] == "in full" and info["stacks"] == 4
        assert info["stacks_read_in_full"] == sorted(x + s for x in (X0, XM) for s in (".down_proj", ".gate_up_proj"))
        recs = prov["tensors_routed"]
        assert set(info["stack_kept"]) == {X0 + ".down_proj", X0 + ".gate_up_proj"}
        down = [r for r in recs if r["name"].endswith("down_proj")]
        want = sum(r["edit_kept"] * r["edit_sq"] for r in down) / sum(r["edit_sq"] for r in down)
        assert abs(info["stack_kept"][X0 + ".down_proj"]["kept"] - want) < 1e-9
        assert info["kept_min_stack"] == min(k["kept"] for k in info["stack_kept"].values())
        print("  edit kept", {r["name"].split("experts.")[1]: round(r["edit_kept"], 4) for r in recs})

        # an expert under the floor does not end the run: its stack is counted and the switch decides
        floor = HE.KEPT_MIN
        HE.KEPT_MIN = 2.0
        try:
            run(w, "--official-experts", w["experts"], out=os.path.join(root, "out2"))
        finally:
            HE.KEPT_MIN = floor
        info = json.load(open(os.path.join(root, "out2", "heretic_export.json")))["routed_experts"]
        assert {n: k["under_floor"] for n, k in info["stack_kept"].items()} == \
            {X0 + ".down_proj": 2, X0 + ".gate_up_proj": 1} and info["kept_min_stack"] < 2
    finally:
        shutil.rmtree(root)


def test_routed_windows():
    """hf: sources (served from the routed world's files): the stacks with a changed expert are found by their windows
    and read in full, the unchanged MTP stacks only in windows; the result is the local run's. An edit in rows no
    window touches is not seen (the limit the help states)."""
    root = tempfile.mkdtemp(prefix="heretic_export_")
    read = HE.HfSource.read
    asked = []

    def local(self, file, start, end):
        asked.append((self.repo, file, start, end))
        data = open(os.path.join(root, self.repo.split("/")[1], file), "rb").read()
        return data if end is None else data[start:end]

    try:
        w, official, edited = make_routed_world(root)
        HE.HfSource.read = local
        hf = {"edited": "hf:t/edited@" + "0" * 40, "experts": "hf:t/experts@" + "1" * 40}
        run(w, "--expect-edited", "3", "--official-experts", hf["experts"], edited=hf["edited"])
        prov = check_routed_out(w, official, edited)
        assert prov["routed_experts"]["stacks_read_in_full"] == [X0 + ".down_proj", X0 + ".gate_up_proj"]
        for repo in ("t/edited", "t/experts"):
            head = HE.HfSource(repo, "0" * 40)
            for name in (XM + ".gate_up_proj", XM + ".down_proj", X0 + ".down_proj"):
                _, at, e = head.where(name)
                size = math.prod(e["shape"]) * 2
                reads = [b - a for r, _, a, b in asked if r == repo and b and a < at + size and b > at]
                if name.startswith(XM):
                    assert len(reads) == HE.WINDOWS and max(reads) <= HE.WINDOW, (repo, name, reads)
                else:
                    assert sum(reads) >= size, (repo, name, sum(reads), size)

        shutil.rmtree(w["out"])
        hidden = dict(official)   # expert 0's first rows: no window lies there (window 0 starts 1/32 into it)
        hidden[X0 + ".down_proj"] = official[X0 + ".down_proj"].clone()
        hidden[X0 + ".down_proj"][0, :2] += 0.5
        os.makedirs(os.path.join(root, "hidden"))
        save_file(hidden, os.path.join(root, "hidden", "model.safetensors"))
        refused(w, "changes 0 of the 1 int4 linears, 0 routed-expert linears in the 0 of 4 stacks read in full",
                "--official-experts", hf["experts"], edited="hf:t/hidden@" + "2" * 40)
    finally:
        HE.HfSource.read = read
        shutil.rmtree(root)


def test_routed_refuses():
    root = tempfile.mkdtemp(prefix="heretic_export_")
    try:
        w, official, edited = make_routed_world(root)

        def variant(tensors, change):
            p = tempfile.mkdtemp(dir=root)
            kept = {k: v for k, v in {**tensors, **change}.items() if v is not None}
            save_file(kept, os.path.join(p, "model.safetensors"))
            return p

        gu = X0 + ".gate_up_proj"
        refused(w, f"official: {gu} is missing; the routed experts are read as one stacked BF16 "
                   f"[4, 256, {RH}]")                                      # the official dir holds no stacks
        refused(w, "is missing", "--official-experts", w["experts"], edited=variant(edited, {gu: None}))
        refused(w, f"{gu} is F16 [4, 256, {RH}]", "--official-experts",
                variant(official, {gu: official[gu].half()}))
        refused(w, f"{gu} is BF16 [4, {RH}, 256]", "--official-experts",
                variant(official, {gu: official[gu].transpose(1, 2).contiguous()}))
        # gate and up the other way round in both sources: the changed up_proj meets the base's gate_proj
        swap = {n: torch.cat([t[:, RI:], t[:, :RI]], 1) if n.endswith("gate_up_proj") else t
                for n, t in official.items()}
        swap_ed = {n: torch.cat([t[:, RI:], t[:, :RI]], 1) if n.endswith("gate_up_proj") else t
                   for n, t in edited.items()}
        refused(w, "the base was not made from it", "--official-experts", variant(swap, {}),
                edited=variant(swap_ed, {}))
        refused(w, "changes 0 of the 1 int4 linears and 0 of the 0 BF16 tensors", "--keep-routed-experts")
    finally:
        shutil.rmtree(root)


def main(argv):
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    if argv:
        tests = [(n, f) for n, f in tests if n in argv]
    failed = 0
    for name, fn in tests:
        print(name)
        try:
            fn()
            print("ok")
        except Exception as e:   # noqa: BLE001
            failed += 1
            import traceback
            traceback.print_exc()
            print(f"FAIL {name}: {e}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main(sys.argv[1:])
