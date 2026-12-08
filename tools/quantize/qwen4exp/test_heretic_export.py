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
                        sampling defaults and template compared with the edit's and kept
  test_flash_next_refuses  a BF16 tensor that is f32, reshaped or missing in the edit, a base whose BF16 tensor is not
                        the official's bytes, --expect-edited counting both kinds
"""
import hashlib
import json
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
        run(w, "--expect-edited", "4")
        assert tree_hashes(w["base"]) == before, "the base changed"
        out, base = w["out"], w["base"]
        prov = json.load(open(os.path.join(out, "heretic_export.json")))
        assert prov["model"] == "Qwen3.8-Flash-Next"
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


def test_flash_next_refuses():
    root = tempfile.mkdtemp(prefix="heretic_export_")
    try:
        w, official, edited = make_flash_world(root)

        def variant(tensors, change):
            p = tempfile.mkdtemp(dir=root)
            kept = {k: v for k, v in {**tensors, **change}.items() if v is not None}
            save_file(kept, os.path.join(p, "model.safetensors"))
            return p

        refused(w, "is torch.float32, the base has it BF16", edited=variant(edited, {A_LOG: edited[A_LOG].float()}))
        refused(w, "[4] (finite: True), the base has [8]", edited=variant(edited, {A_LOG: edited[A_LOG][:4]}))
        refused(w, "no " + NORM, edited=variant(edited, {NORM: None}))
        other = (official[A_LOG].float() - 1).to(torch.bfloat16)
        refused(w, "the base was not made from it", official=variant(official, {A_LOG: other}))
        refused(w, "2 of the 3 int4 linears and 2 of the 3 BF16 tensors looked at, 3 expected",
                "--expect-edited", "3")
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
