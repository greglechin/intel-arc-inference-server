#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""Checks for heretic_export.py (tools/quantize/qwen4exp/). CPU, torch + safetensors, no model download.

    test_heretic_export.py [test_name ...]

A synthetic base export (three shards, int4 g64 with signed AutoRound-style scales, a symlinked ple-int8 directory), the
official BF16 weights it was made from and an edit (a rank-1 change of a quarter of the weight's norm on two of the
three writer linears, nothing on the third):

  test_pack_unpack      the nibble order (k = 8r + j in nibble j of word r, low first) and the sign of word 31
  test_requantise       a group inside the base's grid keeps its scale and rounds on it; one past 8.5 steps and one
                        whose scale is 0 take the engine's RTN scale; an all-zero group stays scale 0 and q 8
  test_build            the output: untouched files hardlinked, the symlink kept, only the two shards with an edited
                        linear rewritten, the unedited linear's bytes the base's, the edit kept (measured here
                        independently), the provenance's hashes equal the files', the base unchanged
  test_hf_source        HfSource reads the same tensors as the safetensors files from range reads of an index + shard
  test_refuses          wrong base config, g_idx, another model's weights, f32 / reshaped / missing / non-finite
                        tensors, no edit, --expect-edited off by one, an existing output, a short revision: exit with
                        a message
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


def autoround_like(w, seed):
    """w [N, K] -> (qweight, scales F16 [K/64, N], qzeros) with a random-signed scale amax / 8, as AutoRound writes."""
    g = torch.Generator().manual_seed(seed)
    wf = w.float().reshape(N, K // 64, 64)
    sign = torch.where(torch.rand(N, K // 64, generator=g) < 0.5, -1.0, 1.0)
    s = (sign * wf.abs().amax(-1) / 8.0).to(torch.float16)
    q = (torch.round(wf / s.float().unsqueeze(-1)) + 8).clamp(0, 15).reshape(N, K).to(torch.int64)
    return HE.pack(q), s.t().contiguous(), torch.full((K // 64, N // 8), HE.QZ, dtype=torch.int32)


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
        json.dump({"quantization_config": QC}, f)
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
    w[3, 128:192] = w[3, 128:192].clamp(-0.07, 0.07)    # at most 7 steps of 0.01
    w[3, 130] = 0.0845                                  # 8.45 steps: fits
    w[4, 192:256] = w[4, 192:256].clamp(-0.07, 0.07)
    w[4, 200] = -0.0855                                 # 8.55 steps: does not
    q, s, fresh = HE.requantise(w, s_base)
    assert s[0, 1] > 0 and s[4, 3] > 0
    assert s[1, 0] == 0 and (q[1, :64] == 8).all()
    assert s[3, 2] == s_base[3, 2]
    want = (torch.round(w[3, 128:192] / s_base[3, 2]) + 8).clamp(0, 15)
    assert torch.equal(q[3, 128:192].float(), want)
    assert s[4, 3] == (2 * w[4, 192:256].abs().max() / 15).to(torch.float16).float()
    assert 0 < fresh < 1 and q.min() >= 0 and q.max() <= 15


def test_build():
    root = tempfile.mkdtemp(prefix="heretic_export_")
    try:
        w, official, edited = make_world(root)
        before = tree_hashes(w["base"])
        run(w, "--expect-edited", "2")
        assert tree_hashes(w["base"]) == before, "the base changed"
        out, base = w["out"], w["base"]
        prov = json.load(open(os.path.join(out, "heretic_export.json")))
        assert prov["edited_linears"] == 2 and prov["writer_linears"] == 3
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
            json.dump({"quantization_config": {**QC, "group_size": 128}}, f)
        refused(w, "AutoRound int4 g64")
        with open(cfg, "w") as f:
            json.dump({"quantization_config": QC}, f)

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
        refused(w, "changes 0 of the 3", edited=w["official"])
        refused(w, "2 of the 3 writer linears, 3 expected", "--expect-edited", "3")
        refused(w, "40-hex", edited="hf:a/b@abc123")
        os.makedirs(w["out"])
        refused(w, "exists", out=w["out"])
        refused(w, "is inside", out=os.path.join(w["base"], "inner"))
        assert not os.path.exists(os.path.join(w["base"], "inner"))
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
