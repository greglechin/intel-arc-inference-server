#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""Checks for the Kolibri-1 and Bienenelfe 1.1 quantisation helpers (tools/quantize/kolibri/). CPU, seconds, no model.

    test_kolibri_quant.py [test_name ...]

The logic the stages rest on, without the 156 GB model: row packing, the tool-call parser and the
template's tool turn, the coverage top-up's greedy choice, the bf16 restore (refuses a changed
tensor), the engine-acceptance check on a synthetic export (accepts the right one, rejects each
kind of wrong one), the KL / top-1 / perplexity arithmetic, the card's arm choice, and the committed
prompt lists. Bienenelfe 1.1: the FP8 -> bf16 step (exact rule, rounding measured, refusals), the
shim (the port loads through auto_map and equals the reference), the AutoRound call's bf16 dense
MLPs, the check (dense MLPs bf16, readers without k/v, config keys), the synthetic config, the
script's dry run. The stages end to end on a tiny random model: tools/quantize/README.md.
"""
import json
import math
import os
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import torch  # noqa: E402

import common as C  # noqa: E402

ref = C.kolibri_ref()


class Skip(Exception):
    pass


def test_pack():
    convs = [[1] * 5, [2] * 3, [3] * 9, [4] * 2, [5] * 4]
    rows, starts = C.pack(convs, 10, seqlen=8)
    assert rows[0] == [1] * 5 + [2] * 3 and starts[0] == 2       # two whole conversations
    assert rows[1] == [3] * 8 and starts[1] == 1                 # one cut to fill the row, its tail dropped
    assert len(rows) == 2                                         # [4,4,5,5,5,5] is a partial row: dropped
    assert C.pack(convs, 1, seqlen=8)[0] == [[1] * 5 + [2] * 3]
    print("  rows start at conversation boundaries; the overflowing one is cut; partial rows dropped")


def test_tool_calls():
    sys.path.insert(0, _HERE)
    import calib
    text = ('<think>\nIch rufe das Wetter ab.\n</think>\n\n<tool_call>\n{"name": "get_weather", "arguments": '
            '{"ort": "Kiel"}}\n</tool_call>\n<tool_call>\n{"name": "rechner", "arguments": {"ausdruck": "1+1"}}\n'
            '</tool_call><tool_call>{not json}</tool_call>')
    assert calib.parse_tool_calls(text) == ["get_weather", "rechner"]
    assert calib.parse_tool_calls("keine Werkzeuge") == []
    tok_path = os.environ.get("KOLIBRI_TOKENIZER")
    if not tok_path:
        print("  parser ok; KOLIBRI_TOKENIZER not set - the template comparison is skipped")
        return
    tok = C.load_tokenizer(tok_path)
    msgs = [{"role": "user", "content": "Wetter in Kiel?"},
            {"role": "assistant", "content": "", "reasoning": "Ich rufe das Wetter ab.",
             "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": {"ort": "Kiel"}}}]},
            {"role": "tool", "content": '{"t": 7}'}]
    full = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    head = tok.apply_chat_template(msgs[:2], tokenize=False)
    ids = tok(head, add_special_tokens=False)["input_ids"]
    assert ids[-2:] == tok("<|im_end|>\n", add_special_tokens=False)["input_ids"]
    ours = ids[:-1] + calib.tool_response_ids(tok, ["get_weather"], {"get_weather": '{"t": 7}'})
    assert tok.decode(ours) == full, (tok.decode(ours), full)
    print("  parser ok; the tool turn appended after a generated <|im_end|> == the chat template's rendering")


def test_greedy_topup():
    import coverage
    deficit = torch.tensor([[5, 0, 3], [0, 2, 0]])
    per_row = torch.tensor([[[1, 0, 0], [0, 0, 0]],          # gain 1
                            [[4, 9, 0], [0, 2, 0]],          # gain 6
                            [[0, 0, 3], [0, 0, 7]],          # gain 3
                            [[0, 0, 0], [0, 0, 0]]], dtype=torch.int32)
    chosen = coverage.greedy_topup(deficit, per_row)
    assert chosen == [1, 2, 0] and int(deficit.sum()) == 0, (chosen, deficit)
    d2 = torch.tensor([[0, 0, 50]])
    assert coverage.greedy_topup(d2, torch.tensor([[[1, 1, 0]]], dtype=torch.int32)) == [] and int(d2.sum()) == 50
    print("  most deficit filled first; stops when no row helps")


def _oracle_tests():
    """tools/oracle/test_kolibri_ref.py as a module (its tiny configs and checkpoint writers)."""
    if "test_kolibri_ref" in sys.modules:
        return sys.modules["test_kolibri_ref"]
    import importlib.util
    spec = importlib.util.spec_from_file_location("test_kolibri_ref", os.path.join(C.ORACLE, "test_kolibri_ref.py"))
    t = importlib.util.module_from_spec(spec)
    sys.modules["test_kolibri_ref"] = t
    spec.loader.exec_module(t)
    return t


def _tiny_export(tmp: str, attn: str = "int4", model_type: str = "kolibri1"):
    """A bf16 source and a matching int4 export (experts, and attention when attn == int4)."""
    t = _oracle_tests()
    if model_type == "kolibri1":
        d, c, sd = t.tiny(seed=3, hidden_size=64, moe_intermediate_size=64, shared_expert_intermediate_size=64,
                          num_attention_heads=4, head_dim=16, num_key_value_heads=4)
    else:
        d, c, sd = t.tiny11(seed=3, moe_intermediate_size=64, shared_expert_intermediate_size=64,
                            mlp_only_intermediate_size=64)
    src = os.path.join(tmp, "src")
    exp = os.path.join(tmp, "exp")
    os.makedirs(src)
    os.makedirs(exp)
    t.write_checkpoint(src, d, sd)
    q = {}
    for name, w in sd.items():
        if (".mlp.experts." in name or ".mlp.shared_experts." in name or
                (attn == "int4" and ".self_attn." in name and name.endswith("_proj.weight"))):
            base = name[:-len(".weight")]
            qw, s, qz, _ = t.gptq_pack(w)
            q[base + ".qweight"], q[base + ".scales"], q[base + ".qzeros"] = qw, s, qz
        else:
            q[name] = w.float()                         # AutoRound on a CPU writes these in fp32
    qc = {"bits": 4, "group_size": 64, "sym": True, "quant_method": "auto-round",
          "packing_format": "auto_round:auto_gptq",
          "extra_config": {f"model.layers.{i}.mlp.gate": {"bits": 16, "data_type": "float"}
                           for i in range(c.num_hidden_layers)}}
    t.write_checkpoint(exp, dict(d, quantization_config=qc), q)
    return src, exp, c


def test_restore_and_check():
    import check
    with tempfile.TemporaryDirectory() as tmp:
        src, exp, c = _tiny_export(tmp)
        errs, _ = check.check(exp, src, "int4", 8)
        assert any("must be BF16" in e for e in errs), errs[:3]          # fp32 leftovers are rejected
        stats = C.restore_bf16(exp, src)
        assert stats["restored"] > 0 and stats["shards_rewritten"] > 0, stats
        errs, info = check.check(exp, src, "int4", 8)
        assert not errs, errs[:5]
        assert info["dequant_rel_err_max"] < 0.2 and info["int4_linears"] == c.num_hidden_layers * (3 * c.num_experts + 7)
        assert C.read_json(os.path.join(exp, "config.json"))["dtype"] == "bfloat16"
        print(f"  restored {stats['restored']} fp32 tensors to the source's bf16; ACCEPTED "
              f"(dequant rel err {info['dequant_rel_err_max']:.3f})")
        # each kind of wrong export is rejected
        from safetensors.torch import load_file, save_file
        fn = sorted(f for f in os.listdir(exp) if f.endswith(".safetensors"))
        shards = {f: load_file(os.path.join(exp, f)) for f in fn}

        def mutate(fnc):
            with tempfile.TemporaryDirectory() as t2:
                for f in os.listdir(exp):
                    if not f.endswith(".safetensors"):
                        with open(os.path.join(exp, f), "rb") as a, open(os.path.join(t2, f), "wb") as b:
                            b.write(a.read())
                new = {f: dict(v) for f, v in shards.items()}
                fnc(new, t2)
                for f, v in new.items():
                    save_file(v, os.path.join(t2, f))
                return check.check(t2, src, "int4", 10 ** 6)[0]       # every int4 linear dequantised

        def find(new, suffix):
            for f, v in new.items():
                for k in v:
                    if k.endswith(suffix):
                        return f, k
            raise KeyError(suffix)

        def bad_qz(new, _):
            f, k = find(new, "experts.3.up_proj.qzeros")
            new[f][k] = new[f][k].clone()
            new[f][k][0, 0] = 0x66666666
        assert any("expected 0x77777777" in e for e in mutate(bad_qz))

        def bad_gidx(new, _):
            f, k = find(new, "experts.0.gate_proj.qweight")
            K = new[f][k].shape[0] * 8
            g = (torch.arange(K, dtype=torch.int32) // 64)
            g[0] = 1                                     # k = 0 claims group 1: a permutation
            new[f][k[:-len(".qweight")] + ".g_idx"] = g
        assert any("activation-order" in e for e in mutate(bad_gidx))

        def bias_changed(new, _):
            f, k = find(new, "layers.1.moe.router.expert_bias")
            new[f][k] = new[f][k].clone() + 0.125
        assert any("differs from the bf16 source" in e for e in mutate(bias_changed))

        def shared_bf16(new, _):   # our export quantises the shared experts
            f, k = find(new, "layers.0.mlp.shared_experts.up_proj.qweight")
            base = k[:-len(".qweight")]
            for suf in (".qweight", ".scales", ".qzeros"):
                new[f].pop(base + suf, None)
            new[f][base + ".weight"] = torch.zeros(64, 64, dtype=torch.bfloat16)
        assert any("shipped unquantised" in e for e in mutate(shared_bf16))

        def transposed(new, _):
            f, k = find(new, "experts.5.down_proj.qweight")
            w = new[f][k]
            new[f][k] = w.flip(1).contiguous()
        assert any("relative error" in e for e in mutate(transposed))

        def asym(_, d2):
            cfg = C.read_json(os.path.join(d2, "config.json"))
            cfg["quantization_config"]["sym"] = False
            C.write_json(os.path.join(d2, "config.json"), cfg)
        assert any("sym true" in e for e in mutate(asym))
        print("  rejected: a bad qzeros word, a permuting g_idx, a changed expert_bias, a bf16 shared "
              "expert, a column-permuted qweight, an asymmetric config")


def test_restore_refuses_changed_tensor():
    with tempfile.TemporaryDirectory() as tmp:
        src, exp, _ = _tiny_export(tmp)
        from safetensors.torch import load_file, save_file
        f = sorted(x for x in os.listdir(exp) if x.endswith(".safetensors"))[0]
        sd = load_file(os.path.join(exp, f))
        k = next(k for k in sd if k.endswith("norm.weight"))
        sd[k] = sd[k] * 1.0001
        save_file(sd, os.path.join(exp, f))
        try:
            C.restore_bf16(exp, src)
        except SystemExit as e:
            assert "refusing" in str(e)
            print("  a tensor that is not the widened source is refused, not rounded back")
            return
        raise AssertionError("restore_bf16 accepted a changed tensor")


def test_eval_metrics():
    import evaluate

    class H:                          # a "reference" whose head is the identity on fp32 logits
        def head(self, x):
            return x.float()
    V, T = 7, 5
    lp = torch.randn(1, T, V)
    ids = torch.randint(0, V, (1, T))
    s = evaluate.metrics(H(), lp, H(), lp.clone(), ids, "cpu", chunk=2)
    m = evaluate.finish(s)
    assert m["tokens"] == T - 1 and abs(m["kl"]) < 1e-6 and m["top1"] == 1.0 and abs(m["ppl_bf16"] - m["ppl_quant"]) < 1e-6
    q = lp.clone()
    q[0, :, 0] += 2.0
    m2 = evaluate.finish(evaluate.metrics(H(), lp, H(), q, ids, "cpu"))
    P, Q = torch.log_softmax(lp[0, :-1], -1), torch.log_softmax(q[0, :-1], -1)
    want = float((P.exp() * (P - Q)).sum(-1).mean())
    assert abs(m2["kl"] - want) < 1e-6 and m2["kl"] > 0
    nll = -P.gather(1, ids[0, 1:, None]).mean()
    assert abs(m2["ppl_bf16"] - math.exp(float(nll))) < 1e-4
    b = evaluate.bars({"de": {"kl": 0.055}, "en": {"kl": 0.014}})
    assert b == {"de_target": True, "de_minimum": True, "en": False}
    print(f"  KL(P||Q) = mean over positions of sum p (log p - log q) ({m2['kl']:.4f}); bars")


def test_card_pick():
    import card
    ok = {"bars": {"de_target": False, "de_minimum": True, "en": True}}
    bad = {"bars": {"de_target": False, "de_minimum": False, "en": True}}
    assert card.pick({"tune-attn_int4": ok, "tune-attn_bf16": ok}, "auto") == "tune-attn_int4"
    assert card.pick({"tune-attn_int4": bad, "tune-attn_bf16": ok}, "auto") == "tune-attn_bf16"
    assert card.pick({"tune-attn_int4": bad, "rtn-attn_int4": ok}, "auto") is None
    assert card.pick({"rtn-attn_int4": bad}, "rtn-attn_int4") == "rtn-attn_int4"
    print("  int4 attention if it clears the bars, else bf16 attention, else no card")


def test_prompt_lists():
    P = {n: C.read_jsonl(os.path.join(C.PROMPTS, n + ".jsonl"))
         for n in ("de_chat", "en_chat", "code", "de_tools", "de_doc_tasks")}
    for n, rows in P.items():
        ids = [r["id"] for r in rows]
        assert len(ids) == len(set(ids)), n
        assert {r["split"] for r in rows} <= {"calib", "eval"}, n
        if n != "de_doc_tasks":
            assert any(r["split"] == "eval" for r in rows) and any(r["split"] == "calib" for r in rows), n
    for r in P["de_tools"]:
        names = [t["function"]["name"] for t in r["tools"]]
        assert set(r["tool_results"]) == set(names), r["id"]
        for v in r["tool_results"].values():
            json.loads(v)
    print("  " + ", ".join(f"{n} {len(v)}" for n, v in P.items()) + "; splits and tool results consistent")


def test_synth_pack_roundtrip():
    # make_synth's RTN packer against dequant.py's rule: w_hat = (q - 8) * scale
    import make_synth as S
    g = torch.Generator().manual_seed(0)
    w = torch.randn(128, 256, generator=g).to(torch.bfloat16)          # [N, K]
    qw, sc, qz = S.pack_rtn_g64(w)                                     # I32 [K/8, N], F16 [K/64, N], I32
    assert qw.shape == (32, 128) and sc.shape == (4, 128) and (qz == 0x77777777).all()
    assert qw.dtype == torch.int32 and sc.dtype == torch.float16 and qz.dtype == torch.int32
    deq = S.dequant(qw, sc)                                            # [N, K] fp32, dequant.py's rule
    rel = (deq - w.float()).norm() / w.float().norm()
    assert rel < 0.15
    # nibble order: element k of a column sits in word k // 8, bits 4 (k % 8) - dequant.py's rule
    assert torch.equal(S.dequant(qw, sc)[:, 0], (((qw[0] & 0xF) - 8).float() * sc[0].float()))
    # ... and the same bits as dequant.py itself (its bf16 output, transposed)
    assert torch.equal(ref._dequant.dequant_gptq(qw, sc, 64).t().float(), deq.to(torch.bfloat16).float())
    print(f"  RTN g64 round trip: relative error {float(rel):.4f}; nibble order and dequant.py agree")


def test_synth_config_prefix():
    import make_synth as S
    d = S.synth_config(layers=5, attn="bf16")
    assert d["num_hidden_layers"] == 5 and d["layer_types"][4] == "full_attention"
    assert d["layer_types"][:4] == ["sliding_attention"] * 4 and d["hidden_size"] == 2560
    assert d["quantization_config"]["packing_format"] == "auto_round:auto_gptq"
    assert all(d["quantization_config"]["extra_config"][f"model.layers.{i}.self_attn.q_proj"]["bits"] == 16
               for i in range(5))
    i4 = S.synth_config(layers=1, attn="int4")
    assert i4["layer_types"] == ["sliding_attention"] and not any("self_attn" in k for k in
                                                                    i4["quantization_config"]["extra_config"])
    ref.KConfig.from_dict({k: v for k, v in d.items() if k != "quantization_config"})   # the reference reads it
    print("  5 layers = 4 sliding + full layer 4; auto_round:auto_gptq; bf16 attention excluded per layer")


# --------------------------------------------------------------------------------------------
# Bienenelfe 1.1

def _write_fp8(tmp: str, scale_pow2: bool = False):
    """A tiny Bienenelfe 1.1 in the FP8 release's layout: every MLP projection F8_E4M3 with a
    128 x 128 block scale (hidden 64 and widths 64 / 48: partial blocks), the rest bf16."""
    import make_tiny
    t = _oracle_tests()
    d, c, sd = t.tiny11(seed=4, moe_intermediate_size=64, shared_expert_intermediate_size=64,
                        mlp_only_intermediate_size=192)
    fp8 = {}
    for n, w in sd.items():
        if ".mlp." in n and n.endswith("_proj.weight"):
            q, sc = make_tiny.to_fp8(w)
            if scale_pow2:
                sc = torch.exp2(torch.round(torch.log2(sc)))
            fp8[n], fp8[n + "_scale_inv"] = q, sc.float()
        else:
            fp8[n] = w
    keep = ["lm_head"] + [f"model.layers.{i}.self_attn.{p}" for i in range(c.num_hidden_layers)
                          for p in ("q_proj", "o_proj")] + [f"model.layers.{i}.mlp.gate" for i in range(2, 20)]
    t.write_checkpoint(tmp, dict(d, quantization_config={"quant_method": "fp8", "activation_scheme": "dynamic",
                                                         "weight_block_size": [128, 128],
                                                         "modules_to_not_convert": keep}), fp8)
    for fn in ("generation_config.json",):
        with open(os.path.join(C.PORT_DIR_1_1, fn), "rb") as a, open(os.path.join(tmp, fn), "wb") as b:
            b.write(a.read())
    return d, c, sd, fp8


def _dequant(argv):
    import dequant_fp8
    old = sys.argv
    try:
        sys.argv = ["dequant_fp8.py"] + argv
        dequant_fp8.main()
    finally:
        sys.argv = old


def test_dequant_fp8():
    """bf16(fp32(fp8) x scale) per 128 x 128 block (partial blocks included), the unscaled tensors
    byte for byte, config without quantization_config; the rounding measured (none with power-of-two
    scales); an FP8 tensor inside modules_to_not_convert, or a wrong scale shape, stops it."""
    from safetensors.torch import load_file
    with tempfile.TemporaryDirectory() as tmp:
        src, out = os.path.join(tmp, "fp8"), os.path.join(tmp, "bf16")
        os.makedirs(src)
        d, c, sd, fp8 = _write_fp8(src)
        _dequant(["--model", src, "--out", out])
        got = {}
        for f in os.listdir(out):
            if f.endswith(".safetensors"):
                got.update(load_file(os.path.join(out, f)))
        assert set(got) == set(sd), sorted(set(got) ^ set(sd))[:5]
        worst = 0.0
        for n, w in got.items():
            assert w.dtype == torch.bfloat16, n
            if n + "_scale_inv" in fp8:
                q, sc = fp8[n], fp8[n + "_scale_inv"]
                N, K = q.shape
                full = sc.repeat_interleave(128, 0)[:N].repeat_interleave(128, 1)[:, :K]
                assert torch.equal(w, (q.float() * full).to(torch.bfloat16)), n
                exact = q.double() * full.double()
                worst = max(worst, float(((w.double() - exact).abs() / exact.abs().clamp(min=1e-300)).max()))
            else:
                assert torch.equal(w, sd[n]), n
        cfg = C.read_json(os.path.join(out, "config.json"))
        assert "quantization_config" not in cfg and cfg["dtype"] == "bfloat16" and cfg["kv_source_layers"][9] == 4
        rep = C.read_json(os.path.join(out, "dequant_fp8.json"))
        assert not rep["exact"] and set(rep["fp8"]) == {"experts", "shared_experts", "dense_mlp"}
        assert abs(max(v["max_rel"] for v in rep["fp8"].values()) - worst) < 1e-12 and worst <= 2 ** -8
        assert os.path.exists(os.path.join(out, "generation_config.json"))
        C.make_shim(out, os.path.join(tmp, "shim"))                       # the bf16 snapshot makes a shim
        try:
            C.make_shim(src, os.path.join(tmp, "shim2"))
        except SystemExit as e:
            assert "quantised" in str(e)
        else:
            raise AssertionError("a shim of the FP8 release was made")
        rounded = sum(v["rounded"] for v in rep["fp8"].values())
        n_all = sum(v["n"] for v in rep["fp8"].values())

        src2, out2 = os.path.join(tmp, "fp8p2"), os.path.join(tmp, "bf16p2")
        os.makedirs(src2)
        _write_fp8(src2, scale_pow2=True)
        _dequant(["--model", src2, "--out", out2])
        assert C.read_json(os.path.join(out2, "dequant_fp8.json"))["exact"]

        cfg = C.read_json(os.path.join(src, "config.json"))
        cfg["quantization_config"]["modules_to_not_convert"].append("model.layers.3.mlp.experts")
        C.write_json(os.path.join(src, "config.json"), cfg)
        try:
            _dequant(["--model", src, "--out", os.path.join(tmp, "bad")])
        except SystemExit as e:
            assert "modules_to_not_convert" in str(e), e
        else:
            raise AssertionError("an FP8 tensor in modules_to_not_convert was converted")
    print(f"  {rounded} of {n_all} weights rounded to bf16, worst {worst:.2e} of the weight (bound 2^-8); "
          "power-of-two scales exact; FP8 inside modules_to_not_convert refused")


def test_shim_1_1():
    """The shim of a bf16 Bienenelfe 1.1 loads through auto_map (trust_remote_code, AutoRound's loader)
    as Kolibri1_1ForCausalLM with every port file beside it, and computes the reference's logits."""
    from transformers import AutoModelForCausalLM
    t = _oracle_tests()
    d, c, sd = t.tiny11(seed=5)
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "src")
        os.makedirs(src)
        t.write_checkpoint(src, d, sd)
        shim = C.make_shim(src, os.path.join(tmp, "shim"))
        assert {fn for _, fn in C.VARIANTS["kolibri1_1"]["files"]} <= set(os.listdir(shim))
        m = AutoModelForCausalLM.from_pretrained(shim, trust_remote_code=True, dtype=torch.bfloat16,
                                                 attn_implementation="eager").eval()
        assert type(m).__name__ == "Kolibri1_1ForCausalLM"
        ids = torch.randint(0, 250, (40,), generator=torch.Generator().manual_seed(2)).tolist()
        with torch.no_grad():
            got = m(torch.tensor([ids]), use_cache=False).logits[0].float()
        r = ref.KolibriRef(c, ref.DictSource(sd), mode="bf16", prefetch=False)
        assert torch.equal(got, r.forward(ids, 0, r.new_cache()))
    print("  auto_map -> Kolibri1_1ForCausalLM (5 port files); logits == the reference bitwise")


def test_autoround_call_1_1():
    """--print-only: the dense MLPs are named one linear at a time (a substring rule would take
    layer 10's experts too), attention added in the bf16 arm, device_map as given."""
    import subprocess
    t = _oracle_tests()
    d, c, sd = t.tiny11(seed=6)
    with tempfile.TemporaryDirectory() as tmp:
        t.write_checkpoint(tmp, d, sd)
        out = subprocess.run([sys.executable, os.path.join(_HERE, "autoround_run.py"), "--model", tmp, "--shim",
                              os.path.join(tmp, "no-shim"), "--calib", os.path.join(tmp, "none.safetensors"),
                              "--out", os.path.join(tmp, "o"), "--iters", "0", "--attn", "bf16", "--device", "cuda",
                              "--print-only"], capture_output=True, text=True, check=True).stdout
    want = ",".join(["self_attn"] + [f"model.layers.{i}.mlp.{n}_proj" for i in (0, 1) for n in ("gate", "up", "down")])
    assert f"ignore_layers={want!r}" in out and "device_map='cuda'" in out, out
    print(f"  ignore_layers={want}")


def test_check_1_1():
    """A Bienenelfe 1.1 export: dense MLPs and the readers' missing k/v are what check expects; a
    quantised dense MLP or a config key AutoRound dropped is rejected; restore_config puts it back."""
    import check
    import autoround_run
    with tempfile.TemporaryDirectory() as tmp:
        src, exp, c = _tiny_export(tmp, "int4", "kolibri1_1")
        C.restore_bf16(exp, src)
        errs, info = check.check(exp, src, "int4", 8)
        assert not errs, errs[:5]
        n_int4 = sum((4 if c.owns_kv(i) else 2) + (0 if c.is_dense(i) else 3 * c.num_experts + 3)
                     for i in range(c.num_hidden_layers))
        assert info["int4_linears"] == n_int4, (info["int4_linears"], n_int4)
        cfg = C.read_json(os.path.join(exp, "config.json"))
        cfg.pop("kv_source_layers")
        cfg["index_topk"] = 2048
        C.write_json(os.path.join(exp, "config.json"), cfg)
        errs, _ = check.check(exp, src, "int4", 8)
        assert any("kv_source_layers" in e for e in errs) and any("index_topk" in e for e in errs), errs
        assert autoround_run.restore_config(exp, src) == ["index_topk", "kv_source_layers"]
        assert {fn for _, fn in C.VARIANTS["kolibri1_1"]["files"]} <= set(os.listdir(exp))
        assert not check.check(exp, src, "int4", 8)[0]
        t = _oracle_tests()
        from safetensors.torch import load_file, save_file
        f = next(f for f in os.listdir(exp) if f.endswith(".safetensors") and
                 "model.layers.0.mlp.up_proj.weight" in load_file(os.path.join(exp, f)))
        shard = load_file(os.path.join(exp, f))
        w = shard.pop("model.layers.0.mlp.up_proj.weight")
        qw, s, qz, _ = t.gptq_pack(w)
        shard.update({"model.layers.0.mlp.up_proj.qweight": qw, "model.layers.0.mlp.up_proj.scales": s,
                      "model.layers.0.mlp.up_proj.qzeros": qz})
        save_file(shard, os.path.join(exp, f))
        errs, _ = check.check(exp, src, "int4", 8)
        assert any("mlp.up_proj.weight: missing (shipped as int4" in e for e in errs), errs
    print(f"  ACCEPTED ({n_int4} int4 linears: no k/v on layers 9 and 14, dense MLPs bf16); a dropped "
          "kv_source_layers, a changed index_topk and an int4 dense MLP rejected; restore_config puts keys back")


def test_synth_config_1_1():
    import make_synth as S
    d = S.synth_config(layers=10, attn="bf16", model_type="kolibri1_1")
    c = ref.KConfig.from_dict({k: v for k, v in d.items() if k != "quantization_config"})
    assert c.index_layers == [4] and c.kv_source_layers[9] == 4 and c.mlp_only_layers == [0, 1]
    ex = d["quantization_config"]["extra_config"]
    assert "model.layers.0.mlp.down_proj" in ex and not any(".mlp\\.gate" in k and "layers\\.1\\." in k for k in ex)
    assert "model.layers.9.self_attn.q_proj" in ex and "model.layers.9.self_attn.k_proj" not in ex
    names = ref.expected_names(c)
    assert "model.layers.9.self_attn.k_proj.weight" not in names and "model.layers.1.mlp.gate_proj.weight" in names
    print("  10 layers: dense 0-1 (bf16 in extra_config), index layer 4, layer 9 reads 4's K/V (no k/v_proj)")


def test_script_dry_run_1_1():
    import subprocess
    sh = os.path.join(C.REPO, "tools", "quantize_bienenelfe11.sh")
    out = subprocess.run([sh, "--dry-run"], capture_output=True, text=True, check=True,
                         env=dict(os.environ, OUT="/w")).stdout
    assert out.splitlines()[1] == "== bf16" and "dequant_fp8.py --model Aleph-Alpha/Bienenelfe-1.1 --out /w/Bienenelfe-1.1-BF16" in out
    assert "--gen-model Aleph-Alpha/Bienenelfe-1.1" in out and "--shim /w/Bienenelfe-1.1 " in out
    lst = subprocess.run([sh, "--list"], capture_output=True, text=True, check=True).stdout.split()
    assert lst == ["bf16", "calib", "coverage", "rtn", "tune", "eval", "check", "card"]
    bad = subprocess.run([sh, "--list"], capture_output=True, text=True, env=dict(os.environ, TP="2"))
    assert bad.returncode == 2
    k1 = subprocess.run([os.path.join(C.REPO, "tools", "quantize_kolibri1.sh"), "--list"], capture_output=True,
                        text=True, check=True).stdout.split()
    assert k1 == lst[1:]
    print("  bf16 first, generation on the FP8 release, TP 2 refused; Kolibri-1's stage list unchanged")


TESTS = [test_pack, test_tool_calls, test_greedy_topup, test_restore_and_check, test_restore_refuses_changed_tensor,
         test_eval_metrics, test_card_pick, test_prompt_lists, test_synth_pack_roundtrip, test_synth_config_prefix,
         test_dequant_fp8, test_shim_1_1, test_autoround_call_1_1, test_check_1_1, test_synth_config_1_1,
         test_script_dry_run_1_1]


def main() -> None:
    only = sys.argv[1:]
    for t in TESTS:
        if only and t.__name__ not in only:
            continue
        print(t.__name__, flush=True)
        t()
    print("ok")


if __name__ == "__main__":
    main()
