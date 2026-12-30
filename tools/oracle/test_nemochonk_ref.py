"""nemochonk_ref.py on the small checkpoint of nemochonk_make_tiny.py: decode against prompt, chunks, the selection against a
form written from its definition, and, where the makers' code is importable (PYTHONPATH holds it), every part it has a torch
form of (nemochonk_fork_probe.py)."""
import math

import pytest
import torch

from tools.oracle import nemochonk_mtp as M
from tools.oracle import nemochonk_ref as R
from tools.oracle.nemochonk_make_tiny import TOPK, make

DTYPES = [torch.float32, torch.bfloat16]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    torch.set_num_threads(4)
    return make(tmp_path_factory.mktemp("nemochonk"))


def ids_of(n: int, seed: int = 1) -> torch.Tensor:
    return torch.randint(0, 3000, (n,), generator=torch.Generator().manual_seed(seed))


@pytest.fixture
def row_by_row(monkeypatch):
    """Rows that do not depend on the rows beside them: a GEMM library sums in an order of the batch's shape, and a vector
    loop's exp is not its scalar tail's (taken in fp64 here)."""
    for where, name in ((torch, "exp"), (torch, "exp2"), (torch, "sigmoid"), (torch, "tanh"), (torch, "rsqrt"), (R.F, "silu"),
                        (R.F, "softplus")):
        f = getattr(where, name)
        monkeypatch.setattr(where, name, lambda x, f=f: f(x.double()).float())
    monkeypatch.setattr(R.F, "linear", lambda x, w: torch.stack([(w * v).sum(-1) for v in x]) if len(x) else x.new_zeros(0, w.shape[0]))
    monkeypatch.setattr(torch, "bmm", lambda a, b: (a[:, :, None] * b.mT[:, None]).sum(-1))
    monkeypatch.setattr(R.Model, "score", staticmethod(lambda q, weight, keys: sum(
        torch.relu((q[:, h, None] * keys.float()[None]).sum(-1)) * weight[:, h, None] for h in range(q.shape[1]))))


@pytest.mark.parametrize("dtype", DTYPES)
def test_decode_equals_prompt(tiny, dtype, row_by_row):
    """A prompt in one pass, in passes cut at odd rows and one row at a time across the selection's cut: the same bits."""
    model, ids = R.Model(tiny, dtype), ids_of(TOPK + 14)
    whole, = model.forward([(ids, model.new_chat())])
    for cuts in ((5, 6, TOPK - 1, TOPK, TOPK + 1, len(ids)), (TOPK - 6, *range(TOPK - 5, len(ids) + 1))):
        chat, out, a = model.new_chat(), [], 0
        for b in cuts:
            out += model.forward([(ids[a:b], chat)])
            a = b
        assert chat.length == len(ids)
        got = torch.cat(out)
        assert torch.equal(got, whole), f"{dtype} {cuts[:3]}: {(got != whole).any(-1).nonzero()[:3].tolist()}"


def test_scan(monkeypatch):
    """The compiled recurrence and the plain one against fp64, over a run in two pieces."""
    g = torch.Generator().manual_seed(8)
    t, h, n, dk, dv = 40, 3, 3, 128, 64
    q, k, v = torch.randn(t, h, dk, generator=g), torch.randn(t, h, n, dk, generator=g), torch.randn(t, h, n, dv, generator=g)
    x = R.F.normalize(q, dim=-1), R.F.normalize(k, dim=-1), v, torch.rand(t, h, generator=g), torch.rand(t, h, n, generator=g)

    def run(dtype, cuts=(0, 17, t)):
        st = R.DeltaState(torch.zeros(h, dv, dk, dtype=dtype), torch.zeros(0))
        return torch.cat([R.Model.scan(st, *(y[a:b].to(dtype) for y in x)) for a, b in zip(cuts, cuts[1:])]), st.s
    exact = run(torch.float64)
    forms = {"as it runs": run(torch.float32)}
    if R.scan_heads:
        assert all(torch.equal(a, b) for a, b in zip(run(torch.float32), run(torch.float32, (0, t))))
    monkeypatch.setattr(R, "scan_heads", None)
    forms["plain"] = run(torch.float32)
    for name, got in forms.items():
        for a, b in zip(got, exact):
            assert float((a - b).abs().max()) < 2e-6 * float(b.abs().max()), name


@pytest.mark.parametrize("dtype", DTYPES)
def test_items_are_independent(tiny, dtype, row_by_row):
    """Two chats in one walk are what each is alone."""
    model = R.Model(tiny, dtype)
    a, b = ids_of(20), ids_of(TOPK + 9, 2)
    both = model.forward([(a, model.new_chat()), (b, model.new_chat())])
    for ids, got in ((a, both[0]), (b, both[1])):
        assert torch.equal(got, model.forward([(ids, model.new_chat())])[0])


def test_selection(tiny):
    """The best 64 of a row's past by the definition, the lower position first among equals, and ties do fall on the cut."""
    model, g = R.Model(tiny), torch.Generator().manual_seed(3)
    q, keys = R.cache_row(torch.randn(40, 2, 128, generator=g)), R.cache_row(torch.randn(200, 128, generator=g))
    keys[50:90] = keys[7]   # equal scores that are not zero
    weight = torch.randn(40, 2, generator=g)
    got = model.select(q, weight, keys, 160)
    for r in range(40):
        score = [(sum(float(torch.relu(q[r, h] @ keys[p])) * float(weight[r, h]) for h in range(2)), p) for p in range(161 + r)]
        exact = [(round(s, 4), p) for s, p in score]
        best = sorted(p for _, p in sorted(exact, key=lambda t: (-t[0], t[1]))[:TOPK])
        assert got[r].tolist() == best, r
    assert model.cut_ties[0] > 0


def test_shortcut(tiny):
    """A block's experts read its input: a changed output of its own mixer moves the shared half and leaves theirs."""
    def run(scale):
        model, notes = R.Model(tiny), {}
        block = next(b for b, (kind, _, _) in enumerate(model.c.blocks) if kind == "ME")
        delta, own = model.delta, f"layers.{model.c.blocks[block][1]}."
        model.delta = lambda x, prefix, st: delta(x, prefix, st) * (scale if prefix == own else 1)
        model.forward([(ids_of(9), model.new_chat())], lambda i, b, name, v: notes.setdefault(name, v) if b == block else None)
        return notes
    a, b = run(1.0), run(2.0)
    assert torch.equal(a["route.ids"], b["route.ids"]) and torch.equal(a["latent"], b["latent"])
    assert not torch.equal(a["mixer"], b["mixer"]) and not torch.equal(a["ffn"], b["ffn"])


def test_dtype_forms_agree(tiny):
    """bf16 is the judge with roundings: the final rows point the same way."""
    ids = ids_of(TOPK + 20)
    rows = [m.forward([(ids, m.new_chat())])[0].float() for m in (R.Model(tiny, d) for d in DTYPES)]
    assert float(torch.cosine_similarity(*rows).median()) > 0.95


def test_goldens(tiny, tmp_path):
    """run, then forced on its ids: the same rows; taps have the shapes they name."""
    from safetensors.torch import load_file
    model, prompts = R.Model(tiny), [ids_of(12).tolist(), ids_of(TOPK + 5, 4).tolist()]
    outs = [tmp_path / f"{i}.golden.safetensors" for i in range(2)]
    tokens = R.write_goldens(model, prompts, outs, 6, None, 3, (tmp_path / "rows.safetensors", 0))
    again = [tmp_path / f"{i}.forced.safetensors" for i in range(2)]
    R.write_goldens(R.Model(tiny), prompts, again, 6, tokens, 0, None)
    for i, (a, b) in enumerate(zip(outs, again)):
        a, b = load_file(a), load_file(b)
        assert torch.equal(a["logits"], b["logits"]) and a["logits"].shape == (7, 3000)
        assert a["nll"].shape == (len(prompts[i]) - 1,)
        assert a["tokens"].tolist() == a["logits"][:-1].argmax(-1).tolist()
        assert a["input.0"].shape == (9, 256) and a["streams.2"].shape == (9, 768) and a["route.ids.2"].shape == (9, 4)
        rows = a["select.2"]
        assert rows.shape == (9, TOPK)
        assert (rows[0] >= 0).sum() == min(TOPK, len(prompts[i]) - 2)
    dump = load_file(tmp_path / "rows.safetensors")
    assert dump["mixer.0"].shape == (12, 256) and dump["latent.2"].shape == (12, 64)


def test_restart(tiny, tmp_path, monkeypatch):
    """A run ended in the middle of a pass and asked for again: it goes on behind the block kept and writes the same bytes; a pass
    with other ids or other settings does not take that state."""
    from safetensors.torch import load_file
    monkeypatch.setattr(R.PassState, "IDS", 1)
    monkeypatch.setattr(R.PassState, "EVERY", 2)
    prompts = [ids_of(12).tolist(), ids_of(TOPK + 5, 4).tolist()]
    texts = [{"id": i, "kind": "code", "prompt_ids": p, "token_ids": ids_of(6, 9 + i).tolist()} for i, p in enumerate(prompts)]
    connection, blocks_read = R.Model.connection, []

    class Ended(Exception):
        pass

    def goldens(out, act=True):
        R.write_goldens(R.Model(tiny, act=act), prompts, [out / f"{i}.golden.safetensors" for i in range(2)], 4, None, 3,
                        (out / "rows.safetensors", 0), 5)

    def whole_texts(out):
        R.write_texts(R.Model(tiny), texts, out, True, 4096)

    def counted(self, prefix, end=None):
        blocks_read.append(prefix)
        if end and len(blocks_read) > end:
            raise Ended
        return connection(self, prefix)
    for write in (goldens, whole_texts):
        whole, parts = tmp_path / f"{write.__name__}-whole", tmp_path / f"{write.__name__}-parts"
        whole.mkdir(), parts.mkdir()
        write(whole)
        monkeypatch.setattr(R.Model, "connection", lambda self, p: counted(self, p, 6))
        blocks_read.clear()
        with pytest.raises(Ended):
            write(parts)
        assert len([f for f in parts.iterdir()]) == 1   # the state alone
        monkeypatch.setattr(R.Model, "connection", counted)
        if write is goldens:   # the same ids with other settings: from the first block
            state = next(parts.iterdir())
            kept = state.read_bytes()
            blocks_read.clear()
            other = tmp_path / "other"
            other.mkdir()
            (other / state.name).write_bytes(kept)
            goldens(other, act=False)
            assert blocks_read[0] == "layers.0."
        blocks_read.clear()
        write(parts)
        assert blocks_read[0] != "layers.0."
        assert sorted(f.name for f in parts.iterdir()) == sorted(f.name for f in whole.iterdir())
        for f in whole.iterdir():
            if f.suffix == ".safetensors":
                a, b = load_file(f), load_file(parts / f.name)
                assert a.keys() == b.keys() and all(R.torch.equal(a[k], b[k]) for k in a), f.name
            else:
                assert f.read_bytes() == (parts / f.name).read_bytes(), f.name


def test_score_rows():
    """By hand: p = .6 .3 .0997 .0003; min-p 0.005 cuts the last."""
    p = torch.tensor([[.6, .3, .0997, .0003]])
    row, = R.score_rows(p.log(), [1])
    mass = .9997
    q = [.6 / mass, .3 / mass, .0997 / mass]
    entropy = -sum(v * math.log(v) for v in q)
    assert abs(row["entropy"] - entropy) < 1e-6 and abs(row["logq"] - math.log(q[1])) < 1e-6 and not row["cut"] and row["top"] == 0
    assert abs(row["var"] - (sum(v * math.log(v) ** 2 for v in q) - entropy ** 2)) < 1e-6
    assert R.score_rows(p.log(), [3])[0]["cut"]


@pytest.mark.parametrize("dtype", DTYPES)
def test_mtp(tiny, dtype, row_by_row):
    """The branches of rounds_of against the layer run a row at a time behind each anchor, across the selection's cut."""
    model = R.Model(tiny, dtype)
    mtp, ids = M.Mtp(model), ids_of(TOPK + 8, 5)
    hidden, = model.forward([(ids, model.new_chat())])
    first, last = TOPK - 5, TOPK + 3
    got = M.rounds_of(mtp, ids, hidden, first, last)
    assert got["cand3"].shape == (last - first, 4, 4, 16)
    for p in range(first, last):
        def behind(tail):
            """The outputs of the rows 0 .. p and of `tail`'s ids, each on its predecessor's output."""
            st = model.new_attention()
            out = mtp.forward(ids[1:p + 2], hidden[:p + 1], st)[-1:]
            for t in tail:
                out = mtp.forward(torch.tensor([t]), out, st)
            return mtp.best(out, 16)
        c1, l1 = behind([])
        a = p - first
        assert got["cand1"][a].tolist() == c1[0].tolist() and torch.equal(got["logp1"][a], l1[0])
        for s in (0, 3):
            c2, l2 = behind([int(c1[0, s])])
            assert got["cand2"][a, s].tolist() == c2[0].tolist() and torch.equal(got["logp2"][a, s], l2[0]), (p, s)
            c3, l3 = behind([int(c1[0, s]), int(c2[0, 2])])
            assert got["cand3"][a, s, 2].tolist() == c3[0].tolist() and torch.equal(got["logp3"][a, s, 2], l3[0]), (p, s)


def test_texts_and_mtp_files(tiny, tmp_path, monkeypatch):
    """Texts read with their ids given, the MTP fixture and rounds made of their dumps. The tap behind the last block is the final
    hidden rows."""
    from safetensors import safe_open
    from safetensors.torch import load_file
    last = len(R.Model(tiny).c.blocks) - 1
    monkeypatch.setattr(R, "READOUTS", (0, last))
    texts = [{"id": i, "kind": "code", "prompt_ids": ids_of(n, i).tolist(), "token_ids": ids_of(20, 9 + i).tolist()}
             for i, n in enumerate((8, TOPK))]
    model = R.Model(tiny)
    R.write_texts(model, texts, tmp_path, True, 4096)
    dump = load_file(tmp_path / "1.taps.safetensors")
    with safe_open(tmp_path / "1.taps.safetensors", "pt") as f:
        assert f.metadata()["layers"] == f"0,{last}" and f.metadata()["tap_mode"] == "block_readout"
    whole, = model.forward([(torch.tensor(texts[1]["prompt_ids"] + texts[1]["token_ids"]), model.new_chat())])
    assert torch.allclose(dump["hidden"].float(), whole.float(), atol=2e-2)
    assert torch.equal(dump[f"tap.L{last}"], dump["hidden"]) and dump["tap.L0"].shape == dump["hidden"].shape
    routes = load_file(tmp_path / "1.routes.safetensors")
    assert routes["ids"].shape == (TOPK + 20, 3, 4) and (routes["ids"].diff(dim=-1) > 0).all()
    assert torch.allclose(routes["p"].sum(-1), torch.ones(TOPK + 20, 3))
    mtp = M.Mtp(model)
    M.write_fixture(mtp, tmp_path / "1.taps.safetensors", tmp_path / "fixture.safetensors", 4)
    M.write_rounds(mtp, tmp_path, tmp_path / "rounds.safetensors", 16)
    fixture, rounds = load_file(tmp_path / "fixture.safetensors"), load_file(tmp_path / "rounds.safetensors")
    # the fixture's first anchor stands behind the prompt's last row, where the rounds begin
    assert fixture["drafts"][0].tolist() == [int(rounds["code__1.cand1"][0, 0]), int(rounds["code__1.cand2"][0, 0, 0]),
                                             int(rounds["code__1.cand3"][0, 0, 0, 0])]


def test_answers(tmp_path):
    """Ids drawn from the very distribution pass; from one a little sharper they do not."""
    from tools.oracle.nemochonk_answers import verdict
    g = torch.Generator().manual_seed(6)
    logits = torch.randn(20000, 50, generator=g) * 2
    z = {}
    for sharp in (1.0, 1.1):
        p = torch.softmax(logits * sharp, -1)
        p = torch.where(p >= 0.005 * p.amax(-1, keepdim=True), p, 0.0)
        ids = torch.multinomial(p, 1, generator=g)[:, 0].tolist()
        text = verdict(R.score_rows(logits, ids))
        z[sharp] = [float(part.split()[0]) for part in text.replace(";", "").split("z ")[1:]]
    assert all(abs(v) < 3 for v in z[1.0]), z
    assert all(abs(v) > 4 for v in z[1.1]), z


def test_makers_parts():
    """Every piece the makers' code has a CPU form of: no element differs but where the kernel's own order is another one."""
    pytest.importorskip("vllm.models.mistral.mistral_large5.nvidia.moe")
    from tools.oracle.nemochonk_fork_probe import EXPECTED, parts
    for what, (ours, theirs) in parts().items():
        assert what in EXPECTED or torch.equal(ours, theirs), what
        assert torch.allclose(ours.float(), theirs.float(), rtol=2 ** -6, atol=2 ** -5), what


def test_replay_of_recorded_steps():
    """The replay's tree over a recursive proposer's steps is a block drafter's where a step depends on the last pick alone."""
    from tools.oracle import drafter_replay as D
    g = torch.Generator().manual_seed(2)
    cand = torch.randint(0, 50, (3, 16), generator=g)
    logp = torch.log_softmax(torch.randn(3, 16, 16, generator=g) * 2, -1)
    deep = ({1: cand[0].tolist(), 2: cand[1].expand(16, 16).tolist(), 3: cand[2].expand(16, 16, 16).tolist()},
            {1: logp[0, 0].tolist(), 2: logp[1].tolist(), 3: logp[2].expand(16, 16, 16).tolist()})
    flat = cand.tolist(), logp.tolist()
    assert D.best_first(*deep, 15, 3) == D.best_first(*flat, 15, 3)
    text = [int(cand[0, 5]), int(cand[1, 2]), int(cand[2, 9])]
    assert D.tree_kept(*deep, text, 4000, 3) == D.tree_kept(*flat, text, 4000, 3) == 3
    short = tuple({**d, 2: d[2][:4], 3: [v[:4] for v in d[3][:4]]} for d in deep)
    assert all(len(p) < 2 or p[0] < 4 for p in D.best_first(*short, 15, 3))
