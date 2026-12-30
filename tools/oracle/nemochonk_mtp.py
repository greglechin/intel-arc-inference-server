# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""Mistral 5 Nano's MTP layer in plain torch: its drafts, a fixture for the engine's test, and recorded rounds.

    python -m tools.oracle.nemochonk_mtp fixture SNAPSHOT --texts DIR --name NAME --out FILE [--samples 8] [--dtype fp32|bf16]
    python -m tools.oracle.nemochonk_mtp rounds SNAPSHOT --texts DIR --out FILE [--most 256] [--dtype fp32|bf16]

Both read the `<name>.taps.safetensors` of nemochonk_ref.py `texts --dumps`: a text's ids and the target's final hidden rows,
so the target itself does not run.

The layer. x = mtp_linear(norm_e(embedding) | norm_h(hidden)), an FP8 linear on the pair; then one residual stream: a sparse
attention with its own selection (K and V kept in bf16, the keys in E4M3) on attention_norm(x); r = x + a; the shared expert
reads ffn_norm(r), the router and the experts read shortcut_moe_pre_norm(x); out = mtp_norm(r + routed + shared). The
logits are the model's own head on `out`. A norm reads its sum in fp32, before the sum is rounded for the stream.

The drafts. The row at position p takes the target's hidden row p and the id at p + 1, and says the id at p + 2; its K, V
and key stand at p. It runs over every position of the text, the prompt's too. The next step stands at p + 1 with the layer's
own output in the hidden row's place and the id just drafted; the third at p + 2. When a round ends, the rows behind the last
kept id are written again from the target's hidden rows.

`rounds`: at every position of a text's continuation the 16 likeliest ids of step 1, of step 2 behind each of step 1's four
likeliest, and of step 3 behind each of those four's own four likeliest, with their log-probabilities (drafter_replay.py
walk reads the file: a chain of 3 and trees).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .nemochonk_ref import SCORE_ROWS, AttentionState, Model, describe, linear, rms_norm_twice

PREFIX = "mtp_layers.0."
BEST, SENDERS, DEPTH = 16, 4, 3


class Mtp:
    def __init__(self, model: Model):
        self.m = model
        self.norm = {n: model.get(f"{p}.weight") for n, p in (
            ("e", "mtp_norm_e"), ("h", "mtp_norm_h"), ("out", "mtp_norm"), ("attention", PREFIX + "attention_norm"),
            ("ffn", PREFIX + "ffn_norm"), ("shortcut", PREFIX + "shortcut_moe_pre_norm"))}
        self.table = model.t["tok_embeddings.weight"]

    def rms(self, x: torch.Tensor, name: str) -> torch.Tensor:
        return rms_norm_twice(x, self.norm[name], self.m.c.eps, self.m.dtype)

    def enter(self, ids: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        e = self.table[ids.cpu()].to(self.m.dtype).to(self.m.device)
        pair = torch.cat([self.rms(e, "e"), self.rms(hidden.to(self.m.dtype).to(self.m.device), "h")], -1)
        return linear(self.m.rounded(pair), self.m.weights("", ("mtp_linear",))["mtp_linear"])

    def leave(self, x: torch.Tensor, attention: torch.Tensor) -> torch.Tensor:
        total = x.float() + attention.float()
        w = self.m.weights(PREFIX, Model.MIXTURE)
        routed = self.m.routed(self.rms(x, "shortcut"), PREFIX)[0]
        ffn = (routed.float() + self.m.shared(self.rms(total, "ffn"), w["shared_experts.w1"], w["shared_experts.w2"]).float())
        return self.rms(ffn.to(x.dtype).float() + total.to(x.dtype).float(), "out")

    @torch.inference_mode()
    def forward(self, ids: torch.Tensor, hidden: torch.Tensor, st: AttentionState) -> torch.Tensor:
        """Rows at the positions behind `st`: ids [T] (each the id behind the row's position), hidden [T, D]."""
        x = self.enter(ids, hidden)
        return self.leave(x, self.m.attention(self.rms(x, "attention"), PREFIX, st, "bf16"))

    @torch.inference_mode()
    def draft(self, ids: torch.Tensor, hidden: torch.Tensor, past: AttentionState, n: torch.Tensor,
              own: list[tuple[torch.Tensor, ...]]) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """One row a branch: branch r reads the first n[r] rows of `past`, then `own` (the K, V and key of its earlier steps),
        then itself. Returns the outputs and the branches' rows."""
        m, x = self.m, self.enter(ids, hidden)
        z = self.rms(x, "attention")
        q, k, v, key = m.rows(z, PREFIX, "bf16")
        k_, v_, key_ = (torch.stack([o[i] for o in own] + [new], 1) for i, new in enumerate((k, v, key)))
        ask = m.asks(z, PREFIX) if int(n.max()) + k_.shape[1] > m.c.dsa["topk"] else None
        a = torch.cat([self.attend(q[a:b], past, n[a:b], k_[a:b], v_[a:b], key_[a:b], ask and (ask[0][a:b], ask[1][a:b]))
                       for a in range(0, len(n), SCORE_ROWS) for b in [min(len(n), a + SCORE_ROWS)]])
        return self.leave(x, m.out(a, PREFIX)), (k, v, key)

    def attend(self, q, past: AttentionState, n, k, v, key, ask) -> torch.Tensor:
        """Row r over the first n[r] rows of `past` and its branch's own k, v, key [R, E, .]."""
        m, rows, topk = self.m, past.k.shape[0], self.m.c.dsa["topk"]
        there = torch.cat([torch.arange(rows, device=n.device) < n[:, None],
                           torch.ones(len(n), k.shape[1], dtype=torch.bool, device=n.device)], 1)
        count = there.sum(-1)
        at = torch.sort(~there, dim=-1, stable=True).indices[:, :min(int(count.max()), topk)]   # those there, in order
        if (cut := count > topk).any():
            score = torch.cat([m.score(*ask, past.key), (torch.relu(torch.bmm(ask[0], key.float().mT)) * ask[1][..., None]).sum(1)], 1)
            at[cut] = m.best(score.masked_fill(~there, -math.inf)[cut])
        mine = (at >= rows)[..., None]

        def pick(shared, own):
            index = (at - rows).clamp(min=0)[..., None].expand(-1, -1, own.shape[-1])
            return torch.where(mine, own.gather(1, index), shared[at.clamp(max=rows - 1)])
        return m.attend(q, pick(past.k, k), pick(past.v, v), there.gather(1, at))

    def best(self, out: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The n likeliest ids of each row and their log-probabilities, equal ones by the lower id."""
        ids, logp = [], []
        for a in range(0, out.shape[0], 256):
            lp = torch.log_softmax(self.m.logits(out[a:a + 256]), -1)
            near = lp.topk(n + 8, -1).indices.sort(-1).values
            order = lp.gather(-1, near).sort(dim=-1, descending=True, stable=True)
            ids.append(near.gather(-1, order.indices[:, :n]))
            logp.append(order.values[:, :n])
        return torch.cat(ids), torch.cat(logp)


def read_text(path: Path) -> tuple[torch.Tensor, torch.Tensor, dict]:
    with safe_open(path, "pt") as f:
        return f.get_tensor("ids").long(), f.get_tensor("hidden"), dict(f.metadata())


def rounds_of(mtp: Mtp, ids: torch.Tensor, hidden: torch.Tensor, first: int, last: int, batch: int = 512) -> dict[str, torch.Tensor]:
    """The candidates behind every anchor p in [first, last): the id at p + 1 is known, steps say p + 2 .. p + 4."""
    st = mtp.m.new_attention()
    out = mtp.forward(ids[1:last + 1], hidden[:last], st)
    got: dict[str, list] = {}

    def keep(step: int, cand, logp, shape):
        got.setdefault(f"cand{step}", []).append(cand.view(-1, *shape, BEST).int().cpu())
        got.setdefault(f"logp{step}", []).append(logp.view(-1, *shape, BEST).float().cpu())
    dev = mtp.m.device
    for a in range(first, last, batch):
        p = torch.arange(a, min(a + batch, last), device=dev)
        c1, l1 = mtp.best(out[p], BEST)
        keep(1, c1, l1, ())
        two = p.repeat_interleave(SENDERS)
        o2, row2 = mtp.draft(c1[:, :SENDERS].flatten(), out[two], st, two + 1, [])
        c2, l2 = mtp.best(o2, BEST)
        keep(2, c2, l2, (SENDERS,))
        three, r2 = two.repeat_interleave(SENDERS), torch.arange(len(two), device=dev).repeat_interleave(SENDERS)
        o3, _ = mtp.draft(c2[:, :SENDERS].flatten(), o2[r2], st, three + 1, [tuple(t[r2] for t in row2)])
        keep(3, *mtp.best(o3, BEST), (SENDERS, SENDERS))
    return {k: torch.cat(v) for k, v in got.items()}


def write_rounds(mtp: Mtp, directory: Path, out: Path, most: int) -> None:
    values, meta = {}, {"kind": "mtp", "rows": str(DEPTH), "drafter": str(mtp.m.snapshot), "tensors": json.dumps(describe(mtp.m))}
    started = time.monotonic()
    for path in sorted(directory.glob("*.taps.safetensors")):
        ids, hidden, md = read_text(path)
        n_prompt, n = int(md["n_prompt"]), min(int(md["n"]), int(md["n_prompt"]) + most)
        # an anchor of the replay stands at the first id not drafted for, n_prompt <= p <= n - 2: the layer's row before it
        key = md["name"].replace("/", "__")
        for k, v in rounds_of(mtp, ids, hidden, n_prompt - 1, n - 2).items():
            values[f"{key}.{k}"] = v
        values[f"{key}.ids"] = ids[:n].int()
        meta[key] = json.dumps({"name": md["name"], "n_prompt": n_prompt, "n": n})
        print(f"{md['name']}: {n - 1 - n_prompt} anchors, {time.monotonic() - started:.0f} s", flush=True)
    save_file({k: v.contiguous() for k, v in values.items()}, out, metadata=meta)


def write_fixture(mtp: Mtp, path: Path, out: Path, samples: int) -> None:
    """`hidden` bf16 [T, D] and `ids` [T + 1] of a text's start: a test feeds the layer the first T rows, drafts behind the rows
    `anchors` [S] and compares `drafts` [S, 3] and `logits` fp32 [S, 3, V]."""
    ids, hidden, md = read_text(path)
    first, last = int(md["n_prompt"]) - 1, min(int(md["n"]) - 1, int(md["n_prompt"]) + 64)
    anchors = torch.linspace(first, last - 1, samples).long().unique()
    st = mtp.m.new_attention()
    rows = mtp.forward(ids[1:last + 1], hidden[:last], st)
    drafts, logits, h, n, own = [], [], rows[anchors], anchors.to(mtp.m.device) + 1, []
    for step in range(DEPTH):
        if step:
            h, row = mtp.draft(drafts[-1], h, st, n, own)
            own.append(row)
        logits.append(mtp.m.logits(h).cpu())
        drafts.append(logits[-1].argmax(-1).to(mtp.m.device))
    save_file({"hidden": hidden[:last].contiguous(), "ids": ids[:last + 1].int().contiguous(), "anchors": anchors.int(),
               "drafts": torch.stack(drafts, 1).int().cpu().contiguous(), "logits": torch.stack(logits, 1).contiguous()}, out,
              metadata={"text": md["name"], **describe(mtp.m)})
    print(f"wrote {out}: {len(anchors)} anchors of {last} rows, drafts {torch.stack(drafts, 1).tolist()}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    for mode in ("fixture", "rounds"):
        q = sub.add_parser(mode)
        q.add_argument("snapshot", type=Path)
        q.add_argument("--texts", type=Path, required=True)
        q.add_argument("--out", type=Path, required=True)
        q.add_argument("--dtype", choices=("fp32", "bf16"), default="bf16")
        q.add_argument("--threads", type=int, default=int(os.environ.get("ORACLE_THREADS", 22)))
        if mode == "fixture":
            q.add_argument("--name", required=True)
            q.add_argument("--samples", type=int, default=8)
        else:
            q.add_argument("--most", type=int, default=256, help="ids of each continuation")
    a = ap.parse_args()
    from . import cpu_lock
    cpu_lock.hold()
    torch.set_num_threads(a.threads)
    mtp = Mtp(Model(a.snapshot, torch.float32 if a.dtype == "fp32" else torch.bfloat16))
    if a.mode == "fixture":
        write_fixture(mtp, a.texts / f"{a.name}.taps.safetensors", a.out, a.samples)
    else:
        write_rounds(mtp, a.texts, a.out, a.most)


if __name__ == "__main__":
    main()
