# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""Mistral 5 Nano's text reference in plain torch: the release's forward, block by block, on the CPU or a GPU.

    python -m tools.oracle.nemochonk_ref run SNAPSHOT --prompt IDS.txt --out NAME.golden.safetensors [--prompt .. --out ..]
        [--dtype fp32|bf16] [--gen 64 | --force NAME.golden.safetensors ..] [--taps N] [--spread N] [--rows FILE --rows-at N]
    python -m tools.oracle.nemochonk_ref forced SNAPSHOT --dir CONTEXTS --out DIR [--dtype fp32|bf16]
    python -m tools.oracle.nemochonk_ref texts SNAPSHOT --texts FILE.jsonl --out DIR [--act-fp8 off] [--dumps]
    python -m tools.oracle.nemochonk_ref load SNAPSHOT

`run`: the prompts walk through the blocks together (a block's experts are decoded once for all), then the greedy ids, or
another golden's, a position at a time. A golden holds `logits` from the prompt's last row on, `tokens`, `prompt_ids`,
`nll`, and with --taps N of the last N prompt rows and every generated one, a block b: `input.B` (what its mixer reads; at
the block count the final hidden rows), `mixer.B`, `ffn.B`, `streams.B`, `route.ids.B`, `route.w.B`, `select.B` (the positions
read, -1 behind the last). --spread N: `row_logits` at N `rows` spread over the prompt. --rows: 4,096 prompt rows of every mixer's output and every experts' sum in latent width.
`forced`: every <key>.prompt.ids + <key>.force.ids of a directory in one pass, in the same layout without taps.
`texts`: whole texts, a line {"id", "prompt_ids", "token_ids"} each, read with their ids given: <out>/scores.jsonl has for
each of a text's own ids what nemochonk_answers.py compares; --dumps adds <id>.taps.safetensors, the hidden rows and the block
readouts a drafter reads (the layout of dump_taps.py), and <id>.routes.safetensors (the traces offload_curve.py reads).
A pass over 4,096 ids and more is kept in a file every eight blocks (PassState), and a run that was ended goes on from there.
`load`: every tensor of the text model and the MTP layer read once, and none left over.

What is computed
- Residual: three streams, the token's embedding in each. A read is sum_s bf16(sigmoid(read_s)) stream_s with fused
  multiply-adds in fp32, s ascending, rounded to bf16, then an RMS norm in fp32 rounded once. A write is
  stream_s <- bf16(fma(update, 2 sigmoid(write_s), stream_s (1 - 0.1 sigmoid(-retention_s)))). A block reads its mixer's
  input and, with a mixture, the experts' input (the shortcut) from the same streams, before the mixer writes.
- Gated delta (M): q, three k, three v, the gate, the decay and three beta from one input; a causal depthwise convolution
  of width 4 and SiLU over q|k|v; q and k l2-normalised (eps 1e-6) and rounded; g = -exp(A) softplus(decay + dt), beta =
  sigmoid; a token decays the state once, then takes three updates S += beta (v - S k) k^T, then q / sqrt(128) reads it. The
  output times SiLU(gate) through an RMS norm over groups of 64, then wo.
- Sparse attention (*): 16 query heads on one K/V head, no rotation. K and V go through the cache's row: E4M3 with one
  power-of-two scale for 128 values. The softmax runs over the selected positions in ascending order, 64 at a time in base
  2 with a running maximum; the probabilities are rounded to bf16 against that running maximum before they meet V.
- The selection: q = wq_b(LayerNorm(x)), 4 heads of 128, k = LayerNorm(wk(x)), both E4M3 with one scale for 128 values;
  score = sum_h (weights_proj(x)_h / sqrt(128 x 4)) relu(q_h . k), fp32; the best 2,048 of the positions up to and with the
  row's own, all of them while there are no more. The makers' kernels leave the order of equal scores open: here the lower
  position wins.
- Mixture (E): the router and the latent projection read the shortcut; key = sigmoid(logit) + bias, the best 10, ties to the
  lower id, weights sigmoid / sum x 3.16; an expert is w2 relu(16 tanh(w1 x / 16))^2 with MXFP4 weights; the weighted sum in
  fp32 and rounded, an RMS norm, the projection up. The shared expert reads the streams behind the mixer. Both halves are one write.
- FP8 linears and experts read their input rounded to E4M3 with a power-of-two scale for 32 columns (--act-fp8 off: as it
  is, which is what the makers' code does on an H100).
- The head in fp32.

--dtype bf16 has a rounding to bf16 wherever the makers' kernels store one; every GEMM is an fp32 GEMM of the bf16 values
rounded once. --dtype fp32, the judge, leaves those roundings out and keeps the E4M3 ones, which the model is trained with.
--kv bf16 keeps the K/V rows in bf16 in place of E4M3.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from . import device as devices
from .dequant import fp8_decode, fp8_round, mxfp4_unpack
from .nemochonk_facts import blocks, headers

TILE = 64            # the selected positions one softmax step takes
SCORE_ROWS = 256     # the query rows the selection and the attention take together
LOG2E = 1.4426950408889634


# ---- rounding points ------------------------------------------------------------------------------------------------

def e4m3(x: torch.Tensor) -> torch.Tensor:
    """fp32 |x| <= 448 to the nearest E4M3 value, ties to even, as fp32."""
    if x.device.type == "cpu":
        return x.to(torch.float8_e4m3fn).float()
    exp = ((x.view(torch.int32) >> 23) & 0xFF).clamp(min=121)   # 2^-6 and up: x over its quantum 2^(exp - 130) is exact
    return torch.round(x * ((257 - exp) << 23).view(torch.float32)) * ((exp - 3) << 23).view(torch.float32)


def scaled_e4m3(x: torch.Tensor, group: int, up: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
    y = x.float().unflatten(-1, (-1, group))
    scale = up(y.abs().amax(-1, keepdim=True))
    inv = torch.where(scale == 0, scale, 1.0 / scale)
    return (e4m3((y * inv).clamp(-448.0, 448.0)) * scale).flatten(-2).to(x.dtype)


def act_scale(amax: torch.Tensor) -> torch.Tensor:
    """The power of two at or above amax x fp32(1 / 448): any mantissa rounds up, a denormal one above half only."""
    bits = (amax * (1.0 / 448.0)).view(torch.int32)
    exp, man = (bits >> 23) & 0xFF, bits & 0x7FFFFF
    exp = (exp + ((man != 0) & ((exp != 0) | (man > 0x400000))).int()).clamp(max=254)
    return (exp << 23).view(torch.float32)


def row_scale(amax: torch.Tensor) -> torch.Tensor:
    """The power of two at or above amax / 448."""
    return (((amax / 448.0).view(torch.int32) + 0x7FFFFF) & 0x7F800000).view(torch.float32)


def act_fp8(x: torch.Tensor) -> torch.Tensor:
    """What an FP8 linear and an expert read: E4M3, a scale for 32 columns."""
    return scaled_e4m3(x, 32, act_scale)


def cache_row(x: torch.Tensor) -> torch.Tensor:
    """A row of the K/V cache, a key or a query of the selection: E4M3, a scale for 128 values."""
    return scaled_e4m3(x, 128, row_scale)


def fma(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """a b + c in fp32 with one rounding."""
    if a.device.type == "cpu":
        return (a.double() * b.double() + c.double()).float()   # the product is exact in fp64

    def split(v):
        t = 4097.0 * v
        hi = t - (t - v)
        return hi, v - hi
    # without fp64: the rounding errors of the product and of the sum added back (equal but for a rare last bit)
    a, b, c = torch.broadcast_tensors(a, b, c)
    p = a * b
    (ah, al), (bh, bl) = split(a), split(b)
    ep = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    s = p + c
    z = s - p
    return s + (((p - (s - z)) + (c - z)) + ep)


def linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """x [T, K], w [N, K] fp32 -> [T, N] in x's dtype: the fp32 product of x's values, rounded once."""
    return F.linear(x.float(), w).to(x.dtype)


def sigmoid(x: torch.Tensor) -> torch.Tensor:
    return 1.0 / (1.0 + torch.exp(-x.float()))


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """In fp32, rounded once: the norms fused with a read of the streams."""
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * w.float()


def rms_norm_twice(x: torch.Tensor, w: torch.Tensor, eps: float, dtype: torch.dtype) -> torch.Tensor:
    """Normalised in fp32, rounded, times the weight, rounded: the norms that stand alone."""
    x = x.float()
    return ((x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)).to(dtype).float() * w.float()).to(dtype)


def layer_norm(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float) -> torch.Tensor:
    y = x.float()
    y = y - y.mean(-1, keepdim=True)
    return (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps) * w.float() + b.float()).to(x.dtype)


def relu2(x: torch.Tensor, clamp: float, twice: bool) -> torch.Tensor:
    """relu(clamp tanh(x / clamp))^2; `twice`: the clamped value is rounded too, as the experts have it."""
    c = clamp * torch.tanh(x.float() / clamp)
    return torch.relu(c.to(x.dtype).float() if twice else c).square().to(x.dtype)


try:
    import numba

    @numba.njit(parallel=True, fastmath={"reassoc", "nsz"})
    def scan_heads(s, q, k, v, decay, beta, out):
        """Model.scan on a CPU: every head walks all positions by itself, so no thread waits for another at a position."""
        for h in numba.prange(s.shape[0]):
            m = s[h]
            for t in range(q.shape[0]):
                m *= decay[t, h]
                for i in range(k.shape[2]):
                    key = k[t, h, i]
                    for a in range(m.shape[0]):
                        row, dot = m[a], numba.float32(0)
                        for c in range(key.shape[0]):
                            dot += row[c] * key[c]
                        u = (v[t, h, i, a] - dot) * beta[t, h, i]
                        for c in range(key.shape[0]):
                            row[c] += u * key[c]
                for a in range(m.shape[0]):
                    row, dot = m[a], numba.float32(0)
                    for c in range(row.shape[0]):
                        dot += row[c] * q[t, h, c]
                    out[t, h, a] = dot
except ImportError:
    scan_heads = None


# ---- the residual streams -------------------------------------------------------------------------------------------

def mix(x: torch.Tensor, logit: torch.Tensor) -> torch.Tensor:
    """The three streams [T, 3 D] weighted into one [T, D]."""
    streams = x.unflatten(-1, (logit.numel(), -1)).float()
    factor = sigmoid(logit).to(x.dtype).float()
    out = torch.zeros_like(streams[:, 0])
    for s in range(logit.numel()):
        out = fma(factor[s], streams[:, s], out)
    return out.to(x.dtype)


def read(x: torch.Tensor, logit: torch.Tensor, norm: torch.Tensor, eps: float) -> torch.Tensor:
    return rms_norm(mix(x, logit), norm, eps).to(x.dtype)


def write(x: torch.Tensor, update: torch.Tensor, gain: torch.Tensor, retention: torch.Tensor, forget: float) -> torch.Tensor:
    """`update` [T, D] fp32 into every stream."""
    streams = x.unflatten(-1, (gain.numel(), -1)).float()
    keep = fma(sigmoid(-retention.float()), torch.tensor(-forget, device=x.device), torch.tensor(1.0, device=x.device))
    return fma(update[:, None], (2.0 * sigmoid(gain))[:, None], streams * keep[:, None]).to(x.dtype).flatten(-2)


# ---- checkpoint -----------------------------------------------------------------------------------------------------

@dataclass
class Config:
    raw: dict

    def __post_init__(self):
        p, m, g, wide = self.raw, self.raw["moe"], self.raw["gdp"], self.raw["residual"]["wide_residual"]
        fits = (g["output_gate"] == "mamba2" and g["decay"] == {"activation": "softplus", "lower_bound": None}
                and m["renorm_strategy"] == "NORMALIZED_SIGMOID" and m["router_bias_space"] == "score"
                and p["ffn_type"] == "squared_relu" and p["nope"] == "nope" and not wide["wide_embedding"]
                and p["n_kv_heads"] == 1 and not p["tied_embeddings"])
        if not fits:
            raise ValueError("params.json asks for a form this reference does not compute")
        self.dim, self.eps, self.vocab, self.clamp = p["dim"], p["norm_eps"], p["vocab_size"], p["squared_relu_tanh_clamp_scale"]
        self.heads, self.head_dim = p["n_heads"], p["head_dim"]
        self.dsa, self.moe, self.gdp = p["dsa"], m, g
        self.streams, self.forget = wide["num_residuals"], wide["retention"]["max_forget"]
        self.blocks = blocks(p["hybrid_layer_pattern"])


class Tensors:
    """The checkpoint's tensors by name, mapped from its files."""

    def __init__(self, snapshot: Path):
        self.head = headers(snapshot)
        self.maps = {path: torch.from_file(str(path), shared=False, size=path.stat().st_size, dtype=torch.uint8)
                     for path in {t["file"] for t in self.head.values()}}

    def __contains__(self, name: str) -> bool:
        return name in self.head

    def __getitem__(self, name: str) -> torch.Tensor:
        t = self.head[name]
        a, b = (t["base"] + o for o in t["data_offsets"])
        raw, dtype = self.maps[t["file"]][a:b], {"U8": torch.uint8, "BF16": torch.bfloat16, "F32": torch.float32}[t["dtype"]]
        if a % dtype.itemsize:
            raw = raw.clone()
        return raw.view(dtype).view(t["shape"])


@dataclass
class DeltaState:
    s: torch.Tensor           # [H, V, K] fp32
    conv: torch.Tensor        # the last three rows of q|k|v in front of the convolution


@dataclass
class AttentionState:
    k: torch.Tensor           # the cache's rows as they read back, [n, 256]
    v: torch.Tensor
    key: torch.Tensor         # the selection's keys, [n, 128]


@dataclass
class Chat:
    """A sequence's state behind the ids it has read."""
    blocks: list = field(default_factory=list)
    length: int = 0


# this code as it was loaded: the file may be replaced while a run goes on
CODE = [hashlib.sha256((Path(__file__).parent / f).read_bytes()).hexdigest() for f in ("nemochonk_ref.py", "dequant.py")]


class PassState:
    """A long pass kept in one file every EVERY blocks: what the items' streams hold, the chats and what was noted so far. The
    same pass asked for again goes on behind the last block kept; another one (its ids, the release's revision, the settings or
    this code differ) starts anew and replaces the file."""

    EVERY, IDS = 8, 4096   # blocks between two writes; shorter passes are not kept

    def __init__(self, path: Path, model: "Model", settings: tuple, sinks: list[dict]):
        """`sinks`: the dicts the pass's note() fills; they are kept and put back."""
        self.path, self.sinks = path, sinks
        release = model.snapshot.resolve().name, hashlib.sha256((model.snapshot / "params.json").read_bytes()).hexdigest()
        self.settings = (*CODE, *release, str(model.dtype), model.act, model.kv, model.device.type, *settings)

    def key(self, items) -> str:
        return hashlib.sha256(repr((self.settings, [ids.tolist() for ids, _ in items])).encode()).hexdigest()

    def load(self, model: "Model", items) -> tuple[int, list[torch.Tensor]] | None:
        if not self.path.exists():
            return None
        kept = torch.load(self.path, map_location=model.device, weights_only=False)
        if kept["key"] != self.key(items):
            return None
        for (_, chat), blocks_ in zip(items, kept["chats"]):
            chat.blocks = blocks_
        for sink, was in zip(self.sinks, kept["sinks"]):
            sink.clear()
            sink.update(was)
        model.cut_ties = kept["cut_ties"]
        print(f"  goes on behind block {kept['next'] - 1} ({self.path})", flush=True)
        return kept["next"], kept["streams"]

    def save(self, model: "Model", items, block: int, streams: list[torch.Tensor]) -> None:
        partial = self.path.with_name(self.path.name + ".partial")
        torch.save({"key": self.key(items), "next": block + 1, "streams": streams, "chats": [chat.blocks for _, chat in items],
                    "sinks": [dict(k) for k in self.sinks], "cut_ties": model.cut_ties}, partial)
        os.replace(partial, self.path)

    def done(self) -> None:
        self.path.unlink(missing_ok=True)


# ---- the model ------------------------------------------------------------------------------------------------------

class Model:
    """`hold`: the dense weights and the head stay in memory in fp32 once read (17 GB for the release); without it a block's
    are read from the files when a pass comes to it, which the page cache serves while there is room."""

    def __init__(self, snapshot: str | Path, dtype: torch.dtype = torch.bfloat16, *, act: bool = True, kv: str = "fp8",
                 device: str | torch.device = "cpu", hold: bool = False):
        self.snapshot, self.dtype, self.act, self.kv = Path(snapshot), dtype, act, kv
        self.device, self.hold, self.held = torch.device(device), hold, {}
        self.c = Config(json.loads((self.snapshot / "params.json").read_text()))
        self.t = Tensors(self.snapshot)
        self.final_norm, self.readout = self.get("norm.weight"), self.get("wide_residual_readout.read_logit")
        self.head = self.get("output.weight")
        if hold or self.device.type != "cpu":
            self.head = self.head.float()
        self.experts: tuple[str, dict] = ("", {})   # a GPU's decoded experts of the block at hand
        self.connections = defaultdict(list)
        for n in self.t.head:
            if m := re.match(r"(layers\.\d+\.)(.*(?:_connection|_reader)\..*|(?:attention|ffn|shortcut_moe_pre)_norm\.weight)$", n):
                self.connections[m[1]].append(m[2])
        self.cut_ties = [0, 0]   # the selections whose cut falls inside a group of equal scores, and all with a cut

    def get(self, name: str) -> torch.Tensor:
        return self.t[name].to(self.device)

    def weights(self, prefix: str, names: tuple[str, ...]) -> dict[str, torch.Tensor]:
        """`names` under `prefix`, the matrices in fp32 (an FP8 linear's as it is served), the rest as stored."""
        if (prefix, names) in self.held:
            return self.held[prefix, names]
        out = {}
        for n in names:
            w = self.get(f"{prefix}{n}.weight" if f"{prefix}{n}.weight" in self.t else prefix + n)
            if f"{prefix}{n}.qscale_weight" in self.t:
                w = fp8_decode(*fp8_round(w, self.get(f"{prefix}{n}.qscale_weight")))
            out[n] = w.float() if w.dim() == 2 else w
        self.held[prefix, names] = out
        return out

    def rounded(self, x: torch.Tensor) -> torch.Tensor:
        return act_fp8(x) if self.act else x

    # gated delta

    DELTA = tuple(f"attention.{n}" for n in ("wq", "wk", "wv", "wo_gate", "w_decay", "w_beta", "wo", "q_conv1d", "k_conv1d",
                                             "v_conv1d", "o_norm", "decay.A_log", "decay.dt_bias"))

    def new_delta(self) -> DeltaState:
        g = self.c.gdp
        h, k, v, n = g["n_v_heads"], g["qk_head_dim"], g["v_head_dim"], g["num_householder"]
        return DeltaState(torch.zeros(h, v, k, device=self.device),
                          torch.zeros(g["conv_kernel_size"] - 1, h * ((1 + n) * k + n * v), dtype=self.dtype, device=self.device))

    def delta(self, x: torch.Tensor, prefix: str, st: DeltaState) -> torch.Tensor:
        w = {n.removeprefix("attention."): t for n, t in self.weights(prefix, self.DELTA).items()}
        g = self.c.gdp
        h, dk, dv, n, t = g["n_v_heads"], g["qk_head_dim"], g["v_head_dim"], g["num_householder"], x.shape[0]
        q, k, v, gate, decay, beta = (linear(x, w[m]) for m in ("wq", "wk", "wv", "wo_gate", "w_decay", "w_beta"))
        rows = torch.cat([st.conv, torch.cat([q, k, v], -1)])
        st.conv = rows[-st.conv.shape[0]:].clone()
        conv = torch.cat([w["q_conv1d"], w["k_conv1d"], w["v_conv1d"]])
        acc = torch.zeros(t, rows.shape[1], device=x.device)
        for j in range(conv.shape[1]):
            acc += rows[j:j + t].float() * conv[:, j]
        q, k, v = F.silu(acc).to(x.dtype).split([h * dk, h * n * dk, h * n * dv], -1)
        log_decay = -torch.exp(w["decay.A_log"].float()) * F.softplus(decay.float() + w["decay.dt_bias"].float())
        q, k = (self.unit(m) for m in (q.view(t, h, dk), k.view(t, h, n, dk)))
        out = self.scan(st, q * dk ** -0.5, k, v.view(t, h, n, dv).float(), torch.exp(log_decay),
                        torch.sigmoid(beta.float()).view(t, h, n)).to(x.dtype)
        gated = (out.flatten(1).float() * F.silu(gate.float())).unflatten(-1, (-1, dv))
        gated = gated * torch.rsqrt(gated.square().mean(-1, keepdim=True) + self.c.eps)
        return linear((gated.flatten(-2) * w["o_norm"].float()).to(x.dtype), w["wo"])

    def unit(self, x: torch.Tensor) -> torch.Tensor:
        y = x.float()
        return (y * (1.0 / torch.sqrt(y.square().sum(-1, keepdim=True) + 1e-6))).to(x.dtype).float()

    @staticmethod
    def scan(st: DeltaState, q, k, v, decay, beta) -> torch.Tensor:
        """The recurrence a position at a time: q [T, H, K], k [T, H, N, K], v [T, H, N, V], decay [T, H], beta [T, H, N]."""
        if scan_heads and q.device.type == "cpu" and q.dtype == torch.float32:
            numba.set_num_threads(min(torch.get_num_threads(), numba.config.NUMBA_NUM_THREADS))
            st.s, out = st.s.clone(), torch.empty(*q.shape[:2], v.shape[-1])
            scan_heads(*(x.contiguous().numpy() for x in (st.s, q, k, v, decay, beta, out)))
            return out
        s, out = st.s.clone(), []
        for t in range(q.shape[0]):
            s *= decay[t, :, None, None]
            for i in range(k.shape[2]):
                key = k[t, :, i, :, None]
                u = (v[t, :, i, :, None] - torch.bmm(s, key)) * beta[t, :, i, None, None]
                s += torch.bmm(u, key.mT)
            out.append(torch.bmm(s, q[t, :, :, None])[..., 0])
        st.s = s
        return torch.stack(out)

    # sparse attention

    ATTENTION = tuple(f"attention.{n}" for n in ("wq", "wk", "wv", "wo", "indexer.wq_b", "indexer.wk", "indexer.weights_proj",
                                                "indexer.q_input_norm.weight", "indexer.q_input_norm.bias",
                                                "indexer.k_norm.weight", "indexer.k_norm.bias"))

    def new_attention(self) -> AttentionState:
        rows = lambda n: torch.zeros(0, n, dtype=self.dtype, device=self.device)
        return AttentionState(rows(self.c.head_dim), rows(self.c.head_dim), rows(self.c.dsa["head_dim"]))

    def attention(self, x: torch.Tensor, prefix: str, st: AttentionState, kv: str, note=None) -> torch.Tensor:
        """`note(rows, positions)`: told each block of rows with the positions it reads [rows, 2,048], where it selects."""
        t, before, d = x.shape[0], st.k.shape[0], self.c.dsa
        q, k, v, key = self.rows(x, prefix, kv)
        st.k, st.v, st.key = torch.cat([st.k, k]), torch.cat([st.v, v]), torch.cat([st.key, key])
        if before + t > d["topk"]:
            iq, iw = self.asks(x, prefix)
        out = []
        for a in range(0, t, SCORE_ROWS):
            b = min(t, a + SCORE_ROWS)
            dense = max(a, min(b, d["topk"] - before))   # the rows up to here read every position there is
            if dense > a:
                n = before + dense
                past = torch.arange(n, device=x.device) <= torch.arange(before + a, n, device=x.device)[:, None]
                out.append(self.attend(q[a:dense], st.k[:n].expand(dense - a, -1, -1), st.v[:n].expand(dense - a, -1, -1), past))
            if dense < b:
                at = self.select(iq[dense:b], iw[dense:b], st.key[:before + b], before + dense)
                out.append(self.attend(q[dense:b], st.k[at], st.v[at], None))
                if note:
                    note(dense, at)
        return self.out(torch.cat(out), prefix)

    def out(self, x: torch.Tensor, prefix: str) -> torch.Tensor:
        return linear(self.rounded(x.flatten(1)), self.weights(prefix, self.ATTENTION)["attention.wo"])

    def rows(self, x: torch.Tensor, prefix: str, kv: str) -> tuple[torch.Tensor, ...]:
        """The queries [T, H, D] of the attention's input x, and what the cache keeps of it: K, V, the selection's key."""
        w = {n.removeprefix("attention."): t for n, t in self.weights(prefix, self.ATTENTION).items()}
        xr = self.rounded(x)
        stored = cache_row if kv == "fp8" else (lambda r: r.to(torch.bfloat16).to(r.dtype))
        key = layer_norm(linear(x, w["indexer.wk"]), w["indexer.k_norm.weight"], w["indexer.k_norm.bias"], self.c.dsa["norm_eps"])
        return (linear(xr, w["wq"]).view(-1, self.c.heads, self.c.head_dim), stored(linear(xr, w["wk"])),
                stored(linear(xr, w["wv"])), cache_row(key))

    def asks(self, x: torch.Tensor, prefix: str) -> tuple[torch.Tensor, torch.Tensor]:
        """The selection's queries [T, 4, 128] and head weights [T, 4], fp32."""
        w, d = {n.removeprefix("attention."): t for n, t in self.weights(prefix, self.ATTENTION).items()}, self.c.dsa
        q = layer_norm(x, w["indexer.q_input_norm.weight"], w["indexer.q_input_norm.bias"], d["norm_eps"])
        q = cache_row(linear(self.rounded(q), w["indexer.wq_b"])).float().view(-1, d["n_heads"], d["head_dim"])
        return q, linear(x, w["indexer.weights_proj"]).float() * (d["head_dim"] ** -0.5 * d["n_heads"] ** -0.5)

    @staticmethod
    def score(q: torch.Tensor, weight: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
        """[R, n] in fp32, the heads added in their order."""
        out = torch.zeros(q.shape[0], keys.shape[0], device=q.device)
        for h in range(q.shape[1]):
            out += torch.relu(q[:, h] @ keys.float().T) * weight[:, h, None]
        return out

    def select(self, q, weight, keys, first: int) -> torch.Tensor:
        """Rows [first ..): the positions of their best `topk` keys, ascending."""
        score, r, n = self.score(q, weight, keys), q.shape[0], keys.shape[0]
        score.masked_fill_(torch.arange(n, device=q.device) > torch.arange(first, first + r, device=q.device)[:, None], -math.inf)
        return self.best(score)

    def best(self, score: torch.Tensor) -> torch.Tensor:
        """The columns of each row's `topk` highest scores, ascending; of equal ones at the cut the lower columns."""
        r, k = score.shape[0], self.c.dsa["topk"]
        cut = score.topk(k, -1, sorted=False).values.amin(-1, keepdim=True)
        above, equal = score > cut, score == cut
        room = k - above.sum(-1, keepdim=True)
        self.cut_ties[0] += int((equal.sum(-1, keepdim=True) > room).sum())
        self.cut_ties[1] += r
        return (above | (equal & (equal.cumsum(-1) <= room))).nonzero()[:, 1].view(r, k)

    def attend(self, q, k, v, past) -> torch.Tensor:
        """q [R, H, D] over each row's own k, v [R, n, D] in their order; `past` [R, n]: the ones it may read (None: all)."""
        score = torch.bmm(q.float(), k.float().mT) * (self.c.head_dim ** -0.5 * LOG2E)
        if past is not None:
            score.masked_fill_(~past[:, None], -math.inf)
        top = torch.full(score.shape[:2], -math.inf, device=q.device)
        total, acc = torch.zeros_like(top), torch.zeros_like(q, dtype=torch.float32)
        for a in range(0, score.shape[-1], TILE):
            part = score[..., a:a + TILE]
            now = torch.maximum(part.amax(-1), top)
            keep, p = torch.exp2(top - now), torch.exp2(part - now[..., None])
            total = total * keep + p.sum(-1)
            acc = acc * keep[..., None] + torch.bmm(p.to(q.dtype).float(), v[:, a:a + TILE].float())
            top = now
        return (acc / total[..., None]).to(q.dtype)

    # feed-forwards

    MIXTURE = ("gate", "router_biases", "routed_expert_down_proj", "routed_expert_up_proj", "routed_expert_norm",
               "shared_experts.w1", "shared_experts.w2")

    def shared(self, x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
        return linear(self.rounded(relu2(linear(self.rounded(x), w1), self.c.clamp, False)), w2)

    def expert(self, prefix: str, e: int) -> tuple[torch.Tensor, torch.Tensor]:
        def decode():
            return tuple(mxfp4_unpack(self.get(f"{prefix}experts.{e}.{n}.weight"), self.get(f"{prefix}experts.{e}.{n}.weight_scale"))
                         for n in ("w1", "w2"))
        if self.device.type == "cpu":
            return decode()
        if self.experts[0] != prefix:
            self.experts = (prefix, {})
        if e not in self.experts[1]:
            self.experts[1][e] = decode()
        return self.experts[1][e]

    def route(self, x: torch.Tensor, w: dict) -> tuple[torch.Tensor, torch.Tensor]:
        score = torch.sigmoid(F.linear(x.float(), w["gate"]))
        key = score + w["router_biases"]
        key = torch.where(torch.isnan(key), math.inf, key)
        ids = torch.sort(key, dim=-1, descending=True, stable=True).indices[:, :self.c.moe["num_experts_per_tok"]].clone()
        part = score.gather(1, ids)
        return ids, part / part.sum(-1, keepdim=True) * self.c.moe["routed_scale"]

    def routed(self, x: torch.Tensor, prefix: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """The experts' half from the shortcut x: its output, the experts' ids and weights, their weighted sum."""
        w = self.weights(prefix, self.MIXTURE)
        ids, weight = self.route(x, w)
        latent = self.rounded(linear(x, w["routed_expert_down_proj"]))
        total = torch.zeros(latent.shape, device=x.device)
        order = torch.argsort(ids.flatten(), stable=True)
        counts = torch.bincount(ids.flatten(), minlength=self.c.moe["num_experts"]).tolist()
        at = 0
        for e, n in enumerate(counts):
            if not n:
                continue
            slots = order[at:at + n]
            at += n
            rows, (w1, w2) = slots // ids.shape[1], self.expert(prefix, e)
            y = self.rounded(relu2(linear(latent[rows], w1), self.c.clamp, True))
            total.index_add_(0, rows, F.linear(y.float(), w2) * weight.flatten()[slots, None])
        total = total.to(x.dtype)
        out = linear(rms_norm_twice(total, w["routed_expert_norm"], self.c.eps, x.dtype), w["routed_expert_up_proj"])
        return out, ids, weight, total

    # the walk

    def new_chat(self) -> Chat:
        return Chat([self.new_delta() if kind[0] == "M" else self.new_attention() for kind, _, _ in self.c.blocks])

    @torch.inference_mode()
    def forward(self, items: list[tuple[torch.Tensor, Chat]], note: Callable | None = None,
                state: PassState | None = None) -> list[torch.Tensor]:
        """[(ids [T], its chat)] -> the final hidden rows [T, D] of each; every item runs through a block before the next
        block is read. note(item, block, name, value): told `input` (what the block's mixer reads; at the block count: the
        final hidden rows), `mixer`, `ffn`, `latent` (the experts' weighted sum), `streams` (behind the block), `route.ids`,
        `route.w` and `select` (its value (first row, positions))."""
        note = note or (lambda *a: None)
        c, table = self.c, self.t["tok_embeddings.weight"]
        cuts, started = [ids.shape[0] for ids, _ in items], time.monotonic()
        state = state if sum(cuts) >= PassState.IDS else None
        first, xs = (state and state.load(self, items)) or (0, None)
        if xs is None:
            xs = [table[ids.cpu()].to(self.dtype).to(self.device).repeat(1, c.streams) for ids, _ in items]
        for b, (kind, mixer, ffn) in enumerate(c.blocks):
            if b < first:
                continue
            p = f"layers.{mixer}."
            if not self.hold:
                self.held.clear()
            w = self.connection(p)
            normed = [read(x, w["attention_connection.reader.read_logit"], w["attention_norm"], c.eps) for x in xs]
            if kind[1:] == "E":
                short = torch.cat([read(x, w["shortcut_moe_reader.read_logit"], w["shortcut_moe_pre_norm"], c.eps) for x in xs])
                routed, ids, weight, latent = (v.split(cuts) for v in self.routed(short, p))
            for i, (x, (_, chat)) in enumerate(zip(xs, items)):
                note(i, b, "input", normed[i])
                if kind[0] == "M":
                    y = self.delta(normed[i], p, chat.blocks[b])
                else:
                    y = self.attention(normed[i], p, chat.blocks[b], self.kv, lambda row, at, i=i: note(i, b, "select", (row, at)))
                note(i, b, "mixer", y)
                x = write(x, y.float(), w["attention_connection.writer.write_logit"],
                          w["attention_connection.writer.discount.retention_logit"], c.forget)
                if ffn is not None:
                    f = w if kind[1:] == "E" else self.connection(f"layers.{ffn}.")
                    z = read(x, f["ffn_connection.reader.read_logit"], f["ffn_norm"], c.eps)
                    if kind[1:] == "E":
                        m = self.weights(p, self.MIXTURE)
                        up = routed[i].float() + self.shared(z, m["shared_experts.w1"], m["shared_experts.w2"]).float()
                        for name, v in (("route.ids", ids[i]), ("route.w", weight[i]), ("latent", latent[i])):
                            note(i, b, name, v)
                    else:
                        m = self.weights(f"layers.{ffn}.", ("ffn.ffn.w1", "ffn.ffn.w2"))
                        up = self.shared(z, m["ffn.ffn.w1"], m["ffn.ffn.w2"]).float()
                    note(i, b, "ffn", up)
                    x = write(x, up, f["ffn_connection.writer.write_logit"],
                              f["ffn_connection.writer.discount.retention_logit"], c.forget)
                note(i, b, "streams", x)
                xs[i] = x
            if sum(cuts) >= 4096:
                print(f"  block {b} ({kind}): {time.monotonic() - started:.0f} s", flush=True)
            if state and ((b + 1) % PassState.EVERY == 0 or b + 1 == len(c.blocks)):
                state.save(self, items, b, xs)
        out = []
        for i, (x, (_, chat)) in enumerate(zip(xs, items)):
            chat.length += x.shape[0]
            out.append(read(x, self.readout, self.final_norm, c.eps))
            note(i, len(c.blocks), "input", out[-1])
        return out

    def connection(self, prefix: str) -> dict[str, torch.Tensor]:
        """The scalars and norms around a sublayer's reads and writes."""
        return {n.removesuffix(".weight"): self.get(prefix + n) for n in self.connections[prefix]}

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return torch.cat([F.linear(hidden.float(), w.float()) for w in self.head.split(32768)], -1)


# ---- what a run writes ----------------------------------------------------------------------------------------------

class Taps:
    """The rows a golden keeps of one item: from row `first` of a pass on."""

    def __init__(self, model: Model):
        self.model, self.rows = model, defaultdict(list)
        self.picked: dict[tuple[int, int], torch.Tensor] = {}   # by block and row

    def note(self, block: int, name: str, value, first: int, start: int, count: int) -> None:
        """`value` holds rows start .. start + count - 1 of the sequence; those from `first` on are kept."""
        if name == "select":
            row, at = value
            for r in range(at.shape[0]):
                if start + row + r >= first:
                    self.picked[block, start + row + r] = at[r].int().cpu()
        elif name != "latent" and start + count > first:
            keep = value[max(0, first - start):]
            self.rows[f"{name}.{block}"].append((keep.int() if name == "route.ids" else keep).cpu().clone())

    def tensors(self, first: int, end: int) -> dict[str, torch.Tensor]:
        out = {k: torch.cat(v) for k, v in self.rows.items()}
        k = self.model.c.dsa["topk"]
        for b, (kind, _, _) in enumerate(self.model.c.blocks):
            if kind[0] == "*":
                dense = lambda p: F.pad(torch.arange(p + 1, dtype=torch.int32), (0, k - p - 1), value=-1)
                out[f"select.{b}"] = torch.stack([self.picked[b, p] if p >= k else dense(p) for p in range(first, end)])
        return out


ROWS = 4096   # of --rows


def write_goldens(model: Model, prompts: list[list[int]], outs: list[Path], gen: int, force: list[list[int]] | None, taps: int,
                  rows: tuple[Path, int] | None, spread: int = 0) -> list[list[int]]:
    chats, kept = [model.new_chat() for _ in prompts], [Taps(model) for _ in prompts]
    firsts = [max(0, len(p) - taps) if taps else math.inf for p in prompts]
    dump: dict[str, torch.Tensor] = {}
    started = time.monotonic()

    state = PassState(outs[0].with_name(outs[0].name + ".pass"), model, ("run", taps, rows and rows[1]),
                      [dump, *(d for t in kept for d in (t.rows, t.picked))])

    def step(ids: list[list[int]]) -> list[torch.Tensor]:
        def note(i, block, name, value):
            start, count = chats[i].length, len(ids[i])
            if taps:
                kept[i].note(block, name, value, firsts[i], start, count)
            if rows and i == 0 and start == 0 and name in ("mixer", "latent"):
                dump[f"{name}.{block}"] = value[rows[1]:rows[1] + ROWS].float().cpu().clone()
        return model.forward([(torch.tensor(v), c) for v, c in zip(ids, chats)], note, state if ids is prompts else None)

    hidden = step(prompts)
    print(f"prompts of {[len(p) for p in prompts]} ids: {time.monotonic() - started:.0f} s", flush=True)
    if rows:
        save_file(dump, rows[0], metadata={"row0": str(rows[1]), **describe(model)})
    logits, nll, between = [], [], []
    for h, p in zip(hidden, prompts):
        nll.append(torch.cat([surprise(model.logits(h[a:min(a + 256, len(p) - 1)]), p[a + 1:min(a + 256, len(p) - 1) + 1])
                              for a in range(0, len(p) - 1, 256)] or [torch.zeros(0)]))
        logits.append([model.logits(h[-1:]).cpu()])
        at = torch.linspace(0, len(p) - 1, spread).long()
        between.append((at.int(), model.logits(h[at]).cpu()))
    tokens: list[list[int]] = [[] for _ in prompts]
    for j in range(gen):
        for i, t in enumerate(tokens):
            t.append(force[i][j] if force else int(logits[i][-1][0].argmax()))
        for i, h in enumerate(step([t[-1:] for t in tokens])):
            logits[i].append(model.logits(h).cpu())
        if j in (0, 7):
            print(f"{j + 1} ids each: {time.monotonic() - started:.0f} s", flush=True)
    print(f"{gen} ids each: {time.monotonic() - started:.0f} s", flush=True)
    for i, (p, out) in enumerate(zip(prompts, outs)):
        values = {"logits": torch.cat(logits[i]), "tokens": torch.tensor(tokens[i], dtype=torch.int32),
                  "prompt_ids": torch.tensor(p, dtype=torch.int32), "nll": nll[i]}
        if spread:
            values |= {"rows": between[i][0], "row_logits": between[i][1]}
        if taps:
            values |= kept[i].tensors(firsts[i], len(p) + gen)
        save(values, out, {**describe(model), "n_prompt": str(len(p)), "gen": str(gen), "logits_row0": str(len(p) - 1),
                           "taps_row0": str(firsts[i]) if taps else "", "forced": str(int(force is not None))})
    state.done()
    ties, cuts = model.cut_ties
    print(f"selections whose cut falls into equal scores: {ties} of {cuts}", flush=True)
    return tokens


def surprise(logits: torch.Tensor, ids: list[int]) -> torch.Tensor:
    return -torch.log_softmax(logits, -1).gather(1, torch.tensor(ids, device=logits.device)[:, None])[:, 0].cpu()


def describe(model: Model) -> dict[str, str]:
    return {"snapshot": str(model.snapshot), "dtype": "fp32" if model.dtype == torch.float32 else "bf16", "kv": model.kv,
            "act_fp8": str(int(model.act)), "layers": str(len(model.c.blocks)), "vocab_used": str(model.c.vocab),
            "device": devices.describe(model.device)}


def save(values: dict[str, torch.Tensor], out: Path, meta: dict[str, str]) -> None:
    partial = out.with_name(out.name + ".partial")
    save_file({k: v.contiguous() for k, v in values.items()}, partial, metadata=meta)
    os.replace(partial, out)
    print(f"wrote {out}", flush=True)


def write_forced(model: Model, directory: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    ids = lambda f: list(map(int, f.read_text().split()))
    jobs = [(k, ids(directory / f"{k}.prompt.ids"), ids(directory / f"{k}.force.ids"))
            for k in sorted(f.name.removesuffix(".prompt.ids") for f in directory.glob("*.prompt.ids"))
            if not (out / f"{k}.golden.safetensors").exists()]
    if not jobs:
        return print("nothing to do")
    state = PassState(out / "pass", model, ("forced",), [])
    finals = model.forward([(torch.tensor(p + f), model.new_chat()) for _, p, f in jobs], state=state)
    for (key, p, f), h in zip(jobs, finals):
        text, n = p + f, len(p)
        nll = [surprise(model.logits(h[a:min(a + 256, n - 1)]), text[a + 1:min(a + 256, n - 1) + 1]) for a in range(0, n - 1, 256)]
        rows = [model.logits(h[a:a + 256]).cpu() for a in range(n - 1, len(text), 256)]
        save({"logits": torch.cat(rows), "tokens": torch.tensor(f, dtype=torch.int32), "prompt_ids": torch.tensor(p, dtype=torch.int32),
              "nll": torch.cat(nll or [torch.zeros(0)])}, out / f"{key}.golden.safetensors",
             {**describe(model), "n_prompt": str(n), "gen": str(len(f)), "logits_row0": str(n - 1), "forced": "1"})
    state.done()


MIN_P = 0.005   # the release's sampling: temperature 1, top-p 1, ids below 0.005 of the likeliest one's probability cut


def score_rows(logits: torch.Tensor, ids: list[int]) -> list[dict]:
    """For each row p and the id drawn behind it: q is p without the ids min-p cuts, renormalised."""
    logp = torch.log_softmax(logits.double(), -1)
    top, best = logp.max(-1)
    kept = logp >= top[:, None] + math.log(MIN_P)
    mass = torch.where(kept, logp.exp(), 0.0).sum(-1)
    logq = torch.where(kept, logp - mass.log()[:, None], 0.0)
    q = torch.where(kept, logq.exp(), 0.0)
    entropy = -(q * logq).sum(-1)
    var = (q * logq.square()).sum(-1) - entropy.square()
    own = torch.tensor(ids, device=logits.device)[:, None]
    lp = logp.gather(1, own)[:, 0]
    return [{"id": i, "logp": a, "cut": not c, "logq": a - math.log(m), "entropy": h, "var": v, "top": b, "top_q": math.exp(t) / m}
            for i, a, c, m, h, v, b, t in zip(ids, lp.tolist(), kept.gather(1, own)[:, 0].tolist(), mass.tolist(), entropy.tolist(),
                                              var.tolist(), best.tolist(), top.tolist())]


READOUTS = (0, 10, 19, 29, 39)   # the blocks a DFlash 2 drafter of this model reads behind


def write_texts(model: Model, texts: list[dict], out: Path, dumps: bool, batch: int) -> None:
    """Texts of like length together, at most `batch` ids a pass; a text whose score is there is left out."""
    out.mkdir(parents=True, exist_ok=True)
    scores = out / "scores.jsonl"
    done = {json.loads(line)["name"] for line in scores.read_text().splitlines()} if scores.exists() else set()
    todo = sorted((t for t in texts if str(t["id"]) not in done), key=lambda t: len(t["prompt_ids"]) + len(t["token_ids"]))
    mixtures = [b for b, (kind, _, _) in enumerate(model.c.blocks) if kind[1:] == "E"]
    while todo:
        took, n = [], 0
        while todo and (not took or n + len(todo[0]["prompt_ids"]) + len(todo[0]["token_ids"]) <= batch):
            took.append(todo.pop(0))
            n += len(took[-1]["prompt_ids"]) + len(took[-1]["token_ids"])
        started = time.monotonic()
        kept: list[dict] = [{} for _ in took]

        def note(i, block, name, value):
            if name == "input" and block - 1 in READOUTS or name in ("route.ids", "route.w"):
                kept[i][name, block] = value.to(torch.bfloat16 if name == "input" else value.dtype).cpu()
        ids = [t["prompt_ids"] + t["token_ids"] for t in took]
        state = PassState(out / "pass", model, ("texts", dumps), kept)
        finals = model.forward([(torch.tensor(v), model.new_chat()) for v in ids], note if dumps else None, state)
        for t, text, h, have in zip(took, ids, finals, kept):
            first = len(t["prompt_ids"]) - 1
            rows = [r for a in range(first, len(text) - 1, 256)
                    for r in score_rows(model.logits(h[a:min(a + 256, len(text) - 1)]), text[a + 1:min(a + 256, len(text) - 1) + 1])]
            name = str(t["id"])
            if dumps:
                # `layers` are the taps' here, as a drafter's reader asks for them, not the model's number of them
                meta = {**describe(model), "name": f"{t.get('kind', 'text')}/{name}", "n_prompt": str(first + 1), "n": str(len(text)),
                        "tap_from": "0", "layers": ",".join(map(str, READOUTS)), "tap_mode": "block_readout"}
                # a copy: the last readout is the same tensor, and a file holds none twice
                save({"ids": torch.tensor(text, dtype=torch.int32), "hidden": h.to(torch.bfloat16).cpu().clone(),
                      **{f"tap.L{b}": have["input", b + 1] for b in READOUTS if ("input", b + 1) in have}},
                     out / f"{name}.taps.safetensors", meta)
                routes, order = torch.stack([have["route.ids", b] for b in mixtures], 1).sort(-1)
                weight = torch.stack([have["route.w", b] for b in mixtures], 1).gather(-1, order)
                save({"ids": routes.int(), "p": weight / model.c.moe["routed_scale"]}, out / f"{name}.routes.safetensors",
                     {"layers": str(len(mixtures)), "experts": str(model.c.moe["num_experts"]),
                      "top_k": str(model.c.moe["num_experts_per_tok"]), "source": meta["name"]})
            with open(scores, "a") as f:
                f.write(json.dumps({"name": name, "kind": t.get("kind"), "n_prompt": first + 1, "act_fp8": model.act, "rows": rows}) + "\n")
        state.done()
        print(f"{len(took)} texts, {n} ids: {time.monotonic() - started:.0f} s, {len(todo)} left", flush=True)


def load_all(model: Model) -> None:
    """The names the forward reads against the files'."""
    seen: set[str] = set()
    get = model.t.__class__.__getitem__

    class Watched(Tensors):
        def __getitem__(self, name):
            seen.add(name)
            return get(self, name)
    model.t.__class__ = Watched
    seen |= {"norm.weight", "wide_residual_readout.read_logit", "output.weight"}   # the constructor's
    model.t["tok_embeddings.weight"]
    for kind, mixer, ffn in model.c.blocks:
        p = f"layers.{mixer}."
        model.connection(p)
        model.weights(p, Model.DELTA if kind[0] == "M" else Model.ATTENTION)
        if kind[1:] == "-":
            model.connection(f"layers.{ffn}.")
            model.weights(f"layers.{ffn}.", ("ffn.ffn.w1", "ffn.ffn.w2"))
        if kind[1:] == "E":
            model.weights(p, Model.MIXTURE)
            for e in range(model.c.moe["num_experts"]):
                for w in model.expert(p, e):
                    if not torch.isfinite(w).all():
                        raise SystemExit(f"{p}experts.{e}: a value that is not finite")
        model.held.clear()
    rest = [n for n in model.t.head if n not in seen and n.startswith(("layers.", "tok_", "norm.", "output.", "wide_"))]
    print(f"{len(seen)} tensors read; {len(rest)} of the text model's left over {rest[:5]}")
    if rest:
        raise SystemExit(1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    for mode in ("run", "forced", "texts", "load"):
        q = sub.add_parser(mode)
        q.add_argument("snapshot", type=Path)
        q.add_argument("--dtype", choices=("fp32", "bf16"), default="bf16")
        q.add_argument("--act-fp8", choices=("on", "off"), default="on")
        q.add_argument("--kv", choices=("fp8", "bf16"), default="fp8")
        q.add_argument("--device", default="cpu", help="cpu, or a GPU (xpu) for fp32 runs (device.py)")
        q.add_argument("--threads", type=int, default=int(os.environ.get("ORACLE_THREADS", 22)))
        q.add_argument("--hold", action="store_true", help="keep the dense weights in memory: 17 GB, faster steps")
        if mode == "run":
            q.add_argument("--prompt", type=Path, action="append", required=True)
            q.add_argument("--out", type=Path, action="append", required=True)
            q.add_argument("--gen", type=int, default=64)
            q.add_argument("--force", type=Path, action="append", help="a golden a prompt: its ids are given")
            q.add_argument("--taps", type=int, default=0)
            q.add_argument("--spread", type=int, default=0)
            q.add_argument("--rows", type=Path, help="of the first prompt")
            q.add_argument("--rows-at", type=int, default=0)
        if mode == "forced":
            q.add_argument("--dir", type=Path, required=True)
            q.add_argument("--out", type=Path, required=True)
        if mode == "texts":
            q.add_argument("--texts", type=Path, required=True)
            q.add_argument("--out", type=Path, required=True)
            q.add_argument("--dumps", action="store_true")
            q.add_argument("--batch", type=int, default=49152, help="ids a pass (a pass reads and decodes every expert)")
    a = ap.parse_args()
    if a.device == "cpu":
        from . import cpu_lock
        cpu_lock.hold()
        torch.set_num_threads(a.threads)
    elif a.dtype != "fp32":
        raise SystemExit("--device: fp32 only")
    else:
        devices.setup(a.device)
    model = Model(a.snapshot, torch.float32 if a.dtype == "fp32" else torch.bfloat16, act=a.act_fp8 == "on", kv=a.kv, device=a.device,
                  hold=a.hold)
    if a.mode == "load":
        load_all(model)
    elif a.mode == "forced":
        write_forced(model, a.dir, a.out)
    elif a.mode == "texts":
        write_texts(model, [json.loads(line) for line in a.texts.read_text().splitlines()], a.out, a.dumps, a.batch)
    else:
        from safetensors import safe_open
        if len(a.prompt) != len(a.out) or (a.force and len(a.force) != len(a.out)):
            raise SystemExit("an --out, and a --force where there is one, for each --prompt")
        force = None
        if a.force:
            force = []
            for path in a.force:
                with safe_open(path, "pt") as f:
                    force.append(f.get_tensor("tokens").tolist())
        for tokens in write_goldens(model, [list(map(int, p.read_text().split())) for p in a.prompt], a.out,
                                    len(force[0]) if force else a.gen, force, a.taps, (a.rows, a.rows_at) if a.rows else None, a.spread):
            print("ids:", tokens, flush=True)


if __name__ == "__main__":
    main()
