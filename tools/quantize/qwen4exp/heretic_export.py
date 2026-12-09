#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""Put a BF16 weight edit into our int4 g64 export: a NEW export directory, the input untouched.

    heretic_export.py --base <int4 export> --edited <dir | hf:REPO@REV40> --official <dir | hf:REPO@REV40> --out <dir>
                      [--official-experts <dir | hf:REPO@REV40> | --keep-routed-experts] [--expect-edited N]

The edit is published in BF16, while the engine takes every dense projection as int4 g64. Which tensors are looked at
follows the base's config.json model_type:

  qwen4_moe (Qwen4-35B-A3B)       the three writer linears Heretic edits: `mlp.shared_expert.down_proj`,
                                  `linear_attn.out_proj`, `self_attn.o_proj` of the main model (80)
  qwen4_exp (Qwen3.8-Flash-Next)  every linear the base holds as int4 but the routed experts (300: QSA q/k/v/o, GDN
                                  in_proj_qkv / in_proj_z / out_proj, shared expert gate / up / down), every tensor it
                                  keeps BF16 but the n-gram PLE table (1,129: norms, router, gates,
                                  hyper-connections, indexer, conv1d, A_log, dt_bias, in_proj_a / b, embedding,
                                  lm_head, vision, PLE projections, the MTP layer's), and the routed experts' gate /
                                  up / down linears (512 a layer, 48 layers and the MTP layer's: 75,264), read from the
                                  stacked BF16 `mlp.experts.gate_up_proj` [E, 2I, H] (gate_proj rows 0..I, up_proj
                                  I..2I) and `mlp.experts.down_proj` [E, H, I]; the n-gram table is never read

Each is read from `--edited` and from `--official` (the weights the base export was quantised from); a linear whose
bytes differ is requantised from the edited weights, a BF16 tensor whose bytes differ is copied as it is (it must be
BF16 of the base's shape, and the base's copy must be the official's bytes), the others stay as the base has them.

The official routed experts come from `--official-experts` when given (a vLLM int4 checkpoint holds Qwen's exact BF16
dense tensors but its routed experts as int4 g128, so it can be `--official` but not this). When either source is
hf:, each stack (2.5 or 5 GB) is first compared in 16 windows of 32 KiB, window i in expert (2i+1)E/32 at (2i+1)/32 of
its length (both halves of gate_up_proj), and read in full only when a window differs: an edit confined to experts and
rows that no window touches is MISSED on an hf: source (heretic-2 changes all 512 experts of layer 33's stack);
local directories are compared in full. A full read takes 8 experts a request, 8 requests in flight.
`--keep-routed-experts` does not read them and keeps the base's, for an edit that leaves them alone given in a form
without the stacks (Swift 1.5's routed experts are Qwen's bytes).

Each edited linear is rounded to nearest (q = clamp(rint(w / s) + 8, 0, 15)) twice: on the BASE's own scales (the
signed f16 scales AutoRound tuned) and on the engine's RTN scales (f16(2 amax / 15), loader::rtn_int4_g64); each group
of 64 keeps the one with the lower squared error against the edited weights. Measured against urakozz's exports, with
kept = <dequant(new) - dequant(base), edit> / |edit|^2 and the error |dequant(new) - edited| / |edited|:

  Heretic's 31 edited writers of Qwen4-35B-A3B (a low-rank change of 6-37% of |W|): 98.8% kept (98.1-99.2%), error
  0.1169 against the base's 0.1215 against the official weights, below it on every tensor; 10-36% of the groups take
  the RTN scale. Rounding on the base's scales with a fresh scale only past 8.5 steps kept 99.1% at error 0.1210 (up
  to 0.002 above the base's); adding the edit to the base's integers kept 87% (the part below half a step is lost).
  Swift 1.5's fine-tune of Qwen3.8-Flash-Next (30 tensors, 3 layers of each of the 10 families it changes): a
  full-rank change of 0.2-2.4% of |W|, 2-17% of the int4 error, a median 0.00-0.03 of a step per weight. Adding it to
  the integers keeps 0-42% (mean 1.7%); this rule keeps 95.6-100.1% (mean 98.0%) at error 0.1034-0.1653 against the
  base's 0.1045-0.1665, 0.0007 or more below it on every tensor, 3.5-10% of the groups on the RTN scale, 4-11% of the
  integers changed. The 8.5-step rule kept 94.4-100.4% with the error up to 0.0015 above the base's; RTN alone keeps
  96-102% but its error is on average 0.010 above the base's. A rank-1 change of 15% of |W| added to the same Swift
  weights keeps 97.6-98.8%, error below the base's on all 30. trohrbaugh's heretic-2 of Qwen3.8-Flash-Next, layer 33:
  its 512 routed down_proj (3.1-5.4% of |W|) keep 97.1-98.8% (mean 98.0%) at error 0.0937-0.1065 against the base's
  0.0968-0.1114, below it on all 512, 13-19% of the groups on the RTN scale; its out_proj and shared expert down_proj
  keep 98.2% and 98.1% at 0.1018 and 0.1009 (base 0.1039, 0.1054).

A share kept near 1 means the edit is carried in expectation: below a step, the rounding of each weight moves with it.

Refused (exit 1, nothing written): a base that is not AutoRound int4 g64 symmetric in the GPTQ packing with qzeros
0x77777777, no g_idx and f16 scales, or of another model_type; a candidate missing from either source, not BF16 or of
another shape than the base's (a routed-expert stack is checked in both sources before any tensor is read); a base
whose dequantised linear is not within 0.3 of the official weight (another model, not another rounding: the exports'
own error is 0.10-0.17), or whose BF16 tensor is not the official's bytes; an edited linear more than 1.0 of |W| from
the official one (another model: another layer's weights in place measure 1.29-1.62, the real edits 0.002-0.37); an
edit that changes none of the tensors looked at, or not `--expect-edited` of them; a requantised linear that keeps
under 90% of its edit.

The tokenizer, chat template and sampling defaults stay the base's: the edit's tokenizer.json, tokenizer_config.json,
chat_template.jinja and generation_config.json are compared with the base's (parsed, for JSON) and the result is
recorded. Swift 1.5's tokenizer.json is Qwen3.8's (its split regex lacks \\p{M}, which b70-serve refuses for Flash-Next;
vocabulary, merges and added tokens are the same), its chat_template.jinja renders the same text (it drops only the
{% generation %} markers), its tokenizer_config.json has the same eos / pad tokens and lacks the base's processor and
extra-special-token keys, and its generation_config.json is the same.

Every file of `--base` is hardlinked (copied when the directories are on different filesystems) into `--out`, a
symlink stays a symlink to the same place, and only the shards that hold an edited tensor are rewritten (tmp file,
then rename). config.json, the index and the README are the base's. `heretic_export.json` in `--out` records the
inputs, the method, the counts per family, the small-file comparison and the sha256 of every rewritten tensor and file.
"""
import argparse
import collections
import concurrent.futures
import hashlib
import http.client
import json
import math
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import torch
from safetensors import safe_open
from safetensors.torch import save_file

WRITERS = re.compile(r"^model\.language_model\.layers\.\d+\.(mlp\.shared_expert\.down_proj|linear_attn\.out_proj"
                     r"|self_attn\.o_proj)$")
ROUTED = re.compile(r"\.mlp\.experts\.\d+\.")
EXPERT = re.compile(r"^(.+\.mlp\.experts)\.(\d+)\.gate_proj\.qweight$")
WINDOWS, WINDOW = 16, 1 << 15   # per routed-expert stack on an hf: source: 16 x 32 KiB from each of the two sources
TENSOR_WINDOWS = 4              # per dense linear or BF16 tensor on an hf: source, first byte to last
SLAB = 8                        # experts a read of a routed-expert stack (26 MB of down_proj, 52 MB of gate_up_proj)
THREADS = 16                    # reads in flight
CHUNK, CONNECTIONS = 4 << 20, 32   # an hf: read over 4 MiB goes as 4 MiB ranges, up to 32 at once a source: one
                                   # connection to the hub gives ~2 MB/s from ai.lan (its downloads use aria2c's 16)
PLE_TABLE = ".ple_embedding.ngram_embedding."
MODELS = {"qwen4_moe": "Qwen4-35B-A3B", "qwen4_exp": "Qwen3.8-Flash-Next"}
SMALL = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json")
QZ = 0x77777777
BASE_ERR_MAX = 0.3   # |dequant(base) - official| / |official|: 0.10-0.17 on the real exports, ~1.4 for another model
EDIT_MAX = 1.0       # |edited - official| / |official|: 0.002-0.37 for the real edits, 1.29-1.62 for another weight
KEPT_MIN = 0.9       # share of the edit the requantised linear must carry: 0.956-1.001 measured, 0.87 in the dead zone
EDIT_RESOLVED = 0.002   # KEPT_MIN applies to an edit of at least this share of |W| (Swift 1.5's smallest, kept 0.956):
                        # a smaller one is under int4 g64's resolution, its kept share counted, not checked
                        # (AEON-7's Flash-Next edit measures 0.0004-0.12 of |W| in sampled windows)
HF_REV = re.compile(r"^hf:([^@]+)@([0-9a-f]{40})$")


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def tensor_bytes(t):
    return t.contiguous().view(torch.uint8).numpy().tobytes()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


class Ranged:
    """Byte-range access to a source's safetensors files through its read(file, start, end) and weight map `files`
    (None: one model.safetensors); the routed experts are read this way, a slab of experts at a time."""

    def header(self, file):
        if file not in self.headers:
            n = int.from_bytes(self.read(file, 0, 8), "little")
            self.headers[file] = (n, json.loads(self.read(file, 8, 8 + n)))
        return self.headers[file]

    def where(self, name):
        """(file, offset of the tensor's data in it, its header entry) or None."""
        file = "model.safetensors" if self.files is None else self.files.get(name)
        if file is None:
            return None
        n, head = self.header(file)
        if name not in head:
            return None
        return file, 8 + n + head[name]["data_offsets"][0], head[name]

    def window(self, name, start, end):
        file, at, _ = self.where(name)
        return self.read(file, at + start, at + end)

    def experts(self, name, lo, hi):
        """Experts lo..hi of a stacked BF16 [E, ...] tensor, and the file they came from."""
        file, at, e = self.where(name)
        per = math.prod(e["shape"][1:]) * 2
        raw = self.read(file, at + lo * per, at + hi * per)
        return torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(hi - lo, *e["shape"][1:]), file


class DirSource(Ranged):
    """BF16 tensors of a safetensors directory (index or one file)."""

    def __init__(self, path):
        self.path = path
        index = os.path.join(path, "model.safetensors.index.json")
        if os.path.exists(index):
            with open(index, encoding="utf-8") as f:
                self.files = json.load(f)["weight_map"]
        else:
            with safe_open(os.path.join(path, "model.safetensors"), "pt") as f:
                self.files = {n: "model.safetensors" for n in f.keys()}
        self.label = path
        self.headers = {}

    def read(self, file, start, end):
        with open(os.path.join(self.path, file), "rb") as f:
            f.seek(start)
            return f.read(end - start)

    def get(self, name):
        """(tensor, where it came from) or None."""
        if name not in self.files:
            return None
        with safe_open(os.path.join(self.path, self.files[name]), "pt") as f:
            return f.get_tensor(name), {"file": self.files[name]}

    def small(self, file):
        """The bytes of a file beside the weights, or None."""
        p = os.path.join(self.path, file)
        if not os.path.exists(p):
            return None
        with open(p, "rb") as f:
            return f.read()


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class HfSource(Ranged):
    """BF16 tensors of a Hugging Face repo at a full revision, by HTTP range reads of the safetensors files."""

    def __init__(self, repo, rev):
        self.repo, self.rev = repo, rev
        self.label = f"hf:{repo}@{rev}"
        self.headers, self.urls = {}, {}
        self.pool = concurrent.futures.ThreadPoolExecutor(CONNECTIONS)
        try:
            self.files = json.loads(self.read("model.safetensors.index.json", 0, None))["weight_map"]
        except OSError:
            self.files = None   # one model.safetensors

    def resolve(self, file):
        """The file's download URL: the redirect Hugging Face answers with, taken once a file, so the range reads go
        to it and not each through the resolve endpoint (which answers 429 to a burst of about a thousand)."""
        url = f"https://huggingface.co/{self.repo}/resolve/{self.rev}/{file}"
        try:
            urllib.request.build_opener(NoRedirect).open(urllib.request.Request(url, method="HEAD"), timeout=120)
            self.urls[file] = url
        except urllib.error.HTTPError as e:
            if e.code not in (301, 302, 303, 307, 308):
                raise
            self.urls[file] = urllib.parse.urljoin(url, e.headers["Location"])
        return self.urls[file]

    def read(self, file, start, end):
        if end is None or end - start <= CHUNK:
            return self.range(file, start, end)
        cuts = range(start, end, CHUNK)
        return b"".join(self.pool.map(lambda a: self.range(file, a, min(a + CHUNK, end)), cuts))

    def range(self, file, start, end):
        """One request: bytes start..end of the file (the whole file when end is None), retried."""
        for attempt in range(8):
            try:
                req = urllib.request.Request(self.urls.get(file) or self.resolve(file),
                                             headers={} if end is None else {"Range": f"bytes={start}-{end - 1}"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                if end is None or len(data) == end - start:
                    return data
            except urllib.error.HTTPError as e:
                if e.code in (403, 410) and file in self.urls:   # the signed download URL expired: resolve again
                    del self.urls[file]
                elif e.code not in (429, 500, 502, 503, 504):
                    raise
            except (OSError, http.client.HTTPException):   # a dropped connection, a short read
                pass
            if attempt == 7:
                raise OSError(f"{self.label}: {file} bytes {start}-{end} not read in 8 attempts")
            time.sleep(min(60, 2 ** attempt))

    def get(self, name):
        got = self.where(name)
        if got is None:
            return None
        file, at, e = got
        if e["dtype"] != "BF16":
            raise SystemExit(f"{self.label}: {name} is {e['dtype']}, not BF16")
        a, b = e["data_offsets"]
        raw = self.read(file, at, at + b - a)
        t = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(e["shape"])
        return t, {"file": file, "start": at, "end": at + b - a}

    def small(self, file):
        try:
            return self.read(file, 0, None)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            raise


def open_source(spec):
    m = HF_REV.match(spec)
    if m:
        return HfSource(m.group(1), m.group(2))
    if spec.startswith("hf:"):
        raise SystemExit(f"{spec}: a Hugging Face source is hf:REPO@REVISION with the full 40-hex revision")
    return DirSource(spec)


def unpack(qweight):
    """I32 [K/8, N] -> q int [N, K]; nibble j of word r is k = 8r + j."""
    shifts = torch.arange(8, dtype=torch.int32).mul(4).view(1, 8, 1)
    nib = (qweight.unsqueeze(1) >> shifts) & 0xF
    return nib.reshape(-1, qweight.shape[1]).t().contiguous()


def pack(q):
    """q int [N, K] in 0..15 -> I32 [K/8, N]."""
    n, k = q.shape
    shifts = torch.arange(8, dtype=torch.int64).mul(4).view(1, 8, 1)
    words = (q.to(torch.int64).t().reshape(k // 8, 8, n) << shifts).sum(1)
    return (words - ((words >> 31) << 32)).to(torch.int32)


def dequant(q, s):
    """q [N, K], s f32 [N, K/64] -> f32 [N, K], (q - 8) x scale."""
    return (q.float() - 8.0) * s.repeat_interleave(64, 1)


def requantise(w, s_base):
    """The edited weights w [N, K] rounded to nearest on the base's scales s_base [N, K/64] and on the engine's RTN
    scales; each group keeps the one with the lower squared error against w. Returns (q [N, K], scales f32 [N, K/64],
    share of groups with the RTN scale)."""
    n, k = w.shape
    g = w.float().reshape(n, k // 64, 64)

    def rounded(s):
        sb = s.unsqueeze(-1)
        q = torch.where(sb != 0, torch.round(g / torch.where(sb != 0, sb, torch.ones_like(sb))) + 8.0,
                        torch.full_like(g, 8.0)).clamp(0, 15)
        return q, ((q - 8.0) * sb - g).square().sum(-1)

    q_base, err_base = rounded(s_base)
    s_rtn = (2.0 * g.abs().amax(-1) / 15.0).to(torch.float16).float()
    q_rtn, err_rtn = rounded(s_rtn)
    fresh = err_rtn < err_base
    q = torch.where(fresh.unsqueeze(-1), q_rtn, q_base)
    return q.reshape(n, k).to(torch.int64), torch.where(fresh, s_rtn, s_base), fresh.float().mean().item()


def check_base(base, wm):
    """The base's config.json model_type, refused unless the export is one this tool knows."""
    with open(os.path.join(base, "config.json"), encoding="utf-8") as f:
        config = json.load(f)
    qc = config.get("quantization_config", {})
    want = {"quant_method": "auto-round", "bits": 4, "group_size": 64, "sym": True,
            "packing_format": "auto_round:auto_gptq"}
    bad = {k: qc.get(k) for k, v in want.items() if qc.get(k) != v}
    if bad:
        raise SystemExit(f"{base}: not an AutoRound int4 g64 symmetric export in the GPTQ packing, quantization_config "
                         f"has {bad} where {want} is needed")
    if any(n.endswith(".g_idx") for n in wm):
        raise SystemExit(f"{base}: ships g_idx tensors (activation order); the engine's kernels read none")
    if config.get("model_type") not in MODELS:
        raise SystemExit(f"{base}: config.json model_type is {config.get('model_type')!r}; the tensors an edit is "
                         f"carried into are known for " + ", ".join(f"{k} ({v})" for k, v in MODELS.items()))
    return config["model_type"]


def candidates(base, wm, model):
    """(the int4 linears an edit is requantised into, the BF16 tensors an edit is copied into). Qwen4-35B-A3B: the
    three writer families. Qwen3.8-Flash-Next: every int4 linear but the routed experts (carried from their stacks,
    routed_stacks), every BF16 tensor but the n-gram PLE table (never read)."""
    linears = sorted(n[:-len(".qweight")] for n in wm if n.endswith(".qweight"))
    if model == "qwen4_moe":
        return [p for p in linears if WRITERS.match(p)], []
    rest = [n for n in wm if not ROUTED.search(n) and PLE_TABLE not in n]
    bf16 = []
    for fn in sorted({wm[n] for n in rest}):
        with safe_open(os.path.join(base, fn), "pt") as f:
            bf16 += [n for n in rest if wm[n] == fn and f.get_slice(n).get_dtype() == "BF16"]
    return [p for p in linears if not ROUTED.search(p)], sorted(bf16)


def family(name):
    return re.sub(r"\.\d+\.", ".N.", name)


def routed_stacks(base, wm):
    """{stacked BF16 name: (its shape, [(the expert's linear, first row, end row) in each expert's slice])} for every
    layer whose routed experts the base holds as int4 linears, the MTP layer's too: `X.gate_up_proj` [E, 2I, H] holds
    gate_proj in rows 0..I and up_proj in rows I..2I (urakozz's gate_proj is 0.10 from rows 0..640 of Qwen's, 1.40
    from rows 640..1280), `X.down_proj` is [E, H, I]."""
    count = collections.Counter(m.group(1) for m in map(EXPERT.match, wm) if m)
    stacks = {}
    for x, experts in sorted(count.items()):
        with safe_open(os.path.join(base, wm[x + ".0.gate_proj.qweight"]), "pt") as f:
            h8, i = f.get_slice(x + ".0.gate_proj.qweight").get_shape()
        stacks[x + ".gate_up_proj"] = ([experts, 2 * i, h8 * 8], [("gate_proj", 0, i), ("up_proj", i, 2 * i)])
        stacks[x + ".down_proj"] = ([experts, h8 * 8, i], [("down_proj", 0, h8 * 8)])
    return stacks


def sample_windows(shape):
    """(start, end) byte ranges of a stacked BF16 [E, ...] tensor: window i of WINDOWS lies in expert (2i+1)E/2W,
    (2i+1)/2W of the way into it, so the windows spread over the experts and over the rows of each (both halves of
    gate_up_proj)."""
    per = math.prod(shape[1:]) * 2
    out = []
    for i in range(WINDOWS):
        start = (2 * i + 1) * shape[0] // (2 * WINDOWS) * per + (2 * i + 1) * per // (2 * WINDOWS)
        out.append((start, min(start + WINDOW, (start // per + 1) * per)))
    return out


def spread(nbytes):
    """(start, end) byte ranges of a tensor on an hf: source: TENSOR_WINDOWS windows of WINDOW bytes from its first
    byte to its last, or the whole of it when that is no bigger."""
    if nbytes <= TENSOR_WINDOWS * WINDOW:
        return [(0, nbytes)]
    starts = [i * (nbytes - WINDOW) // (TENSOR_WINDOWS - 1) // 2 * 2 for i in range(TENSOR_WINDOWS)]
    return [(s, s + WINDOW) for s in starts]


def pipelined(fn, jobs):
    """fn(job) for each job in order, THREADS of them in flight and no more waiting: reads over a slow link overlap
    without a whole routed-expert stack held at once."""
    with concurrent.futures.ThreadPoolExecutor(THREADS) as ex:
        pending = collections.deque()
        for job in jobs:
            pending.append(ex.submit(fn, job))
            if len(pending) == THREADS:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def carry(base, wm, p, we, wo, sources, at, new, check=True):
    """The edited weight `we` of the base's int4 linear p requantised into `new` (shard -> {name: tensor}): its record,
    or None when `we` is the official `wo` (`sources`: the edited and the official source, `at`: where each weight came
    from). Refused: a base linear not in the int4 g64 form or not made from `wo`, an edit too far from `wo` to be one,
    and with `check` a result that keeps too little of it (a routed expert's stack is checked as a whole instead)."""
    edited, official = sources
    qw, sc, qz = (_read(base, wm, p + s) for s in (".qweight", ".scales", ".qzeros"))
    k, n = qw.shape[0] * 8, qw.shape[1]
    if qw.dtype != torch.int32 or sc.dtype != torch.float16 or tuple(sc.shape) != (k // 64, n) \
            or qz.dtype != torch.int32 or not bool((qz == QZ).all()):
        raise SystemExit(f"{base}: {p} is not int4 g64 (I32 qweight [K/8, N], F16 scales [K/64, N], qzeros "
                         f"0x77777777)")
    for src, w in ((edited, we), (official, wo)):
        if w.dtype != torch.bfloat16 or tuple(w.shape) != (n, k) or not torch.isfinite(w.float()).all():
            raise SystemExit(f"{src.label}: {p}.weight is {w.dtype} {list(w.shape)} (finite: "
                             f"{bool(torch.isfinite(w.float()).all())}), the base has [{n}, {k}] BF16")
    if not torch.isfinite(sc.float()).all():
        raise SystemExit(f"{base}: {p}.scales has a non-finite scale")
    s_base = sc.float().t().contiguous()
    q_base = unpack(qw)
    deq_base = dequant(q_base, s_base)
    wof = wo.float()
    err_base = ((deq_base - wof).norm() / wof.norm()).item()
    if err_base > BASE_ERR_MAX:
        raise SystemExit(f"{base}: {p} is {err_base:.3f} from {official.label}'s weight (at most "
                         f"{BASE_ERR_MAX}): the base was not made from it")
    if torch.equal(we.view(torch.int16), wo.view(torch.int16)):
        return None
    delta = we.float() - wof
    edit = (delta.norm() / wof.norm()).item()
    if edit > EDIT_MAX:
        raise SystemExit(f"{p}: {edited.label}'s weight is {edit:.3f} of |W| from {official.label}'s (at most "
                         f"{EDIT_MAX}): it is not an edit of that model")
    q, s, fresh = requantise(we, s_base)
    deq = dequant(q, s)
    kept = ((deq - deq_base) * delta).sum().item() / (delta * delta).sum().item()
    if check and kept < KEPT_MIN and edit >= EDIT_RESOLVED:
        raise SystemExit(f"{p}: the requantised linear keeps {kept:.3f} of the edit (at least {KEPT_MIN}), the edit "
                         f"{edit:.4f} of |W|")
    qweight, scales = pack(q), s.to(torch.float16).t().contiguous()
    new.setdefault(wm[p + ".qweight"], {})[p + ".qweight"] = qweight
    new[wm[p + ".qweight"]][p + ".scales"] = scales
    return {
        "name": p, "shape": [n, k], "edit_over_weight": edit,
        "edit_kept": kept, "edit_sq": (delta * delta).sum().item(), "error_base_vs_official": err_base,
        "error_new_vs_edited": ((deq - we.float()).norm() / we.float().norm()).item(),
        "groups_with_rtn_scale": fresh,
        "edited": {"sha256": sha256_bytes(tensor_bytes(we)), **at[0]},
        "official": {"sha256": sha256_bytes(tensor_bytes(wo)), **at[1]},
        "base_qweight_sha256": sha256_bytes(tensor_bytes(qw)), "base_scales_sha256": sha256_bytes(tensor_bytes(sc)),
        "qweight_sha256": sha256_bytes(tensor_bytes(qweight)), "scales_sha256": sha256_bytes(tensor_bytes(scales)),
    }


def link_tree(src, dst, skip):
    """Every file of src into dst: a hardlink (a copy across filesystems), a symlink as a symlink to the same place;
    `skip` names the files (relative to src) that are written by the caller."""
    os.makedirs(dst)
    linked = copied = symlinks = 0
    for root, dirs, files in os.walk(src, followlinks=False):
        rel = os.path.relpath(root, src)
        out = dst if rel == "." else os.path.join(dst, rel)
        for d in list(dirs):
            p = os.path.join(root, d)
            if os.path.islink(p):
                dirs.remove(d)
                os.symlink(os.path.abspath(os.path.join(root, os.readlink(p))), os.path.join(out, d))
                symlinks += 1
            else:
                os.makedirs(os.path.join(out, d))
        for fn in files:
            p = os.path.join(root, fn)
            if os.path.relpath(p, src) in skip:
                continue
            if os.path.islink(p):
                os.symlink(os.path.abspath(os.path.join(root, os.readlink(p))), os.path.join(out, fn))
                symlinks += 1
                continue
            try:
                os.link(p, os.path.join(out, fn))
                linked += 1
            except OSError:
                shutil.copy2(p, os.path.join(out, fn))
                copied += 1
    return {"hardlinked": linked, "copied": copied, "symlinks": symlinks}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="the int4 g64 export (not modified)")
    ap.add_argument("--edited", required=True, help="BF16 tensors of the edit: a safetensors dir or hf:REPO@REV40")
    ap.add_argument("--official", required=True, help="BF16 tensors the base was quantised from: dir or hf:REPO@REV40")
    ap.add_argument("--official-experts", help="Flash-Next: the official routed experts as stacked BF16 tensors, when "
                                               "--official holds them in another form (default: --official)")
    ap.add_argument("--keep-routed-experts", action="store_true",
                    help="Flash-Next: do not read the routed experts, keep the base's (an edit that leaves them alone)")
    ap.add_argument("--out", required=True, help="the new export directory (must not exist)")
    ap.add_argument("--expect-edited", type=int,
                    help="refuse unless exactly this many tensors differ (requantised linears, routed experts' "
                         "included, + copied BF16 tensors)")
    a = ap.parse_args(argv)
    if os.path.lexists(a.out):
        raise SystemExit(f"{a.out} exists; the output is a new directory")
    if os.path.realpath(a.out).startswith(os.path.realpath(a.base) + os.sep):
        raise SystemExit(f"{a.out} is inside {a.base}")
    with open(os.path.join(a.base, "model.safetensors.index.json"), encoding="utf-8") as f:
        wm = json.load(f)["weight_map"]
    model = check_base(a.base, wm)
    edited, official = open_source(a.edited), open_source(a.official)
    official_experts = open_source(a.official_experts) if a.official_experts else official
    prefixes, bf16 = candidates(a.base, wm, model)
    if not prefixes:
        raise SystemExit(f"{a.base}: none of the {MODELS[model]} linears an edit is carried into is int4 here")
    stacks = routed_stacks(a.base, wm) if model == "qwen4_exp" and not a.keep_routed_experts else {}
    for name, (shape, _) in stacks.items():
        for src in (edited, official_experts):
            got = src.where(name)
            if got is None or got[2]["dtype"] != "BF16" or got[2]["shape"] != shape:
                have = "missing" if got is None else f"{got[2]['dtype']} {got[2]['shape']}"
                raise SystemExit(f"{src.label}: {name} is {have}; the routed experts are read as one stacked BF16 "
                                 f"{shape} a layer (--official-experts names another source of the official ones, "
                                 f"--keep-routed-experts keeps the base's for an edit that leaves them alone)")
    for src in (edited, official, official_experts):   # the hub's headers fetched side by side, not one at a time
        if isinstance(src, HfSource) and src.files is not None:
            list(pipelined(src.header, sorted(set(src.files.values()))))
    # every tensor looked at, in both sources, before any is read: a gap found after gigabytes of reads costs them all
    looked = [p + ".weight" for p in prefixes] + bf16
    for name in looked:
        for src in (edited, official):
            got = src.where(name)
            if got is None:
                raise SystemExit(f"{src.label}: no {name} (a vLLM checkpoint that keeps the MTP layer apart lacks "
                                 f"some: --official hf:REPO@REV reads the official weights from the hub)")
            if name in bf16 and got[2]["dtype"] != "BF16":
                raise SystemExit(f"{src.label}: {name} is {got[2]['dtype']}, the base has it BF16")

    # On an hf: source the dense linears and BF16 tensors are compared in windows too and read in full only where one
    # differs: at ~2 MB/s, reading all 1,429 of them from both sources (~22 GB) was most of a Flash-Next run.
    sampled_dense = isinstance(edited, HfSource) or isinstance(official, HfSource)
    if sampled_dense:
        differ, jobs = set(), []
        for name in looked:
            e, o = (src.where(name)[2] for src in (edited, official))
            if e["dtype"] != o["dtype"] or e["shape"] != o["shape"]:
                differ.add(name)   # read in full, where the checks below refuse it
            else:
                jobs += [(name, *w) for w in spread(o["data_offsets"][1] - o["data_offsets"][0])]
        same = pipelined(lambda j: edited.window(*j) == official.window(*j), jobs)
        differ |= {j[0] for j, s in zip(jobs, same) if not s}
        print(f"  dense linears and BF16 tensors: {len(differ)} of the {len(looked)} differ in a window, read in full",
              flush=True)
        prefixes_read, bf16_read = [p for p in prefixes if p + ".weight" in differ], [n for n in bf16 if n in differ]
    else:
        prefixes_read, bf16_read = prefixes, bf16

    new = {}        # shard -> {tensor name: tensor}
    records = []
    for p, ((we, we_at), (wo, wo_at)) in zip(prefixes_read, pipelined(
            lambda p: [src.get(p + ".weight") for src in (edited, official)], prefixes_read)):
        rec = carry(a.base, wm, p, we, wo, (edited, official), (we_at, wo_at), new)
        if rec is None:
            continue
        records.append(rec)
        print(f"  {p}: edit {rec['edit_over_weight']:.3f} of |W|, kept {rec['edit_kept']:.4f}, RTN scales "
              f"{rec['groups_with_rtn_scale']:.3f}", flush=True)
    copied = []
    for name in bf16_read:
        (we, we_at), (wo, wo_at) = [src.get(name) for src in (edited, official)]
        if we.shape == wo.shape and torch.equal(we.view(torch.int16), wo.view(torch.int16)):
            continue
        wb = _read(a.base, wm, name)
        finite = bool(torch.isfinite(we.float()).all())
        if we.shape != wb.shape or not finite:
            raise SystemExit(f"{edited.label}: {name} is {list(we.shape)} (finite: {finite}), the base has "
                             f"{list(wb.shape)}")
        if wo.shape != wb.shape or not torch.equal(wb.view(torch.int16), wo.view(torch.int16)):
            raise SystemExit(f"{a.base}: {name} is not {official.label}'s bytes: the base was not made from it")
        new.setdefault(wm[name], {})[name] = we
        wof = wo.float()
        copied.append({
            "name": name, "shape": list(we.shape), "edit_over_weight": ((we.float() - wof).norm() / wof.norm()).item(),
            "edited": {"sha256": sha256_bytes(tensor_bytes(we)), **we_at},
            "official": {"sha256": sha256_bytes(tensor_bytes(wo)), **wo_at},
        })
        print(f"  {name}: BF16, edit {copied[-1]['edit_over_weight']:.3f} of |W|, copied", flush=True)

    # Routed experts: on an hf: source each stack is compared in windows and read in full only where one differs (an
    # edit confined to experts and rows no window touches is missed there); local directories are compared in full.
    # A stack's 512 expert edits are checked together: the layer writes their sum, and one expert with a small edit can
    # keep under KEPT_MIN by itself (AEON-7's layer 0, expert 75: 0.895) while the stack keeps far more.
    routed, full, stack_kept = [], [], {}
    sampled = isinstance(edited, HfSource) or isinstance(official_experts, HfSource)
    if stacks and sampled:
        jobs = [(name, *w) for name, (shape, _) in stacks.items() for w in sample_windows(shape)]
        same = pipelined(lambda j: edited.window(*j) == official_experts.window(*j), jobs)
        full = sorted({j[0] for j, s in zip(jobs, same) if not s})
        print(f"  routed experts: {len(full)} of the {len(stacks)} stacks differ in a window, read in full",
              flush=True)
    elif stacks:
        full = sorted(stacks)
    for name in full:
        shape, parts = stacks[name]
        x = name.rsplit(".", 1)[0]
        slabs = range(0, shape[0], SLAB)
        done = []
        for lo, ((te, fe), (to, fo)) in zip(slabs, pipelined(
                lambda lo: [s.experts(name, lo, min(lo + SLAB, shape[0])) for s in (edited, official_experts)], slabs)):
            for i in range(te.shape[0]):
                for part, r0, r1 in parts:
                    we, wo = te[i, r0:r1], to[i, r0:r1]
                    if torch.equal(we.view(torch.int16), wo.view(torch.int16)):
                        continue
                    at = [{"file": f, "tensor": name, "expert": lo + i, "rows": [r0, r1]} for f in (fe, fo)]
                    done.append(carry(a.base, wm, f"{x}.{lo + i}.{part}", we, wo, (edited, official_experts), at, new,
                                      check=False))
        routed += done
        if done:
            span = {k: (min(r[k] for r in done), max(r[k] for r in done))
                    for k in ("edit_over_weight", "edit_kept", "groups_with_rtn_scale")}
            stack_kept[name] = {
                "kept": sum(r["edit_kept"] * r["edit_sq"] for r in done) / sum(r["edit_sq"] for r in done),
                "min": span["edit_kept"][0],
                "under_floor": sum(r["edit_kept"] < KEPT_MIN and r["edit_over_weight"] >= EDIT_RESOLVED for r in done)}
            print(f"  {name}: {len(done)} expert linears, edit {span['edit_over_weight'][0]:.3f}-"
                  f"{span['edit_over_weight'][1]:.3f} of |W|, kept {stack_kept[name]['kept']:.4f} in all "
                  f"({span['edit_kept'][0]:.4f}-{span['edit_kept'][1]:.4f}, {stack_kept[name]['under_floor']} "
                  f"under {KEPT_MIN}), RTN scales {span['groups_with_rtn_scale'][0]:.3f}-"
                  f"{span['groups_with_rtn_scale'][1]:.3f}", flush=True)
    changed = len(records) + len(routed) + len(copied)
    if not changed or (a.expect_edited is not None and changed != a.expect_edited):
        raise SystemExit(f"the edit changes {len(records)} of the {len(prefixes)} int4 linears"
                         + (f", {len(routed)} routed-expert linears in the {len(full)} of {len(stacks)} stacks "
                            f"read in full" if stacks else "")
                         + f" and {len(copied)} of the {len(bf16)} BF16 tensors looked at"
                         + (f", {a.expect_edited} expected" if a.expect_edited is not None else ""))
    families = {kind: dict(sorted(collections.Counter(family(r["name"]) for r in recs).items()))
                for kind, recs in (("requantised", records + routed), ("copied", copied))}
    for kind, counts in families.items():
        for fam, count in counts.items():
            print(f"  {kind} {count:3d} x {fam}")
    small_edits = [r["edit_kept"] for r in records + routed if r["edit_over_weight"] < EDIT_RESOLVED]
    if small_edits:
        print(f"  {len(small_edits)} of the {len(records) + len(routed)} requantised linears have an edit under "
              f"{EDIT_RESOLVED} of |W|: kept {min(small_edits):.3f}-{max(small_edits):.3f}, not checked", flush=True)

    # Tokenizer, chat template and sampling defaults stay the base's: the edit's copies are compared and recorded only.
    small = {}
    for fn in SMALL:
        if not os.path.exists(os.path.join(a.base, fn)):
            continue
        with open(os.path.join(a.base, fn), "rb") as f:
            mine = f.read()
        theirs = edited.small(fn)
        same = theirs is not None and (json.loads(mine) == json.loads(theirs) if fn.endswith(".json")
                                       else mine == theirs)
        small[fn] = {"kept": "base", "base_sha256": sha256_bytes(mine),
                     "edited": "absent" if theirs is None else "same" if same else "differs",
                     "edited_sha256": None if theirs is None else sha256_bytes(theirs)}
    differ = [fn for fn, r in small.items() if r["edited"] == "differs"]
    if differ:
        print(f"  kept the base's {', '.join(differ)}; {edited.label} has other copies "
              f"(heretic_export.json: small_files)")

    links = link_tree(a.base, a.out, set(new))
    files = {}
    for fn, repl in sorted(new.items()):
        with safe_open(os.path.join(a.base, fn), "pt") as f:
            meta = f.metadata()
            tensors = {n: repl[n] if n in repl else f.get_tensor(n) for n in f.keys()}
        dst = os.path.join(a.out, fn)
        save_file(tensors, dst + ".tmp", metadata=meta or {"format": "pt"})
        os.replace(dst + ".tmp", dst)
        files[fn] = {"sha256": sha256_file(dst), "tensors_replaced": sorted(repl)}
        print(f"  wrote {fn}", flush=True)
    prov = {
        "tool": "tools/quantize/qwen4exp/heretic_export.py",
        "method": "edited BF16 weight rounded to nearest (q = clamp(rint(w / s) + 8, 0, 15)) on the base's own signed "
                  "f16 scales and on f16(2 amax / 15); each group of 64 keeps the one with the lower squared error "
                  "against the edited weights. Changed BF16 tensors the base keeps BF16 are copied as they are",
        "inputs": {"base": os.path.abspath(a.base), "edited": edited.label, "official": official.label,
                   "base_index_sha256": sha256_file(os.path.join(a.base, "model.safetensors.index.json")),
                   "base_config_sha256": sha256_file(os.path.join(a.base, "config.json"))},
        "model": MODELS[model], "linears": len(prefixes), "edited_linears": len(records), "bf16_tensors": len(bf16),
        "copied_bf16_tensors": len(copied), "edits_under_resolution": len(small_edits),
        "compared": f"{TENSOR_WINDOWS} windows of {WINDOW} bytes a tensor, read in full where one differs"
        if sampled_dense else "in full", "families": families, "small_files": small, "files_rewritten": files,
        "files_linked": links,
        "routed_experts": None if model != "qwen4_exp" else
        "kept, not read (--keep-routed-experts)" if not stacks else {
            "official": official_experts.label, "stacks": len(stacks), "edited_linears": len(routed),
            "kept_min_stack": min((k["kept"] for k in stack_kept.values()), default=None), "stack_kept": stack_kept,
            "compared": f"{WINDOWS} windows of {WINDOW} bytes a stack, read in full where one differs" if sampled
            else "in full", "stacks_read_in_full": full},
        "tensors": records, "tensors_routed": routed, "tensors_copied": copied,
    }
    with open(os.path.join(a.out, "heretic_export.json"), "w", encoding="utf-8") as f:
        json.dump(prov, f, indent=1)
    print(f"heretic_export: {len(records)} of {len(prefixes)} int4 linears requantised, "
          + (f"{len(routed)} routed-expert linears, " if stacks else "")
          + f"{len(copied)} of {len(bf16)} BF16 tensors copied, in {len(files)} shards; "
          f"{links['hardlinked']} files hardlinked, {links['copied']} copied, {links['symlinks']} symlinks; "
          f"{a.out}/heretic_export.json")
    low = {n: k["kept"] for n, k in stack_kept.items() if k["kept"] < KEPT_MIN}
    if low:
        print(f"heretic_export: {len(low)} routed-expert stacks keep under {KEPT_MIN} of their edit: "
              + ", ".join(f"{n} {v:.3f}" for n, v in sorted(low.items())))


def _read(base, wm, name):
    with safe_open(os.path.join(base, wm[name]), "pt") as f:
        return f.get_tensor(name)


if __name__ == "__main__":
    sys.exit(main())
