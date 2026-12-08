#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""Put a BF16 weight edit into our int4 g64 export: a NEW export directory, the input untouched.

    heretic_export.py --base <int4 export> --edited <dir | hf:REPO@REV40> --official <dir | hf:REPO@REV40> --out <dir>
                      [--expect-edited N]

The edit is published in BF16, while the engine takes every dense projection as int4 g64. Which tensors are looked at
follows the base's config.json model_type:

  qwen4_moe (Qwen4-35B-A3B)       the three writer linears Heretic edits: `mlp.shared_expert.down_proj`,
                                  `linear_attn.out_proj`, `self_attn.o_proj` of the main model (80)
  qwen4_exp (Qwen3.8-Flash-Next)  every linear the base holds as int4 but the routed experts (300: QSA q/k/v/o, GDN
                                  in_proj_qkv / in_proj_z / out_proj, shared expert gate / up / down), and every tensor
                                  it keeps BF16 but the n-gram PLE table (1,129: norms, router, gates,
                                  hyper-connections, indexer, conv1d, A_log, dt_bias, in_proj_a / b, embedding,
                                  lm_head, vision, PLE projections, the MTP layer's); routed experts and the n-gram
                                  table are never read

Each is read from `--edited` and from `--official` (the weights the base export was quantised from); a linear whose
bytes differ is requantised from the edited weights, a BF16 tensor whose bytes differ is copied as it is (it must be
BF16 of the base's shape, and the base's copy must be the official's bytes), the others stay as the base has them.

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
  weights keeps 97.6-98.8%, error below the base's on all 30.

A share kept near 1 means the edit is carried in expectation: below a step, the rounding of each weight moves with it.

Refused (exit 1, nothing written): a base that is not AutoRound int4 g64 symmetric in the GPTQ packing with qzeros
0x77777777, no g_idx and f16 scales, or of another model_type; a candidate missing from either source, not BF16 or of
another shape than the base's; a base whose dequantised linear is not within 0.3 of the official weight (another
model, not another rounding: the exports' own error is 0.10-0.17), or whose BF16 tensor is not the official's bytes;
an edited linear more than 1.0 of |W| from the official one (another model: another layer's weights in place measure
1.29-1.62, the real edits 0.002-0.37); an edit that changes none of the tensors looked at, or not `--expect-edited` of
them; a requantised linear that keeps under 90% of its edit.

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
import hashlib
import json
import os
import re
import shutil
import sys
import urllib.error
import urllib.request

import torch
from safetensors import safe_open
from safetensors.torch import save_file

WRITERS = re.compile(r"^model\.language_model\.layers\.\d+\.(mlp\.shared_expert\.down_proj|linear_attn\.out_proj"
                     r"|self_attn\.o_proj)$")
ROUTED = re.compile(r"\.mlp\.experts\.\d+\.")
PLE_TABLE = ".ple_embedding.ngram_embedding."
MODELS = {"qwen4_moe": "Qwen4-35B-A3B", "qwen4_exp": "Qwen3.8-Flash-Next"}
SMALL = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json")
QZ = 0x77777777
BASE_ERR_MAX = 0.3   # |dequant(base) - official| / |official|: 0.10-0.17 on the real exports, ~1.4 for another model
EDIT_MAX = 1.0       # |edited - official| / |official|: 0.002-0.37 for the real edits, 1.29-1.62 for another weight
KEPT_MIN = 0.9       # share of the edit the requantised linear must carry: 0.956-1.001 measured, 0.87 in the dead zone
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


class DirSource:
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


class HfSource:
    """BF16 tensors of a Hugging Face repo at a full revision, by HTTP range reads of the safetensors files."""

    def __init__(self, repo, rev):
        self.repo, self.rev = repo, rev
        self.label = f"hf:{repo}@{rev}"
        self.headers = {}
        try:
            self.files = json.loads(self.read("model.safetensors.index.json", 0, None))["weight_map"]
        except OSError:
            self.files = None   # one model.safetensors

    def read(self, file, start, end):
        url = f"https://huggingface.co/{self.repo}/resolve/{self.rev}/{file}"
        req = urllib.request.Request(url, headers={} if end is None and start == 0 else
                                     {"Range": f"bytes={start}-{end - 1}"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    return r.read()
            except OSError:
                if attempt == 2:
                    raise

    def header(self, file):
        if file not in self.headers:
            n = int.from_bytes(self.read(file, 0, 8), "little")
            self.headers[file] = (n, json.loads(self.read(file, 8, 8 + n)))
        return self.headers[file]

    def get(self, name):
        if self.files is None:
            file = "model.safetensors"
        elif name in self.files:
            file = self.files[name]
        else:
            return None
        n, head = self.header(file)
        if name not in head:
            return None
        e = head[name]
        a, b = e["data_offsets"]
        raw = self.read(file, 8 + n + a, 8 + n + b)
        if e["dtype"] != "BF16":
            raise SystemExit(f"{self.label}: {name} is {e['dtype']}, not BF16")
        t = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(e["shape"])
        return t, {"file": file, "start": 8 + n + a, "end": 8 + n + b}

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
    three writer families. Qwen3.8-Flash-Next: every int4 linear but the routed experts, every BF16 tensor but the
    n-gram PLE table; neither of those is read."""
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
    ap.add_argument("--out", required=True, help="the new export directory (must not exist)")
    ap.add_argument("--expect-edited", type=int,
                    help="refuse unless exactly this many tensors differ (requantised linears + copied BF16 tensors)")
    a = ap.parse_args(argv)
    if os.path.lexists(a.out):
        raise SystemExit(f"{a.out} exists; the output is a new directory")
    if os.path.realpath(a.out).startswith(os.path.realpath(a.base) + os.sep):
        raise SystemExit(f"{a.out} is inside {a.base}")
    with open(os.path.join(a.base, "model.safetensors.index.json"), encoding="utf-8") as f:
        wm = json.load(f)["weight_map"]
    model = check_base(a.base, wm)
    edited, official = open_source(a.edited), open_source(a.official)
    prefixes, bf16 = candidates(a.base, wm, model)
    if not prefixes:
        raise SystemExit(f"{a.base}: none of the {MODELS[model]} linears an edit is carried into is int4 here")

    new = {}        # shard -> {tensor name: tensor}
    records = []
    for p in prefixes:
        got = [src.get(p + ".weight") for src in (edited, official)]
        for src, g in zip((edited, official), got):
            if g is None:
                raise SystemExit(f"{src.label}: no {p}.weight")
        (we, we_at), (wo, wo_at) = got
        qw, sc, qz = (_read(a.base, wm, p + s) for s in (".qweight", ".scales", ".qzeros"))
        k, n = qw.shape[0] * 8, qw.shape[1]
        if qw.dtype != torch.int32 or sc.dtype != torch.float16 or tuple(sc.shape) != (k // 64, n) \
                or qz.dtype != torch.int32 or not bool((qz == QZ).all()):
            raise SystemExit(f"{a.base}: {p} is not int4 g64 (I32 qweight [K/8, N], F16 scales [K/64, N], qzeros "
                             f"0x77777777)")
        for src, w in ((edited, we), (official, wo)):
            if w.dtype != torch.bfloat16 or tuple(w.shape) != (n, k) or not torch.isfinite(w.float()).all():
                raise SystemExit(f"{src.label}: {p}.weight is {w.dtype} {list(w.shape)} (finite: "
                                 f"{bool(torch.isfinite(w.float()).all())}), the base has [{n}, {k}] BF16")
        if not torch.isfinite(sc.float()).all():
            raise SystemExit(f"{a.base}: {p}.scales has a non-finite scale")
        s_base = sc.float().t().contiguous()
        q_base = unpack(qw)
        deq_base = dequant(q_base, s_base)
        wof = wo.float()
        err_base = ((deq_base - wof).norm() / wof.norm()).item()
        if err_base > BASE_ERR_MAX:
            raise SystemExit(f"{a.base}: {p} is {err_base:.3f} from {official.label}'s weight (at most "
                             f"{BASE_ERR_MAX}): the base was not made from it")
        if torch.equal(we.view(torch.int16), wo.view(torch.int16)):
            continue
        delta = we.float() - wof
        edit = (delta.norm() / wof.norm()).item()
        if edit > EDIT_MAX:
            raise SystemExit(f"{p}: {edited.label}'s weight is {edit:.3f} of |W| from {official.label}'s (at most "
                             f"{EDIT_MAX}): it is not an edit of that model")
        q, s, fresh = requantise(we, s_base)
        deq = dequant(q, s)
        kept = ((deq - deq_base) * delta).sum().item() / (delta * delta).sum().item()
        if kept < KEPT_MIN:
            raise SystemExit(f"{p}: the requantised linear keeps {kept:.3f} of the edit (at least {KEPT_MIN})")
        qweight, scales = pack(q), s.to(torch.float16).t().contiguous()
        new.setdefault(wm[p + ".qweight"], {})[p + ".qweight"] = qweight
        new[wm[p + ".qweight"]][p + ".scales"] = scales
        records.append({
            "name": p, "shape": [n, k], "edit_over_weight": edit,
            "edit_kept": kept, "error_base_vs_official": err_base,
            "error_new_vs_edited": ((deq - we.float()).norm() / we.float().norm()).item(),
            "groups_with_rtn_scale": fresh,
            "edited": {"sha256": sha256_bytes(tensor_bytes(we)), **we_at},
            "official": {"sha256": sha256_bytes(tensor_bytes(wo)), **wo_at},
            "base_qweight_sha256": sha256_bytes(tensor_bytes(qw)), "base_scales_sha256": sha256_bytes(tensor_bytes(sc)),
            "qweight_sha256": sha256_bytes(tensor_bytes(qweight)), "scales_sha256": sha256_bytes(tensor_bytes(scales)),
        })
        print(f"  {p}: edit {records[-1]['edit_over_weight']:.3f} of |W|, kept {kept:.4f}, RTN scales {fresh:.3f}",
              flush=True)
    copied = []
    for name in bf16:
        got = [src.get(name) for src in (edited, official)]
        for src, g in zip((edited, official), got):
            if g is None:
                raise SystemExit(f"{src.label}: no {name}")
            if g[0].dtype != torch.bfloat16:
                raise SystemExit(f"{src.label}: {name} is {g[0].dtype}, the base has it BF16")
        (we, we_at), (wo, wo_at) = got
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
    changed = len(records) + len(copied)
    if not changed or (a.expect_edited is not None and changed != a.expect_edited):
        raise SystemExit(f"the edit changes {len(records)} of the {len(prefixes)} int4 linears and {len(copied)} of "
                         f"the {len(bf16)} BF16 tensors looked at"
                         + (f", {a.expect_edited} expected" if a.expect_edited is not None else ""))
    families = {kind: dict(sorted(collections.Counter(family(r["name"]) for r in recs).items()))
                for kind, recs in (("requantised", records), ("copied", copied))}
    for kind, counts in families.items():
        for fam, count in counts.items():
            print(f"  {kind} {count:3d} x {fam}")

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
        "copied_bf16_tensors": len(copied), "families": families, "small_files": small, "files_rewritten": files,
        "files_linked": links,
        "tensors": records, "tensors_copied": copied,
    }
    with open(os.path.join(a.out, "heretic_export.json"), "w", encoding="utf-8") as f:
        json.dump(prov, f, indent=1)
    print(f"heretic_export: {len(records)} of {len(prefixes)} int4 linears requantised, {len(copied)} of {len(bf16)} "
          f"BF16 tensors copied, in {len(files)} shards; "
          f"{links['hardlinked']} files hardlinked, {links['copied']} copied, {links['symlinks']} symlinks; "
          f"{a.out}/heretic_export.json")


def _read(base, wm, name):
    with safe_open(os.path.join(base, wm[name]), "pt") as f:
        return f.get_tensor(name)


if __name__ == "__main__":
    sys.exit(main())
