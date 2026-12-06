#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""Put a weight edit of the three writer linears into our int4 g64 export: a NEW export directory, the input untouched.

    heretic_export.py --base <int4 export> --edited <dir | hf:REPO@REV40> --official <dir | hf:REPO@REV40> --out <dir>
                      [--expect-edited N]

The edit is published in BF16 (Heretic's: `mlp.shared_expert.down_proj`, `linear_attn.out_proj`, `self_attn.o_proj`
of the main model, every layer), while the engine takes every dense projection as int4 g64. Each of those 80
linears is read from `--edited` and from `--official` (the weights the base export was quantised from); the ones
whose bytes differ are requantised from the edited weights, the others stay as the base has them.

The edit is a low-rank change of 6-37% of the weight's norm, as large as the int4 error itself (12%), so it is rounded
into the grid, not added to the integers: adding it to the base's integers (round(dequant(base) + edit)) lost 13%
of it where the edit is smaller than half a step. Each edited linear is rounded to nearest on the BASE's own
scales (q = clamp(rint(w / s) + 8, 0, 15), the signed f16 scales AutoRound tuned); a group whose edited weights
reach past 8.5 steps of that scale (half a step beyond the grid's own +-8 end) or whose scale is 0 takes the
engine's own RTN scale instead (f16(2 amax / 15), loader::rtn_int4_g64). Measured on Heretic's 31 edited tensors
against the Qwen4-35B-A3B export: 99.1% of the edit's component is kept, the error against the edited weights is
0.1210 against the base's 0.1215 against the official ones, and about a third of the groups take a fresh scale.

Refused (exit 1, nothing written): a base that is not AutoRound int4 g64 symmetric in the GPTQ packing with qzeros
0x77777777, no g_idx and f16 scales; a candidate missing from either source, not BF16 or of another shape than the
base's; a base whose dequantised linear is not within 0.2 of the official weight (another model, not another
rounding: the export's own error is 0.10-0.14); an edit that changes none of the 80, or not `--expect-edited` of
them; a requantised linear that keeps under 95% of its edit. Only these three families are looked at: an edit that
changes other tensors is not carried.

Every file of `--base` is hardlinked (copied when the directories are on different filesystems) into `--out`, a
symlink stays a symlink to the same place, and only the shards that hold an edited linear are rewritten (tmp file,
then rename). config.json, the index and the README are the base's. `heretic_export.json` in `--out` records the
inputs, the method and the sha256 of every rewritten tensor and file.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import urllib.request

import torch
from safetensors import safe_open
from safetensors.torch import save_file

WRITERS = re.compile(r"^model\.language_model\.layers\.\d+\.(mlp\.shared_expert\.down_proj|linear_attn\.out_proj"
                     r"|self_attn\.o_proj)$")
QZ = 0x77777777
FIT = 8.5            # steps of the base's scale an edited group may reach before it takes a fresh scale
BASE_ERR_MAX = 0.2   # |dequant(base) - official| / |official|: 0.10-0.14 on the real export, ~1.4 for another model
KEPT_MIN = 0.95      # share of the edit the requantised linear must carry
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
    """The edited weights w [N, K] rounded on the base's scales s_base [N, K/64]; a group that does not fit takes the
    engine's RTN scale. Returns (q [N, K], scales f32 [N, K/64], share of groups with a fresh scale)."""
    n, k = w.shape
    g = w.float().reshape(n, k // 64, 64)
    amax = g.abs().amax(-1)
    fresh = amax > FIT * s_base.abs()
    s_rtn = (2.0 * amax / 15.0).to(torch.float16).float()
    s = torch.where(fresh, s_rtn, s_base)
    sb = s.unsqueeze(-1)
    q = torch.where(sb != 0, torch.round(g / torch.where(sb != 0, sb, torch.ones_like(sb))) + 8.0,
                    torch.full_like(g, 8.0))
    return q.clamp(0, 15).reshape(n, k).to(torch.int64), s, fresh.float().mean().item()


def check_base(base, wm):
    with open(os.path.join(base, "config.json"), encoding="utf-8") as f:
        qc = json.load(f).get("quantization_config", {})
    want = {"quant_method": "auto-round", "bits": 4, "group_size": 64, "sym": True,
            "packing_format": "auto_round:auto_gptq"}
    bad = {k: qc.get(k) for k, v in want.items() if qc.get(k) != v}
    if bad:
        raise SystemExit(f"{base}: not an AutoRound int4 g64 symmetric export in the GPTQ packing, quantization_config "
                         f"has {bad} where {want} is needed")
    if any(n.endswith(".g_idx") for n in wm):
        raise SystemExit(f"{base}: ships g_idx tensors (activation order); the engine's kernels read none")


def candidates(wm):
    return sorted(n[:-len(".qweight")] for n in wm if n.endswith(".qweight") and WRITERS.match(n[:-len(".qweight")]))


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
    ap.add_argument("--expect-edited", type=int, help="refuse unless exactly this many linears differ")
    a = ap.parse_args(argv)
    if os.path.lexists(a.out):
        raise SystemExit(f"{a.out} exists; the output is a new directory")
    if os.path.realpath(a.out).startswith(os.path.realpath(a.base) + os.sep):
        raise SystemExit(f"{a.out} is inside {a.base}")
    with open(os.path.join(a.base, "model.safetensors.index.json"), encoding="utf-8") as f:
        wm = json.load(f)["weight_map"]
    check_base(a.base, wm)
    edited, official = open_source(a.edited), open_source(a.official)
    prefixes = candidates(wm)
    if not prefixes:
        raise SystemExit(f"{a.base}: none of the writer linears is int4 here")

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
        q, s, fresh = requantise(we, s_base)
        deq = dequant(q, s)
        delta = we.float() - wof
        kept = ((deq - deq_base) * delta).sum().item() / (delta * delta).sum().item()
        if kept < KEPT_MIN:
            raise SystemExit(f"{p}: the requantised linear keeps {kept:.3f} of the edit (at least {KEPT_MIN})")
        qweight, scales = pack(q), s.to(torch.float16).t().contiguous()
        new.setdefault(wm[p + ".qweight"], {})[p + ".qweight"] = qweight
        new[wm[p + ".qweight"]][p + ".scales"] = scales
        records.append({
            "name": p, "shape": [n, k], "edit_over_weight": (delta.norm() / wof.norm()).item(),
            "edit_kept": kept, "error_base_vs_official": err_base,
            "error_new_vs_edited": ((deq - we.float()).norm() / we.float().norm()).item(),
            "groups_with_fresh_scale": fresh,
            "edited": {"sha256": sha256_bytes(tensor_bytes(we)), **we_at},
            "official": {"sha256": sha256_bytes(tensor_bytes(wo)), **wo_at},
            "base_qweight_sha256": sha256_bytes(tensor_bytes(qw)), "base_scales_sha256": sha256_bytes(tensor_bytes(sc)),
            "qweight_sha256": sha256_bytes(tensor_bytes(qweight)), "scales_sha256": sha256_bytes(tensor_bytes(scales)),
        })
        print(f"  {p}: edit {records[-1]['edit_over_weight']:.3f} of |W|, kept {kept:.4f}, fresh scales {fresh:.3f}",
              flush=True)
    if not records or (a.expect_edited is not None and len(records) != a.expect_edited):
        raise SystemExit(f"the edit changes {len(records)} of the {len(prefixes)} writer linears"
                         + (f", {a.expect_edited} expected" if a.expect_edited is not None else ""))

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
        "method": f"edited BF16 weight rounded to nearest on the base's own signed f16 scales (q = clamp(rint(w / s) "
                  f"+ 8, 0, 15)); a group reaching past {FIT} steps of its scale, or with scale 0, takes "
                  f"f16(2 amax / 15)",
        "inputs": {"base": os.path.abspath(a.base), "edited": edited.label, "official": official.label,
                   "base_index_sha256": sha256_file(os.path.join(a.base, "model.safetensors.index.json")),
                   "base_config_sha256": sha256_file(os.path.join(a.base, "config.json"))},
        "writer_linears": len(prefixes), "edited_linears": len(records), "files_rewritten": files,
        "files_linked": links,
        "tensors": records,
    }
    with open(os.path.join(a.out, "heretic_export.json"), "w", encoding="utf-8") as f:
        json.dump(prov, f, indent=1)
    print(f"heretic_export: {len(records)} of {len(prefixes)} writer linears requantised in {len(files)} shards; "
          f"{links['hardlinked']} files hardlinked, {links['copied']} copied, {links['symlinks']} symlinks; "
          f"{a.out}/heretic_export.json")


def _read(base, wm, name):
    with safe_open(os.path.join(base, wm[name]), "pt") as f:
        return f.get_tensor(name)


if __name__ == "__main__":
    sys.exit(main())
