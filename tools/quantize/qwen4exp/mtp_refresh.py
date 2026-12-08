#!/usr/bin/env python3
"""Rebuild a finished Qwen4-35B-A3B export's MTP head from a newer source revision, nothing else.

AutoRound never tunes the MTP head (`mtp.*` is not a transformers module): at export its copy_missing_tensors_from_source
copies the source's `mtp.*` tensors into model_extra_tensors.safetensors, splits the fused experts per expert and
rounds the routed experts to nearest at the export's bits and group (the head's attention and shared expert stay bf16,
by the config's extra_config). So a source revision that changes only the MTP weights needs only that file again.

This runs the same AutoRound function against a scratch directory beside the export: the export's config.json /
quantization_config.json, its index without the MTP file's entries, and links to its other shards (the function reads
them; anything it would rewrite replaces the link, never the export's file). Steps:
  1. --old (the revision the export was made from): the rebuilt file must equal the export's byte for byte - the
     rule reproduces what the run wrote, or nothing is replaced;
  2. --new: the rebuilt file must hold exactly the same tensor names, shapes and dtypes;
  3. the export's file moves to --trash, the new one takes its place (the index is unchanged: same names, same file).

    mtp_refresh.py <export dir> --old <old snapshot> --new <new snapshot> --trash <dir>
CPU only, a few minutes (2333 tensors, ~3 GB at W8A16).
"""
import argparse
import json
import os
import shutil
import sys

from safetensors import safe_open

EXTRA = "model_extra_tensors.safetensors"


def rebuild(src: str, ex: str, scratch: str) -> str:
    from auto_round.utils.missing_tensors import copy_missing_tensors_from_source

    os.makedirs(scratch)
    for f in ("config.json", "quantization_config.json"):
        if os.path.exists(os.path.join(ex, f)):
            shutil.copy(os.path.join(ex, f), scratch)
    idx = json.load(open(os.path.join(ex, "model.safetensors.index.json")))
    idx["weight_map"] = {k: v for k, v in idx["weight_map"].items() if v != EXTRA}
    for shard in set(idx["weight_map"].values()):
        os.symlink(os.path.join(ex, shard), os.path.join(scratch, shard))
    with open(os.path.join(scratch, "model.safetensors.index.json"), "w") as f:
        json.dump(idx, f, indent=2)
    copy_missing_tensors_from_source(src, scratch)
    out = os.path.join(scratch, EXTRA)
    if not os.path.isfile(out):
        sys.exit(f"mtp_refresh: AutoRound wrote no {EXTRA} from {src}")
    for shard in set(idx["weight_map"].values()):
        if not os.path.islink(os.path.join(scratch, shard)):
            sys.exit(f"mtp_refresh: AutoRound rewrote {shard} in the scratch copy - the export's file is untouched, "
                     "but this export differs from what the rule expects")
    return out


def layout(path: str) -> dict:
    with safe_open(path, "pt") as f:
        return {k: (f.get_slice(k).get_dtype(), tuple(f.get_slice(k).get_shape())) for k in f.keys()}


def same_bytes(a: str, b: str) -> int:
    """the number of tensors that differ (names must match)"""
    n = 0
    with safe_open(a, "pt") as fa, safe_open(b, "pt") as fb:
        for k in fa.keys():
            x, y = fa.get_tensor(k), fb.get_tensor(k)
            if x.dtype != y.dtype or x.shape != y.shape or not x.contiguous().view(-1).view(dtype=__import__("torch").uint8).equal(
                    y.contiguous().view(-1).view(dtype=__import__("torch").uint8)):
                n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export")
    ap.add_argument("--old", required=True, help="the snapshot the export was made from")
    ap.add_argument("--new", required=True, help="the snapshot with the new MTP weights")
    ap.add_argument("--trash", required=True, help="where the export's old MTP file goes")
    a = ap.parse_args()
    ex = os.path.abspath(a.export)
    cur = os.path.join(ex, EXTRA)
    if not os.path.isfile(cur):
        sys.exit(f"mtp_refresh: {cur} does not exist")
    idx = json.load(open(os.path.join(ex, "model.safetensors.index.json")))["weight_map"]
    names = {k for k, v in idx.items() if v == EXTRA}
    if not names or any(not k.startswith("mtp.") for k in names):
        sys.exit(f"mtp_refresh: {EXTRA} must hold the MTP head only (it holds {len(names)} tensors, "
                 f"{sum(not k.startswith('mtp.') for k in names)} outside mtp.*)")
    want = layout(cur)

    for t in (EXTRA, ".mtp-refresh"):
        if os.path.lexists(os.path.join(a.trash, t)):
            sys.exit(f"mtp_refresh: {os.path.join(a.trash, t)} exists - give another --trash")
    work = os.path.join(ex, ".mtp-refresh")
    if os.path.exists(work):
        sys.exit(f"mtp_refresh: {work} exists from an earlier attempt - move it to the trash first")
    os.makedirs(work)

    old = rebuild(os.path.abspath(a.old), ex, os.path.join(work, "old"))
    if layout(old) != want:
        sys.exit("mtp_refresh: rebuilt from --old, the MTP file's layout differs from the export's - not replaced")
    d = same_bytes(old, cur)
    if d:
        sys.exit(f"mtp_refresh: rebuilt from --old, {d} tensors differ from the export's - the rule does not reproduce "
                 "the run (another AutoRound or config?), not replaced")
    print(f"mtp_refresh: rebuilt from --old: {len(want)} tensors, every one byte-identical to the export's")

    new = rebuild(os.path.abspath(a.new), ex, os.path.join(work, "new"))
    if layout(new) != want:
        sys.exit("mtp_refresh: rebuilt from --new, the layout (names, shapes, dtypes) differs from the export's - "
                 "not replaced")
    d = same_bytes(new, cur)
    print(f"mtp_refresh: rebuilt from --new: same layout, {d} of {len(want)} tensors changed")

    os.makedirs(a.trash, exist_ok=True)
    shutil.move(cur, os.path.join(a.trash, EXTRA))
    shutil.move(new, cur)
    os.chmod(cur, 0o644)
    shutil.move(work, os.path.join(a.trash, ".mtp-refresh"))
    print(f"mtp_refresh: replaced {cur} (the old file and the scratch copies in {a.trash})")


if __name__ == "__main__":
    main()
