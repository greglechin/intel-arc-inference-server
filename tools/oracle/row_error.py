#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""What a row loses on its way between two cards: int8 with a scale a block of columns, against bf16.

    row_error.py ROWS.safetensors [--kinds FILE.json]

ROWS holds fp32 rows [N, D] under names like mixer.7 or latent.7 (nemochonk_ref.py `run --rows`). Two cards send halves of a
row; here the whole row is rounded, which bounds what one half's rounding does. Printed for each kind of row, over its
tensors: the error's rms over the row's own rms (the mean and the worst row), and the share of a row's squared error that sits
in its worst 1 % of blocks (one large value costs its block's neighbours). --kinds maps a name to the kind it is counted
under; without it the part before the dot.
"""
import argparse
import json
from collections import defaultdict

import numpy as np

BLOCKS = (64, 32, 16)


def int8_rows(x: np.ndarray, block: int) -> np.ndarray:
    """The block's largest magnitude is 127 steps; round to nearest even."""
    y = x.reshape(x.shape[0], -1, block)
    step = np.abs(y).max(-1, keepdims=True) / 127
    return (np.rint(y / np.where(step == 0, 1, step)) * step).reshape(x.shape)


def bf16_rows(x: np.ndarray) -> np.ndarray:
    b = x.astype(np.float32).view(np.uint32)
    return ((b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000).astype(np.uint32).view(np.float32)


def errors(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per row: rms error over the row's rms, the worst 1 % of 16-column blocks' share of the squared error."""
    e = (y - x).astype(np.float64) ** 2
    blocks = np.sort(e.reshape(e.shape[0], -1, 16).sum(-1), -1)[:, ::-1]
    top = max(1, blocks.shape[1] // 100)
    total = np.maximum(e.sum(-1), 1e-300)
    return np.sqrt(e.sum(-1) / np.maximum((x.astype(np.float64) ** 2).sum(-1), 1e-300)), blocks[:, :top].sum(-1) / total


def main() -> None:
    from safetensors.numpy import load_file
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rows")
    ap.add_argument("--kinds")
    a = ap.parse_args()
    names = json.load(open(a.kinds)) if a.kinds else {}
    groups = defaultdict(list)
    for name, x in load_file(a.rows).items():
        groups[names.get(name, name.split(".")[0])].append(x)
    forms = {"bf16": bf16_rows, **{f"int8, blocks of {b}": (lambda x, b=b: int8_rows(x, b)) for b in BLOCKS}}
    print("| rows | form | error / row, mean | worst row | in the worst 1 % of blocks |\n|---|---|---:|---:|---:|")
    for kind, xs in sorted(groups.items()):
        for form, f in forms.items():
            got = [errors(x, f(x)) for x in xs]
            r, share = (np.concatenate([g[i] for g in got]) for i in (0, 1))
            print(f"| {kind} ({len(xs)} x {xs[0].shape[1]}) | {form} | {100 * r.mean():.3f} % | {100 * r.max():.2f} % | {100 * share.mean():.0f} % |")


if __name__ == "__main__":
    main()
