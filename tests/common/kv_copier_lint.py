#!/usr/bin/env python3
"""Fails when an engine copies a chat's state or K/V rows between a card and host memory itself.

mqb::mnemosyne::MQBCopier (src/mqb/mnemosyne/mqb_copier.h) makes every such copy, both ways: it owns the lists on each card,
their order and their waits. The model plug-ins, and the adapters under src/cli, only say where a slot's
things lie - CopyPiece lists from the model's description (each model's pieces) - and call copier().save / restore. So:

- save_state, load_state, save_kv and load_kv append no copy and no fill, make no command list and wait for none: what
  a pass must copy on a card first (a staging) is a function of its own, and what a model does after a restore is the
  `after` it gives the copier
- the names of the lists, waits and switches the engines once had for it do not come back: a drafter's ring is
  ring_pieces(), a save beside the steps is the copier's save_beside, a restore beside them its restore_beside.

usage: kv_copier_lint.py <repo root>
"""
import re
import sys
from pathlib import Path

CALLS = re.compile(r"\b(save_state|load_state|save_kv|load_kv)\s*\(([^;{}()]|\([^()]*\))*\)[^;{}]*\{")
IN_BODY = re.compile(r"(\.|->)(copy|copy_2d|fill)\s*\(|host_synchronize|\bCmdList\b|zeCommandList\w+")
GONE = re.compile(
    r"\b(snap_copy_?|snap_rows_|snap_end_?|snap_bcs_|snap_beside_|snap_state_wait|snap_pending_|snap_async_|image_saving_"
    r"|fill_beside_?|fill_done|fill_wait|fill_lists?|fill_far_|kv_load_list|kv_store_|kv_copy_|state_copy_|pf_kv_"
    r"|save_ring|load_ring|save_rings|load_rings|save_global_kv|load_global_kv|in_host_order)\b"
    r"|\bsnap_rows\(|\bload_lists?\(\)|\bcopy_lists\(\)")


def body(text, start):
    depth, i = 1, start
    while i < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        i += 1
    return text[start:i]


def main():
    root = Path(sys.argv[1])
    bad = []
    for top in ("src/runtime", "src/cli", "src/mqb/serve", "src/mqb/blocks", "src/mqb/prefill", "src/mqb/speculation",
                "src/model/qwen38"):
        for path in sorted((root / top).rglob("*")):
            if path.suffix not in (".h", ".cc"):
                continue
            text = path.read_text(errors="replace")
            name = path.relative_to(root)
            for n, line in enumerate(text.splitlines(), 1):
                code = line.split("//")[0]
                if m := GONE.search(code):
                    bad.append(f"{name}:{n}: {m.group(0)}: an engine's own list, wait or switch for a chat's copies")
            for m in CALLS.finditer(text):
                at = text.count("\n", 0, m.start()) + 1
                for k, line in enumerate(body(text, m.end()).splitlines()):
                    if hit := IN_BODY.search(line.split("//")[0]):
                        bad.append(f"{name}:{at + k}: {m.group(1)} holds '{hit.group(0)}': give the copier the pieces")
    for b in bad:
        print(b)
    print(f"kv_copier_lint: {len(bad)} places where an engine copies a chat itself (use mqb::mnemosyne::MQBCopier: "
          "copier().save / restore with the model's pieces)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
