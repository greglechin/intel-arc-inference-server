#!/usr/bin/env python3
"""Fails when a model's code records a crossing of the prompt pass between cards itself.

The rows that cross between the cards sharing a copy of a model are sent and waited for by
mqb::fiber::UbersMeerFiber::Exchange alone (src/mqb/fiber/ubers_meer_fiber.h, on the lists of
src/mqb/fiber/ubers_meer_fiber_lists.h). A model names its crossings as data (its *_ubers_meer.h) and calls
At::send and At::arrive where its launches write or read the rows; copies that are no exchange between cards
but share a copy list go through At::beside, rows that cross once behind a walk through Exchange::once.

In the prompt pass's files under src/runtime, src/mqb/prefill and src/model/qwen38 (a file named *prefill*, or one that uses UbersMeerFiber),
outside the fiber's two files and the list wrappers, no statement may
  - wait for or signal another card's rows by the event pool's words: rows_left, wait_rows, wait_arrival,
    release_arrivals, a pool's arrivals(), arrive(list, card, event) or await(list, card, event);
  - copy to or from, or wait for or signal an event of, the other card by name: a copy, a wait_event or a
    signal whose arguments say `peer...`, `theirs`, or a card indexed by `[1 - r]` or `[c.to]`.

A kernel that stores into another card's memory by itself is no host crossing and passes (a launch's argument).
The decode step's exchange between the cards is its kernels' mailboxes and outside this lint.

usage: ubers_meer_exchange_lint.py <repo root>
"""
import re
import sys
from pathlib import Path

OWN = {"ubers_meer_fiber.h", "ubers_meer_fiber_lists.h", "cut.cc"}
WRAPPERS = {("prefill", "context.h"), ("prefill", "context.cc")}   # the compute list type's wait on a word
WORDS = re.compile(r"\b(rows_left|wait_rows|wait_arrival|release_arrivals)\s*\(|(\.|->)arrivals\s*\(")
POOL_CALL = re.compile(r"(\.|->)(arrive|await)\s*\(")
ACROSS = re.compile(r"\b(copy|copy_2d|zeCommandListAppendMemoryCopy|zeCommandListAppendMemoryCopyRegion|wait_event|"
                    r"barrier_signal|signal)\s*\(")
OTHER = re.compile(r"\bpeer\w*|\btheirs\b|\b(cards_?|dev|c)\s*\[\s*(1\s*-\s*\w+(->\w+)?|\w+\.to)\s*\]")
USE = "use UbersMeerFiber::Exchange::At::send / arrive (beside, Exchange::once) with the model's crossings as data"


def args_of(text, at):
    """The top-level arguments of the call whose '(' is at text[at]; None when the statement is cut."""
    depth, start, out = 0, at + 1, []
    for i in range(at, len(text)):
        c = text[i]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            if depth == 0:
                out.append(text[start:i])
                return out
        elif c == "," and depth == 1:
            out.append(text[start:i])
            start = i + 1
    return None


def strip_comments(text):
    text = re.sub(r"/\*.*?\*/", lambda m: re.sub(r"[^\n]", " ", m.group()), text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def main():
    root = Path(sys.argv[1])
    bad = []
    for path in sorted(p for top in ("runtime", "mqb/prefill", "model/qwen38") for p in (root / "src" / top).rglob("*")):
        if path.suffix not in (".h", ".cc") or path.name in OWN or (path.parent.name, path.name) in WRAPPERS:
            continue
        text = strip_comments(path.read_text(errors="replace"))
        if "prefill" not in path.name and "UbersMeerFiber" not in text:
            continue
        line_of = lambda pos: text.count("\n", 0, pos) + 1
        hits = set()
        for m in WORDS.finditer(text):
            hits.add((line_of(m.start()), "the event pool's arrival words"))
        for m in POOL_CALL.finditer(text):
            a = args_of(text, m.end() - 1)
            if a is not None and len(a) == 3:
                hits.add((line_of(m.start()), "the event pool's arrival words"))
        for m in ACROSS.finditer(text):
            a = args_of(text, m.end() - 1)
            if a is not None and OTHER.search(",".join(a)):
                hits.add((line_of(m.start()), f"{m.group(1)}() names the other card"))
        for n, why in sorted(hits):
            bad.append(f"{path.relative_to(root)}:{n}: {why}")
    for b in bad:
        print(b)
    print(f"ubers_meer_exchange_lint: {len(bad)} crossings recorded outside UbersMeerFiber" +
          (f"; {USE}" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
