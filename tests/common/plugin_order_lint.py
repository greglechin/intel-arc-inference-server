#!/usr/bin/env python3
"""Fails when a model's plug-in orders the chunks of a prompt itself.

A model states what is true of the units of one chunk (PromptUnits::units, src/mqb/prefill/order.h). XMXCaesar finds the
order of the chunks in flight from that, and UbersMeerFiber records the copies between the cards, their waits and their
signals. So in src/model, comments aside:
  - no function or field of a plug-in says how two chunks stand to each other: needs, written, stagger, and beside with a
    chunk among its arguments;
  - nothing asks for the order (mqb::prefill::order);
  - no prompt file names another chunk than its own (an index next to chunk.index, or a walk's last), makes a copy engine's list, or waits for or signals an event;
  - chunk_units.h and chunk_units.cc, which hold the facts, name no lane, no turn, no buffer count and no index.
ALLOWED has the places that do so for something else than the order of the chunks, each with what it is. An entry that
matches nothing fails too.

usage: plugin_order_lint.py <repo root>
"""
import re
import sys
from pathlib import Path

HOOKS = re.compile(r"\b(needs|written)\s*\(\s*const\s+(mqb::prefill::)?Chunk\b|\bstagger\b|\bbeside\s*\(\s*const\s+(mqb::prefill::)?Chunk\b")
ORDER = re.compile(r"\bmqb::prefill::(order\s*\(|Order\b)")
CHUNKS = re.compile(r"\bchunk(\.|->)index\s*([-+]|[<>](?!>))|\bindex\(chunk\)\s*[-+]|\bchunks_?\s*\[[^\]]*[-+]\s*1\s*\]")
EVENTS = re.compile(r"\b(immediate_copy|wait_event|wait_arrival|barrier_signal|SyncEventPool|zeCommandListAppend(Barrier|WaitOnEvents|SignalEvent))\b"
                    r"|(\.|->)signal\s*\(")
FACTS = re.compile(r"\b(lanes?|turns?|stagger|kAheadBuffers|index)\b")

# (file, what the line holds): why it is no order of chunks
ALLOWED = {
    ("mistral5/prompt.cc", "experts_->shared("): "the host's experts read ahead: which chunk begins and which ends the shared copies",
    ("qwen4/units.cc", "e->shared("): "the host's experts read ahead: which chunk begins and which ends the shared copies",
    ("qwen4/units.cc", "chunk.index > lanes_"): "the n-gram rows read from the drive: the chunks whose staging is free again",
    ("qwen4/units.cc", "prompt_rows->ahead()"): "the n-gram rows read from the drive: behind the call's last chunk",
    ("qwen4/units.cc", "prompt_rows->ended("): "the n-gram rows read from the drive: the chunks that have ended",
    ("qwen4/prompt.cc", "ple.ready"): "the n-gram rows read from the drive: the host's event behind them",
    ("flash_next/prompt_rows.cc", "SyncEventPool"): "the n-gram rows read from the drive: the host's events behind them",
    ("flash_next/prompt_rows.h", "SyncEventPool"): "the n-gram rows read from the drive: the host's events behind them",
}


def strip_comments(text):
    text = re.sub(r"/\*.*?\*/", lambda m: re.sub(r"[^\n]", " ", m.group()), text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def found(name, line, prompt):
    if HOOKS.search(line):
        yield "says how two chunks stand to each other"
    if ORDER.search(line):
        yield "asks for the order of the chunks"
    if prompt and CHUNKS.search(line):
        yield "names another chunk than its own"
    if prompt and EVENTS.search(line):
        yield "makes a copy list, or waits for or signals an event"
    if name.startswith("chunk_units.") and FACTS.search(line):
        yield "a fact of a unit names a lane, a turn, a buffer count or an index"


def main():
    models = Path(sys.argv[1]) / "src" / "model"
    bad, used, facts = [], set(), 0
    for path in sorted(models.rglob("*")):
        if path.suffix not in (".h", ".cc"):
            continue
        name = path.relative_to(models).as_posix()
        text = strip_comments(path.read_text(errors="replace"))
        prompt = "prompt" in path.name or "units" in path.name or "PromptUnits" in text
        facts += path.name.startswith("chunk_units.")
        for n, line in enumerate(text.split("\n"), 1):
            for why in found(path.name, line, prompt):
                entry = next((k for k in ALLOWED if k[0] == name and k[1] in line), None)
                if entry:
                    used.add(entry)
                else:
                    bad.append(f"src/model/{name}:{n}: {why}: {line.strip()}")
    bad += [f"plugin_order_lint.py: ALLOWED has a place that is gone: {f}, '{what}'" for f, what in ALLOWED if (f, what) not in used]
    if facts == 0:
        bad.append("src/model: no chunk_units file, nothing was looked at")
    for b in bad:
        print(b)
    if bad:
        print("a model states facts of its units (PromptUnits::units), XMXCaesar finds the order (src/mqb/prefill/order.h)")
        return 1
    print(f"plugin_order_lint OK: {facts} files of unit facts, {len(used)} places allowed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
