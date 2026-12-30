#!/usr/bin/env python3
"""Fails when a function of the plug-ins' interfaces is not in tests/common/plugin_interface.txt, or one there is gone.

The interfaces are the abstract classes a model or a drafter implements: PromptUnits (src/mqb/prefill/units.h), FamilyCard
and ModelFamily (src/model/model_family.h), and the drafters' (src/mqb/speculation/speculation_engine.h). The list says of
each function which fact it asks for. A function that would ask a model for an order, a wait or a number of requests to
take has no such half line: it belongs to a part of src/mqb.

usage: plugin_interface_lint.py <repo root>
"""
import re
import sys
from pathlib import Path

HEADERS = ("src/mqb/prefill/units.h", "src/model/model_family.h", "src/mqb/speculation/speculation_engine.h")
PLATFORM = {"Cards"}   # what the platform gives a drafter
CLASS = re.compile(r"^(?:class|struct)\s+(\w+)[^;]*\{\s*$")
FUNCTION = re.compile(r"^\s+virtual\b(?!\s*~)[^()]*?[\s*&](\w+)\s*\(")


def declared(root):
    out = set()
    for header in HEADERS:
        cls = None
        for line in (root / header).read_text().split("\n"):
            line = line.split("//")[0].rstrip()
            if m := CLASS.match(line):
                cls = m[1]
            elif (m := FUNCTION.match(line)) and cls not in PLATFORM:
                out.add(f"{cls}::{m[1]}")
    return out


def main():
    root = Path(sys.argv[1])
    listed, bad = {}, []
    for n, line in enumerate((root / "tests/common/plugin_interface.txt").read_text().split("\n"), 1):
        if not line.strip() or line.startswith("#"):
            continue
        name, _, fact = line.partition(" ")
        if not fact.strip():
            bad.append(f"plugin_interface.txt:{n}: {name} says no fact")
        if name in listed:
            bad.append(f"plugin_interface.txt:{n}: {name} stands there twice")
        listed[name] = fact.strip()
    have = declared(root)
    bad += [f"{name} is not in tests/common/plugin_interface.txt: which fact does it ask for?" for name in sorted(have - set(listed))]
    bad += [f"{name} is in tests/common/plugin_interface.txt and in no interface" for name in sorted(set(listed) - have)]
    for b in bad:
        print(b)
    if bad or not have:
        return 1
    print(f"plugin_interface_lint OK: {len(have)} functions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
