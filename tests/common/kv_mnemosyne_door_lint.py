#!/usr/bin/env python3
"""Fails when C++ outside src/mqb/mnemosyne includes one of that folder's inside headers.

mqb_mnemosyne.h is the folder's one door for src/ and tools/: kv_pool.h, kv_elastic.h, prefix_cache.h and
prefix_disk.h are included by it and by the folder's own files only. The folder itself includes nothing from
src/server or src/cli: its library stands below theirs. Tests of the inside headers may include them.

usage: kv_mnemosyne_door_lint.py <repo root>
"""
import re
import sys
from pathlib import Path

INSIDE = re.compile(r'#include "mqb/mnemosyne/(kv_pool|kv_elastic|prefix_cache|prefix_disk)\.h"')
ABOVE = re.compile(r'#include "(server|cli)/')


def main():
    root = Path(sys.argv[1])
    bad = []
    for top in ("src", "tools"):
        for path in sorted((root / top).rglob("*")):
            if path.suffix not in (".h", ".cc"):
                continue
            own = (root / "src" / "mqb" / "mnemosyne") in path.parents
            for n, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
                if (ABOVE if own else INSIDE).search(line):
                    bad.append(f"{path.relative_to(root)}:{n}: {line.strip()}")
    for b in bad:
        print(b)
    print(f"kv_mnemosyne_door_lint: {len(bad)} includes across the door")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
