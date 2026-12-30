#!/usr/bin/env python3
"""Fails when an engine's source names a KV of a request's own.

Every request's KV lies in its copy's page pool (src/mqb/mnemosyne): there is no other KV memory, reset, plan or
snapshot path for a request alone. The names of the removed second paths fail wherever they come back. (What hangs on
the number of requests is held by requests_as_data_lint.py.)

usage: kv_one_memory_lint.py <repo root>
"""
import re
import sys
from pathlib import Path

GONE = re.compile(r"\brows_zero_\b|\bpooled\(|!kv_pool_\b(?!->)|\bkv_pool_ \?|\bif \(kv_pool_\)|pools_\.empty\(\)|"
                  r"Buffers::zero_rows|kv_end_\b")
FILES = ("src/model/muse15", "src/model/qwen38")


def sources(root):
    for f in FILES:
        p = root / f
        for path in ([p] if p.is_file() else sorted(p.rglob("*"))):
            if path.suffix in (".h", ".cc"):
                yield path


def code(line):
    return line.split("//", 1)[0]


def main():
    root = Path(sys.argv[1])
    bad = []
    for path in sources(root):
        for i, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
            if GONE.search(code(line)):
                bad.append(f"{path.relative_to(root)}:{i}: a second path for one request's KV: {line.strip()}")
    for b in bad:
        print(b)
    print(f"kv_one_memory_lint: {len(bad)} findings")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
