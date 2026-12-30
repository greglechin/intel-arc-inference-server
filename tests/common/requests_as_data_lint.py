#!/usr/bin/env python3
"""Fails when a model or a drafter tells one request from several in its own code.

What hangs on the number of requests at once stands as data or is decided once for every model: a prompt chunk's width
in the model's config.jsonc (prompt.cut's `width`), how a request's pages are found in model::pages_of
(src/model/model_family.h), which lists there are in the list tables (`least` and `most` of a row, ListRow::held_by),
and a buffer's size from the widest row of its table (model::most_rows). A comparison of the number of requests with one
or two anywhere else under src/model or src/mqb/speculation is a second answer to one of these questions. A name that a
file gives the number (`const uint32_t R = shape.requests;`) counts as the number in the block it stands in.

usage: requests_as_data_lint.py <repo root>
"""
import re
import sys
from pathlib import Path

FOLDERS = ("src/model", "src/mqb/speculation")
SHARED = ("src/model/model_family.h", "constexpr Pages pages_of(uint32_t requests)")   # the one place that asks

COUNT = r"(?:[\w\]\[)(]+(?:\.|->))*(?:requests|seqs)(?:\(\))?"   # ask.requests, taps[0]->requests(), d.seqs
ALIAS = re.compile(r"\b(\w+) = " + COUNT + r"[;,]")


def asks(count):
    """A pattern of `count` told from one: compared with 1 or 2 on either side, or taken less one as a yes or no. (At least
    1 it always is, and a term's last factor is no number of requests.)"""
    return re.compile(rf"(?<![\w.>]){count}\)?\s*(?:(?:==|!=|<=|>)\s*[12]|(?:<|>=)\s*2)u?\b"
                      rf"|(?<![\w.])(?<![-+*/%] )(?:[12]u?\s*(?:==|!=|<|>=)|2u?\s*(?:<=|>))\s*{count}(?![\w.(]|->)"
                      rf"|(?<![\w.>]){count}\s*-\s*1u?\s*(?:\?|&&|\|\||\)\s*(?:\{{|return\b|continue\b|break\b))")


def code(text):
    """The text with its comments blanked, line for line."""
    text = re.sub(r"/\*.*?\*/", lambda m: re.sub(r"[^\n]", " ", m.group()), text, flags=re.S)
    return [line.split("//", 1)[0] for line in text.splitlines()]


def findings(lines):
    named = asks(COUNT)
    names = []   # (the depth of the block it stands in, the pattern of the name)
    depth = 0
    for n, line in enumerate(lines, 1):
        if named.search(line) or any(p.search(line) for _, p in names):
            yield n
        for a in ALIAS.finditer(line):
            names.append((depth + line[:a.start()].count("{") - line[:a.start()].count("}"), asks(re.escape(a.group(1)))))
        depth += line.count("{") - line.count("}")
        names = [(d, p) for d, p in names if d <= depth]


def main():
    root = Path(sys.argv[1])
    bad, files = [], 0
    for folder in FOLDERS:
        for path in sorted((root / folder).rglob("*")):
            if path.suffix not in (".h", ".cc"):
                continue
            files += 1
            rel = str(path.relative_to(root))
            lines = code(path.read_text(errors="replace"))
            for n in findings(lines):
                if rel == SHARED[0] and lines[n - 1].startswith(SHARED[1]):
                    continue
                bad.append(f"{rel}:{n}: {lines[n - 1].strip()}")
    for b in bad:
        print(b)
    print(f"requests_as_data_lint: {files} files, {len(bad)} places tell one request from several")
    return 1 if bad or files == 0 else 0


if __name__ == "__main__":
    sys.exit(main())
