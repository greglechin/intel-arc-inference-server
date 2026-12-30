#!/usr/bin/env python3
"""Fails when a source embeds a file a compiler cache would not see change.

ccache's direct mode compares the files a source includes, not the ones it embeds: with only the embedded file changed
it hands the old object back, and the program keeps the old values. So each source of src/ and tests/ with an #embed
includes the generated header (cmake/embed_hashes.cmake) that holds the hash of that file, as the file stands now.

usage: embed_hashes_lint.py <repo root> <generated headers' folder>
"""
import hashlib
import re
import sys
from pathlib import Path

EMBED = re.compile(r'^\s*#\s*embed\s+"([^"]+)"', re.M)
HEADER = re.compile(r'^\s*#\s*include\s+"(embeds/\w+\.h)"', re.M)
ROW = re.compile(r'"([0-9a-f]{64})  ([^"]+)"')


def main():
    root, generated = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    bad, embeds = [], 0
    for path in sorted(p for d in ("src", "tests") for p in (root / d).rglob("*") if p.suffix in (".h", ".cc", ".cpp")):
        text = path.read_text(errors="replace")
        files = EMBED.findall(text)
        if not files:
            continue
        rows = {f: sha for h in HEADER.findall(text) if (generated / h).exists()
                for sha, f in ROW.findall((generated / h).read_text())}
        for name in files:
            embeds += 1
            file = (path.parent / name).resolve()
            rel = file.relative_to(root).as_posix()
            if rel not in rows:
                bad.append(f"{path.relative_to(root)} embeds {rel} and includes no header with its hash: name the file in "
                           "a b70_embed_hashes of CMakeLists.txt and include embeds/<name>.h")
            elif rows[rel] != hashlib.sha256(file.read_bytes()).hexdigest():
                bad.append(f"{path.relative_to(root)}: the generated hash of {rel} is not the file's")
    print("\n".join(bad))
    print(f"embed_hashes_lint: {embeds} embedded files, {len(bad)} without their hash")
    return 1 if bad or not embeds else 0


sys.exit(main())
