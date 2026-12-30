#!/usr/bin/env python3
"""httplib.h cut into its declarations and its implementation, so the implementation is compiled once.

    split.py <httplib.h> <out dir>      writes <out dir>/httplib.h and <out dir>/httplib.cc

The header marks the part "that will be part of the .cc file if split into .h + .cc" with two border lines inside
namespace httplib. What stands between them goes to httplib.cc without its `inline`, the rest stays the header.
"""
import os
import sys

BORDER = "// ----------------------------------------------------------------------------"


def main():
    source, out = sys.argv[1], sys.argv[2]
    lines = open(source, encoding="utf-8").read().split("\n")
    borders = [i for i, line in enumerate(lines) if line.strip() == BORDER]
    if len(borders) != 2:
        sys.exit(f"split.py: {source} has {len(borders)} border lines, expected 2")
    first, second = borders
    if "Implementation that will be part of the .cc file" not in "\n".join(lines[first:first + 6]):
        sys.exit(f"split.py: {source}: the first border does not open the implementation part")
    header = lines[:first] + lines[second + 1:]
    body = [line.replace("inline ", "") for line in lines[first + 1:second]]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "httplib.h"), "w", encoding="utf-8") as f:
        f.write("\n".join(header))
    with open(os.path.join(out, "httplib.cc"), "w", encoding="utf-8") as f:
        f.write('#include "httplib.h"\nnamespace httplib {\n' + "\n".join(body) + "\n} // namespace httplib\n")


if __name__ == "__main__":
    main()
