#!/usr/bin/env python3
"""Fails when a file outside the models' folder names a model.

A model is one plug-in under src/model/ behind model::ModelFamily (model/model_family.h); the registry beside it is
the one place that lists them. Everything else asks the plug-in instead of naming it, so a new model is a new folder
and a line in the registry. This lint reads every source file under src/ and fails on a model's name in its text or
its file name, outside src/model/.

Two lists hold what is allowed today:
  - NUMBERS: files of the shared components whose comments quote a measured number with the model it was measured
    on. Nothing in their code asks for a model.
  - FOLDERS: folders that still hold a model's own engine, kernels, chat format or tool-call parser. A file there may
    name its model; each folder leaves this list when its content moves behind the plug-in.
A new file that names a model belongs in src/model/<family>/.

src/mqb/ holds what the models share and includes nothing of src/runtime/.

usage: model_names_lint.py <repo root>
"""
import re
import sys
from pathlib import Path

NAME = re.compile(r"qwen ?3\.?8|qwen38|qwen ?4|qwen35|flash[-_ ]?next|flashnext|muse|inkling|lfm3|ripple|mistral|nemochonk", re.I)
SUFFIXES = {".h", ".cc", ".cl", ".txt", ".py", ".inc"}
NUMBERS = {
    "src/l0/kernel.h",
    "src/l0/memory.h",
}
# Exactly these folders, not the ones below them.
FOLDERS = {
    "src/cli", "src/common", "src/server", "src/tokenizer",
    "src/kernels", "src/kernels/attention", "src/kernels/cards", "src/kernels/delta", "src/kernels/drafter",
    "src/kernels/embedding", "src/kernels/experts", "src/kernels/head", "src/kernels/linear", "src/kernels/media",
    "src/kernels/residual", "src/kernels/sparse_attention", "src/kernels/support",
}


def main():
    root = Path(sys.argv[1])
    bad = []
    for path in sorted((root / "src").rglob("*")):
        if not path.is_file() or path.suffix not in SUFFIXES:
            continue
        name = path.relative_to(root).as_posix()
        if name.startswith("src/model/") or name in NUMBERS or path.parent.relative_to(root).as_posix() in FOLDERS:
            continue
        found = NAME.search(path.name)
        line = 0
        if not found:
            for line, text in enumerate(path.read_text(errors="replace").splitlines(), 1):
                found = NAME.search(text)
                if found:
                    break
        if found:
            bad.append(f"{name}:{line}: names a model ('{found.group(0)}')")
    for path in sorted((root / "src" / "mqb").rglob("*")):
        if path.is_file() and re.search(r'^#include "runtime/', path.read_text(errors="replace"), re.M):
            bad.append(f"{path.relative_to(root).as_posix()}: src/mqb/ includes nothing of src/runtime/")
    for path in sorted((root / "src" / "mqb").rglob("*")):
        if path.is_file() and re.search(r'^#include "model/\w+/', path.read_text(errors="replace"), re.M):
            bad.append(f"{path.relative_to(root).as_posix()}: src/mqb/ includes no header of a model's folder")
    for b in bad:
        print(b)
    if bad:
        print(f"model_names_lint: {len(bad)} file(s) outside src/model/ name a model; ask the plug-in "
              "(model/model_family.h) instead, or move the file into the model's folder")
        return 1
    print("model_names_lint: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
