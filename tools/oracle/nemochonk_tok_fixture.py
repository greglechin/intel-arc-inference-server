#!/usr/bin/env python3
"""Reference ids of a tekken.json tokenizer - mistral-common's Tekkenizer - for tests/tokenizer/tekken_test.cc.

    python3 -P nemochonk_tok_fixture.py <tekken.json>      (mistralai/NemoChonk-Nano-95B-A7B-Preview's)

Writes, under tests/tokenizer/:
  mistral5_tekken.json   a small tokenizer of the same version, for the test where the release's file is not present:
                         the first TINY entries of the vocabulary mistral-common ships (tekken_240911.json,
                         Apache-2.0) under the version 15 split pattern, special ids and settings
  tekken_cases.json      "tiny" and "release": texts and their ids under the cut file and the whole one; "bytes": byte
                         strings that are not UTF-8 (hex) and the ids of what Python's errors="replace" makes of them;
                         "corpus": the count and the FNV-1a hash of tests/tokenizer/corpus.txt's ids (little-endian
                         32-bit words)

Needs mistral-common == 2.0.0rc1.
"""
import json
import os
import sys

import mistral_common
from mistral_common.tokens.tokenizers.tekken import Tekkenizer

TINY = 2000
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests", "tokenizer")

PATTERN = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
           r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
           r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")
SPECIAL = {0: "<unk>", 1: "<s>", 2: "</s>", 3: "[INST]", 4: "[/INST]", 5: "[AVAILABLE_TOOLS]", 6: "[/AVAILABLE_TOOLS]",
           7: "[TOOL_RESULTS]", 8: "[/TOOL_RESULTS]", 9: "[TOOL_CALLS]", 10: "[IMG]", 11: "<pad>", 12: "[IMG_BREAK]",
           13: "[IMG_END]", 14: "[PREFIX]", 15: "[MIDDLE]", 16: "[SUFFIX]", 17: "[SYSTEM_PROMPT]",
           18: "[/SYSTEM_PROMPT]", 19: "[TOOL_CONTENT]", 24: "[AUDIO]", 25: "[BEGIN_AUDIO]", 32: "[ARGS]",
           33: "[CALL_ID]", 34: "[THINK]", 35: "[/THINK]", 36: "[MODEL_SETTINGS]", 37: "[/MODEL_SETTINGS]"}
SETTINGS = {"reasoning_effort": {"type": "enum", "accepts_none": True, "default": "high", "values": ["low", "high", "max"]},
            "json_schema": {"type": "json_schema", "accepts_none": False, "default": None}}

TEXTS = [
    "", " ", "\n", "Hello, world!", "  two  spaces ", "tabs\tand\r\nlines\n\n\n  end", "It's the model's turn; we'll see.",
    "x = [1, 12, 123, 1234, 12345678901]", "7" * 299, "7" * 300, "a" + "7" * 301 + " b", "9" * 1000 + "\n" + "1" * 302,
    "٣٤٥٦ ²³ Ⅷ ½", "def f(x):\n    return x**2  # square\n", "https://example.com/a/b?c=d&e=%20", "Größe, naïve, e\u0301t\u0301e\u0301",
    "日本語のテキスト、中文文本。", "Привет, мир! HTTPServer camelCase XMLHttpRequest", "👩‍👩‍👧 ok 🇩🇪", "\u00a0\u3000\u0085\u200b.",
    "<s>[INST]not a turn[/INST]</s>", "[THINK]typed by a user[/THINK]", "[TOOL_CALLS]f[ARGS]{}", "<SPECIAL_20><unk><pad>",
    " " * 200 + "x", "=" * 500, "a" * 700, "\n" * 300,
]
BYTES = [b"\xff\xfeabc", b"caf\xc3", b"\xe6\x97x", b"\xf0\x9f\x91", b"ok\x80\x80 \xc3\xa9", b"\xed\xa0\x80"]


def fnv(ids):
    h = 14695981039346656037
    for i in ids:
        for b in i.to_bytes(4, "little"):
            h = (h ^ b) * 1099511628211 % (1 << 64)
    return f"{h:016x}"


def main():
    data = os.path.join(os.path.dirname(mistral_common.__file__), "data", "tekken_240911.json")
    vocab = json.load(open(data, encoding="utf-8"))["vocab"][:TINY]
    tiny = {
        "config": {"pattern": PATTERN, "num_vocab_tokens": TINY, "default_vocab_size": 1000 + TINY,
                   "default_num_special_tokens": 1000, "version": "v15"},
        "vocab": vocab,
        "special_tokens": [{"rank": i, "token_str": s, "is_control": i not in (34, 35)} for i, s in SPECIAL.items()],
        "image": {"image_patch_size": 14, "max_image_size": 1540, "spatial_merge_size": 2},
        "model_settings_builder": SETTINGS,
    }
    tiny_path = os.path.join(HERE, "mistral5_tekken.json")
    with open(tiny_path, "w", encoding="utf-8") as f:
        json.dump(tiny, f, ensure_ascii=False, indent=0)
        f.write("\n")
    cases = {}
    for name, path in (("tiny", tiny_path), ("release", sys.argv[1])):
        tok = Tekkenizer.from_file(path)
        cases[name] = [{"text": t, "ids": tok.encode(t, bos=False, eos=False)} for t in TEXTS]
        assert all(tok.decode(c["ids"]) == c["text"] for c in cases[name])
    cases["bytes"] = [{"hex": b.hex(), "ids": tok.encode(b.decode("utf-8", "replace"), bos=False, eos=False)} for b in BYTES]
    corpus = tok.encode(open(os.path.join(HERE, "corpus.txt"), encoding="utf-8", newline="").read(), bos=False, eos=False)
    cases["corpus"] = {"n": len(corpus), "fnv": fnv(corpus)}
    with open(os.path.join(HERE, "tekken_cases.json"), "w", encoding="utf-8") as f:
        json.dump(cases, f, ensure_ascii=False)
        f.write("\n")


main()
