#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""Prompts for Mistral 5 Nano's reference sets as ids, encoded by mistral-common.

    python -m tools.oracle.nemochonk_prompts SNAPSHOT OUT --long FILE.txt

Writes OUT/<name>.ids and <name>.txt (the ids decoded, control ids by name): code and cjk (tests/golden/prompts), 4k and 32k
(the first characters of FILE that fit, then a question on them: 4,096 and 32,768 ids), agentic (the recorded coding session
with tool calls, q4exp_agentic.json), and passkey-10 / -50 / -90 (32k of filler, the key at that share of it). Effort low: the
answer starts at once.

Needs mistral-common == 2.0.0rc1.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

PROMPTS = Path(__file__).resolve().parents[2] / "tests" / "golden" / "prompts"
FILLER = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
NEEDLE = "The pass key is 71432. Remember it. 71432 is the pass key. "


class Encoder:
    """mistral-common behind the call the set makers use of a transformers tokenizer."""

    def __init__(self, snapshot: str | Path):
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
        self.tok = MistralTokenizer.from_file(str(Path(snapshot) / "tekken.json"))

    def apply_chat_template(self, messages: list[dict], tools: list[dict] | None = None, reasoning_effort: str = "low",
                            **_) -> list[int]:
        from mistral_common.protocol.instruct.request import ChatCompletionRequest
        out = []
        for m in messages:
            m = {k: v for k, v in m.items() if v is not None}
            if m.get("tool_calls"):
                m["tool_calls"] = [{**c, "function": {**c["function"], "arguments": a if isinstance(a, str) else
                                                      json.dumps(a, ensure_ascii=False)}}
                                   for c in m["tool_calls"] for a in [c["function"]["arguments"]]]
            out.append(m)
        request = ChatCompletionRequest.from_openai(messages=out, reasoning_effort=reasoning_effort, tools=tools or [])
        return self.tok.encode_chat_completion(request).tokens

    def decode(self, ids: list[int]) -> str:
        from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
        return self.tok.instruct_tokenizer.tokenizer.decode(ids, special_token_policy=SpecialTokenPolicy.KEEP)


def fitted(encode, text: str, ids: int) -> list[int]:
    """`encode` of the longest start of `text` (cut at a space) that has at most `ids` ids."""
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(encode(text[:mid])) <= ids:
            lo = mid
        else:
            hi = mid - 1
    return encode(text[:max(text.rfind(" ", 0, lo + 1), 1)])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("snapshot", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--long", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    enc = Encoder(a.snapshot)

    def ask(text: str) -> list[int]:
        return enc.apply_chat_template([{"role": "user", "content": text}])
    code, cjk, long = (p.read_text() for p in (PROMPTS / "code.txt", PROMPTS / "cjk.txt", a.long))
    agentic = json.loads((PROMPTS / "q4exp_agentic.json").read_text())
    sets = {"code": ask(f"Explain this function, then write it in one line:\n\n```python\n{code}```"), "cjk": ask(cjk)}
    for name, n in (("4k", 4096), ("32k", 32768)):
        sets[name] = fitted(lambda t: ask(f"{t}\n\nSummarise this documentation in five sentences."), long, n)
    sets["agentic"] = enc.apply_chat_template(agentic["messages"], tools=agentic["tools"])
    for share in (10, 50, 90):
        n = (32768 - 100) // len(ask(FILLER * 100)) * 100   # sentences that fit, by their mean length
        at = n * share // 100
        sets[f"passkey-{share}"] = ask(FILLER * at + NEEDLE + FILLER * (n - at) + "\n\nWhat is the pass key?")
    for name, ids in sets.items():
        (a.out / f"{name}.ids").write_text(" ".join(map(str, ids)) + "\n")
        text = enc.decode(ids)
        (a.out / f"{name}.txt").write_text(text)
        print(f"{name}: {len(ids)} ids, ends {text[-60:]!r}")


if __name__ == "__main__":
    main()
