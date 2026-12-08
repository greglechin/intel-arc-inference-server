#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""The `taps` stage's input for Qwen3.8-Flash-Next's DFlash 2 drafter: the training recordings' requests rendered by
Flash-Next's own chat template.

    flash_next_sources.py --target <our Flash-Next export> --ids-dir DIR --out SOURCES.json [--done TAPS_DIR] RECORDING_DIR...

The recordings' `prompt_ids` are Qwen3.8-27B tokens, and Flash-Next's tokenizer and chat template are not
Qwen3.8-27B's, so each request is rendered again exactly as inkling_sources.py renders it for Inkling (its messages
and tools through the target's template, add_generation_prompt, the request's reasoning_effort when it sets one),
one ids file a request. The taps stage runs one `b70-decode --parallel pp --dump-taps` over all of them: a greedy
continuation each, the drafter tuned on the text the engine itself writes. The same held-out rule
(`opencode-session-2` refused; A4 / golden never pass through here) and `--done`.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inkling_sources import main  # noqa: E402

if __name__ == "__main__":
    main()
