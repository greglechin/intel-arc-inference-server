# Benchmarks

Measured speeds per model and setup: the figures the [README](../README.md#performance) quotes, and the detail behind
them. The test system is a PCIe 3.0 workstation with DDR4-2133 memory and two Intel Arc Pro B70 cards with peer-to-peer
between them; the Arc Pro B60 has [its own table](#arc-pro-b60).

**Prefill** is the model reading the prompt; **decode** is the model writing its answer. All figures are tokens per
second (t/s) unless a table says otherwise. `tp` splits every layer over two cards, `replica` runs one copy of the model
per card ([running on two cards](17-running-models.md#two-cards)).

- [Served decode, one request](#served-decode-one-request)
- [Served decode, several requests](#served-decode-several-requests)
- [The prompt pass](#the-prompt-pass)
- [Decode without a drafter](#decode-without-a-drafter)
- [d1-Omni-2B](#d1-omni-2b)
- [Arc Pro B60](#arc-pro-b60)
- [Reproducing these numbers](#reproducing-these-numbers)

## Served decode, one request

Measured through `b70-serve` with [BetterBench](https://github.com/GGZ14/BetterBench) 0.6.1 (corpus v1: 29 chat prompts
in 8 categories, up to 800 tokens each), its **standard** profile: sampled at temperature 0.7, top-p 0.95, top-k 20.
Thinking is off and the drafter is on (`--spec auto`). A category's figure is the median of its 20 measured requests
(100 for code, 20 in the DSpark and DSpine rows), decode only: the tokens after the first, over the time from the
first to the last. **Score** is BetterBench's weighted mix (code 0.3, reasoning 0.2, prose 0.15, JSON 0.15, file edits 0.1,
summaries 0.1).

### Muse Glimmer 1.5 30B

| Setup | Score | Code | File edits | JSON | Reasoning | Summaries | Prose | Chat | Math |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| One card | 172 | 198 | 240 | 250 | 94 | 218 | 69 | 98 | 225 |
| Two cards, `tp` | 265 | 309 | 364 | 368 | 142 | 369 | 103 | 162 | 341 |

### Qwen4-35B-A3B

| Setup | Score | Code | File edits | JSON | Reasoning | Summaries | Prose | Chat | Math |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| One card | 344 | 403 | 369 | 520 | 250 | 304 | 184 | 323 | 455 |
| Two cards, `tp` | 424 | 489 | 455 | 649 | 314 | 370 | 232 | 403 | 559 |
| Two cards, `tp`, W8A16 | 339 | 374 | 354 | 519 | 267 | 320 | 188 | 307 | 446 |

W8A16 is the high-precision export `urakozz/Qwen4-35B-A3B-W8A16-g64-AutoRound-GPTQ`: every quantised linear is int8,
the routed experts included. It is 61 GB and runs on two cards, with the same int4 drafter. Its distance to the bf16
original, over 46 agentic contexts in fp32:

| Export | KL divergence | Same top token |
|---|---:|---:|
| W4A16 | 0.083 | 93.7 % |
| W8A16 | 0.020 | 97.0 % |

### Qwen3.8-Flash-Next

| Setup | Score | Code | File edits | JSON | Reasoning | Summaries | Prose | Chat | Math |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Two cards, `tp` | 280 | 348 | 335 | 359 | 200 | 237 | 162 | 193 | 344 |

At the model's own sampling settings (temperature 1.0, top-p 0.95, top-k 20) with `--kv-cache int8`:

| Setup | Score | Code | File edits | JSON | Reasoning | Summaries | Prose | Chat | Math |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Two cards, `tp` | 236 | 262 | 284 | 337 | 179 | 209 | 143 | 186 | 304 |

### Inkling 2 Mini

| Setup | Score | Code | File edits | JSON | Reasoning | Summaries | Prose | Chat | Math |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| One card | 207 | 234 | 243 | 279 | 145 | 221 | 131 | 145 | 239 |
| Two cards, `tp` | 287 | 329 | 327 | 385 | 198 | 306 | 184 | 214 | 342 |
| One card, DSpark drafter | 141 | 152 | 201 | 183 | 94 | 153 | 93 | 106 | 140 |
| Two cards, `tp`, DSpark drafter | 187 | 207 | 252 | 253 | 127 | 192 | 115 | 129 | 210 |

The DSpark rows run `--spec mtp`, the drafter inside the model's own release; the others run DFlash 2.

### Qwen3.8-27B

| Setup | Score | Code | File edits | JSON | Reasoning | Summaries | Prose | Chat | Math |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| One card | 140 | 166 | 156 | 186 | 116 | 123 | 79 | 122 | 182 |
| One card, DSpine drafter | 142 | 168 | 212 | 230 | 87 | 102 | 58 | 123 | 170 |
| Two cards, `tp` | 209 | 253 | 243 | 287 | 153 | 174 | 116 | 147 | 272 |

The DSpine row runs `--spec dflash --draft-model urakozz/Qwen3.8-27B-DSpine-b16-W4A16-g64-AutoRound`, up to 15 drafts a
step; the others run DFlash 2.

## Served decode, several requests

BetterBench's concurrency sweep, greedy (temperature 0): 48 requests a level over the whole corpus, at most N at a time.
The figure is the total of all requests' tokens over the level's wall time. The server runs `--max-num-seqs 16` in the
rows with a 16-request cell and 8 in the others.

| Model | Setup | 1 request | 2 | 4 | 8 | 16 |
|---|---|---:|---:|---:|---:|---:|
| Muse Glimmer 1.5 30B | One card | 126 | - | - | 322 | - |
| Muse Glimmer 1.5 30B | Two cards, `tp` | 193 | - | - | 470 | 529 |
| Qwen4-35B-A3B | One card | 320 | 428 | 513 | 638 | - |
| Qwen4-35B-A3B | Two cards, `tp` | 395 | - | - | 797 | 876 |
| Qwen4-35B-A3B | Two cards, `replica` | 313 | 615 | 772 | 910 | - |
| Qwen4-35B-A3B W8A16 | Two cards, `tp` | 319 | 406 | 505 | 612 | - |
| Qwen3.8-Flash-Next | Two cards, `tp` | 226 | 297 | 344 | 395 | 435 |
| Qwen3.8-27B | One card | 135 | - | - | 353 | - |
| Qwen3.8-27B | Two cards, `tp` | 195 | - | - | 477 | 522 |
| Qwen3.8-27B | Two cards, `replica` | - | - | - | - | 623 |
| Inkling 2 Mini | One card | 176 | - | - | 240 | - |
| Inkling 2 Mini | Two cards, `tp` | 255 | - | - | 390 | 412 |
| Inkling 2 Mini | Two cards, `replica` | - | - | - | - | 446 |

What one request sees, as medians at each level:

| Model | Setup | Decode per request at 1 / 8 / 16 | First token at 1 / 8 / 16, ms |
|---|---|---:|---:|
| Muse Glimmer 1.5 30B | One card | 213 / 65 / - | 97 / 156 / - |
| Muse Glimmer 1.5 30B | Two cards, `tp` | 341 / 94 / 52 | 65 / 105 / 128 |
| Qwen4-35B-A3B, int8 KV cache | One card | 411 / 103 / - | 58 / 86 / - |
| Qwen4-35B-A3B | Two cards, `tp` | 489 / 133 / 76 | 47 / 66 / 88 |
| Qwen4-35B-A3B W8A16, int8 KV cache | Two cards, `tp` | 389 / 97 / - | 61 / 87 / - |
| Qwen3.8-Flash-Next | Two cards, `tp` | 289 / 58 / 34 | 126 / 170 / 220 |
| Qwen3.8-27B | One card | 172 / 58 / - | 133 / 190 / - |
| Qwen3.8-27B | Two cards, `tp` | 253 / 80 / 42 | 104 / 146 / 149 |
| Qwen3.8-27B | Two cards, `replica` | - / - / 62 | - / - / 197 |
| Inkling 2 Mini | One card | 232 / 33 / - | 190 / 226 / - |
| Inkling 2 Mini | Two cards, `tp` | 333 / 57 / 29 | 130 / 155 / 162 |
| Inkling 2 Mini | Two cards, `replica` | - / - / 35 | - / - / 237 |

## The prompt pass

The prompt pass alone (`b70-decode --bench`: no drafter, no prefix cache). **int8** is the opt-in
`--prefill-backend l0-int8` pass with `--kv-cache int8` (Muse Glimmer 1.5 keeps its own cache format and takes the first
flag alone); **bf16** is the default pass.

| Model | Setup | Pass | 4k prompt | 32k prompt |
|---|---|---|---:|---:|
| Muse Glimmer 1.5 30B | One card | bf16 | 2,109 | 1,881 |
| Muse Glimmer 1.5 30B | One card | int8 | 3,722 | 3,054 |
| Muse Glimmer 1.5 30B | Two cards, `tp` | bf16 | 3,989 | 3,666 |
| Muse Glimmer 1.5 30B | Two cards, `tp` | int8 | 6,876 | 5,734 |
| Qwen4-35B-A3B | One card | bf16 | 11,101 | 9,915 |
| Qwen4-35B-A3B | One card | int8 | 12,923 | 12,020 |
| Qwen4-35B-A3B | Two cards, `tp` | bf16 | 16,344 | 17,914 |
| Qwen4-35B-A3B | Two cards, `tp` | int8 | 18,554 | 20,677 |
| Qwen4-35B-A3B W8A16 | Two cards, `tp` | bf16 | 12,616 | 14,568 |
| Qwen4-35B-A3B W8A16 | Two cards, `tp` | int8 | 16,792 | 19,246 |
| Qwen3.8-Flash-Next | Two cards, `tp` | bf16 | 6,422 | 6,995 |
| Qwen3.8-Flash-Next | Two cards, `tp` | int8 | 7,696 | 8,876 |
| Inkling 2 Mini | One card | bf16 | 5,941 | 5,024 |
| Inkling 2 Mini | One card | int8 | 6,274 | 5,180 |
| Inkling 2 Mini | Two cards, `tp` | bf16 | 8,216 | 8,048 |
| Inkling 2 Mini | Two cards, `tp` | int8 | 11,023 | 10,109 |
| Qwen3.8-27B | One card | bf16 | 2,173 | 1,782 |
| Qwen3.8-27B | One card | int8 | 3,535 | 2,964 |
| Qwen3.8-27B | Two cards, `tp` | bf16 | 3,852 | 3,337 |
| Qwen3.8-27B | Two cards, `tp` | int8 | 6,508 | 5,322 |

The context is sized for the prompt: `--max-len 65536` for W8A16's bf16 row, `--max-len 33280` for the
others. A larger context can plan narrower prompt chunks and read a little slower: on two cards Qwen4-35B-A3B takes
8192-row chunks up to a 98k context and 4096-row chunks above it.

Longer prompts on Inkling 2 Mini:

| Setup | Pass | 16k prompt | 64k prompt |
|---|---|---:|---:|
| One card | bf16 | 4,808 | 3,838 |
| One card | int8 | 5,029 | 3,915 |
| Two cards, `tp` | int8 | 8,397 | 6,817 |

A 1,039,547-token prompt on Qwen4-35B-A3B (two cards `tp`, `--kv-cache int8`) reads at 5,980 t/s, and the answer after
it decodes at 113 t/s without a drafter.

A short prompt on Qwen4-35B-A3B passes in 38.6 ms at 103 tokens on one card and 33.4 ms on two; on Qwen3.8-Flash-Next in
69.7 ms on two.

## Decode without a drafter

The next tokens after a prompt of the given length, `b70-decode --bench`, one request:

| Model | Setup | KV cache | 4k | 32k | 128k | 512k |
|---|---|---|---:|---:|---:|---:|
| Qwen4-35B-A3B | One card | bf16 | 144 | - | 132 | - |
| Qwen4-35B-A3B | One card | int8 | 149 | - | - | 125 |
| Qwen4-35B-A3B | Two cards, `tp` | bf16 | 191 | 181 | - | - |
| Qwen4-35B-A3B W8A16 | Two cards, `tp` | bf16 | 152 | 146 | - | - |
| Inkling 2 Mini | Two cards, `tp` | bf16 | 116 | - | - | - |

## d1-Omni-2B

d1-Omni-2B generates nothing: a request is one prompt pass, and its answers are read at the question rows. The table is
the pass in milliseconds on one card, one question, the median of five passes:

| Pass | 200 tokens | 1k tokens | 4k tokens | 16k tokens |
|---|---:|---:|---:|---:|
| W8A8 (`--prefill-backend l0-int8`) | 7.1 | 17.9 | 89 | 577 |
| bf16 | 16.0 | 67.3 | 137 | 928 |

- With `head_ids` (scores for the options' tokens only), 200 tokens with 16 questions take 6.2 ms on the W8A8 pass.
- Requests that wait for the card share the next pass, up to 8 sequences. Each sequence's answers are bitwise those of a
  pass over it alone, on both passes.
- Agreement with an fp32 run of the model on 60 recorded requests (288 questions): 283 decisions are the same on the
  W8A8 pass, 285 on bf16.

## Arc Pro B60

One Arc Pro B60 in a host with 64 GB of RAM: Qwen4-35B-A3B with DFlash 2, a 131,072-token context, the int8 KV cache,
`--n-gram-location ram`, thinking off. The prompt pass is `--prefill-backend l0-int8` unless a row says `l0`.

| What | Result |
|---|---|
| Decode, prose | 126-160 t/s |
| Decode, code | 266-280 t/s |
| Decode at a 64k context | 112-175 t/s |
| Decode without a drafter | 116 t/s |
| Prompt, 4k (`b70-decode`) | 6,300 t/s, 0.65 s |
| Prompt, 16k | 5,500 t/s, 2.9 s |
| Prompt, 64k | 5,200 t/s, 12.3 s |
| Prompt, 110k, `l0` | 4,500 t/s, 24 s |
| Time to first token, short prompt | 0.07-0.12 s |
| VRAM in use | 21.05 of 23.91 GiB, every expert resident |

## Reproducing these numbers

Start the server for the row, wait until `GET /health` answers 200, then run the client with nothing else on the cards.

**Served decode** uses BetterBench (`pip install -e .` from its checkout, Python 3.10 or newer). BetterBench sends no
`chat_template_kwargs`, so a short wrapper turns thinking off on every request:

```sh
cat > bb_nothink.py <<'PY'
import sys
import betterbench.client as client
from betterbench.cli import main
_build = client._build_payload
def _payload(*args, **kwargs):
    p = _build(*args, **kwargs)
    p.setdefault("chat_template_kwargs", {"enable_thinking": False})
    return p
client._build_payload = _payload
sys.exit(main())
PY
M=$(curl -s localhost:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
# one request, the standard profile
python3 bb_nothink.py run --endpoint http://localhost:8000/v1 --model "$M" --decode --out std.json
# several requests, greedy: the levels go up to the server's --max-num-seqs
echo '{"concurrency_levels": [1, 2, 4, 8]}' > levels.json
python3 bb_nothink.py run --endpoint http://localhost:8000/v1 --model "$M" --concurrency --greedy --config levels.json --out all.json
```

The one-request figures are the combined decode and the categories of `std.json`; the several-request figures are the
aggregate t/s per level of `all.json`. Run the sweep once as a warm-up before the measured run, so that the first level
does not start on idle clocks.

**The prompt pass** takes one load for both lengths:

```sh
b70-decode <repo> --parallel 1 --bench --prefill-length 4096,32768 --tg 64 --max-len 33280
b70-decode <repo> --parallel 1 --bench --prefill-length 4096,32768 --tg 64 --max-len 33280 --prefill-backend l0-int8 --kv-cache int8
```

The Qwen4-35B-A3B rows add `--n-gram-location ram`

`b70-decode --bench --prefill-length` runs one untimed prompt pass of the first length and its `--tg` tokens before the
timed ones. d1-Omni-2B takes `--prefill-length 200,1024,4096,16384`

The arguments per setup (`b70-serve` as in the README's [Run](../README.md#run) section):

| Setup | `b70-serve` and `b70-decode` arguments |
|---|---|
| Muse Glimmer 1.5, one card | `meta-models/Muse-Glimmer-1.5-30B-INT4 --parallel 1` |
| Muse Glimmer 1.5, two cards | the same with `--parallel tp` |
| Qwen4-35B-A3B, one card | `urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ --parallel 1 --n-gram-location ram` |
| Qwen4-35B-A3B, two cards | `urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ --parallel tp` or `--parallel replica` |
| Qwen4-35B-A3B W8A16 | `urakozz/Qwen4-35B-A3B-W8A16-g64-AutoRound-GPTQ --parallel tp` |
| Qwen3.8-Flash-Next | `urakozz/Qwen3.8-Flash-Next-int3-experts-g64-GPTQ --parallel tp --weights-cache <DIR>` |
| Inkling 2 Mini, one card | `thinkingmachines/Inkling-2-Mini --parallel 1` |
| Inkling 2 Mini, two cards | the same with `--parallel tp` or `--parallel replica` |
| Qwen3.8-27B, one card | `urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ --parallel 1` |
| Qwen3.8-27B, two cards | the same with `--parallel tp` or `--parallel replica` |

Several requests add `--max-num-seqs 8` or `--max-num-seqs 16`. Everything else stays at its default: `--spec auto`
takes the DFlash 2 drafter when it is downloaded, and the server's `spec:` startup line names the drafter in use. On the
test system the default holds the n-gram table in host memory for Qwen4-35B-A3B on two cards and for Qwen3.8-Flash-Next
with up to 8 requests; with 16 it stays on the drive.
