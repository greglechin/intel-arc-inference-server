# tools/interp: the residual-stream study

Qwen4-35B-A3B sometimes never leaves its thinking in a long agentic turn ("OK, final. Two calls. Writing now.
Actually, let me reconsider...", reworded until `max_tokens`). `tools/bench/loop_check.py --save` keeps every replayed
answer. These tools teacher-force those saved answers through b70's own prompt pass and record the hidden states along
them, so stuck runs and clean runs can be compared: is there a direction in the residual stream that predicts the
spiral, how early does it show, and does the model's next-token distribution ever favour closing its thinking.

b70 is not deterministic per seed, so a stuck run cannot be replayed by its seed. Its saved text can be prefilled
instead: the prompt pass computes, for every position of that text, the same layers over the same tokens that the
decode ran when it wrote them (teacher forcing; the prompt pass's sums run in other orders, so its states are decode's
to a cosine bar, not bit for bit).

## What is recorded

Qwen4 keeps **hyper-connections** in place of a single residual stream: every position carries `hc` = 4 streams of
`hidden` = 2,048 values (bf16 `H`, `[hc][hidden]`). The embedding starts all four. Each block (a layer's mixer and its
MoE) reads one input made from the streams - each stream normed, gated per value, the four averaged - and its output is
added back into every stream with that position's own inject weight per stream. So no single vector is "the" residual;
the four streams together are, and the tap keeps all four.

For each layer index `l` named in `layers`, the tap copies `H` right after the combine that opens layer `l`'s mixer:
the residual stream layer `l` reads before its norm (layer `l - 1`'s output folded in; at the PLE layer the n-gram
block's addition too). Index `40` (the model's layer count) is the last layer's output, what the final mixer reads.
It also copies the final mixer's output - the row `lm_head` reads (the final norm is part of that mixer) - for every
dumped position.

## The server: `b70-serve --resid-dump DIR`

Off by default; with it the server refuses to start on anything but the plain one-card prompt pass, one line each:
`--spec` other than `off`, the prefix cache on (it needs `--prefix-cache-gb 0`: a restored prefix would skip the tapped
positions), `--vision` on, `--parallel` pp / tp / replica, `--max-num-seqs` above 1. Off, the prompt pass appends
exactly the launches and copies it did before.

A `/v1/completions` request from a loopback address, not streamed, carrying

    "resid_dump": {"name": "stuck-seed26", "from": 81234, "stride": 4, "layers": [0, 4, 8, 40], "labels": {...}}

has the positions `from, from + stride, ...` below the prompt's end tapped (`layers` defaults to every 4th layer, the
last and its output; `stride` to 1) and writes, in `DIR`:

| file | contents |
|---|---|
| `<name>.resid.npy` | uint16 `[layers][n][hc][hidden]`: bfloat16 bit patterns (float32 = uint32 << 16) |
| `<name>.final.npy` | uint16 `[n][hidden]`: bfloat16, the final mixer's output |
| `<name>.json` | model, build (the kernel set's hash), layers, `from` / `stride` / `n`, shapes, dtype, the prompt's length, the dumped positions' token ids, `labels` as sent |

The reply carries `"resid_dump": {"files", "positions", "bytes"}`; the server prints the size before writing. The rows
sit in pinned host memory until written: a 12,000-position dump at the default layers is 2.4 GB.

Sizes at the defaults (12 layer indices x 4 streams x 2,048 bf16 + 2,048 for the final row = 200,704 bytes a
position): a run stuck at the 12,000-token cap at `--stride 4` is 3,000 positions, 0.60 GB; a clean run of ~3,000
reasoning tokens 0.15 GB; at `--stride 1` four times that.

## The tools

`resid_dump.py` (stdlib) renders the capture's chat prompt through `/tokenize` exactly as `/v1/chat/completions`
does (held to `usage.prompt_tokens` of one real chat call), appends `"\n"` (the newline after `<think>` the reasoning
parser drops) and a run's saved reasoning, and sends it to `/v1/completions` with the dump field over the reasoning's
positions (every `--stride`-th, the last one kept). By default every stuck run (`finish length`), every recovered run
(it finished, but with a repeated share of at least `--recovered` 0.15: a spiral that broke out) and the first 12 clean
runs by seed. Prints per run positions, bytes and seconds; keeps `index.json` in `--out` and skips runs already there.

`resid_probe.py` (numpy) per layer fits the difference-of-means direction between the stuck runs' spiral region (their
last `--tail` 3,000 reasoning tokens) and the clean runs' reasoning (recovered runs are scored, never fitted on), scores
it leave-one-run-out (and a ridge probe on
the top principal components the same way; 0.5 balanced accuracy is chance), plots each run's score along its reasoning
at the best layer with the direction fit without that run, and with `--model` reads `lm_head` from the checkpoint to
give `log p(</think>)` and `log p("\n\n")` along the runs, also at sentence and line ends. Since the spiral region
sits late in long reasonings and clean runs are short, it then checks position: the best layer's held-out scores per
reasoning-offset bin (`--bin` 1,000 tokens) for stuck, recovered and clean runs side by side, and per layer the
direction re-fit on stuck against clean rows in one common offset window, bin by bin, where offset alone scores 0.5
(`position.csv`, `matched.csv`). With `--model` it reads the best layer's direction through a logit lens (scaled by the
final mixer's norm weight, averaged over the four streams, through `lm_head`; an approximation of the real gated mix)
and lists the tokens it raises and lowers most (`lens.csv`). It needs numpy; on ai.lan run it in an image that has it:

    docker run --rm --entrypoint python3 -v $PWD/tools/interp:/t:ro -v /mnt/kvcache/resid-dumps:/d \
      -v <checkpoint dir>:/m:ro ghcr.io/greglechin/vllm-xpu:qwen4 /t/resid_probe.py --dir /d --model /m

Tests: `tools/interp/test_resid_dump.py` (a fake server), `tools/interp/test_resid_probe.py` (synthetic dumps with a
planted direction; exits 77 without numpy).
