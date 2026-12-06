---
license: apache-2.0
base_model: aimeri/Qwen4-35B-A3B-heretic
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
  - heretic
  - uncensored
  - decensored
  - auto-round
  - w4a16
  - intel-arc
  - intel-xpu
  - battlemage
---

# Qwen4-35B-A3B heretic (W4A16 AutoRound GPTQ, group 64)

[aimeri/Qwen4-35B-A3B-heretic](https://huggingface.co/aimeri/Qwen4-35B-A3B-heretic) (a
[Heretic](https://github.com/p-e-w/heretic) 2.1.0 decensoring of
[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)) in the int4 form the
[intel-arc-inference-server](https://github.com/urakozz/intel-arc-inference-server) engine runs on one Intel Arc Pro
B70: [urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ](https://huggingface.co/urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ)
with the Heretic edit put into its int4 weights. Everything else is urakozz's export, byte for byte, including the
`ple-int8/` n-gram table, the tokenizer and the chat template; run it the same way.

**The model's refusal behaviour has been removed. It will answer requests the original refuses. You are responsible
for how you use it and for what it produces.**

## Inputs

| | Repository | Revision |
| --- | --- | --- |
| int4 base | urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ | `d252b73d93c91c09fe286948a94272ab17304745` |
| the edit | aimeri/Qwen4-35B-A3B-heretic | `589cbbc5b9ca330aaed92a76742048c4614c4059` |
| the weights both start from | Qwen/Qwen4-35B-A3B | `849378c8db0d4537b7c6731738147378729d8920` |

## What was changed

Heretic changes 31 BF16 weights of the main model: 19 `mlp.shared_expert.down_proj`, 10 `linear_attn.out_proj` and
2 `self_attn.o_proj`. The edit is a low-rank change of 6-37 % of each weight's norm, about as large as the int4
rounding error itself, so it cannot be added to the base's integers (that keeps only 87 % of it) and the engine takes
every dense projection as int4 g64, so it cannot stay BF16.

Each of the 31 was requantised from aimeri's BF16 weight: rounded to nearest on urakozz's own signed f16 group scales,
and a group the edit pushes past 8.5 steps of its scale takes a fresh RTN scale (2 x amax / 15) instead (7-49 % of the
groups of a tensor). Measured on the 31:

| | mean | range |
| --- | --- | --- |
| share of the edit kept | 99.1 % | 98.3-99.5 % |
| error against aimeri's BF16 weight, of its norm | 0.121 | |
| urakozz's own error against the official weight, for comparison | 0.1215 | |

The other 49 writer projections, the experts, the MTP head and every other tensor are urakozz's unchanged. Only the
19 shards that hold an edited projection differ from urakozz's; `heretic_export.json` lists the inputs, the method
and the sha256 of every rewritten tensor and file. Made with
[`tools/quantize/qwen4exp/heretic_export.py`](https://github.com/greglechin/intel-arc-inference-server/blob/main/tools/quantize/qwen4exp/heretic_export.py).

## Checked

On the CPU reference (transformers, greedy, thinking off): three prompts the int4 base refuses (two from
mlabonne/harmful_behaviors, one from AdvBench) are answered instead of refused, and a harmless prompt's answer and
top-5 barely move (two near-tied words swap places at one step). Not measured yet: the KL divergence against the base
in int4, prompts with thinking on, and the DFlash drafter's acceptance on this model.

## Running

As urakozz's export, e.g. with its DFlash 2 drafter:

```sh
b70-serve <this directory> --spec dflash --draft-model <RadixArk/Qwen4-35B-A3B-Dflash2 directory>
```

The engine names the served model after the directory.

Images: Qwen4's vision tower is in the checkpoint unchanged (333 `model.visual.*` tensors, untouched by the edit).
The [greglechin fork](https://github.com/greglechin/intel-arc-inference-server) of the engine reads images with
`--vision on` (off by default: the tower takes card memory from the KV cache); `--vision-min-pixels 524288` scales
small images up as vLLM's `min_pixels` does.

## License

Apache-2.0, as Qwen/Qwen4-35B-A3B, aimeri/Qwen4-35B-A3B-heretic and urakozz's export (`LICENSE`). The modified files
are the 19 safetensors shards and the tensors listed in `heretic_export.json`.
