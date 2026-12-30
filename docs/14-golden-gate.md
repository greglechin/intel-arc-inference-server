# Correctness checks

This page describes how the engine's output is verified: the reference it is compared with, what must match, how a
difference in rounding is judged, and how to run the checks. The guarantees for users are in
[19-reproducibility.md](19-reproducibility.md).

## Levels

| Level | Compared with | Must hold |
|---|---|---|
| Kernel | a host implementation of the same math | the kernel test's bound, or equal bytes |
| Model | the original model in Hugging Face `transformers` on the CPU | the same greedy tokens |
| Run modes | the engine's plain decoding, or a float32 reference where another kernel runs | equal bytes, or the float32 judge below |
| Repeatability | the same run again | equal bytes |
| Server | `b70-decode` on the same prompt | the same ids |

## The golden gate

The golden gate runs the whole engine on a real checkpoint and compares its greedy output with the reference model's: the
loader, every kernel, the recorded command list and the decode loop. The reference is `transformers` with the pure-PyTorch
implementation of each layer, on the same checkpoint. `tools/oracle/` produces the reference files
([its README](../tools/oracle/README.md)).

Qwen3.8-27B, Muse Glimmer 1.5 and Inkling 2 Mini share one test, `family_judge_test`: it reads each prompt with the prompt
pass, feeds the reference's tokens one at a time and holds every row of scores against the reference's row of the same
context. It runs on one card (`_1_`) and on two (`_2_`). For Qwen3.8-27B the prompts are English prose, Python source,
Chinese text with emoji and a prompt of 2,820 tokens (`tests/golden/prompts/{prose,code,cjk,long}.ids`).

| Test | Covers |
|---|---|
| `family_judge_<model>_<cards>_l0_test` | the bf16 prompt pass and the decode behind it |
| `family_judge_<model>_<cards>_int8_test` | the int8 prompt pass |
| `family_judge_qwen38_<cards>_kv8_test` | the bf16 prompt pass over the int8 KV cache |
| `family_answer_qwen4_<cards>_<pass>_test` | a text decode wrote against the same text read by the prompt pass, both against fp32 |
| `qwen4exp_golden_test` | Qwen4-35B-A3B and Qwen3.8-Flash-Next, with the experts the router selects |
| `inkling2_golden_test` | Inkling 2 Mini |

### Tied rows

`qwen4exp_golden_test` and `inkling2_golden_test` compare tokens. The reference's scores have bf16 precision, so two tokens can share the highest score exactly. Such a row is undetermined:
the engine's token must be one of the tied tokens. Every other row must match exactly. The test computes the ties from the
reference's scores and prints them.

After a difference the test continues with the reference's token, so each later row is judged in the reference's context.

### Diagnostics

The test also prints the cosine similarity of every layer's hidden state, the recurrent state and the scores against the
reference, and marks values below 0.999 with `**LOW**`. These help to find the layer of a fault. They do not decide the
result: only token equality does.

## Repeatability

`replay_determinism_test` replays the recorded decode step from the same state several times and compares token ids, every
layer's hidden state and every buffer byte for byte. `family_copy_test` reads each prompt twice, the second time in two
calls, and holds the texts equal.

## Speculative decoding

Every verified row must have the bits of the plain step at the same position, so that greedy output does not depend on the
drafter. The `verify_rows_bitwise_*` tests compare the rows of every list width with the plain step, per model, drafter and
number of requests, on one card and under `tp`.

A drafter that proposes nonsense leaves the output correct and only makes it slower. `family_drafts_test`
therefore compares the drafts the cards make over a text with those of the drafter's reference run, and fails when fewer are
kept.

## The float32 judge

Two correct bf16 implementations of a sum can differ in the last bit, and greedy decoding then picks another token where
two candidates are almost equal. Where a mode runs another kernel than plain decoding does, both are compared with a
float32 run of the original model on exactly the same context (`tests/golden/forced_judge.h`). The mode passes when one of these holds:

- its output is identical to plain decoding;
- it disagrees with the float32 model on no more rows than plain decoding does;
- each token it picks differently lies at most 10 bf16 ulps below the float32 model's best token (an ulp is the smallest
  step between two bf16 values of that size).

The cosine distance of its score rows to float32 may be at most twice that of plain decoding.

A context without a float32 reference is reported as awaiting one, and the test is skipped. To judge it, write the contexts
out with `B70_DUMP_FORCED`, run `tools/oracle/qwen_forced.py` on them, and pass the result with `B70_FORCED_JUDGE`
([environment-variables.md](environment-variables.md)).

## Approximations

- The delta-net layers' prompt pass carries each fp32 value as two bf16 parts so that the matrix engine can multiply them.
  It is checked by tokens and state similarity.
- `--prefill-backend l0-int8` is an opt-in approximation ([16-int8-prefill.md](16-int8-prefill.md#accuracy)).
- `--kv-cache int8` stores the context in int8 and is checked by the same gates as the bf16 cache.

## Running the checks

```sh
ctest --test-dir build --output-on-failure -LE checkpoint     # everything that needs no model files
ctest --test-dir build --output-on-failure -R family_judge_qwen38
```

A test whose model or reference files are missing exits with 77, which `ctest` reports as skipped. A skipped test is not a
pass. Reference files belong to one checkpoint; `tools/oracle/golden.sh` makes them, about 1 GB per set.
