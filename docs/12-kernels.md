# Kernels

This page is the reference for the engine's GPU kernels: what each family computes, where it runs, the formats it reads
and writes, and the guarantees it gives. It is for readers who integrate, port or audit the kernels. Current speeds are in
the [README](../README.md#performance).

The kernels are OpenCL C in `src/kernels/`, compiled ahead of time with `ocloc` for one card type. The host code that
launches them is in `src/mqb/` and the models' folders under `src/model/`. [04-architecture.md](04-architecture.md) describes how the launches form a decode step
and a prompt pass.

**Contents**

- [Terms](#terms)
- [Overview](#overview) and [where the sources are](#sources)
- [Common contracts](#common-contracts), including [the rounding discipline](#rounding-discipline)
- [Decode linears](#decode-linears)
- [Kernels between the linears](#kernels-between-the-linears)
- [Token input and output](#token-input-and-output)
- [`delta_step`](#delta_step), the delta-net layer
- [Decode attention](#decode-attention), including M-RoPE and the int8 KV cache
- [Prefill kernels](#prefill-kernels), including [the MoE prompt pass](#the-moe-prompt-pass)
- [Vision tower kernels](#vision-tower-kernels), [Inkling's vision tower](#inklings-vision-tower) and
  [Mistral 5's vision tower](#mistral-5s-vision-tower)
- [Kernels of the other models](#kernels-of-the-other-models), including
  [d1-Omni-2B's audio encoder](#d1-omni-2bs-audio-encoder)

## Terms

- *Xe-core*: one of the card's 32 compute blocks.
- *Sub-group*: 16 lanes that execute together (SIMD16).
- *Work-group*: a set of sub-groups scheduled together on one Xe-core.
- *SLM*: shared local memory, the scratch memory of one work-group.
- *GRF*: the general register file; a kernel is compiled for 128 or 256 registers a thread.
- *DPAS*: the matrix-engine instruction (dot product accumulate systolic).
- *GEMV / GEMM*: matrix times vector, matrix times matrix.
- *Split-K*: a dot product's long axis cut into slices that different threads sum; the partial sums are added afterwards.
- *GQA*: grouped-query attention, several query heads sharing one key/value head.
- *GDN*: gated delta-net, a linear-attention layer whose memory is a recurrent state of fixed size.
- *RNE*: round to nearest, ties to even; `rne_bf16(x)` below.
- *ulp*: unit in the last place, the distance between adjacent representable numbers.

## Overview

| part | kernels | what they do |
|---|---|---|
| decode linears | `linear_rows`, `linear_rows_wide`, `linear_rows_int8`, `linear_step_int4`, `linear_step_int8`, `linear_step_bf16` | int4, int8 and bf16 weights times 1 to 64 rows |
| between the linears | `prep_*` | residual add, RMSNorm, activation, gated head |
| token input and output | `embedding_step`, `argmax_*`, `drafter_candidate_*` | the token's embedding; the greedy token; the best candidates of a sampled row |
| delta-net | `delta_step*`, `delta_ring_commit` | the recurrent layer of a decode step |
| decode attention | `attention_step_prep`, `attention_rows`, `attention_step_walk`, `attention_step_walk_reduce` and their int8-KV forms | attention over the KV cache |
| prompt pass | `pf_*` | the same layers over a chunk of up to 4,096 rows |
| MoE | `experts/`, `sparse_attention/`, `residual/hyper.cl` | routing, experts, block-sparse attention, hyper-connections |
| drafters | `drafter/` | DFlash 2, DSpine and the MTP heads |
| vision and audio | `media/` | the image towers and the audio encoder |
| two cards | `cards/step.cl`, `cards/prompt_fold.cl` | the card-to-card sums of tensor parallel |

A binary's name carries the shape it is built for: `_M<rows>`, `_K<inputs>`, `_N<outputs>`, `_S<split-K slices>`,
`_L<weight layout>`, `_D<hidden width>`, `_Q<q>KV<kv>` for attention heads, `_GK<k>V<v>` for delta-net heads, `_KV8` for the
int8 KV cache, `_MR` for M-RoPE and `_ROWS` for a step over several requests.

### Sources

The sources are sorted by what they compute, in folders under `src/kernels/`. A page or a comment names a source by its
folder and file, e.g. `attention/step.cl`.

| folder | what its kernels compute |
|---|---|
| `attention/` | attention over the KV cache, and the int8 cache's writers and readers |
| `sparse_attention/` | block-sparse attention: the choice of blocks (`select.cl`) and the attention over them; the choice of single positions and the attention over those (`tokens.cl`) |
| `delta/` | the delta-net layer |
| `linear/` | the linears, one file a weight format; the conversion of int4 and bf16 weights (`unpack_*`); the int8 pass's rotation (`rotate*.h`) |
| `experts/` | routing and the routed experts, one file a weight format |
| `residual/` | what lies between the linears: residual sums, norms, activations, short convolutions, hyper-connections |
| `embedding/` | the tokens' embeddings and the n-gram embeddings |
| `head/` | the greedy token and the candidates of a sampled row |
| `drafter/` | the block drafters, the MTP head's fusion and the draft tree |
| `cards/` | the sums between two cards |
| `media/` | the image towers and the sound encoder |
| `support/` | measurement and start-up helpers |

A kernel's name begins with its folder. Then `step` is a decode step, `rows` a list of several rows and `prompt` the prompt
pass, and what follows says what is special: `attention_step_window` reads a window of the cache, `experts_prompt_int4`
reads int4 experts. A binary's name is its kernel's and the shape it is built for.

Each folder also holds its build list (`CMakeLists.txt`) and the host's table of its binaries' names and launch shapes
(`kernels.h`, namespace `kernels::<folder>`). The top of `src/kernels/` holds what several folders use:

| file | what it holds |
|---|---|
| `CMakeLists.txt` | the shared builders and settings; it includes the folders' lists |
| `kernels.h` | where the binaries are, and the words of the control block |
| `shapes.h` | the models' widths the binaries are built at |
| `lists.h` | the binaries a pass or a list of the models with hyper-connections binds |
| `bf16.h`, `runs_table.h` | code the kernel sources share |

## Common contracts

- **Replay.** The decode kernels run from command lists that are recorded once and replayed for every token. A kernel has no
  atomics on floating-point data and no data-dependent reduction order, so a replayed list gives the same bits.
- **Row independence.** An output row depends only on its own input row. Every kernel role computes the same bits at every
  row count, whichever binary runs, so a row checked by speculative decoding, or computed beside other requests' rows, has
  the bits of the plain step at the same position. [19-reproducibility.md](19-reproducibility.md) states the guarantees
  and their conditions.
- **No clamping.** An index out of range is reported, not corrected: `embedding_step` writes nothing and sets
  `Control::debug_flag` to `0xDEAD0001`.
- **Alignment.** 2D block reads need a 64-byte aligned base, a width of at least 64 bytes and a pitch that is a multiple of
  16 bytes. The host checks these before a launch.

### Rounding discipline

The reference is PyTorch, which rounds after every operation: a linear's output is bf16, and an elementwise operation
widens to fp32 and rounds its result to bf16. The kernels round at the same points:

- a linear's split-K partials are summed in fp32 and rounded to bf16 once;
- the residual add is `rne_bf16(f32(resid) + f32(branch))`;
- a norm widens its bf16 input to fp32, multiplies by the fp32 weight `1 + w` and rounds to bf16 once;
- sums inside an operation stay in fp32, and their order is fixed by a pairwise tree that the kernel and its host
  reference state identically.

Three rules keep the results reproducible on the host, so that a test can require bit-exact equality:

1. `1.0f / sqrt(x)`, never `rsqrt(x)`, whose accuracy is implementation-defined.
2. A multiply-add is an explicit `fma` or two rounded operations, never left to the compiler's contraction.
3. Every kernel is built with `-cl-fp32-correctly-rounded-divide-sqrt`, the default in `cmake/ocloc.cmake`: OpenCL
   otherwise allows 2.5 ulp on both operations. `-cl-denorms-are-zero` is not allowed.

## Decode linears

All decode linears compute `out[m][n] = Σ_k x[m][k] · w[k][n]` for M rows of bf16 activations. They write fp32 partials
`[S][M][N]`, one per split-K slice, which the next `prep` kernel sums.

| kernel | weights | rows | used for |
|---|---|---|---|
| `linear_rows` | int4, groups of 64 | 1 to 16 | the int4 linears of every decode and verify step |
| `linear_rows_wide` | int4, groups of 64 | 32, 64 | the wide verify steps of prompt lookup |
| `linear_rows_int8` | int8, one scale per output | 1 to 64 | the int8 `lm_head` and the drafter's int8 linears |
| `linear_step_int4` | int4, groups of 64 | 1 | int4 shapes without a one-row `linear_rows` build |
| `linear_step_int8` | int8, one scale per output | 1 to 16 | an int8 `lm_head` at one row and in the MTP draft steps of the Qwen4 family, the tap projections of Inkling 2 Mini at every row count |
| `linear_step_bf16` | bf16 | 1 to 8 | delta-net gates, MoE routers, MTP linears, a bf16 `lm_head` |

`kernels::linear::int4_linear_variant` and `int8_linear_variant` (`src/kernels/linear/kernels.h`) pick the kernel for a shape and a row count.

### `linear_rows` and `linear_rows_int8`

`linear_rows` reads each int4 weight tile once, converts it in registers and multiplies it with all M rows on the matrix
engine. The int4 value is `(q − 8) · scale`, with one fp16 scale per 64 inputs and output column. Each group of 64 inputs
is four DPAS from a zero accumulator, and `acc += group · scale` in fp32. The split-K width and the work-group shape are
set per weight shape in `kernels::linear::kSmallMTuning` and do not depend on M, so row m has the same bits at every M
(`tests/kernels/gemm_sm_test.cc`). The build with `_nx20` in its name applies the RMSNorm to its input in the same launch, with
`residual_step_norm`'s arithmetic (`tests/kernels/gemm_sm_norm_test.cc`).

`linear_rows_wide` gives the same rows at 32 and 64. A work-group holds the row chunks that share a weight tile, so the
weights are read from memory once.

`linear_rows_int8` reads int8 weights in 256-byte tiles of 16 inputs by 16 outputs and applies the output's fp32 scale once to
the sum.

### `linear_step_int4`

`linear_step_int4` reads the same bytes and writes the same output layout as `linear_rows`, one lane per output column. It supports two
weight layouts of the same 4.25 bits per weight:

- layout 0, the checkpoint's own: `qweight[K/8][N]` u32 and `scales[K/64][N]` fp16, mapped without a repack;
- layout 1, tiled: 544-byte blocks of 16 columns by 64 inputs with their 16 scales, repacked at load.

Which layout a tensor takes is part of the model description (`src/model/qwen38/desc.cc`).

### `linear_step_int8`

The int8 `lm_head`. The loader quantises a bf16 head to int8 at load, with one fp32 scale per output column
(`src/mqb/loader/forms/int8_rows.h`).

### `linear_step_bf16`

bf16 weights in tiles of 16 outputs by 8 inputs, stored as `[n_tile][k_octet][8 k][16 n]`. `kernels::linear::gemv_bf16_tiling(N)`
sets the number of columns a work-group owns and the number of sub-groups that split a tile's inputs. The slices are
merged through SLM with a fixed pairwise tree.

## Kernels between the linears

`src/kernels/residual/step.cl` holds everything between two linears of a decode step.

### `residual_step_fold` and `residual_step_norm`

The residual add and RMSNorm, in two launches:

```
residual_step_fold      mixer_b     = rne_bf16(Σ_s partials[s][m][k])
                   resid[m][k] = rne_bf16(f32(resid[m][k]) + f32(mixer_b))
                   sumsq[g][m] = Σ_{k in chunk g} f32(resid[m][k])²

residual_step_norm   rstd        = 1 / sqrt(Σ_g sumsq[g][m] / K + 1e-6)
                   x[m][k]     = rne_bf16(f32(resid[m][k]) · rstd · norm_w[k])
```

The number of chunks `g` is `mqb::blocks::DecodeBuffers::kNormGroups` and is part of both binary names.

### `residual_step_silu_mul`

The MLP activation: `x = rne_bf16(f32(rne_bf16(silu(gate))) · f32(up))`, with `silu(x) = x / (1 + exp(-x))`. The gate and up
columns are interleaved in blocks of 16 ([13-loader.md](13-loader.md)).

### `residual_step_gated_head`

The output head of the delta-net layer: RMSNorm of each head's output, the norm weight, then the product with
`silu(z)`. The norm weight is used as stored, without the `1 +` of the other norms.

`tests/kernels/prep_test.cc` compares these kernels with a host reference: the residual and norm kernels bit for bit, the
two activations within 2 bf16 ulp, because OpenCL allows `exp` 3 ulp.

## Token input and output

### `embedding_step`

Copies the embedding row of `Control::cur_token[m]` into the residual stream, bf16, without arithmetic. The id is read from
the control block in memory when the kernel runs, which is what lets one recorded list serve every token.

### `argmax`

`head_argmax_stage1` reduces each block of 1,024 logits to its best (value, index) pair. `head_argmax_stage2` folds the pairs, writes
`out_token`, sets `cur_token` and advances `pos` in the control block. The larger value wins and an exact tie goes to the
lower id, as in `torch.argmax`. Padding rows of the vocabulary are masked, so an id the tokenizer cannot decode is never
produced. Under tensor parallel, `cards_step_argmax_stage1` and `cards_step_argmax_stage2` reduce each card's half, and the host compares
the two results with the same rule.

### Candidates for sampling

`drafter_candidate_stage1` and `drafter_candidate_values` (`drafter/candidate.cl`) return the best 64 or 128 ids and logits of a
sampled row, best first. The host filters and draws from them ([04-architecture.md](04-architecture.md#sampling)).

## `delta_step`

One kernel computes the delta-net mixer between its two linears: the depthwise convolution over the last four inputs and
its SiLU, the l2 norm of q and k, the decay and gate, and the update of the recurrent state. Per head h:

```
g      = -exp(A_log[h]) · softplus(a + dt_bias[h])
beta   = sigmoid(b)
S      = S · exp(g)
S[k,v] = S[k,v] + kf[k] · (v[v] − Σ_k S[k,v] · kf[k]) · beta
o[v]   = Σ_k qf[k] · S[k,v]
```

- The state is fp32, one 128 x 128 matrix per head, updated in place. The convolution history is a ring of bf16 rows. Both
  have the layout the prompt pass writes, so decode continues from a chunk without a conversion.
- The two contractions use a fixed tree of 16 bands. `tests/kernels/gdn_ref.h` states the same order, and
  `gdn_step_test` holds the state to a relative error of 1e-5, the output to 1e-3 and the ring bit for bit.
- `delta_step_defer_M<M>` is the form for speculative decoding. It writes each row's recurrence inputs to a pending buffer
  instead of the state. Accepting j drafts sets a count, and the next launch replays those rows into the state first, so a
  sequence holds one state however many rows it verifies. The 32- and 64-row steps chain four links of this kernel, and
  `delta_ring_commit` copies the accepted rows into the convolution ring.
- `_ROWS` builds run the rows of several requests, `TREE` builds the rows of a draft tree.

## Decode attention

A full-attention layer runs three kernels:

```
attention_step_prep           RMSNorm of q and k, RoPE over the first 64 of 256 dims, the output gate;
                    writes K and V into the cache at the row's position
attention_rows    softmax(q Kᵀ / 16) V over the row's keys, one partial result per block of keys
attention_step_walk_reduce      merges the blocks in ascending order, then
                    out = rne_bf16(f32(rne_bf16(acc / sum)) · sigmoid(gate))
```

- **Shapes.** Qwen3.8-27B has 24 query heads on 4 key/value heads of 256 dims, and 12 on 2 per card under tensor parallel.
  The bf16 cache is `[pos][kv heads][256]` for K and for V.
- **Causality.** Row m attends to the positions up to and including its own. A position past that bound never enters the
  arithmetic.
- **Softmax.** The online softmax runs in fp32 over blocks of keys in ascending order. A row's blocks depend only on its
  own key count, so its result does not depend on the other rows of the step.
- **Matrix engine.** `attention_rows` multiplies on DPAS. The queries and the softmax weights are carried as two bf16
  limbs each, about 16 significant bits. `model/qwen38/verify_attn.h` states which form each list binds. `attention_step_walk` is the
  fp32 vector form with the same partials.
- **RoPE.** The rotation is computed in fp32 from tables the loader computes in double precision, and K is rounded to bf16
  once, when it is stored.

`tests/kernels/attn_test.cc` and `attn_v2_test.cc` hold the norm, the RoPE and the cache bit-exact to the host reference and
the output to 2 bf16 ulp. `tests/kernels/attn_verify_dpas_test.cc` and the `verify_rows_bitwise_*` tests cover the matrix
form and its row independence.

### M-RoPE: the `_MR` twins

With `--vision`, an image token of Qwen3.8-27B, Qwen3.8-Flash-Next and Qwen4-35B-A3B has three rotary positions: time,
height and width ([03-models.md](03-models.md)). The kernels that apply RoPE are built a second time with `-DMROPE`, and the
name carries `_MR`. `src/kernels/attention/mrope.h` holds the rule that assigns each frequency to one of the three positions.

- The decode and verify forms rotate row p at `p + Control::rope_shift` on all three axes; the shift is set when a request
  carries images.
- The `_ROWS` forms take the shift from the request's own row (`mqb::blocks::BatchRow::shift`).
- The prompt-pass forms read a `u32 [rows][3]` table of positions that the host writes beside the chunk's ids.

When the three positions of a token are equal, the output is bit-identical to the plain build. A server started without
`--vision` binds the plain builds and refuses images.

### The int8 KV cache

`--kv-cache int8` stores K and V as int8 with one fp16 scale each per row and head, after an orthogonal rotation that
spreads the values evenly. It takes about half the memory of the bf16 cache. `src/kernels/attention/cache_int8.cl` holds the writers
(`attention_step_prep_kv8`), the readers (`attention_step_walk_kv8`, `attention_step_walk_reduce_kv8`, `attention_prompt_kv8`), and `attention_cache_widen`, which
widens a layer's cache exactly to bf16 for long prompt chunks. `attention_rows_kv8` is the matrix-engine form. The
output is rotated back before the gate.

## Prefill kernels

The prompt pass runs the same layers over a chunk of up to 4,096 rows. Its sources are the `prompt*.cl` files. The row
count is a run-time argument, so one set of binaries serves every chunk width. All launches of a chunk are on one
command list in order, a barrier between two launches, without host waits. The walk is in `src/mqb/prefill/` and a model's folder, and
`B70_PREFILL_PROFILE=1` prints the time of each phase.

| kernels | what they compute |
|---|---|
| `embedding_prompt`, `residual_prompt_fold`, `residual_prompt_norm`, `residual_prompt_fold_norm`, `residual_prompt_silu_mul`, `delta_prompt_head`, `linear_prompt_rows_bf16` | the decode kernels' arithmetic over a chunk's rows |
| `linear_unpack_int4_1024` + `linear_prompt_bf16` | an int4 linear: 1,024 columns at a time converted to bf16, then multiplied on the matrix engine |
| `linear_prompt_bf16_short`, `linear_prompt_int4` | the same linear for short chunks; `linear_prompt_int4` converts the int4 weights in registers |
| `linear_prompt_int8_quant`, `linear_prompt_int8_requant`, `linear_prompt_int8_colmax`, `linear_prompt_int8` | the int8 linears of `--prefill-backend l0-int8` ([16-int8-prefill.md](16-int8-prefill.md)) |
| `attention_prompt_prep*` | `attention_step_prep` over a chunk |
| `attention_prompt*`, `attention_prompt_merge` | the attention of a chunk over all earlier keys |
| `attention_prompt_gate` | the output gate |
| `delta_prompt_*` | the delta-net layer over a chunk |

### `linear_prompt_bf16`

`C[l][m][n] = Σ_k A[l][m][k] · B[l][k][n]`, bf16 operands and an fp32 result, one 256 x 256 output tile per work-group. The
leading dimensions and the batch index `l` are arguments. The host pads rows and columns to 256 and K to 32; the padding is
computed and never read. `_T0` reads B as `[K][N]` and `_T1` as `[N][K]`. The `_SILU` build applies the MLP activation to
the interleaved gate and up columns and stores bf16.

`linear_prompt_bf16_short` (up to 1,024 rows) and `linear_prompt_int4` (up to 384 rows) give the same bits as the slab form, so the choice
between them affects speed only.

### `attention_prompt_prep` and `attention_prompt`

`attention_prompt_prep` writes the chunk's K and V into the cache and its rotated queries as bf16. `attention_prompt` computes the whole
attention of a layer in one launch: scores and the product with V on DPAS, the online softmax in fp32, and the weights
rounded to bf16. The `_pair` build gives the same bits for whole chunks, and the `_split` build with `attention_prompt_merge`
spreads a short chunk over spans of 2,048 keys. A row's softmax folds at the same absolute key positions in every form, so
its bits do not depend on the chunk it is read in.

### `delta_prompt_*`

The delta rule over a chunk, computed 64 positions at a time in block form: convolution, l2 norm, gates, the triangular
solve inside each sub-chunk, then the sequential update of the state. The state stays in fp32, and its products on the
matrix engine use two bf16 limbs. `gdn_state` and the convolution ring are left exactly where `delta_step` continues.
`delta_prompt_front` and `delta_prompt_intra` are the combined forms that the MoE models use.

### The MoE prompt pass

The routed expert block of a chunk (`src/kernels/experts/prompt*.cl`):

1. **Route.** The router and the shared expert's gate run as one GEMM, then the top-k per token.
2. **Sort.** `experts_prompt_sort` groups the routed rows by expert on the card and writes the tile table of the next launch.
3. **Experts.** `experts_prompt_int4` runs every expert's tiles in one launch and reads the int4 expert weights directly. Gate and
   up take the SiLU in the same launch.
4. **Combine.** Each token's expert outputs are summed with their routing weights and added to the shared expert's.

`experts_prompt_int8_shared`, `experts_prompt_int8_gate_up` and `experts_prompt_int8_down` are the expert GEMMs of the int8 prompt pass.

## Vision tower kernels

`src/kernels/media/` holds the image encoder's kernels, run by the towers
of the models that take pictures (`src/model/*/tower.cc`) over the launches they share (`src/mqb/media_tower/image/`).
Qwen3.8-27B, Qwen3.8-Flash-Next and Qwen4-35B-A3B share one design: 27 transformer blocks of width 1,152 with 16 heads of
72, and a merger that turns every four patches into one feature of the text model's width (5,120, 2,560 and 2,048). The
tower runs once per image, in bf16, on one card, with its own command lists; images are encoded one at a time while other
requests keep decoding. Its linears are `linear_prompt_bf16` ([13-loader.md](13-loader.md#the-towers-weights) gives the weight
layout).

| step of a block | kernels | rounds to bf16 |
|---|---|---|
| norm 1 | `media_layer_norm` | the output |
| q, k, v | `linear_prompt_bf16`, `media_qkv` | the linear's output; q and k after the rotation |
| attention | `media_flash_attn` | the softmax weights; the output |
| projection | `linear_prompt_bf16`, `media_epilogue` (residual) | the linear's output; the sum |
| norm 2 | `media_layer_norm` | the output |
| MLP | `linear_prompt_bf16`, `media_epilogue` (GELU), `linear_prompt_bf16`, `media_epilogue` (residual) | each linear's output; the activation; the sum |

- `media_embed` adds the bias and the learned position embedding, a 48 x 48 table resampled bilinearly to the image's
  grid, to the patch embedding.
- `media_layer_norm` is LayerNorm with weight and bias, eps 1e-6, computed in fp32 and rounded once.
- `media_qkv` adds the bias, applies the two-axis RoPE to q and k, and stores `[q, k, v][head][patch][72]`.
- `media_epilogue` is the end of a linear in seven builds: bias only, residual, tanh GELU, exact GELU, layer-scaled residual,
  bias with SiLU, and the product of one half of the sums with the SiLU of the other.

### `media_attn`

Attention over the patches of one frame, without a mask, in fp32 everywhere but the output, and in portable OpenCL C. It is
the reference that `media_flash_attn` is tested against (`tests/kernels/vis_flash_attn_test.cc`).

### `media_flash_attn`

The same attention on the matrix engine, with the same arguments and layout, one launch a frame. Scores, softmax and sums
are fp32; the softmax weights are rounded to bf16 as the operand of the product with V, as PyTorch's bf16 attention does.
Rows past the end of the frame are never read. `HD` sets the head size (72 by default, a multiple of 8).

### Accuracy

`tests/model/qwen_vision/qwen4_vision_test.cc` compares the tower's features with the model's own code run in fp32
(`tools/oracle/qwen4_vision_ref.py`). On Qwen4-35B-A3B the mean cosine is 0.9996 on an 8 x 12 patch grid and 0.9974 on a
1,440 x 900 screenshot; the model's own bf16 run differs from fp32 by a similar amount. Encoding the screenshot (5,040
patches) takes 140 ms. A second encode of the same image is bit-identical.

## Inkling's vision tower

`src/model/inkling2/tower.cc` runs Inkling 2 Mini's encoder: 23 blocks of width 1,024 with 16 heads of 64, a layer scale
after each branch, a class token, and a projector of two linears (4,096 to 4,096 to 2,304). An image is padded to whole
tiles of 40 x 40 pixels without resizing, and each tile is one image token: 1,920 x 1,080 is 48 x 27 = 1,296 tokens. The
kernels are the sources above built with other defines (`src/kernels/media/CMakeLists.txt`):

| | Qwen towers | Inkling 2 Mini | kernel |
|---|---|---|---|
| width, heads, norm eps | 1,152, 16 x 72, 1e-6 | 1,024, 16 x 64, 1e-5 | `media_layer_norm_1024` |
| rows | the patches | the class token, then the patches | |
| position table | 48 x 48, `align_corners=True` | 32 x 32, `align_corners=False` | `media_embed_halfpix` |
| RoPE | half rotation, row angles first | interleaved pairs, column angles first, positions from 1 | `media_qkv_pairs` |
| residual | `y + h` | `y + bf16(gamma · h)` | `media_epilogue_resid_scaled` |
| MLP activation | tanh GELU | exact GELU | `media_epilogue_gelu_erf` |
| after the blocks | LayerNorm and the merger | the projector, without bias | `media_epilogue_gelu_erf`, `media_epilogue_bias` |

### `media_flash_attn_hd64`

`media_flash_attn` built for heads of 64. The whole image with its class token is one segment, so a layer is one launch.
`media_attn_hd64` is its fp32 reference.

`tests/model/inkling2/inkling_vision_test.cc` compares the tower with `tools/oracle/inkling2_vision_ref.py`. The features' mean
cosine to the fp32 run is 0.9998 on an 8-token image and 0.9994 or higher on 78-token pages.

## Mistral 5's vision tower

`src/model/mistral5/tower.cc` runs Mistral 5 Nano's encoder: 30 blocks of width 2,048 with 16 heads of 128 and no bias, each over
the whole picture, then an RMSNorm, a linear that merges 2 x 2 patches into one row of 2,048, and two linears to the text model's
3,072 with a tanh GELU between them. The patches lie in tiles of 2 x 2, so the merger reads four rows behind one another; the
release's merger weights are put in that order when they are loaded. The kernels are the sources above built with other defines
(`src/kernels/media/CMakeLists.txt`):

| | Qwen towers | Mistral 5 Nano | kernel |
|---|---|---|---|
| norm | LayerNorm, eps 1e-6 | RMSNorm, eps 1e-5 | `media_rms_norm_2048` |
| positions | a learned table and RoPE | RoPE alone | |
| RoPE | half rotation, both axes at the same frequencies | interleaved pairs, rows at the even frequencies of the head and columns at the odd ones | `media_qkv_rows_first` |
| attention | heads of 72, a frame a launch | heads of 128, the picture in one launch | `media_flash_attn_hd128` |
| MLP | a tanh GELU between two linears | a SiLU gate of 6,144, both halves from one product | `media_epilogue_gated_silu` |

`tests/model/mistral5/mistral5_vision_test.cc` compares the tower with `tools/oracle/nemochonk_vision_ref.py`, and
`tools/probe/nemochonk_vision_pocl.py` walks it on the CPU. `tools/oracle/nemochonk_vision_fork_probe.py` holds that
reference to the makers' own encoder classes in fp64: at most 1.5e-12 apart on eight pictures. On a B70 the image
tokens of a 1,920 x 1,080 page lie 0.034 from the reference in fp32 (1 - cosine of a row, the mean); the reference's
own bf16 run lies 0.036 from it.

Two tests hold the kernels to a host reference on a card, without a checkpoint:
`tests/kernels/mistral5_vis_exact_test.cc` the norm, the rotation and the gate, `tests/kernels/vis_flash_attn_test.cc`
the attention at heads of 128.

## Kernels of the other models

The other models use the kernels above wherever they have the same layer, at their own widths. Their own kernels are:

| where | what |
|---|---|
| `experts/step.cl` | the mixture-of-experts block of a decode step: route, gate and up, down |
| `sparse_attention/`, `residual/hyper.cl`, `embedding/ngram_*.cl`, `experts/*_table.cl`, `experts/rows_once.cl` | Qwen3.8-Flash-Next and Qwen4-35B-A3B (below) |
| `experts/*_fp4.cl`, `attention/*_window.cl`, `attention/prep_relative.cl`, `residual/step_window.cl`, `residual/conv_mix.cl`, `linear/prompt_int8_rot256.cl`, `drafter/dspark.cl` | Inkling 2 Mini: the expert block, the windowed and the full attention, the rows into the attention cache, the fp32 residual and depth mix, the int8 prompt linears, the drafter's inputs |
| `drafter/` | the DFlash 2 and DSpine drafters: attention over the context ring, the candidate lists, the selector walk and DSpine's code bridge |
| `residual/short_conv.cl`, `attention/prompt_window.cl`, `residual/step_window.cl`, `media/audio_conv.cl` | d1-Omni-2B and d1-2B: the short convolution, the attention prep and windowed attention, the norms, and the audio encoder ([below](#d1-omni-2bs-audio-encoder)) |
| `cards/step.cl`, `cards/prompt_fold.cl` | tensor parallel: the sum after each split linear by writes into the other card's memory, and each card's half of the argmax |
| `support/noop.cl`, `support/ctrl_read.cl`, `support/bw_sum.cl` | measurement helpers: launch cost, a control-block read, read bandwidth |

### Flash-Next and Qwen4-35B-A3B

Both models have a residual of 4 hyper-connection streams, delta-net layers beside block-sparse attention layers, an expert
MLP with a shared expert, per-layer n-gram embeddings and an MTP head. Shapes are defines in the binary's name:
Qwen4-35B-A3B has 256 experts of width 512 and 16 query heads on 2 key/value heads, Flash-Next 512 experts of width 640 and
24 on 2. The delta-net layers run `delta_step` and `delta_prompt_*`.

| source | what it does |
|---|---|
| `residual/hyper.cl` | the hyper-connections: combine and grouped norm, the down projection and the up-mix, with int8 weights |
| `sparse_attention/select.cl` | the attention indexer: rotated int4 queries and compressed keys, the block scores, and the choice of the best 512 blocks plus the open one |
| `sparse_attention/step.cl` | decode attention over the chosen blocks, slices merged in ascending order |
| `sparse_attention/prompt.cl` | the prompt pass's attention, each row over its own blocks |
| `experts/step_table.cl`, `experts/rows_once.cl` | the routing (exact ties to the lower id) and the expert block; the union form reads each distinct expert once for all rows that chose it, with the same bits |
| `experts/prompt_table.cl` | the routed experts over a prompt chunk |
| `embedding/ngram_step.cl`, `embedding/ngram_prompt.cl` | the n-gram embedding: the gather from the int8 table and the block with its convolution ring |
| `drafter/mtp_fuse.cl` | the MTP head's fusion of the embedding and the hidden state |
| `experts/load_check.cl` | the integrity check of the expert blocks after loading |

### d1-Omni-2B's audio encoder

The shared sound encoder (`src/mqb/media_tower/audio/encoder.h`), with d1's kernels and table (`src/model/d1/audio.cc`), turns a clip's log-mel features into the rows of its
`<|audio|>` run, in bf16 under both prompt backends. Its linears are `linear_prompt_bf16`. Every other kernel is bit-identical to its
host reference in `lfm3_kernels_test`.

| step | kernels |
|---|---|
| downsampler, 3 x 3 convolutions with stride 2 | `media_audio_conv_in_C256`, `media_audio_conv_dw_C256` |
| downsampler, 1 x 1 convolutions and the output linear | `linear_prompt_bf16`, `media_epilogue_bias_silu`, `media_epilogue_bias` |
| residual and norm | `residual_prompt_fold`, `residual_step_window_norm` |
| convolution layer | `linear_prompt_bf16`, `residual_short_conv_D768_T3`, `linear_prompt_bf16` |
| attention layer, a causal window of 32 keys | `linear_prompt_bf16`, `residual_step_window_prep`, `attention_prompt_window`, `linear_prompt_bf16` |
| MLP | `linear_prompt_bf16` with the SiLU, `linear_prompt_bf16` |
| projector | `media_layer_norm_D768`, `linear_prompt_bf16`, `media_epilogue_gelu_erf`, `linear_prompt_bf16`, `media_epilogue_bias` |

The downsampler runs 256 output rows (2,048 frames) at a time, and each chunk carries the frames its first row needs, so
the result does not depend on the chunking.

### Mistral 5 Nano

One binary a step for any number of rows, of any requests: the launch's grid says how many, and a table of words a row
(`src/kernels/row_words.h`) whose it is, its position and the rows in front of it. A row's bits are the same in a list of
one row and of 64.

| source | what it does |
|---|---|
| `residual/streams.cl` | writes an update into the three residual streams, both cards' parts of it added, and reads their weighted sum through an RMSNorm, as bf16 and rounded to E4M3 with a scale for 32 columns; the squared ReLU; a prompt chunk's rows too |
| `linear/rows_tiles.cl` | a linear over tiles of 16 outputs by 64 inputs: bf16, FP8 with block scales, int4 in groups of 64, or int8 with an fp32 scale a row; and the same weights unpacked to bf16 for a prompt chunk |
| `delta/product.cl` | the delta net: the convolution of four taps, three updates of a head's 64 x 128 state a token, the output's gate and norm. A row of a draft tree starts from its parent's state, and a second walk keeps what stands |
| `delta/product_blocks.cl` | the same updates for a prompt chunk, 16 tokens of a request at a time: first what a block's tokens do to each other, then each request's blocks through its state |
| `sparse_attention/tokens.cl` | the FP8 K, V and keys into the pool's pages; the scores of every position, the 2,048 best of them with the lower position first among equal ones, and the attention over those |
| `experts/latent.cl` | the sigmoid router with its bias, and the experts of a step in a row of 768: two MXFP4 matrices around a squared ReLU, read by the table of their addresses, the CPU's share left out |
| `experts/latent_prompt.cl` | the same for a prompt chunk's rows sorted by expert |
| `head/rows_best.cl` | each row's best id, the lower of two equal ones, and the normaliser of its softmax |

### Muse Glimmer 1.5

Muse Glimmer 1.5 adds `GEMV_FQ4` (with `FQ4_SIGNED=1` and `GEMV_NCOL=2` on wide N) to `src/kernels/linear/step_int4.cl` and
`RASTER_G=8` to `src/kernels/linear/prompt_bf16.cl`, both gated behind `#if` defines so existing models' preprocessed
source and compiled binaries are byte-identical. Its kernels:

| source | what it does |
|---|---|
| `linear/step_int4.cl` (`GEMV_FQ4=1`, `FQ4_SIGNED=1`, `GEMV_NCOL=2`) | Decode GEMV over layout-0 group-256 `fractional_q4` weights: exact `bf16((q + o) * s)` in registers (`intel_convert_bfloat16_as_ushort`), 2D block reads (`GEMV_BLOCK2D=8`), `GEMV_AHEAD=2/4`, and `GEMV_NCOL=2` on `gate\|up` and `lm_head` (528-565 GB/s across all five Muse shapes). |
| `residual/step_fp32.cl` | Every op between linears in decode (`M=1..16`) and prefill (`M=4096`): normed int4 embedding, sandwich centred norms (`1 + w`, `1e-5` / `1e-8`), per-token int8 activation quantization (a step's rows as int8 codes with their scale and group sums; a prompt's as bf16 `QUANT_ROW`, or codes with `OUT_I8=1` for `l0-int8`), q/k weightless norm + 3.87 scale + half-split RoPE (sliding) or 4-bit interleaved K/V pack (global), LUT-based sigmoid gate and SwiGLU, 3-phase multi-WG decode post-add (`ns=1` fast path, 0.93 ms across 104 sites) and single-WG vectorized `residual_step_fp32_swiglu_quant_sg` (`WG=1024`, 0.27-0.42 ms across `M=1..16`), soft-capped fp32 head, `residual_step_fp32_dequant`, and `residual_step_fp32_kv_widen` (one-pass 4-bit to bf16 global K/V widener). The `_PG2048` builds write and read the global cache through the KV pool's page table |
| `attention/step_fp32.cl` | Decode attention at 32 query / 2 KV heads (GQA 16, head dim 128, `grid.z = M` row-parallel): 34-block split-KV over the 8,192-row bf16 sliding ring (`WINDOW=2048`) and split-KV in up to 128 blocks of at least 128 keys over packed 4-bit global K/V (`WINDOW=0`, `TGT=128`), with fp32 online softmax (first-tile rescale skip), single-WG fused `attention_step_fp32_reduce_gate_quant` (32 SGs = 32 Q heads, zero-SLM broadcast weights, direct int8 quant) |
| `attention/prompt_fp32.cl` | Prompt-pass flash attention (PAIR RB=2, 2 SGs/row, KT=64, heavy-first causal triangle dispatch): fp32 `exp2` + hi/lo bf16 P, one binary for `l0` and `l0-int8`, zero register spills |
| `linear/prompt_int4_offset.cl` | Direct on-the-fly `fractional_q4` prefill GEMM for short chunks (`C <= 448` on one card, `C <= 320` on two, zero dequant, zero bf16 weight scratch), bitwise the `residual_step_fp32_dequant + linear_prompt_bf16_T0_B16_RG8` path |
| `linear/prompt_int8_int4_offset.cl` | Native group-256 W4A8 prefill GEMM (`--prefill-backend l0-int8`) using Battlemage `i8 x s4 k32` XMX DPAS on pre-flipped signed `fractional_q4` nibbles, `RASTER_G=8` L2 tiling, int32 group accumulation and fp32 group-256 rescale (`accf += xsum * ((o + 8) * s) + acci * s`), zero dequant, zero spills |
| `linear/rows_int4_offset.cl` | Small-M (`M = 1..16`) XMX bf16 DPAS `fractional_q4` g256 (`AHEAD=2` 128-K pair loop, `as_uint((ushort2))` / `ushort16` pack, `FQ_KS=3` on `q|k|v|g` and `FQ_KS=4` on all other linears, `M8`/`M16` split, 128 GRF, 0 spills, 566 GB/s at `M=1` / 501 GB/s at `M=16`) and bf16 (`BF_KS=4`) GEMMs of the DFlash 2 drafter and of the head behind a prompt's last row (bitwise row-independent) |
| `linear/rows_int8_int4_offset.cl` | Muse decode and verify linears, 1 to 16 rows: the int8 codes of her activations times the 4-bit codes as they lie (`i8 x s4 k32` DPAS), exact int32 sums a group of 256 inputs, two fused fp32 steps a group in four fixed parts, then the row's scale. A row's bits are the same in every list |
| `embedding/int4_offset.cl` | DFlash 2 anchor raw `fractional_q4` embedding gather + mask row fill, target residual tap scatter (`[1, 13, 25, 37, 49]`), and fp32-to-bf16 / bf16-to-fp32 helpers (128 GRF, 0 spills) |
| `drafter/select.cl` (`MAXR=15`) | Shared DFlash 2 selector kernel extended under `#if MAXR > 8 && !defined(DSPINE)` for 16-row blocks (0 spills; existing `MAXR <= 8` binaries unchanged) |
| `media/tower_int4_int8.cl` | Muse Glimmer 1.5's vision tower, the kernels of its own: `int4_affine` and `int8_symmetric` gs=32 dequant, the patch embedding's interpolated position rows, the gather into window order and back, q, k and v with their biases and 2D RoPE, the 2x2 spatial merge and the weightless RMSNorm of the image tokens. Its LayerNorm (`media/layer_norm.cl`, `HIDDEN=1536`, eps 1e-5), GELU (`media/epilogue.cl`) and window or full attention (`media/flash_attn.cl`, 96 per head) are the towers' shared kernels |
