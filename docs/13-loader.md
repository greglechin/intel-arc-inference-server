# The loader

This page describes how the engine finds a checkpoint, what it requires of it, what it checks, and how the weights are
laid out on the card. It is for integrators who prepare checkpoints and for developers. One loader (`src/mqb/loader`) reads
every model, every drafter and every tower.

A checkpoint that does not meet the requirements is refused at load with a message that names the tensor or config
field. Everything decoding needs is on the card, in its final layout, when the load returns.

## Finding the snapshot

The model argument is a directory that holds `config.json`, or an `<org>/<name>` repo id. A repo id is looked up in the
Hugging Face cache (`$HF_HOME/hub`, or `~/.cache/huggingface/hub`) at the revision in `refs/main`. The engine never
downloads: a missing snapshot is an error that names the path and the `hf download` command.

`model.safetensors.index.json` is the list of tensors. Each tensor is read from the shard the index names, and its
offsets are checked against the file.

The model is told from `config.json`: each plug-in says whether a checkpoint is its own. An unsupported architecture is
refused by name.

## A model's table

A model states its weights as a table (`src/mqb/loader/line.h`), a line for every buffer on the card:

- the tensors that fill it, by name;
- the **encodings** it accepts them in, which is what the file holds;
- the **form** the card then holds, which is what a kernel reads, and the arithmetic between the two;
- how the cards of a copy share it: all of it on each card, a run of the outputs, or a run of the inputs.

The table is resolved against the checkpoint's file headers before a weight is read. The start asks it for the bytes of every
card when it plans the memory, and then loads the same table. Every tensor of the checkpoint must belong to a line or to a
pattern the model skips with a reason; a tensor nobody knows is refused by its name.

A line can also compute its buffer, from no tensor (a RoPE table) or from several. It then names every tensor it reads: the
loader computes the buffer once those are in memory, and stops the load where the computation asks for another one.

| Models | Table |
|---|---|
| Qwen3.8-27B | `src/model/qwen38/tensors.h` |
| Qwen3.8-Flash-Next, Qwen4-35B-A3B | `src/model/qwen4/tensors.cc` |
| Inkling 2 Mini | `src/model/inkling2/tensors.cc` |
| Muse Glimmer 1.5 | `src/model/muse15/tensors.h` |
| Mistral 5 Nano | `src/model/mistral5/tensors.cc` |
| d1-Omni-2B, d1-2B | `src/model/d1/tensors.h` |
| DFlash 2 and DSpine drafters | `src/mqb/speculation/kinds/dflash/tensors.cc` |

### Encodings

What a tensor is follows from the tensors under its name, not from the labels in `config.json`:

| Encoding | Found | Requirements |
|---|---|---|
| GPTQ int4, int3, int8 | `<name>.qweight` | `.scales` present, F16, a scale for 64 or 128 inputs; `qweight` I32 |
| fractional int4 | `<name>.weight_packed` | `.weight_scale` and `.weight_offset`, F16, one for 256 inputs |
| NVFP4, MXFP8 and MXFP4 | an expert's `.weight` with its block scales | the shapes the release has; the scales' type tells NVFP4 (F8_E4M3) from MXFP4 (U8) |
| bf16 trained as FP8 | `<name>.weight` with `<name>.qscale_weight` | F32 scales, a power of two for 32 inputs; the load rounds each value over its scale to E4M3 |
| plain | `<name>.weight` | the type the line names, mostly BF16 |

A line takes the first of its encodings the file has. A layer in any other one is refused by name.

### Forms on the card

| Form | Layout, K inputs and N outputs |
|---|---|
| columns | GPTQ's words `[K/8][N]`, the scales in a buffer of their own |
| tiles | 16 outputs by 64 inputs with the scales inline: 544 bytes at int4, 416 at int3, 1,056 at int8 |
| int8 rows | tiles of 16 by 16 and an fp32 scale a row, made at load of bf16 |
| int8 groups | the same tiles and an f16 scale for 32 inputs of a row, made at load of bf16 |
| fractional int4 | codes `[K/8][N]`, scales and offsets `[K/256][N]` |
| FP tiles | NVFP4, MXFP8 or MXFP4 codes, the release's or rounded at load, with their block scales |
| bf16 tiles, rows | linears in bf16; norms, embeddings and small tensors, in bf16 or widened to fp32 |

## Quantisation configs

For Qwen3.8-Flash-Next, Qwen4-35B-A3B, Mistral 5 Nano's int4 export and the drafters `quantization_config` is read as well. It must describe int4 (int8 for
the Qwen4-35B-A3B W8A16 export), symmetric, group size 64 or 128, without activation ordering. Both config vocabularies are
read:

| | GPTQ | AutoRound |
|---|---|---|
| `quant_method` | `gptq` | `auto-round` |
| `packing_format` | absent | `auto_round:auto_gptq` |
| `desc_act` | `false` | absent; accepted when the checkpoint ships no `g_idx` |
| layers kept in bf16 | `dynamic`, rules starting with `-:` | `extra_config`, modules with `bits: 16` |

`input_rotation` says that the int4 weights are stored as W R, with R a normalised Hadamard matrix in blocks of 128 inputs. A
model whose linears turn their rows by R first takes such a checkpoint, and refuses one in int4 without the entry; every other
model, and any other rotation, is refused.

A `+:` rule that changes a module's quantisation, an unknown `quant_method` or `packing_format`, and an `extra_config`
module packed in another way are refused.

### Data checks

Before any weight of a GPTQ checkpoint is converted the loader reads every `.qzeros`, `.g_idx` and `.scales` tensor in full:

- every `qzeros` word is `0x77777777`, the symmetric zero point 8 in GPTQ's encoding;
- every `g_idx[k]` is `k / group`, so the columns are in their stored order;
- every scale is a finite f16. Subnormal scales are valid and are used at their exact value.

`qzeros` and `g_idx` are not uploaded.

## g128 checkpoints

A symmetric int4 checkpoint with groups of 128 is accepted. The loader writes each scale twice, which gives a group-64
layer with exactly the same weights. It takes the memory of a group-64 checkpoint and runs at the same speed.

## Qwen3.8-Flash-Next and Qwen4-35B-A3B

The descriptor is built from the config and the tensor names before a device is opened, and `--parallel` and `--max-len
auto` are planned from it. `model_type` is `qwen4_exp` for Qwen3.8-Flash-Next and `qwen4_moe` for
Qwen4-35B-A3B.

- **Linear layers.** The dense projections, the shared experts and the MTP head's experts are each int4, int8 or bf16 as a
  group. A mixed group is refused with the first odd tensor named. In the main model the dense projections and shared
  experts must be quantised at group 64.
- **Routed experts** are int4 or int3, group 64, per layer; int8 in the W8A16 export.
- **MTP head.** Its dense projections stay in bf16. Routed experts that ship in bf16 are converted to int4 at load; the head
  only drafts, so this does not change the output.
- **Hyper-connection mixers** are converted from bf16 to int8 at load, with a scale every 32 values.
- **The n-gram table** (20.8 GB for Qwen4-35B-A3B, 51.8 GB for Qwen3.8-Flash-Next) is read from an int8 file: `ple-int8/`
  inside the snapshot, or `<snapshot>-ple-int8/` beside it. A missing file is refused with the command that makes it.
  With `--n-gram-location ssd` its rows are read from the drive as needed; with `ram` it is pinned in host memory, which is
  refused when less than 16 GiB of host memory would stay free (`B70_HOST_MARGIN_GB`,
  [environment-variables.md](environment-variables.md)). `auto`, the default, takes host memory on more than
  one card where that holds the table and leaves the prefix cache its room.
- **The tokenizer** must be the original model's. Qwen3.8-27B's `tokenizer.json` is refused for Qwen3.8-Flash-Next.
- **Expert placement.** When the routed experts do not all fit the cards' memory, the rest are pinned in host memory
  ([the expert tier](17-running-models.md#memory-the-expert-tier)). After the upload the engine reads sampled words of every
  expert block back from the card and compares them with the checkpoint.

## Drafters

A bf16 DFlash 2 or DSpine release is converted to int8 at load; int4 exports, in GPTQ packing or as fractional int4, load as
they are. The drafter shares
the target's embedding and output head. Its shape is checked against the target's, and a drafter of another model is
refused.

## d1-Omni-2B's W8A8 export

`d1-w8a8.safetensors` names its format, its version and the checkpoint and revision it was made from. `check_int8_export`
(`src/model/d1/int8_export.h`) holds all of them to the bf16 checkpoint it is loaded beside, and refuses an export of
another model. The linears come from the export, in a table of their own over its folder; the embedding, the norms, the
convolutions' taps and the rotary tables come from the checkpoint (`src/model/d1/tensors.h`).

## Layout on the card

### Fused layers

Layers that read the same input are stored as one, so they run as one kernel launch. For Qwen3.8-27B:

| Fused layer | K x N | Parts |
|---|---|---|
| `QkvZ` | 5120 x 16384 | `in_proj_qkv` (10240), `in_proj_z` (6144) |
| `AB` | 5120 x 128 | `in_proj_a` (48), `in_proj_b` (48), 32 zero rows of padding |
| `GateUp` | 5120 x 34816 | `gate_proj` and `up_proj`, interleaved in blocks of 16 columns |
| `Qkv` | 5120 x 14336 | `q_proj` (12288), `k_proj` (1024), `v_proj` (1024) |
| `OutProj`, `OProj` | 6144 x 5120 | one each |
| `Down` | 17408 x 5120 | one |
| `LmHead` | 5120 x 248320 | one |

The interleaving puts output column n of `gate_proj` 16 columns from column n of `up_proj` in one work-group, so their
product is formed in the kernel that computes them. `QkvZ` lies in tiles, the other int4 layers in columns, `AB` in bf16
tiles, or in int4 tiles where the checkpoint has it in int4. On two cards each holds its run of the outputs of `QkvZ`, `AB`,
`GateUp`, `Qkv` and the head, and its run of the inputs of the others.

### What the loader bakes in

Constants are computed once, at load:

| Stored | From | Used by |
|---|---|---|
| `1 + w`, fp32 | `input_layernorm`, `post_attention_layernorm`, `q_norm`, `k_norm`, the final `norm` | RMSNorm ([03-models.md](03-models.md#layer-math)) |
| `w`, bf16 | `linear_attn.norm` | the gated RMSNorm, which has no `+1` |
| `-exp(A_log)`, fp32 | `A_log` | the delta-net decay |
| fp32 `[10240][4]` | `conv1d.weight` | the delta-net convolution |
| int8 with an fp32 scale per row | `lm_head.weight` | the output head. An int4 head is used as it ships |

A layer's small tensors share one or two blocks at fixed offsets (`src/mqb/blocks/delta_block.h`):

```
norms  (both kinds, 40960 B)     [0]      input_layernorm       (1+w) fp32 [5120]
                                 [20480]  post_attention_ln     (1+w) fp32 [5120]

GDN    (164480 B)                [0]      conv1d                fp32 [10240][4]
                                 [163840] -exp(A_log)           fp32 [48]
                                 [164032] dt_bias               fp32 [48]
                                 [164224] linear_attn.norm      plain w bf16 [128]

FA     (2048 B)                  [0]      q_norm                (1+w) fp32 [256]
                                 [1024]   k_norm                (1+w) fp32 [256]
```

### The RoPE table

`rope[p][0][i] = cos(p·θ^(−2i/64))` and `rope[p][1][i] = sin(…)` for `i < 32`, in fp32, for every position below
`--max-len`. The angles are computed in double precision.

## How a load runs

Every file is read once. Up to four threads read 64 MiB at a time in the files' order, up to 16 threads pack each buffer
straight into pinned host memory, and a thread for each card sends it. The tensors read and not yet packed take 8 GiB of host
memory at most, and never more than a quarter of what is free.

`--weights-cache DIR` keeps a model's packed buffers on disk, for every model that writes text; towers, drafters and
the d1 models are packed at every start. An entry is a folder
`<checkpoint>-<cards>-<16 hex digits>` with a file for each card. The digits are a hash of all its bytes follow from: the
format's version, the checkpoint's folder, file names, sizes and times, and every line of the tables. A complete entry with
the same key is read in place of packing; an entry of the same checkpoint and number of cards with another key is removed. An
entry is written where 10 GB stay free on the drive after it. Tables computed for the start, such as RoPE's, are not kept.

## The load report

The loader prints what it did and what each card holds:

```
load: <model> from <snapshot>/: <n> tensors, <n> GB, <n> cards, <n> s
  checks <n> s; read <n> s (<n> GB/s); packed on <n> threads, <n> s waiting for a buffer; sent <n> s; together <n> s
  card 0    <n> B: bf16 <n> GB, int4 <n> GB, int8 <n> GB, rows <n> GB; host <n> B
  skipped   <n> tensors: the image tower (model.visual.*)
  cache     <n> GB written to <DIR>/<checkpoint>-<cards>-<16 hex digits>
```

`rows` are norms, embeddings and small tensors. With `B70_LOAD_HASH=1` a line for each card gives a checksum of what its
buffers hold, read back from the card ([environment-variables.md](environment-variables.md)): two loads that lay the weights
out alike print the same.

`loader_table_test` and `loader_forms_test` hold the resolving of a table and every form to references on the host.
`computed_weights_test` computes every such buffer of every model and tower from zeros, with no checkpoint.

## The towers' weights

A model that reads images or sound has a tower, and its weights are a table of this loader like the text model's, over the
same checkpoint. What every tower's table does alike is in `src/mqb/media_tower/weights.h`; the lines of an image tower's
layers are in `src/mqb/media_tower/image/weights.h`. A tower takes the tensors under its own prefixes and is refused, by
the tensor's name, where one is missing, stored in another type or shape, or not known to it. Its sizes stand in the
model's settings file under `"media"`, and `config.json` is held to them.

### The Qwen models' vision tower

The Qwen models' `model.visual.*` tensors (333, bf16, 0.893 GB on Qwen4-35B-A3B) are loaded with `--vision on` by the
tower their models share (`src/model/qwen_vision/tower.cc`), from the same snapshot directory. `tower_desc` first holds config.json's `vision_config` to the shapes the kernels are
built for (depth 27, width 1152, 16 heads, MLP 4,304, patch 16, temporal patch 2, merge 2, a 48 x 48 position table,
`gelu_pytorch_tanh`, axial RoPE theta 10,000, no deepstack layers) and throws naming the field that differs; the
merger's output width is read from `out_hidden_size`, any width (2,048 on Qwen4-35B-A3B, 2,560 on Qwen3.8-Flash-Next,
5,120 on Qwen3.8-27B). `has_tower` is true when `vision_config` is present and the index lists `model.visual.*`.

The 333 tensors are 27 blocks x 12 (norm1 and norm2 weight and bias, `attn.qkv`, `attn.proj`, `mlp.linear_fc1` and
`linear_fc2` weight and bias) + the patch embedding (weight, bias) + the position table + the merger (norm,
`linear_fc1`, `linear_fc2`, weight and bias each). The loader changes the layout of the linears only, to what `linear_prompt_bf16`
reads (`gemm_l0`'s untransposed form: B is `[K][N]`, N a multiple of 256, K a multiple of 32, 64-byte bases and 16-byte
pitches):

| tensor | checkpoint | on the device |
|---|---|---|
| each Linear weight | `[N][K]` | transposed to `[K][N padded to 256]`, the padding zero |
| `patch_embed.proj.weight` | `[1152][3][2][16][16]` | the Conv3d as a Linear of the patch's 1,536 values: `[1536][1280]` |
| `attn.qkv.weight` | `[3456][1152]` | `[1152][3584]` |
| `attn.proj.weight`, `linear_fc2` N | `[1152][1152]` | `[1152][1280]` |
| `mlp.linear_fc1.weight` | `[4304][1152]` | `[1152][4352]`; its bias padded with zeros to 4,320 |
| `mlp.linear_fc2.weight` | `[1152][4304]` | `[4320][1280]`: K padded to 4,320 with zero rows, so the zero activations of fc1's padded outputs add nothing |
| `merger.linear_fc1.weight` | `[4608][4608]` | `[4608][4608]` |
| `merger.linear_fc2.weight` | `[2048][4608]` | `[4608][2048]` |
| biases, norms | `[n]` | as they are |
| `pos_embed.weight` | `[2304][1152]` | as it is (the kernel resamples it a patch at a time) |
| RoPE `inv_freq` | not in the checkpoint | 18 floats, `1 / theta^(2j / 36)` |

Each tensor is an allocation of its own. The bytes, from `tower_memory` (`tests/model/qwen_vision/qwen4_vision_plan_test.cc`
recomputes them from the shapes): one block is 32,322,240 B (32,292,864 of it the four linears), 27 blocks
872,700,480 B; the embedding 3,932,160 + 2,304 + the position table 5,308,416; the merger 61,359,616 B; `inv_freq` 72 B:
**943,303,048 B** (899.6 MiB), padding included.

The scratch is one allocation, the other half of `tower_memory(desc, patches)`: the residual stream, the norm
output (which the attention reuses for its output) and q, k, v head-major, 11,520 bytes a patch (rows padded to 256),
plus 71.3 MB for the GEMMs' 2,048-row chunks (fp32 sums, the MLP and merger activations, the features' staging, the
patches' staging). For 5,040 patches (a 1,440 x 900 screenshot) 130,285,568 B; 8,160 (1,920 x 1,080) 165,675,008 B;
65,536 (the processor's largest image) 826,277,888 B.

### Inkling's vision tower

Inkling 2 Mini's `model.visual.*` (422 tensors, bf16, 636,512,256 B inside the release's one
`model-00001-of-00001.safetensors`, beside the experts) is loaded with `--vision on` by its tower
(`src/model/inkling2/tower.cc`). `tower_desc` first holds config.json's `vision_config` to what the kernels are built for
(`inkling2_vision`, 23 layers, width 1,024, 16 heads, `mlp_ratio` 4.0, native patch 20, merge 2, a 32 x 32 position
table, projection 4,096 with no bias, LayerNorm 1e-5, `gelu`, axial RoPE theta 10,000; the text width is the model's,
2,304 on Mini) and throws naming the field that differs. `has_tower` is true when `vision_config.model_type` is
`inkling2_vision` and the index lists `model.visual.*`.

The 422 tensors are the embeddings (`backbone.embeddings.class_embedding`, `cls_position_embedding`,
`patch_embedding.weight` `[1024][1200]`, `position_embedding` `[1024][1024]`), `backbone.ln_pre` (weight, bias), 23
blocks x 18 (`backbone.layers.N.`: `ln_1` and `ln_2` weight and bias, `ls_1.gamma` and `ls_2.gamma`, `mlp.c_fc` and
`mlp.c_proj` weight and bias, `self_attn.{q,k,v,out}_proj` weight and bias) and the projector (`proj_in.weight`
`[4096][4096]`, `proj_out.weight` `[2304][4096]`, no biases). Their transformers names differ (`ln_1` is
`layernorm_before`, `c_fc` is `fc1`, `ls_1.gamma` is `lambda_1`, `proj_in` is `merger.linear_1`);
`tools/oracle/inkling2_vision_ref.py` carries the mapping. As for the Qwen tower the loader changes the layout of the
linears only, to what `linear_prompt_bf16` reads:

| tensor | checkpoint | on the device |
|---|---|---|
| each Linear weight | `[N][K]` | transposed to `[K][N padded to 256]`, the padding zero (every N here is already a multiple of 256) |
| `patch_embedding.weight` | `[1024][1200]` | `[1216][1024]`: K padded to 1,216 (a multiple of 32) with zero rows; the host stages each patch row padded with zeros to match |
| `q_proj`, `k_proj`, `v_proj` weight and bias | 3 x `[1024][1024]`, 3 x `[1024]` | stacked into one `[1024][3072]` and one `[3072]`: columns (q, k, v) x (head, d) |
| `self_attn.out_proj.weight`, `mlp.c_proj` N | `[1024][1024]` | `[1024][1024]` |
| `mlp.c_fc.weight` | `[4096][1024]` | `[1024][4096]` |
| `mlp.c_proj.weight` | `[1024][4096]` | `[4096][1024]` |
| `proj_in.weight`, `proj_out.weight` | `[4096][4096]`, `[2304][4096]` | `[4096][4096]`, `[4096][2304]` |
| biases, norms, `ls_*.gamma` | `[n]` | as they are |
| `position_embedding` | `[1024][1024]` | as it is (the kernel resamples it a patch at a time) |
| `class_embedding`, `cls_position_embedding` | `[1024]` each | one `[1024]`, their sum rounded to bf16: the class token's row |
| a zero vector | not in the checkpoint | 4,096 bf16: the bias of the patch embed and of both projector Linears, which have none |
| RoPE `inv_freq` | not in the checkpoint | 16 floats, `1 / theta^(2j / 32)` (equal to the model's own table) |

Each tensor is an allocation of its own. The bytes, from
`tower_memory(desc, patches)` (`tests/model/inkling2/inkling_vision_plan_test.cc` recomputes them from the
shapes): one block is 25,196,544 B, 23 blocks 579,520,512 B; the embedding 2,490,368 + the position table 2,097,152 +
`ln_pre` 4,096 + the class token 2,048 + the zero vector 8,192 + `inv_freq` 64; the projector 52,428,800 B:
**636,551,232 B** (607.1 MiB).

The scratch is one allocation, the other half of `tower_memory(desc, patches)`: the residual stream (and the
projector's padded read of it), the norm output (which the attention reuses for its output) and q, k, v head-major,
10,240 bytes a row (rows padded to 256, one more row than patches for the class token), plus 64.7 MB for the GEMMs'
2,048-row chunks (fp32 sums, the MLP and projector activations, the features' staging, the patches' staging). The
patches of an image are 4 a token: 1,920 x 1,080 (1,296 tokens, 5,184 patches) 121,374,720 B, so the tower takes
757,925,952 B (722.8 MiB) on card 0; the largest image `--vision-max-pixels 4194304` takes (2,621 tokens, 10,484
patches) 173,803,520 B, 810,354,752 B in all (772.8 MiB); 65,536 patches 738,459,648 B.

### Mistral 5's vision tower

Mistral 5 Nano's 276 tensors (bf16, 3.34 GB, the same in the release and in our export) are loaded with `--vision on` by
`src/model/mistral5/tower.cc`: `vision_encoder.patch_conv` and `ln_pre`, 30 layers of `attention.{wq,wk,wv,wo}`,
`feed_forward.{w1,w2,w3}` and two norms, `pre_mm_projector_norm`, `patch_merger.merging_layer` and
`vision_language_adapter.{w_in,w_out}`. `tower_desc` first holds params.json's `vision_encoder` and `dim` to what the
kernels are built for and throws naming the field that differs. No tensor has a bias. The linears are turned as the
other towers' are, with two of them joined and one reordered:

| tensor | checkpoint | on the device |
|---|---|---|
| `attention.wq`, `wk`, `wv` | `[2048][2048]` each | one product, `[2048][6144]` |
| `feed_forward.w1`, `w3` | `[6144][2048]` each | one product, `[2048][12288]`: the gate, then what it multiplies |
| `patch_merger.merging_layer` | `[2048][8192]`, input `4 h + p` the value `h` of patch `p` | `[8192][2048]`, input `2048 p + h`: four rows of the tower behind one another |
| RoPE frequencies | not in the checkpoint | 64 floats, `10000^(-2i / 128)`: `i` even for a patch's row, then odd for its column |

### d1-Omni-2B's audio encoder

d1-Omni-2B's `model.audio_encoder.*` and `model.audio_projector.*` (115,278,144 parameters, bf16, in the checkpoint's
one `model.safetensors` beside the text model) fill the shared sound encoder
(`src/mqb/media_tower/audio/encoder.h`); the table that names them is in `src/model/d1/audio.cc`. `sound_desc` first holds
config.json's `audio_encoder_config` to what the kernels are built for (128 mel bins, 256 channels, hidden 768, a window of 32; its
`text_config`: 17 layers of 768, 8 / 4 heads, a 3-tap short convolution, norm eps 1e-5, RoPE theta 1e6, 10 `conv`
and 7 `full_attention` layer types) and throws naming the field that differs. `has_audio` is true when config.json
has `audio_encoder_config` and the checkpoint holds the downsampler's and the projector's tensors; b70-serve loads the
encoder whenever it is true, with no flag. The layout changes, to what the kernels and `linear_prompt_bf16` read:

| tensor | checkpoint | on the device |
|---|---|---|
| each linear and 1x1 convolution weight | `[N][K]` (`[N][K][1][1]`, `[N][K][1]`) | transposed to `[K][N padded to 256]`, the padding zero |
| `downsample.lin_out.weight` | `[768][4096][1]`, input index c x 16 + f (channel-major) | its columns permuted to f x 256 + c (the maps are time-major, channels innermost), then transposed |
| `downsample.conv_{in,mid,end}.weight` | `[256][1][3][3]` | fp32 `[9][256]`: tap-major (tap 3 i + j: mel tap i, time tap j), one tap's channels contiguous |
| `conv.conv.weight` (short convolution) | `[768][1][3]` | fp32 `[3][768]`, tap-major |
| `self_attn.q_proj`, `k_proj`, `v_proj` | `[768][768]`, 2 x `[384][768]` | one `[768][1536]`: columns q, k, v |
| `feed_forward.w1`, `w3` | 2 x `[1792][768]` | one `[768][3584]`, w1 and w3 interleaved in blocks of 16 columns (the SiLU epilogue's pairs) |
| norms, `q_layernorm` / `k_layernorm`, the 3x3 convolutions' biases | `[n]` | fp32 |
| `lin_mid` / `lin_end` / `lin_out` / projector biases, the projector's LayerNorm | `[n]` | bf16, as they are |
| RoPE cos / sin | not in the checkpoint | fp32 `[7680][2][48]` (a clip's most rows, padded), each value rounded to bf16 (theta 1e6 over the whole head of 96) |

The bytes are `sound_memory(desc, rows).weights`, 233.6 MB (`d1_audio_encoder_test` holds the load to it):
the 230.6 MB of the checkpoint's bf16 tensors, the fp32 taps and norms, and the RoPE table of 2.95 MB. The
`model.codebook_embedding.*` and `model.depth_decoder.*` tensors (the audio output) and the vision tower are not read.

## Muse Glimmer 1.5

`meta-models/Muse-Glimmer-1.5-30B-INT4` packs every linear as `fractional_q4` with group size 256
([03-models.md](03-models.md#muse-glimmer-15)). Its table is `src/model/muse15/tensors.h`:

- **Codes.** Each `[N, K/2]` tensor of packed 4-bit codes (`weight_packed`) is transposed into `[K/8][N]` words, 8 consecutive
  inputs a word, the first in the lowest bits. Every code is stored with its top bit flipped, as a signed 4-bit number, which
  is what the matrix engine multiplies; the kernels that need the release's codes flip it back a word at a time. Scales and
  offsets `[N, K/256]` become `[K/256][N]`, fp16.
- **Fused layers.** `q_proj`, `k_proj`, `v_proj` and `gate_proj` of the attention are one 6656 x 8704 linear, `mlp.gate_proj`
  and `mlp.up_proj` one 6656 x 39936 linear. `embed_tokens` keeps the release's rows, from which single rows are gathered.
- **Norms and RoPE.** A layer's four zero-centred norms are stored as `1 + w`, rounded to bf16 and widened to fp32, in one
  buffer; the final norm is plain `w` in fp32. The sliding layers' RoPE table (cos and sin in fp32 for all 128 dimensions,
  theta 500,000) is computed in fp32, as the release's recipe does, for every position below `--max-len`
- **Sizes.** 13.668 GB are read per token, 14.362 GB of text weights in all. A cold load of them takes ~8.5 s. The 1,309
  `model.vision_*` tensors are loaded by the tower (`src/model/muse15/tower.cc`) with `--vision on`

## Tensors that are not loaded

- `model.visual.*` without `--vision`
- `mtp.*` when the MTP head does not draft
- `*.qzeros` and `*.g_idx`, which are checked and hold constants
- the vision tower and the audio decoder of d1-Omni-2B and d1-2B
- Muse Glimmer 1.5's `model.vision_*` without `--vision on`
- Mistral 5 Nano's `vision_encoder.*`, `pre_mm_projector_norm`, `patch_merger.*` and `vision_language_adapter.*` without
  `--vision on`
