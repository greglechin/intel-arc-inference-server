# The device kernels' build list: what several folders use stands here, each folder's binaries in its own CMakeLists.txt.

# MTP speculative decoding. ON by default - it only ADDS binaries
# (the M = 2..4 verify lists at max_len 16384, the per-row GDN slot variants, the MTP
# head's own); every existing binary's command line is unchanged, and an engine without
# `--spec mtp` binds none of them.
option(B70_MTP "build the MTP verify / draft variants" ON)

# --- the verify cost at M = 5..8 ---
# Bound by:
#   src/model/qwen38/record.cc                              Qwen3.8's verify lists at M = 5..8
# delta/step.cl takes N_SLOTS (`_N8` here: the state after row m into slot (live + m) % 8, SPEC_SLOT_STRIDE one
# gdn_state) and attention/step_walk.cl M <= 8.
# Attention v2 at M = 8 holds 48 (q head, row) pairs per lane and may spill.
option(B70_VERIFY_M8 "build the M = 5..8 verify variants" ON)

# --- the DFlash drafter on the card ---
# No engine binds any of these without a drafter (DFlash's --spec dflash). The draft list and
# the projection list (mqb/speculation/kinds/dflash) bind, at z-lab/Qwen3.8-27B-DFlash2's shapes beside Qwen3.8
# (kernels::drafter::kQwen38, src/kernels/drafter/kernels.h):
#   drafter/prep.cl    drafter_prep_embed, drafter_prep_norm, drafter_prep_conv / drafter_prep_conv_add, drafter_prep_add, drafter_prep_silu_mul, drafter_prep_qkv, drafter_prep_context_store
#   drafter/attn.cl    drafter_attn_part (grid (8 kv heads, 32 blocks of 64 ring offsets)) + drafter_attn_reduce
#   drafter/topk.cl    the 16 best head logits per draft row, two stages; ids >= 248077 are masked
#   drafter/select.cl  DFlash 2's candidate-selector walk (V2), or v1's per-row pick
#   drafter/dspine_bridge.cl  DSpine's code bridge between layers: drafter_dspine_bridge_in, drafter_dspine_bridge_codes, drafter_dspine_bridge_message, drafter_dspine_bridge_out
#   drafter/project_wide.cl  the projection at prefill width: drafter_project_wide_slab_i8 / drafter_project_wide_slab_bf16, drafter_project_wide_norm, drafter_project_wide_ctx_store
# and the reused GEMVs: the drafter's linears at M = 8 (B70_VERIFY_M8's drafter shapes - built there - plus the
# context k||v at N 2048), the target's head at M = 7 rows (int8 from B70_VERIFY_M8; the bf16 head and the compact
# heads at 64k / 128k / bf16 added here). The block reads the ring (the projection's bf16 rows) and its own fp32 K / V.
option(B70_DFLASH "build the DFlash drafter variants" ON)

# --- other models' shapes ------------------------------------------
# Every binary above is built at Qwen3.8's shapes - hidden 5120, FA 24 q / 4 kv
# heads, GDN 16 k / 48 v heads - which the .cl sources bake by default. The
# host names a binary from the model descriptor (src/kernels/shape_suffix.h):
# Qwen3.8's shapes carry no suffix, so every name and
# command line here is unchanged. Another model's kernels that bake a shape
# their name does not otherwise carry are suffixed `_D<hidden>` (embedding_step),
# `_GK<k>V<v>` (delta_step*, residual_step_gated_head) and `_Q<q>KV<kv>` (attention_step_prep,
# attention_step / attention_step_reduce, attention_step_walk); GEMV / prep_res_* names carry K and N
# already. The .cl defines make those constants overridable (GDN_K_HEADS /
# GDN_V_HEADS, FA_Q_HEADS / FA_KV_HEADS); any other shape's missing binary throws
# at capture, as for any unbuilt variant.
#
# --- hidden 2048, 16 q / 2 kv heads, GDN 16 k / 32 v: the q4m shape set's reused binaries ------
# Qwen4-35B-A3B (the q4m shape set, kernels::kQwen4Moe) reuses these generic kernels at its widths: the
# blocks marked B70_Q4M build exactly the names its lists bind (B70_Q4_SET_q4m and its pool, GEMV and small-M lists;
# tests/kernels/qwen4exp_variant_names_test.cc holds the two together).
# Here the M = 1 rows: the bf16 GEMVs (a||b and the router || shared gate at {16, 16}, the bf16 head), the int8 head,
# q||k||v int4 at S2 L0, embedding_step, the GDN step and attention_step_prep at its heads.
option(B70_Q4EXP "build the Qwen3.8-Flash-Next decode variants" ON)

# --- the int8 KV cache (`--kv-cache int8`) -------------------------
# The rotkv scheme: every binary that writes or reads the int8
# cache, from one source (attention/cache_int8.cl, per-family defines as linear/prompt_int8.cl).
# A `--kv-cache bf16` engine (the default) binds none of these.
#   attention_step_prep_M<M>_KV8        the decode writer at M = 1..8 (QKV_S = 2: the main FA layers)
#   attention_step_prep_M<M>_S1_KV8     the MTP head's writer (its bf16 qkv: QKV_S = 1), B70_MTP
#   attention_step_walk_M<M>_T<TGT>_KV8   decode attention v2 over int8 + scales, the un-rotating reduce
# The prefill three are in the folders' CMakeLists.txt. Shapes are Qwen3.8's;
# another model's FA heads name a `_Q<q>KV<kv>` binary nothing builds yet.
option(B70_KV8 "build the --kv-cache int8 variants" ON)

# --- tensor parallel decode over two cards (`--parallel tp`, Qwen3.8) ---
# What a card's M = 1 decode list binds (src/model/qwen38/record.cc) at
# model::tp_card_desc's shapes - GDN 8 k / 24 v heads (conv 5120: NEGA_OFF / DTBIAS_OFF = DeltaBlock::of(5120,
# 24)'s 81920 / 82016 B), FA 12 q / 2 kv heads, MLP 8704, the head's 124160 rows:
#   linears  qkv||z 5120 x 8192 S1 L1, q||k||v 5120 x 7168 S2 L0, gate||up 5120 x 17408 S8 L0 (column-parallel: the
#            one-card cells' S, layout and GEMV_* defines); out_proj / o_proj 3072 x 5120 and down 8704 x 5120 at
#            the one-card S4, L0 with the one-card cells' defines (add_gemv_variant);
#            the int8 head 5120 x 124160; a||b is the one-card binary (128 columns, 48 real)
#   prep     residual_step_silu_mul_M1_I8704, residual_step_gated_head_M1_GK8V24; the norm pair's SP0 fold and finish are one card's
#   GDN, FA  delta_step_M1_GK8V24, attention_step_prep_M1_Q12KV2 / attention_step_walk_M1_T32_Q12KV2 and their _KV8 twins
#   cards/step.cl    cards_step (cards_step_send + cards_step_fold) per rank, cards_step_argmax per vocabulary half
#   sends    the lists bind out_proj / o_proj / down with cards_step_send as their tail (linear_step_int4 _TF, linear_rows _tf at
#            the verify rows: TP_FOLD_SEND, cards/fold_send.h - the last work-group under a chunk sends it); cards_step_send is
#            left to the 16- and 32-row lists, --deterministic's and the DFlash drafter
option(B70_TP "build the tensor-parallel decode variants" ON)

# the verify step's attention on DPAS (attention/rows.cl), in v2's blocking
# and partials, so the reduce is the attention_step_walk_M<M>_T32[_KV8] binary's attention_step_walk_reduce[_kv8] (no new reduce).
#   attention_rows_M<M>_T<TGT>       bf16 KV at the verify lists' M = 2..4 (B70_MTP) and 5..8 (B70_VERIFY_M8)
#   attention_rows_M<M>_T<TGT>_KV8   int8 KV at M = 2..8 (5..8 with B70_VERIFY_M8)
# One setting per KV form for every M (property R, the kernel's header). The capture's rule
# (src/model/qwen38/verify_attn.h) says where they bind.
option(B70_VERIFY_DPAS "build the DPAS verify attention" ON)

# linear_prompt_bf16 for a short chunk (linear/prompt_bf16_short.cl), bit-identical to the two above:
# NA 8-row blocks x NB 16-column atoms a sub-group, SN sub-groups a work-group - the two tiles
# mqb::prefill::pf_small_tile binds (A2_B2_S4 to 896 rows, A4_B2_S4 to 1024;
# tools/probe/probe_small_chunk.cc). 256 GRF where the accumulators alone fill 128 (NA x NB >= 8).
# Additive: no existing binary changes. -DB70_PF_SMALL_SWEEP=ON builds the probe's whole sweep
# (NA 1/2/4 x NB 2/4 x SN 1/2/4) instead.
option(B70_PF_SMALL_SWEEP "build every linear_prompt_bf16_short tile probe_small_chunk sweeps" OFF)

# linear_prompt_bf16_short reading the int4 weights directly (linear/prompt_int4.cl) - no bf16 slab,
# bit-identical to the slab walk. The tiles mqb::prefill::pf_q4_tile binds: plain (both
# layouts) A4_B1_S1 to 32 rows and A8_B1_S2 to 384; gate||up's SiLU form (layout 0) A1_B2_S4 to 8
# rows and A4_B2_S1 to 192 (tools/probe/probe_fused_small.cc). 256 GRF where the accumulators and
# the two groups of words fill the default 128 (NA x NB >= 4). Additive: no existing binary
# changes. -DB70_PF_Q4_SWEEP=ON builds the probe's sweep (NA 1/2/4 x NB 1/2/4 x SN 1/2/4 and NA 8
# x NB 1/2 x SN 1/2, every one plain at both layouts and, NB even, SiLU) instead.
option(B70_PF_Q4_SWEEP "build every linear_prompt_int4 tile probe_fused_small sweeps" OFF)

# --- LFM3 text model (d1-Omni-2B) one-pass prompt ---
# d1 reads its answers off one pass (no decode): one sequence a pass, at most kernels::window_text::kRows rows, every layer's
# rows before the next layer. Shared sources at LFM3's shapes, each change behind the LFM3 define (every other
# binary's command line and source unchanged): residual/step_window.cl (the norm, the sandwich's post norm + add, the attention
# prep with LFM3's gate and one-rounding RoPE, eps 1e-5), attention/prompt_window.cl (the flash over the pass's own rows: window
# 256 in the 8-row form, `set` on the full layers in the query-in-the-lane form QLANE, its 8-row form kept for the
# kernels test), embedding/prompt.cl and residual/prompt.cl's residual_prompt_fold at hidden 2048; the
# GEMMs are the shape-free linear_prompt_bf16 builds over resident bf16 slabs. New: residual/short_conv.cl, the short convolution.
option(B70_LFM3 "build the LFM3 (d1-Omni-2B) prompt-pass variants" ON)

# i8_order_defs(N OUT): GEMV_KMAJOR=1 GEMV_KMAJOR_B=<kInt8HeadKBlock> when the loader writes an int8 tensor of width N
# k-major, else nothing.
function(i8_order_defs N OUT)
  get_property(widths GLOBAL PROPERTY B70_I8_KMAJOR_WIDTHS)
  get_property(block GLOBAL PROPERTY B70_I8_KMAJOR_BLOCK)
  if(N IN_LIST widths)
    set(${OUT} GEMV_KMAJOR=1 GEMV_KMAJOR_B=${block} PARENT_SCOPE)
  else()
    set(${OUT} "" PARENT_SCOPE)
  endif()
endfunction()

# The control block (mqb::blocks::Control, src/mqb/blocks/control.h) seen as a flat
# `uint` array - the kernels that touch it index it with these. This ONE line is
# where the device side's field indices live: no `.cl` file spells a number.
# The host mirror is `kernels::ctrl_index` (src/kernels/kernels.h), which
# argmax_test static_asserts against `offsetof(mqb::blocks::Control, …)`; that the
# numbers below match is proved end to end by argmax_test / embed_gather_test,
# whose every assertion reads or writes a *named struct field*.
set(CTRL_DEFINES CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=2 CTRL_OUT=10 CTRL_DEBUG=18)
# Qwen4's M-RoPE (src/kernels/attention/mrope.h; a shape set built with MR below): the section ends over the 32 rotary frequencies
# (mrope_section [11, 11, 10]: h at i % 3 == 1 below 33, w at i % 3 == 2 below 30), the indexer's block, and
# mqb::blocks::Control::rope_shift's word (the decode forms' shift; control.h's static_assert on offsetof(Control,
# rope_shift) holds it at 192). MROPE_DECODE_DEFINES: the decode, verify and wide forms; MROPE_ROWS_DEFINES: the prompt
# pass's, which read each row's positions from a last argument.
set(MROPE_DECODE_DEFINES MROPE=1 CTRL_SHIFT=192 MROPE_H_END=33 MROPE_W_END=30 MROPE_BLK=4)
set(MROPE_ROWS_DEFINES MROPE=1 MROPE_ROWS=1 MROPE_H_END=33 MROPE_W_END=30 MROPE_BLK=4)
# Inkling's row steps (several requests): the row table's words (mqb::blocks::BatchRow) its kernels read - BROW_ACC a run's
# accepted rows at its commit (BatchRow::pad[0]).
set(INK_BROW_DEFINES BATCH_ROWS=1 BROW_WORDS=8 BROW_POS=0 BROW_KVB=1 BROW_SLOT=4 BROW_ACC=6)
# the positions a KV page of the sequence slots holds (the _PG<page> twins, below and in prefill/).
set(KV_PAGE 2048 CACHE INTERNAL "positions a KV page holds; must equal mqb::mnemosyne::kKvPage and kernels::kKvPage")
set(DFLASH_BUILT OFF)
if(B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  set(DFLASH_BUILT ON)
endif()
set(B70_Q4_SHAPES "q4d;q4m" CACHE STRING "the qwen4_exp shape sets built beside Flash-Next")
set(B70_Q4M OFF)
if(B70_Q4EXP AND "q4m" IN_LIST B70_Q4_SHAPES)
  set(B70_Q4M ON)
endif()

# --- the one-card 32- and 64-row verify lists (deep prompt-lookup runs), bf16 KV ---
# Ids through Control::deep_cur / deep_out (CTRL_CUR 64 / CTRL_OUT 128). The attention is
# the 16-row line (PAIR PVX 8 PVR 2) in row chunks of 16 (RCHUNK: grid dimension 0, a block's
# chunks side by side) with attention_step_walk's reduce alone at the
# list's rows; the linears are linear_rows_wide's rows at 32 / 64; the rest the 16-row list's per-row builds at W.
set(DEEP_W 32 64)
# The drafter split over both cards (a block drafter in halves; kernels::drafter::kQwen38Tp): a card's draft and
# projection lists at its half shapes - 16 q / 4 kv heads, the MLP's 8704, its vocabulary half of the candidate head:
#   drafter_prep (plain and FOLD)   at I 8704, Q16KV4 (drafter_prep_qkv, drafter_prep_silu_mul, drafter_prep_context_store; the rest is the hidden's)
#   drafter_project_wide              the prompt's tapped rows into the card's ring half at prefill width (KV4)
#   drafter_attn                   the DPAS part (KS 4) and its reduce (the H1 B4 binary) at 16 / 4 heads
#   drafter_candidate              a half's top C of its candidate rows (N 124160; card 1's real rows end at 123917)
#   drafter_rerank                 against the card's int8 head half, its ids offset by the half's first (ID_BASE)
#   cards/step.cl                     cards_step_send + cards_step_sum at M 8 per rank: the all-reduce after o and down, the sum in fp32 into
#                             the conv's finish side - S1 (linear_rows_int8's one slice) and S4 (the int4 grid split-K)
# The linears: kernels::linear::kSmallMTuning's rows (the small-M GEMM block below).
set(DFLASH_TP_BUILT OFF)
if(B70_TP AND B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  set(DFLASH_TP_BUILT ON)
endif()
set(_muse_verify_kernels)
# Muse Glimmer 1.5 two-card tensor parallel (`--parallel tp`): per-card widths Q=16, KV=1, INTER=9984, VOCAB=101024;
# DFlash 2 drafter splits to Q=16, KV=4, INTER=9984 with fused P2P mailbox conv-add and GPU top-16 merge -> drafter_select.
set(_muse_tp_kernels)

# --- Qwen3.8-Flash-Next's DFlash 2 drafter ---
# incoai/Qwen3.8-Flash-Next-DFlash2 (kernels::drafter::kFlashNext): hidden 2560, 32 / 8 heads x
# 128, FF 7680, block 8, the 2048 window over a 2048-slot ring, conv group 16 x 2 taps, selector rank 256, the target's
# 248320-row head. Built here: drafter_prep and drafter_project_wide at its hidden and MLP, the drafter's bf16 linears at M 8 and
# the target's head at the 7 draft rows (its int8 and int4 linears are the linear_rows block's below); bound by name from block: drafter_attn (Qwen3.8's drafter has the same
# 32 / 8 x 128 attention), drafter_topk over the 248077 tokens, drafter_select's V2 walk at rank 256.
set(DFLASH_Q4_BUILT OFF)
if(B70_Q4EXP AND B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  set(DFLASH_Q4_BUILT ON)
endif()

# --- the DSpark drafter ---
# src/kernels/drafter/kernels.h kDSpark, dspark_draft_variants: drafter/prep.cl at H 2560, Q20 / KV4, FF 6144, RING 2048,
# VOCAB 128000; drafter/attn.cl CAUSAL=1 (`_C`); drafter/topk.cl over 128000 rows of which 127998 are tokens; drafter/select.cl's V2
# walk at RANK 256 over 128000 codebook rows (the Markov head); linear_step_bf16 at M 8 for its linears and the head at the 7
# draft rows (linear_step_int8 / linear_step_bf16). A name some other block already builds is skipped.
set(DSPARK_DRAFTER OFF)
if(B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  set(DSPARK_DRAFTER ON)
endif()

# --- The qwen4_exp shape sets ---
# The q4_ sources' shapes are #ifndef defines whose defaults are Flash-Next's. A shape set (kernels::ShapeSet, the host half)
# builds the q4_ family binaries whose shapes differ from Flash-Next's, each name carrying the shapes it differs by
# (sparse_attention_select _H<idx heads>[D<dim>]; q4_hc / drafter_mtp_fuse / the HC fin _D<hidden>[L<low rank>]; q4_ple / embedding_ngram_prompt
# _D<hidden>P<heads>x<dim>; the attention _Q<q>KV<kv>; the MoE and the route are already named by their shapes); a
# binary whose shapes are Flash-Next's is the blocks' above and is not built again, and one two sets share is built
# once (q4_set_kernel). The reused binaries (linear_step_int4, linear_step_bf16, the GDN chain, the attention prep, the prompt pass's
# slabs) take Qwen3.8-27B's builds at hidden 5120 and the hidden-2048 blocks' (B70_Q4M) at 2048.
# B70_Q4_SHAPES lists the sets built (kernels::kShapeSets):
#   q4d   the dense Qwen4: hidden 5120, 24 / 4 heads, GDN 16 / 48, the 16 x 256 indexer, the dense MLP
#         at 17408 (Qwen3.8-27B's cells), no PLE, silu
#   q4m   Qwen4-MoE at Qwen4-35B-A3B's widths: hidden 2048, 16 / 2 heads, GDN 16 / 32, 256 experts top 8 x 512,
#         HC low rank 256, PLE 16 x 128, the 4 x 128 indexer
# Each set's GLOBAL PROPERTY B70_Q4_SET_<set> names every binary its one-card lists bind (kernels::qwen4exp
# decode / verify at M 1..4 / the 16-row list / draft / the prompt pass and its head pass at 2048, 4096 and 8192 rows / the
# int8 walk; the linear_rows rows are the small-M block's) - tests/kernels/qwen4exp_variant_names_test.cc holds the two
# together.
# (B70_Q4_SHAPES is declared above, with the hidden-2048 blocks that build what q4m reuses.)
# Q4_SET (the caller's): the set whose list a name joins.
function(q4_set_bind NAME)
  set_property(GLOBAL APPEND PROPERTY B70_Q4_SET_${Q4_SET} ${NAME})
endfunction()
# a set's own binary: declared once (two sets may share it), and bound by the set
function(q4_set_kernel NAME)
  q4_set_bind(${NAME})
  get_property(_done GLOBAL PROPERTY B70_Q4_SET_KERNELS)
  if(NAME IN_LIST _done OR TARGET kernel_${NAME})
    return()
  endif()
  set_property(GLOBAL APPEND PROPERTY B70_Q4_SET_KERNELS ${NAME})
  add_ocloc_kernel(${NAME} ${ARGN})
endfunction()
# a MoE set's form making an operand from fp32 (mqb/prefill/fp32_operands.h; a dense set's walk makes none): bound
# by a MoE set, test-only in a dense one
function(q4_set_moe_kernel NAME)
  if(E GREATER 0)
    q4_set_kernel(${NAME} ${ARGN})
  else()
    q4_set_test_kernel(${NAME} ${ARGN})
  endif()
endfunction()
# a binary only the kernels test runs (the bf16 comparison forms): declared once, bound by no list
function(q4_set_test_kernel NAME)
  get_property(_done GLOBAL PROPERTY B70_Q4_SET_KERNELS)
  if(NAME IN_LIST _done OR TARGET kernel_${NAME})
    return()
  endif()
  set_property(GLOBAL APPEND PROPERTY B70_Q4_SET_KERNELS ${NAME})
  add_ocloc_kernel(${NAME} ${ARGN})
endfunction()
# kernels/shape_suffix.h: the reused sources' names are Qwen3.8-27B's at its shapes, a suffix off them
function(q4_reused_suffixes HIDDEN QH KVH GK GV)
  set(_hs "")
  if(NOT HIDDEN EQUAL 5120)
    set(_hs _D${HIDDEN})
  endif()
  set(_gs "")
  if(NOT (GK EQUAL 16 AND GV EQUAL 48))
    set(_gs _GK${GK}V${GV})
  endif()
  set(_fs "")
  if(NOT (QH EQUAL 24 AND KVH EQUAL 4))
    set(_fs _Q${QH}KV${KVH})
  endif()
  set(_hs "${_hs}" PARENT_SCOPE)
  set(_gs "${_gs}" PARENT_SCOPE)
  set(_fs "${_fs}" PARENT_SCOPE)
endfunction()

# The up-mix _KR forms' sub-groups over the low rank's 32-k groups (kernels::residual::up_mix_kr_ksl): one a group up
# to 16 groups, else one every two (a work-group of at most 1024: q4d's 640 has 20 groups, 10 sub-groups). Past 16
# groups each sub-group holds two groups' weights and activations (UP_NG 2): at the 16-row list 64 activation floats a
# lane where Flash-Next's build holds 32, and 89 KB of SLM against its 47 - unmeasured (spills at 128 GRF possible);
# qwen4exp_kernels_test --shapes q4d --bench-hc-rows checks it bitwise and times it.
function(q4_up_mix_kr_ksl LOW OUT)
  math(EXPR _g "${LOW} / 32")
  if(_g GREATER 16)
    math(EXPR _r "${LOW} % 64")
    if(NOT _r EQUAL 0)
      message(FATAL_ERROR "q4_up_mix_kr_ksl: a low rank past 512 is built in whole 64-k pairs of groups (LOW ${LOW})")
    endif()
    math(EXPR _g "${LOW} / 64")
  endif()
  set(${OUT} ${_g} PARENT_SCOPE)
endfunction()
# A MoE set's tensor-parallel card (`--parallel tp`; model::q4_tp_card's halves, Flash-Next's tensor-parallel blocks at
# the set's widths): the decode and verify lists (M 1..4, each rank) and the prompt pass's card walk at 2048 / 4096 rows.
# GLOBAL PROPERTY B70_Q4_SET_TP_<set> names every binary kernels::tp_decode_variants / tp_prefill_variants /
# pf_int8_variants (the card) bind beyond the set's one-card ones - tests/kernels/qwen4exp_variant_names_test.cc holds
# them together, the 16- and 8-row lists' too (the engine's marker for each is a set name).
function(q4_tp_kernel NAME)
  set_property(GLOBAL APPEND PROPERTY B70_Q4_SET_TP_${Q4_SET} ${NAME})
  get_property(_done GLOBAL PROPERTY B70_Q4_SET_KERNELS)
  if(NAME IN_LIST _done OR TARGET kernel_${NAME})
    return()
  endif()
  set_property(GLOBAL APPEND PROPERTY B70_Q4_SET_KERNELS ${NAME})
  add_ocloc_kernel(${NAME} ${ARGN})
endfunction()
function(q4_tp_bind NAME)
  set_property(GLOBAL APPEND PROPERTY B70_Q4_SET_TP_${Q4_SET} ${NAME})
endfunction()

# --- The qwen4_exp shape sets on the KV page pool (`--max-num-seqs`) ---
# Each paged twin is its contiguous binary's command line (as add_ocloc_kernel recorded it) plus
# -DKV_PAGED, named kernels::kv_paged's `_PG<page>` - the pool block's rule above, at a set's heads: the decode / verify
# rows 1..4, the 16-row list and a drafter's 8-row lists 5..8 where the set builds them (attention_step_prep, its MTP head's _S1,
# sparse_attention_step, the indexer), the prompt pass's indexer at
# its chunk widths (2048, 4096, 8192), its writer, dense flash and sparse flash, the MTP head's kv-only writer, and a MoE set's
# tensor-parallel card at half the heads (rows 1..4 and 16); with KV8 (a MoE set, B70_KV8) each of those writers and readers'
# int8 KV form too (the prompt pass's writer and sparse flash also as _I8S). A twin another block builds (a shared
# name) is that block's. B70_Q4EXP_POOL_KERNELS_<set> lists the set's (tests/kernels/qwen4exp_pool_names_test.cc).
function(add_paged_twin NAME PROP)
  set(_n ${NAME}_PG${KV_PAGE})
  set_property(GLOBAL APPEND PROPERTY ${PROP} kernel_${_n})
  if(TARGET kernel_${_n})
    return()
  endif()
  get_property(_a GLOBAL PROPERTY B70_OCLOC_ARGS_${NAME})
  if(NOT _a)
    message(FATAL_ERROR "add_paged_twin(${NAME}): no add_ocloc_kernel line builds it")
  endif()
  cmake_parse_arguments(P "" "SOURCE" "DEFINES;DEPENDS;OPTIONS;INTERNAL_OPTIONS" ${_a})
  add_ocloc_kernel(${_n} SOURCE ${P_SOURCE} DEFINES ${P_DEFINES} KV_PAGED=${KV_PAGE} OPTIONS ${P_OPTIONS}
                   INTERNAL_OPTIONS ${P_INTERNAL_OPTIONS})
endfunction()
# The list over several requests' verifies at a list's rows: NAME's paged twin over every run in one launch, its
# command line + RUNS=<N> (N 4, 8 for a tp card's 32-row list, 16 for its 64-row one; the segment table: attention/step.cl /
# attention/cache_int8.cl's attention_step_prep, sparse_attention/select.cl's and sparse_attention/step.cl's RUNS, src/kernels/runs_table.h), as NAME_RUNS<N>_PG<page>. With
# FROM (sparse_attention_select's 4-row decode form): FROM's command line at NAME's rows. A twin another block builds (a shared name)
# is that block's.
function(add_runs_twin NAME PROP N)
  set(_n ${NAME}_RUNS${N}_PG${KV_PAGE})
  set_property(GLOBAL APPEND PROPERTY ${PROP} kernel_${_n})
  if(TARGET kernel_${_n})
    return()
  endif()
  set(_from ${NAME})
  if(ARGC GREATER 3)
    set(_from ${ARGV3})
  endif()
  get_property(_a GLOBAL PROPERTY B70_OCLOC_ARGS_${_from})
  if(NOT _a)
    message(FATAL_ERROR "add_runs_twin(${_from}): no add_ocloc_kernel line builds it")
  endif()
  cmake_parse_arguments(P "" "SOURCE" "DEFINES;DEPENDS;OPTIONS;INTERNAL_OPTIONS" ${_a})
  if(ARGC GREATER 3)
    string(REGEX MATCH "_M([0-9]+)_" _m ${NAME})
    list(FILTER P_DEFINES EXCLUDE REGEX "^M=")
    list(APPEND P_DEFINES M=${CMAKE_MATCH_1})
  endif()
  add_ocloc_kernel(${_n} SOURCE ${P_SOURCE} DEFINES ${P_DEFINES} KV_PAGED=${KV_PAGE} RUNS=${N} OPTIONS ${P_OPTIONS}
                   INTERNAL_OPTIONS ${P_INTERNAL_OPTIONS})
endfunction()

# The row steps of 9..16 rows (model::inkling2::kStepRows: three or four decoding requests' rows, a run at most 8): the
# controllers (linear_step_bf16's DPAS on two operands), the fused projections, the taps (linear_step_int8), o_proj and the head
# (linear_rows_int8), the experts' row form (the union an item an expert a window of 8 rows), the argmax
# and the embedding with the ids in Control::wide_cur / wide_out (CTRL_CUR 32 / CTRL_OUT 48: every other list keeps the
# 8-id fields). A row's values are its one-row and 8-row builds'.
set(INK_WIDE_CTRL_DEFINES CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=32 CTRL_OUT=48 CTRL_DEBUG=18)
# --- Qwen4-35B-A3B's DFlash 2 drafter ---
# RadixArk/Qwen4-35B-A3B-Dflash2 (kernels::drafter::kQwen4Moe): hidden 2048, 16 / 2 heads x
# 128, FF 6144, block 8, the 2048 window over a 2048-slot ring, causal inside the block, conv group 16 x 2 taps, selector
# rank 256, the target's 248320-row head. Built here (after the shape sets: q4m's): drafter_prep and drafter_project_wide at its
# hidden, MLP and heads; the attention's H1 / B4 reduce with CAUSAL=1 and the KS 2 DPAS part (2D reads, 256 GRF) at its
# 8 q heads a kv head; drafter_rerank at K 2048; the taps kernel at hidden 2048; the int8 linears at the block's 8 rows
# (kSmallMTuning's kQwen4Moe rows; 2048 x 512 and the 2-bit head at 7 rows are the hidden-2048 head block's builds). drafter_select and
# drafter_candidate are Qwen3.8's (the same vocabulary).
set(DFLASH_Q4M_BUILT OFF)
if(DFLASH_Q4_BUILT AND B70_Q4M)
  set(DFLASH_Q4M_BUILT ON)
endif()

# The widths a shape set's names and defines are made of, in the caller's scope: every folder's add_<folder>_shape_set_tp
# starts with them.
macro(q4_shape_set_tp_widths)
  set(ROWS 1)
  if(B70_MTP)
    set(ROWS 1 2 3 4)
  endif()
  math(EXPR _gk "${GK} / 2")
  math(EXPR _gv "${GV} / 2")
  math(EXPR _qh "${QH} / 2")
  math(EXPR _kvh "${KVH} / 2")
  math(EXPR _i "${INTER} / 2")
  math(EXPR _gu "2 * ${_i}")
  math(EXPR _qkvz "(2 * ${_gk} + ${_gv}) * 128 + ${_gv} * 128")
  math(EXPR _qkvg "2 * ${_qh} * 256 + 2 * ${_kvh} * 256")
  math(EXPR _q "${_qh} * 256")
  math(EXPR _z "${_gv} * 128")
  math(EXPR _gqa "${_qh} / ${_kvh}")
  math(EXPR _fold "${HIDDEN} / 128")   # kernels::cards::tp_fold_g
  # the card's GDN small block (its heads' conv rows, then NegA and dt_bias) and one layer's pending rows
  math(EXPR _conv "(2 * ${_gk} + ${_gv}) * 128 * 4")
  math(EXPR _dtb "${_conv} + ${_gv}")
  math(EXPR _pend "64 * (${_gk} + ${_gv}) * 128 * 2 + 64 * ${_gv} * 2 * 4")
  set(_gh GDN_K_HEADS=${_gk} GDN_V_HEADS=${_gv})
  set(_gs _GK${_gk}V${_gv})
  set(_fa FA_Q_HEADS=${_qh} FA_KV_HEADS=${_kvh})
  set(_ft _Q${_qh}KV${_kvh})
  set(_sig "")
  set(_sigd "")
  if(NOT SILU)
    set(_sig _SIG)
    set(_sigd GDN_GATE_SIGMOID=1)
  endif()
  set(_h _D${HIDDEN})   # kernels::hc_tag
  set(_hd HIDDEN=${HIDDEN})
  if(NOT LOW EQUAL 320)
    set(_h _D${HIDDEN}L${LOW})
    list(APPEND _hd LOW=${LOW})
  endif()
  set(_moe E${E}_T${K}_D${HIDDEN}_I${_i})
  set(_md MOE_E=${E} MOE_K=${K} HIDDEN=${HIDDEN} INTER=${_i} UP_KS=4 DN_KS=1 SHARED_BF16=0 MOE_TP_PART=1)
  set(_tph "")   # the head half's linear_rows_int8 knobs (kernels::linear::kSmallMTuning): the in-work-group split past hidden 2048
  if(NOT HIDDEN EQUAL 2048)
    set(_tph _wg)
  endif()
endmacro()

# The widths a shape set's names and defines are made of, in the caller's scope: every folder's add_<folder>_shape_set
# starts with them.
macro(q4_shape_set_widths)
  set(ROWS 1)
  set(WIDE "")
  if(B70_MTP)
    set(ROWS 1 2 3 4)
    if(B70_VERIFY_M8)
      set(WIDE 16)
      if(E GREATER 0)   # a MoE set's 8-row lists (M 5..8: a DFlash drafter's up to 7 drafts; q4d has no drafter)
        set(WIDE 5 6 7 8 16)
      endif()
    endif()
  endif()
  set(CHUNKS 2048 4096 8192 16384)   # kernels::kPfC, kPfCWide, model::qwen4::kPfCLong, kPfCMax
  set(_wc CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=32 CTRL_OUT=48 CTRL_DEBUG=18)   # the 16-row list's Control slots
  math(EXPR _hcn "4 * ${HIDDEN}")
  math(EXPR _dr "(${LOW} + 4 + 15) / 16 * 16")   # kernels::residual::hc_down_rows
  math(EXPR _qkvz "(2 * ${GK} + ${GV}) * 128 + ${GV} * 128")
  math(EXPR _qkvg "2 * ${QH} * 256 + 2 * ${KVH} * 256")
  math(EXPR _zn "${GV} * 128")
  math(EXPR _gqa "${QH} / ${KVH}")
  math(EXPR _idx_n "(${IDXH} + 1) * ${IDXD}")
  math(EXPR _idx_ld "(${_idx_n} + 255) / 256 * 256")   # model::qwen4::pf_ld
  math(EXPR _pend "64 * (${GK} + ${GV}) * 128 * 2 + 64 * ${GV} * 2 * 4")   # kernels::delta::gdn_pend_layer_bytes
  # the GDN small block's offsets in floats (mqb/blocks/delta_block.h): NegA after the conv rows' 4 taps
  math(EXPR _conv "(2 * ${GK} + ${GV}) * 128 * 4")
  math(EXPR _dtb "${_conv} + ${GV}")
  set(_gdn ${CTRL_DEFINES} NEGA_OFF=${_conv} DTBIAS_OFF=${_dtb})
  if(NOT (GK EQUAL 16 AND GV EQUAL 48))
    list(APPEND _gdn GDN_K_HEADS=${GK} GDN_V_HEADS=${GV})
  endif()
  q4_reused_suffixes(${HIDDEN} ${QH} ${KVH} ${GK} ${GV})
  set(_gh "")
  if(NOT (GK EQUAL 16 AND GV EQUAL 48))
    set(_gh GDN_K_HEADS=${GK} GDN_V_HEADS=${GV})
  endif()
  set(_fh "")
  if(NOT (QH EQUAL 24 AND KVH EQUAL 4))
    set(_fh FA_Q_HEADS=${QH} FA_KV_HEADS=${KVH})
  endif()
  set(_sig "")
  set(_sigd "")
  if(NOT SILU)
    set(_sig _SIG)
    set(_sigd GDN_GATE_SIGMOID=1)
  endif()
  # the family tags (kernels::hc_tag / attn_tag / ple_tag / qsa_tag)
  set(_h "")
  set(_hd HIDDEN=${HIDDEN})
  if(NOT (HIDDEN EQUAL 2560 AND LOW EQUAL 320))
    set(_h _D${HIDDEN})
    if(NOT LOW EQUAL 320)
      set(_h _D${HIDDEN}L${LOW})
      list(APPEND _hd LOW=${LOW})
    endif()
  endif()
  set(_a "")
  if(NOT (QH EQUAL 24 AND KVH EQUAL 2))
    set(_a _Q${QH}KV${KVH})
  endif()
  set(_aq Q4_Q_HEADS=${QH} Q4_KV_HEADS=${KVH} GQA=${_gqa})
  set(_qt "")
  set(_qsa_defs "")
  if(NOT (IDXH EQUAL 4 AND IDXD EQUAL 128))
    set(_qt _H${IDXH})
    set(_qsa_defs IDX_HEADS=${IDXH} IDX_N=${_idx_n})
    if(NOT IDXD EQUAL 128)   # the head width, its norm offset (the QSA small block, model::qwen4::q4_qsa_small) and sqrt
      math(EXPR _kno "512 + ${IDXD}")
      if(NOT IDXD EQUAL 256)
        message(FATAL_ERROR "a shape set: the indexer is built at 128 or 256 dims (IDX_DIM ${IDXD})")
      endif()
      list(APPEND _qsa_defs IDX_DIM=${IDXD} IDX_KNORM_OFF=${_kno} SQRT_IDX=16.0f)
      set(_qt _H${IDXH}D${IDXD})
    endif()
  endif()
  math(EXPR _ksl "${LOW} / 32 % 5")   # kernels::residual::up_mix_ksl: 5 sub-groups where they divide the k-groups, else 4
  if(_ksl EQUAL 0)
    set(_ksl 5)
  else()
    set(_ksl 4)
  endif()
  q4_up_mix_kr_ksl(${LOW} _kgs)
  math(EXPR _pld "(${_dr} + 255) / 256 * 256")   # kernels::residual::pf_hc_down_ld: the prompt pass's down pitch
  math(EXPR _rn "(${E} + 1 + 15) / 16 * 16")
  # experts_step_table_route: two experts a lane while that leaves TOP_K + 1 sub-groups for the threshold, else one (ROUTE_EPL 1: 256
  # experts top 8 - 256 lanes); the name's _L is the lanes
  if(E GREATER 0)
    math(EXPR _lanes "${E} / 2")
    math(EXPR _route_ng "${_lanes} / 16")
    set(_epl "")
    if(NOT _route_ng GREATER K)
      set(_lanes ${E})
      set(_epl ROUTE_EPL=1)
    endif()
    set(_moe E${E}_T${K}_D${HIDDEN}_I${INTER})
    # the in-work-group K splits (kernels::ShapeSet::moe_up_ks / moe_dn_ks): q4m's 2 / 1, else 4 / 2
    if(E EQUAL 256 AND HIDDEN EQUAL 2048)
      set(_md MOE_E=${E} MOE_K=${K} HIDDEN=${HIDDEN} INTER=${INTER} UP_KS=2 DN_KS=1)
    else()
      set(_md MOE_E=${E} MOE_K=${K} HIDDEN=${HIDDEN} INTER=${INTER} UP_KS=4 DN_KS=2)
    endif()
  endif()
  set(_p "")
  if(PLEH GREATER 0)
    set(_p _D${HIDDEN}P${PLEH}x${PLED})
    math(EXPR _hpn "${PLEH} / 2")
    math(EXPR _plee "${PLEH} * ${PLED}")
    math(EXPR _plekv "${_hcn} + ${HIDDEN}")
    set(_ple_defs HIDDEN=${HIDDEN} HEADS=${PLEH} DIM=${PLED} HEADS_PER_NGRAM=${_hpn})
  endif()
endmacro()

# What the kernels include that take any number of rows in one binary: their grid says how many, and a decode list, several
# requests' rows, a draft tree's and (the residual, the delta net, the token attention) a prompt's chunk run the same code.
set(_any_rows_h ${CMAKE_CURRENT_SOURCE_DIR}/fp8_round.h ${CMAKE_CURRENT_SOURCE_DIR}/row_words.h
                ${CMAKE_CURRENT_SOURCE_DIR}/cards/crossing.h ${CMAKE_CURRENT_SOURCE_DIR}/cards/mail.h
                ${CMAKE_CURRENT_SOURCE_DIR}/experts/clamped_relu.h ${CMAKE_CURRENT_SOURCE_DIR}/experts/fp4.h)

# The folders. A list several of them add to is a global property (set_property APPEND).
foreach(_folder support embedding linear residual delta sparse_attention attention experts head cards drafter media)
  include(${CMAKE_CURRENT_SOURCE_DIR}/${_folder}/CMakeLists.txt)
endforeach()

# The targets some tests depend on, by the lists the folders add to
foreach(_list B70_MUSE_DFLASH_KERNELS B70_MUSE_GEMV_KERNELS B70_MUSE_POOL_KERNELS B70_MUSE_TP_KERNELS B70_MUSE_VERIFY_KERNELS B70_VISION_KERNELS)
  get_property(_targets GLOBAL PROPERTY ${_list})
  set(${_list} ${_targets} CACHE INTERNAL "device binaries")
endforeach()

# A generated table a folder (kernels/<folder>/variants.h) and one a set of names bound together (kernels/sets/<set>.h)
foreach(_folder support embedding linear residual delta sparse_attention attention experts head cards drafter media)
  b70_write_variant_table(${_folder})
endforeach()
b70_write_variant_set(dflash kDflash B70_DFLASH_KERNELS)
b70_write_variant_set(tp kTp B70_TP_KERNELS)
b70_write_variant_set(inkling kInkling B70_INKLING_KERNELS)
b70_write_variant_set(inkling_prompt kInklingPrompt B70_INKLING_PREFILL_KERNELS)
b70_write_variant_set(lfm3 kLfm3 B70_LFM3_KERNELS)

# ==== Extra kernel forms ====
# A folder kernels-extra/ at the tree's root, when present, adds forms through its CMakeLists.txt:
# add_extra_form(<variant> SOURCE <file>) builds <variant>'s own command line (its defines and options) from another
# source as extra_<variant>. kernels::path() loads extra_<variant>.bin where it is built in
# place of <variant>.bin: the same entries and arguments, every output byte the same.
function(add_extra_form NAME)
  cmake_parse_arguments(X "" "SOURCE" "" ${ARGN})
  get_property(_a GLOBAL PROPERTY B70_OCLOC_ARGS_${NAME})
  if(NOT _a OR NOT X_SOURCE)
    message(FATAL_ERROR "add_extra_form(${NAME}): needs a variant an add_ocloc_kernel line builds, and SOURCE")
  endif()
  cmake_parse_arguments(P "" "SOURCE" "DEFINES;DEPENDS;OPTIONS;INTERNAL_OPTIONS" ${_a})
  add_ocloc_kernel(extra_${NAME} SOURCE ${X_SOURCE} DEFINES ${P_DEFINES} DEPENDS ${P_DEPENDS} OPTIONS ${P_OPTIONS}
                   INTERNAL_OPTIONS ${P_INTERNAL_OPTIONS})
  add_dependencies(kernel_${NAME} kernel_extra_${NAME})   # whatever builds the variant builds its extra form
  # <kernel dir>/extra_forms.txt: one line a variant with an extra form, "<variant> <its source, from the tree root>",
  # so a check can tell when a change to a source is only ever run through its extra form (B70_EXTRA_KERNELS=0 runs it)
  get_filename_component(_s "${P_SOURCE}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
  file(RELATIVE_PATH _s "${CMAKE_SOURCE_DIR}" "${_s}")
  file(APPEND "${B70_KERNEL_DIR}/extra_forms.txt" "${NAME} ${_s}\n")
endfunction()
file(REMOVE "${B70_KERNEL_DIR}/extra_forms.txt")
if(EXISTS "${CMAKE_SOURCE_DIR}/kernels-extra/CMakeLists.txt")
  add_subdirectory("${CMAKE_SOURCE_DIR}/kernels-extra" "${CMAKE_BINARY_DIR}/kernels-extra")
endif()
