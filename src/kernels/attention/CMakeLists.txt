# The binaries of attention/: attention over the key-value cache: decode steps, row lists and the prompt pass.
# Included by src/kernels/CMakeLists.txt, whose builders and shared settings it uses.

# BROW_SHIFT: the row table's shift word (mqb::blocks::BatchRow::shift; kernels::batch_row::kShift), what the `_ROWS` builds with
# MROPE rope each row at beside its position.
set(MROPE_BROW_DEFINES BROW_SHIFT=7)
# add_mr_twin(NAME MR_NAME ROWS_FORM): the M-RoPE build of kernel NAME, named MR_NAME, from NAME's command line (as
# add_ocloc_kernel recorded it) plus the MROPE defines of the form it is: ROWS_FORM 0 the decode, verify and wide builds
# (MROPE_DECODE_DEFINES, and with `_ROWS` the row table's shift word), 1 the prompt pass's (MROPE_ROWS_DEFINES). A twin
# another block builds (q4_set_kernel's, the same command line) is that block's. Where NAME is a row of a kernel table
# (b70_variant) the twin is a row of it too: an engine binds NAME without a vision tower and MR_NAME with one.
function(add_mr_twin NAME MR_NAME ROWS_FORM)
  if(NOT TARGET kernel_${MR_NAME})
    get_property(_a GLOBAL PROPERTY B70_OCLOC_ARGS_${NAME})
    if(NOT _a)
      message(FATAL_ERROR "add_mr_twin(${NAME}): no add_ocloc_kernel line builds it")
    endif()
    cmake_parse_arguments(P "" "SOURCE" "DEFINES;DEPENDS;OPTIONS" ${_a})
    if(ROWS_FORM)
      set(_d ${MROPE_ROWS_DEFINES})
    else()
      set(_d ${MROPE_DECODE_DEFINES})
      if(NAME MATCHES "_ROWS")
        list(APPEND _d ${MROPE_BROW_DEFINES})
      endif()
    endif()
    add_ocloc_kernel(${MR_NAME} SOURCE ${P_SOURCE} DEFINES ${P_DEFINES} ${_d}
                     DEPENDS ${P_DEPENDS} ${B70_KERNEL_SRC_DIR}/attention/mrope.h OPTIONS ${P_OPTIONS})
  endif()
  get_property(_t GLOBAL PROPERTY B70_VARIANT_TABLE_OF_${NAME})
  get_property(_tm GLOBAL PROPERTY B70_VARIANT_TABLE_OF_${MR_NAME})
  if(_t AND NOT _tm)
    list(GET _t 0 _folder)
    list(GET _t 1 _set)
    b70_variant(${_folder} SET ${_set} NAME ${MR_NAME})
  endif()
endfunction()

# attn: the decode-attention trio (attention_step_prep / attention_step / attention_step_reduce) - the
# 16 full-attention layers. Three entry points in one file, so each binary
# carries all three and the runtime loads the one it asked for (residual/step.cl's
# pattern). Two things vary:
#
#   * `M`, as everywhere - the tokens in flight;
#   * `MAXLEN`, which `attention_step` and `attention_step_reduce` need because
#     `attn_part` is strided `[24][MAXLEN/ATTN_BLOCK][M][258]` (the *grid* comes
#     from `buffers.max_len` at capture, but the stride has to be a compile-time
#     constant). `attention_step_prep` touches no `max_len`-shaped array - it indexes the
#     KV caches by absolute position - so its variants carry no `L`.
#
# ATTN_BLOCK - KV positions per `attention_step` work-group - is the third, and it
# is here rather than as a literal in attention/step.cl because the HOST has to know it
# too: `model::q38::DecodeBuffers::kAttnBlock` sizes `attn_part` and sets
# `attention_step`'s grid, and nothing can check the two against each other. So it
# goes in the NAME on both sides (`attention_step_M1_L16384_B64`,
# `kernels::attention::attn_decode_variant`) exactly as `residual_step_fold`'s `G` does above:
# a host that disagrees names a binary that does not exist and throws at
# capture, instead of striding `attn_part` at one size while the kernel writes
# it at another. `attention_step_prep` does not block, so it carries no `B` either.
#
# 64 positions a block: a smaller block shortens a work-group's serial walk, but doubles `attn_part` and
# `attention_step_reduce`'s merge steps each time it halves, which takes back the gain below 64.
#
# Both compiled lengths use it; there is no mixed-block build, because
# `kAttnBlock` is one number for the whole engine.
#
# `CACHE INTERNAL` (which implies FORCE, so editing the line still takes effect
# on the next configure) rather than a plain `set`: tests/CMakeLists.txt is a
# SIBLING directory scope and would not otherwise see it, and it must, because
# attn_test's `add_dependencies` names the very binaries this number names.
#
# **This is one of THREE homes for the number** -- here,
# `model::q38::DecodeBuffers::kAttnBlock` (src/model/qwen38/buffers.h) and
# `attn_ref::kBlock` (tests/kernels/attn_ref.h) -- and nothing checks them
# against each other at compile time. The guard is the missing-binary throw at
# capture, which needs a device and a loaded model to fire, so a CPU-only build
# never sees a disagreement. Same arrangement for FOLD_G / NORM_G above and
# `mqb::blocks::DecodeBuffers::kNormGroups`.
set(ATTN_BLOCK 64 CACHE INTERNAL
    "KV positions per attention_step work-group; must equal mqb::blocks::DecodeBuffers::kAttnBlock")
#
# QNORM_OFF / KNORM_OFF are the attention layer's small block's offsets **in floats**:
# q_norm, then k_norm, fp32 [256] each (model/qwen38/tensors.h lays them out).
# ATTN_BLOCK is in the SHARED define list, not in add_attn_decode/_reduce
# alone, because all three entry points live in one .cl file: `attention_step_prep`'s
# compile would otherwise trip the `#ifndef ATTN_BLOCK / #error` guard that is
# there to stop a build from silently taking a default. It is inert in that
# binary - `attention_step_prep` expands neither ATTN_BLOCK nor NBLOCKS nor WAVES, so an
# unused `-D` cannot reach its codegen - which is why `attention_step_prep` carries no
# `_B` in its name while the two kernels whose behaviour and buffer stride DO
# depend on the value carry it in theirs.
set(ATTN_DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 ATTN_BLOCK=${ATTN_BLOCK})
set(ATTN_CL ${CMAKE_CURRENT_SOURCE_DIR}/attention/step.cl)
function(add_attn_prep MM)
  add_ocloc_kernel(attention_step_prep_M${MM} SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM})
endfunction()
function(add_attn_decode MM LL)
  add_ocloc_kernel(attention_step_M${MM}_L${LL}_B${ATTN_BLOCK} SOURCE ${ATTN_CL}
                   DEFINES ${ATTN_DEFINES} M=${MM} MAXLEN=${LL})
endfunction()
function(add_attn_reduce MM LL)
  add_ocloc_kernel(attention_step_reduce_M${MM}_L${LL}_B${ATTN_BLOCK} SOURCE ${ATTN_CL}
                   DEFINES ${ATTN_DEFINES} M=${MM} MAXLEN=${LL})
endfunction()
# Decode attention v1 (attention_step / attention_step_reduce) is bound by no engine: v2 below is the only decode attention.
# These three lengths are test-only: attn_v2_test grades v2 against v1 (L4096 synthetic, L131072 on the real capture)
# and attn_test grades v1 against its host reference (L4096, M = 1 and 2). attention_step_prep is shared.
add_attn_prep(1)
add_attn_decode(1 131072)  # attn_v2_test part D's reference
add_attn_reduce(1 131072)
add_attn_decode(1 4096)    # attn_test's buffers: 64 blocks, cheap to fill
add_attn_reduce(1 4096)
# M = 2 is compiled per (the M loop must compile); all three are also
# RUN by attn_test, as the only cover for per-m causal masking (a position valid
# for m = 1 and masked for m = 0, both inside one block and across a block edge).
#
add_attn_prep(2)
add_attn_decode(2 4096)
add_attn_reduce(2 4096)

# decode attention v2 (attention/step_walk.cl), M = 1..4, one binary per M
# holding attention_step_walk + attention_step_walk_reduce. No MAXLEN (the grid is (4, TGT) and the
# partials [24][TGT][M][258] at every max_len); TGT is the host's
# mqb::blocks::DecodeScratch::kAttnV2Blocks and is in the name (`_T32`), as ATTN_BLOCK is.
set(ATTN_V2_TGT 32 CACHE INTERNAL
    "work-groups per kv head of attention_step_walk; must equal mqb::blocks::DecodeScratch::kAttnV2Blocks")
# v2 runs attention/step.cl's `exp` and 1/16 scale. EXP2=0 is on the command lines, inert.
set(ATTN_V2_EXP2 0)
# the key blocks a row of a several-request server's attention, in every list (model/qwen38/verify_attn.h, kPoolAttnBlocks)
set(POOL_ATTN_TGT 8 CACHE INTERNAL "key blocks of the sequence slots' attention; must equal model::q38::kPoolAttnBlocks")
foreach(MM 1 2 3 4)
  add_ocloc_kernel(attention_step_walk_M${MM}_T${ATTN_V2_TGT} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/step_walk.cl
                   DEFINES ${CTRL_DEFINES} M=${MM} TGT=${ATTN_V2_TGT} EXP2=${ATTN_V2_EXP2})
endforeach()

if(B70_MTP)
  foreach(MM 2 3 4)
    if(NOT MM EQUAL 2)   # the M = 2 ones already exist above
      add_attn_prep(${MM})
    endif()
  endforeach()
endif()

if(B70_MTP)
  foreach(MM 1 2 3 4)
    add_ocloc_kernel(attention_step_prep_M${MM}_S1 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM} QKV_S=1)
  endforeach()
endif()

if(B70_VERIFY_M8 AND B70_MTP)
  # M = 16: wide list (its own ids, argmax and attention in its block below) shares the rest.
  foreach(MM 5 6 7 8 16)
    add_attn_prep(${MM})
    add_ocloc_kernel(attention_step_walk_M${MM}_T${ATTN_V2_TGT} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/step_walk.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} TGT=${ATTN_V2_TGT} EXP2=${ATTN_V2_EXP2})
    add_ocloc_kernel(attention_step_prep_M${MM}_S1 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM} QKV_S=1)
  endforeach()
endif()
set(Q4M_FA_HEADS FA_Q_HEADS=16 FA_KV_HEADS=2)

if(B70_Q4M)
  add_ocloc_kernel(attention_step_prep_M1_Q16KV2 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=1 ${Q4M_FA_HEADS})
endif()
if(B70_KV8)
  set(KV8_CL ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl)
  set(KV8_PREP_DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1)
  foreach(MM 1 2 3 4)
    add_ocloc_kernel(attention_step_prep_M${MM}_KV8 SOURCE ${KV8_CL}
                     DEFINES ${KV8_PREP_DEFINES} M=${MM} QKV_S=2)
    add_ocloc_kernel(attention_step_walk_M${MM}_T${ATTN_V2_TGT}_KV8 SOURCE ${KV8_CL}
                     DEFINES ${CTRL_DEFINES} KV8_DEC=1 M=${MM} TGT=${ATTN_V2_TGT})
    if(B70_MTP)
      add_ocloc_kernel(attention_step_prep_M${MM}_S1_KV8 SOURCE ${KV8_CL}
                       DEFINES ${KV8_PREP_DEFINES} M=${MM} QKV_S=1)
    endif()
  endforeach()
  if(B70_VERIFY_M8)
    foreach(MM 5 6 7 8)
      add_ocloc_kernel(attention_step_prep_M${MM}_KV8 SOURCE ${KV8_CL}
                       DEFINES ${KV8_PREP_DEFINES} M=${MM} QKV_S=2)
      add_ocloc_kernel(attention_step_walk_M${MM}_T${ATTN_V2_TGT}_KV8 SOURCE ${KV8_CL}
                       DEFINES ${CTRL_DEFINES} KV8_DEC=1 M=${MM} TGT=${ATTN_V2_TGT})
    endforeach()
  endif()
endif()

if(B70_TP)
  set(TP_FA_HEADS FA_Q_HEADS=12 FA_KV_HEADS=2)
  b70_variant(attention SET tp NAME attention_step_prep_M1_Q12KV2 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=1 ${TP_FA_HEADS})
  b70_variant(attention SET tp NAME attention_step_walk_M1_T${ATTN_V2_TGT}_Q12KV2 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/step_walk.cl
              DEFINES ${CTRL_DEFINES} M=1 TGT=${ATTN_V2_TGT} EXP2=${ATTN_V2_EXP2} ${TP_FA_HEADS})
  if(B70_KV8)
    b70_variant(attention SET tp NAME attention_step_prep_M1_Q12KV2_KV8 SOURCE ${KV8_CL}
                DEFINES ${KV8_PREP_DEFINES} M=1 QKV_S=2 ${TP_FA_HEADS})
    b70_variant(attention SET tp NAME attention_step_walk_M1_T${ATTN_V2_TGT}_Q12KV2_KV8 SOURCE ${KV8_CL}
                DEFINES ${CTRL_DEFINES} KV8_DEC=1 M=1 TGT=${ATTN_V2_TGT} ${TP_FA_HEADS})
  endif()
endif()
if(B70_VERIFY_DPAS AND B70_MTP)
  set(VDPAS_CL ${CMAKE_CURRENT_SOURCE_DIR}/attention/rows.cl)
  # KT=32 PACK=g KS=4 QSPLIT=1, 256 GRF for both KV forms.
  # PSPLIT=1 (P as bf16 hi + lo): P in bf16 alone moves verify rows off the f32 reference's top id
  # (attention/rows.cl's header).
  set(VDPAS_OPTIONS -cl-intel-256-GRF-per-thread)
  # The MTP verify rows M = 2..4, both KV forms, split the same
  # values over the work-group differently - PAIR (S by key atom in each row block's two sub-groups, P V by dim
  # atom over every row block) and, at M = 3 / 4 (three row blocks), PVX = 2 P V-only sub-groups a slice: 32
  # sub-groups, a whole core. Bitwise the plain split (tests/kernels/attn_verify_bitwise_test.cc). M = 5..8's
  # 4-6 row blocks exceed 32 sub-groups (and 128 KB of SLM) in the PAIR split, so both KV forms take SOLO there (PAIR at
  # DSPLIT 256: S by key atom over two row blocks a sub-group, one softmax owner a row block, P V as PAIR's; PVX to
  # 8 sub-groups a slice), bitwise the same; the plain split (one
  # sub-group a row block owning all 256 dims) spills registers at 5..8 rows.
  set(VDPAS_LEVERS_PAIR KT=32 PACK_H=0 KS=4 DSPLIT=128 QSPLIT=1 PSPLIT=1 PAIR=1)
  set(VDPAS_LEVERS_SOLO KT=32 PACK_H=0 KS=4 DSPLIT=256 QSPLIT=1 PSPLIT=1 PAIR=1 SRB=2)
  set(_vdpas_pvx_2 0)
  set(_vdpas_pvx_3 2)
  set(_vdpas_pvx_4 2)
  set(_vdpas_pvx_5 4)
  set(_vdpas_pvx_6 3)
  set(_vdpas_pvx_7 2)
  set(_vdpas_pvx_8 2)
  set(_vdpas_m 2 3 4)
  if(B70_VERIFY_M8)
    list(APPEND _vdpas_m 5 6 7 8)
  endif()
  foreach(MM ${_vdpas_m})
    if(MM LESS_EQUAL 4)
      set(_vdpas_lv ${VDPAS_LEVERS_PAIR} PVX=${_vdpas_pvx_${MM}})
    else()
      set(_vdpas_lv ${VDPAS_LEVERS_SOLO} PVX=${_vdpas_pvx_${MM}})
    endif()
    add_ocloc_kernel(attention_rows_M${MM}_T${ATTN_V2_TGT} SOURCE ${VDPAS_CL}
                     DEFINES ${CTRL_DEFINES} M=${MM} TGT=${ATTN_V2_TGT} ${_vdpas_lv} KV8=0
                     OPTIONS ${VDPAS_OPTIONS})
  endforeach()
  if(B70_KV8)
    foreach(MM 2 3 4)
      add_ocloc_kernel(attention_rows_M${MM}_T${ATTN_V2_TGT}_KV8 SOURCE ${VDPAS_CL}
                       DEFINES ${CTRL_DEFINES} M=${MM} TGT=${ATTN_V2_TGT} ${VDPAS_LEVERS_PAIR} PVX=${_vdpas_pvx_${MM}}
                               KV8=1
                       OPTIONS ${VDPAS_OPTIONS})
    endforeach()
    if(B70_VERIFY_M8)
      foreach(MM 5 6 7 8)
        add_ocloc_kernel(attention_rows_M${MM}_T${ATTN_V2_TGT}_KV8 SOURCE ${VDPAS_CL}
                         DEFINES ${CTRL_DEFINES} M=${MM} TGT=${ATTN_V2_TGT} ${VDPAS_LEVERS_SOLO} PVX=${_vdpas_pvx_${MM}}
                                 KV8=1
                         OPTIONS ${VDPAS_OPTIONS})
      endforeach()
    endif()
  endif()
  # the paged twins (several requests' lists, block above) of the MTP verify lists' M = 2..4, both KV forms.
  if(B70_VERIFY_M8 AND B70_KV8)
    foreach(MM 2 3 4 5 6 7 8)   # M = 5..8: DFlash's verify lists, the one-card lines' values
      foreach(KV8 0 1)
        if(MM LESS_EQUAL 4)
          set(_pg_lv ${VDPAS_LEVERS_PAIR} PVX=${_vdpas_pvx_${MM}})
        else()
          set(_pg_lv ${VDPAS_LEVERS_SOLO} PVX=${_vdpas_pvx_${MM}})
        endif()
        set(_kv "")
        if(KV8)
          set(_kv _KV8)
        endif()
        add_ocloc_kernel(attention_rows_M${MM}_T${ATTN_V2_TGT}${_kv}_PG${KV_PAGE} SOURCE ${VDPAS_CL}
                         DEFINES ${CTRL_DEFINES} M=${MM} TGT=${ATTN_V2_TGT} ${_pg_lv} KV8=${KV8} KV_PAGED=${KV_PAGE}
                         OPTIONS ${VDPAS_OPTIONS})
      endforeach()
    endforeach()
  endif()
  if(B70_VERIFY_M8)
    # verify-cost-m8 probe: the DPAS verify attention (and its v2 reduce) at 8 / 16 key blocks a row;
    # M = 2..4 at the PAIR levers, 5..8 at SOLO's - the production lines' levers
    foreach(TT 2 4 8 16)   # 2 and 4 too
      foreach(MM 2 3 4 5 6 7 8)
        if(MM EQUAL 8 AND TT EQUAL 8)
          continue()   # the production 8-row lines below
        endif()
        add_ocloc_kernel(attention_step_walk_M${MM}_T${TT} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/step_walk.cl
                         DEFINES ${CTRL_DEFINES} M=${MM} TGT=${TT} EXP2=${ATTN_V2_EXP2})
        if(MM LESS_EQUAL 4)
          set(_pvx 2)
          if(MM EQUAL 2)
            set(_pvx 0)
          endif()
          set(_lv KT=32 PACK_H=0 KS=4 DSPLIT=128 QSPLIT=1 PSPLIT=1 PAIR=1 PVX=${_pvx})
        else()
          set(_lv ${VDPAS_LEVERS_SOLO} PVX=${_vdpas_pvx_${MM}})
        endif()
        add_ocloc_kernel(attention_rows_M${MM}_T${TT} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/rows.cl
                         DEFINES ${CTRL_DEFINES} M=${MM} TGT=${TT} ${_lv} KV8=0 OPTIONS -cl-intel-256-GRF-per-thread)
        if(B70_KV8)
          add_ocloc_kernel(attention_step_walk_M${MM}_T${TT}_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                           DEFINES ${CTRL_DEFINES} KV8_DEC=1 M=${MM} TGT=${TT})
          add_ocloc_kernel(attention_rows_M${MM}_T${TT}_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/rows.cl
                           DEFINES ${CTRL_DEFINES} M=${MM} TGT=${TT} ${_lv} KV8=1 OPTIONS -cl-intel-256-GRF-per-thread)
        endif()
      endforeach()
    endforeach()
    # the one-sequence 8-row verify (DFlash K 7) at 8 key blocks a row
    # (model::q38::verify_attn_blocks): attention_rows_M8_T8[_KV8][_PG<page>] at the M = 8 lines' levers above (SOLO)
    # and their reduce attention_step_walk_M8_T8[_KV8][_PG<page>]; the per-card 12 / 2 twins are in the TP block. -2.6 % at depth
    # 4k, -5.6 % at 30k on the bf16 verify against 32 blocks.
    foreach(PG "" _PG${KV_PAGE})
      set(_pgd "")
      if(PG)
        set(_pgd KV_PAGED=${KV_PAGE})
      endif()
      add_ocloc_kernel(attention_step_walk_M8_T8${PG} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/step_walk.cl
                       DEFINES ${CTRL_DEFINES} M=8 TGT=8 EXP2=${ATTN_V2_EXP2} ${_pgd})
      add_ocloc_kernel(attention_rows_M8_T8${PG} SOURCE ${VDPAS_CL}
                       DEFINES ${CTRL_DEFINES} M=8 TGT=8 ${VDPAS_LEVERS_SOLO} PVX=${_vdpas_pvx_8} KV8=0 ${_pgd}
                       OPTIONS ${VDPAS_OPTIONS})
      if(B70_KV8)
        add_ocloc_kernel(attention_step_walk_M8_T8_KV8${PG} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                         DEFINES ${CTRL_DEFINES} KV8_DEC=1 M=8 TGT=8 ${_pgd})
        add_ocloc_kernel(attention_rows_M8_T8_KV8${PG} SOURCE ${VDPAS_CL}
                         DEFINES ${CTRL_DEFINES} M=8 TGT=8 ${VDPAS_LEVERS_SOLO} PVX=${_vdpas_pvx_8} KV8=1 ${_pgd}
                         OPTIONS ${VDPAS_OPTIONS})
      endif()
    endforeach()
  endif()
endif()

# --- the one-card 16-row verify list (long prompt-lookup runs), bf16 KV ---
# One card binds them in its wide list (a verify at
# kWideK). Ids through Control::wide_cur / wide_out (CTRL_CUR 32 / CTRL_OUT 48: embedding_step, argmax and
# head_argmax_stage2_W16 only - no other kernel reads the ids). The linears are linear_rows's M = 16 rows (built below),
# the GDN step delta_step_defer_M16 (above), the attention attention_rows at 16 rows with the key split
# across work-groups (KS 1, DSPLIT 128: the production KS 4 needs 768 lanes at 16 rows) and attention_step_walk_M16's reduce. The same values split as the
# 2-4-row lines split them - PAIR (each row block's scores once, by key atom) at KS 1, PVX 8 (32 sub-groups) and
# PVR 2 (P V by dim atom over half the row blocks: V read twice a work-group, not twelve times); bitwise the KS 1
# DSPLIT 128 line (attn_verify_bitwise_test).
if(B70_MTP AND B70_VERIFY_M8)
  # the rest of the list's per-row binaries (the norms, the MLP's, attention_step_prep / attention_step_walk, the head's KV fill) come
  # from the M = 5..8 loop above, at M = 16
  add_ocloc_kernel(attention_rows_M16_T${ATTN_V2_TGT} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/rows.cl
                   DEFINES ${CTRL_DEFINES} M=16 TGT=${ATTN_V2_TGT} KT=32 PACK_H=0 KS=1 DSPLIT=128 QSPLIT=1 PSPLIT=1 PAIR=1
                           PVX=8 PVR=2 KV8=0
                   OPTIONS -cl-intel-256-GRF-per-thread)
  # a draft tree in the 16-row tap list (src/kernels/drafter/tree_desc.h at CTRL_TREE = Control::tree): RoPE at pos + the
  # row's depth; a chain's tree is attention_step_prep_M16 bit for bit (its attention: the one form's block below)
  add_ocloc_kernel(attention_step_prep_M16_TREE SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=16 TREE=1 CTRL_TREE=64)
endif()

# One sequence's lists on one card at one form (model/qwen38/verify_attn.h, one_form_attn): attention_rows at the
# pool's key blocks, unpaged, at one row (the plain step and verify(0): the pool's M 1 levers; 2..7 rows: the 8-block lines of the
# block above, 8 rows: the 8-row line) and, bf16, at 16 / 32 / 64 rows as the 8-row line in row chunks of 8 (RCHUNK),
# each with attention_step_walk's reduce at the list's rows. The levers move who computes a value, not the value (property R).
if(B70_VERIFY_DPAS AND B70_MTP AND B70_VERIFY_M8)
  foreach(KV8 0 1)
    set(_kv "")
    if(KV8)
      set(_kv _KV8)
    endif()
    add_ocloc_kernel(attention_rows_M1_T${POOL_ATTN_TGT}${_kv} SOURCE ${VDPAS_CL}
                     DEFINES ${CTRL_DEFINES} M=1 TGT=${POOL_ATTN_TGT} KT=32 PACK_H=0 KS=4 DSPLIT=256 QSPLIT=1 PSPLIT=1
                             KV8=${KV8}
                     OPTIONS ${VDPAS_OPTIONS})
  endforeach()
  add_ocloc_kernel(attention_step_walk_M1_T${POOL_ATTN_TGT} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/step_walk.cl
                   DEFINES ${CTRL_DEFINES} M=1 TGT=${POOL_ATTN_TGT} EXP2=${ATTN_V2_EXP2})
  if(B70_KV8)
    add_ocloc_kernel(attention_step_walk_M1_T${POOL_ATTN_TGT}_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                     DEFINES ${CTRL_DEFINES} KV8_DEC=1 M=1 TGT=${POOL_ATTN_TGT})
  endif()
  foreach(MM 16 32 64)
    add_ocloc_kernel(attention_rows_M${MM}_T${POOL_ATTN_TGT} SOURCE ${VDPAS_CL}
                     DEFINES ${CTRL_DEFINES} M=8 RCHUNK=${MM} TGT=${POOL_ATTN_TGT} ${VDPAS_LEVERS_SOLO}
                             PVX=${_vdpas_pvx_8} KV8=0
                     OPTIONS ${VDPAS_OPTIONS})
    add_ocloc_kernel(attention_step_walk_M${MM}_T${POOL_ATTN_TGT} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/step_walk.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} TGT=${POOL_ATTN_TGT} EXP2=${ATTN_V2_EXP2} REDUCE_ONLY=1)
  endforeach()
  # a draft tree in the 16-row tap list: the 16-row build's chunks with a row's list keys its ancestors in depth order,
  # and its reduce over each row's blocks at pos + its depth; a chain's tree is the two 16-row binaries bit for bit
  add_ocloc_kernel(attention_rows_M16_T${POOL_ATTN_TGT}_TREE SOURCE ${VDPAS_CL}
                   DEFINES ${CTRL_DEFINES} M=8 RCHUNK=16 TGT=${POOL_ATTN_TGT} ${VDPAS_LEVERS_SOLO} PVX=${_vdpas_pvx_8}
                           KV8=0 TREE=1 CTRL_TREE=64
                   OPTIONS ${VDPAS_OPTIONS})
  add_ocloc_kernel(attention_step_walk_M16_T${POOL_ATTN_TGT}_TREE SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/step_walk.cl
                   DEFINES ${CTRL_DEFINES} M=16 TGT=${POOL_ATTN_TGT} EXP2=${ATTN_V2_EXP2} REDUCE_ONLY=1 TREE=1
                           CTRL_TREE=64)
endif()

if(B70_MTP AND B70_VERIFY_M8)
  foreach(MM ${DEEP_W})
    add_ocloc_kernel(attention_rows_M${MM}_T${ATTN_V2_TGT} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/rows.cl
                     DEFINES ${CTRL_DEFINES} M=16 RCHUNK=${MM} TGT=${ATTN_V2_TGT} KT=32 PACK_H=0 KS=1 DSPLIT=128 QSPLIT=1
                             PSPLIT=1 PAIR=1 PVX=8 PVR=2 KV8=0
                     OPTIONS -cl-intel-256-GRF-per-thread)
    add_ocloc_kernel(attention_step_walk_M${MM}_T${ATTN_V2_TGT} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/step_walk.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} TGT=${ATTN_V2_TGT} EXP2=${ATTN_V2_EXP2} REDUCE_ONLY=1)
    add_attn_prep(${MM})
    add_ocloc_kernel(attention_step_prep_M${MM}_S1 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM} QKV_S=1)
  endforeach()
endif()

# --- tensor parallel MTP verify (`--parallel tp --spec mtp|auto`, Qwen3.8) ---
# What a card's verify list at M = 1..4 binds (src/model/qwen38/record.cc) at
# model::tp_card_desc's shapes beyond the tensor-parallel M = 1 list - the folded crossing only:
#   GDN      delta_step_defer_M<M>_GK8V24 (the DFlash block below: the list keeps its rows pending, no state slot a
#            row), M = 1..4; residual_step_gated_head_M<M>_GK8V24, M = 2..4
#   FA       attention_step_prep / attention_step_walk at M = 2..4, 12 q / 2 kv, and their _KV8 twins; attention_rows at 12 / 2 with the
#            one-card M = 2..4 lines' levers (the PAIR split, PVX by M)
#   MLP      residual_step_silu_mul_M<M>_I8704 (gate||up at S 8: the per-card linear_rows row has no 2x8 work-group)
#   cards/step.cl    cards_step at M = 2..4 (folded, S4) per rank, cards_step_argmax at M = 2..4 per vocabulary half
#   linears  the per-card linear_rows rows (kernels::linear::kSmallMTuning's rows, built in the small-M GEMM block below)
# The MTP head runs at one card's shapes on each card (replicated, its own KV layer at 24 / 4 heads): its draft list
# and its verify-tail KV fill bind binaries, and the draft's lm_head is the card's int8 vocabulary half
# (the tensor-parallel linear_step_int8_M1_K5120_N124160 and cards_step_argmax_M1).
if(B70_TP AND B70_MTP)
  foreach(MM 2 3 4)
    b70_variant(attention SET tp NAME attention_step_prep_M${MM}_Q12KV2 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM} ${TP_FA_HEADS})
    b70_variant(attention SET tp NAME attention_step_walk_M${MM}_T${ATTN_V2_TGT}_Q12KV2 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/step_walk.cl
                DEFINES ${CTRL_DEFINES} M=${MM} TGT=${ATTN_V2_TGT} EXP2=${ATTN_V2_EXP2} ${TP_FA_HEADS})
    if(B70_KV8)
      b70_variant(attention SET tp NAME attention_step_prep_M${MM}_Q12KV2_KV8 SOURCE ${KV8_CL}
                  DEFINES ${KV8_PREP_DEFINES} M=${MM} QKV_S=2 ${TP_FA_HEADS})
      b70_variant(attention SET tp NAME attention_step_walk_M${MM}_T${ATTN_V2_TGT}_Q12KV2_KV8 SOURCE ${KV8_CL}
                  DEFINES ${CTRL_DEFINES} KV8_DEC=1 M=${MM} TGT=${ATTN_V2_TGT} ${TP_FA_HEADS})
    endif()
    if(B70_VERIFY_DPAS)
      b70_variant(attention SET tp NAME attention_rows_M${MM}_T${ATTN_V2_TGT}_Q12KV2 SOURCE ${VDPAS_CL}
                  DEFINES ${CTRL_DEFINES} M=${MM} TGT=${ATTN_V2_TGT} ${VDPAS_LEVERS_PAIR} PVX=${_vdpas_pvx_${MM}}
                          KV8=0 ${TP_FA_HEADS}
                  OPTIONS ${VDPAS_OPTIONS})
      if(B70_KV8)
        b70_variant(attention SET tp NAME attention_rows_M${MM}_T${ATTN_V2_TGT}_Q12KV2_KV8 SOURCE ${VDPAS_CL}
                    DEFINES ${CTRL_DEFINES} M=${MM} TGT=${ATTN_V2_TGT} ${VDPAS_LEVERS_PAIR}
                            PVX=${_vdpas_pvx_${MM}} KV8=1 ${TP_FA_HEADS}
                    OPTIONS ${VDPAS_OPTIONS})
      endif()
    endif()
  endforeach()
endif()

# --- DFlash under tensor parallel (`--parallel tp --spec dflash`, Qwen3.8) ---
# No engine binds any of these without a drafter. What a card's tap verify list binds at
# M = 1..8 beyond
# M = 1..4 lists, at model::tp_card_desc's shapes (the folded crossing):
#   GDN      delta_step_defer_M<M>_GK8V24, M = 1..8 (below: the list keeps its rows pending, no state slot a row);
#            residual_step_gated_head_M<M>_GK8V24, M = 5..8
#   FA       attention_step_prep / attention_step_walk at M = 5..8, 12 q / 2 kv, and their _KV8 twins; attention_rows at 12 / 2 with the
#            one-card M = 5..8 lines' levers (SOLO: the PAIR split of 2..4 rows does not fit 6+ row blocks)
#   MLP      residual_step_silu_mul_M<M>_I8704, M = 5..8
#   cards/step.cl    cards_step at M = 5..8 (folded, S4) per rank, cards_step_argmax at M = 5..8 per vocabulary half
#   linears  the per-card linear_rows rows (kernels::linear::kSmallMTuning's rows, now at M = 2..8: the small-M GEMM block below)
if(B70_TP AND B70_MTP AND B70_VERIFY_M8)
  foreach(MM 5 6 7 8)
    b70_variant(attention SET tp NAME attention_step_prep_M${MM}_Q12KV2 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM} ${TP_FA_HEADS})
    b70_variant(attention SET tp NAME attention_step_walk_M${MM}_T${ATTN_V2_TGT}_Q12KV2 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/step_walk.cl
                DEFINES ${CTRL_DEFINES} M=${MM} TGT=${ATTN_V2_TGT} EXP2=${ATTN_V2_EXP2} ${TP_FA_HEADS})
    if(B70_KV8)
      b70_variant(attention SET tp NAME attention_step_prep_M${MM}_Q12KV2_KV8 SOURCE ${KV8_CL}
                  DEFINES ${KV8_PREP_DEFINES} M=${MM} QKV_S=2 ${TP_FA_HEADS})
      b70_variant(attention SET tp NAME attention_step_walk_M${MM}_T${ATTN_V2_TGT}_Q12KV2_KV8 SOURCE ${KV8_CL}
                  DEFINES ${CTRL_DEFINES} KV8_DEC=1 M=${MM} TGT=${ATTN_V2_TGT} ${TP_FA_HEADS})
    endif()
    if(B70_VERIFY_DPAS)
      b70_variant(attention SET tp NAME attention_rows_M${MM}_T${ATTN_V2_TGT}_Q12KV2 SOURCE ${VDPAS_CL}
                  DEFINES ${CTRL_DEFINES} M=${MM} TGT=${ATTN_V2_TGT} ${VDPAS_LEVERS_SOLO} PVX=${_vdpas_pvx_${MM}} KV8=0
                          ${TP_FA_HEADS}
                  OPTIONS ${VDPAS_OPTIONS})
      if(B70_KV8)
        b70_variant(attention SET tp NAME attention_rows_M${MM}_T${ATTN_V2_TGT}_Q12KV2_KV8 SOURCE ${VDPAS_CL}
                    DEFINES ${CTRL_DEFINES} M=${MM} TGT=${ATTN_V2_TGT} ${VDPAS_LEVERS_SOLO} PVX=${_vdpas_pvx_${MM}} KV8=1
                            ${TP_FA_HEADS}
                    OPTIONS ${VDPAS_OPTIONS})
      endif()
      if(MM EQUAL 8)   # the one-card 8-row verify's 8 key blocks a row (model::q38::verify_attn_blocks)
        b70_variant(attention SET tp NAME attention_step_walk_M8_T8_Q12KV2 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/step_walk.cl
                    DEFINES ${CTRL_DEFINES} M=8 TGT=8 EXP2=${ATTN_V2_EXP2} ${TP_FA_HEADS})
        # the lists bind the _SW2 twins (kernels::attention::attn_verify_slice_wgs: a block's slices over two work-groups and
        # attention_rows_slice_merge, bitwise); these stay as attn_slice_wg_test's reference
        foreach(SW "" 2)
          set(_sw "")
          set(_swd "")
          if(SW)
            set(_sw _SW${SW})
            set(_swd SLICE_WG=${SW})
          endif()
          b70_variant(attention SET tp NAME attention_rows_M8_T8_Q12KV2${_sw} SOURCE ${VDPAS_CL}
                      DEFINES ${CTRL_DEFINES} M=8 TGT=8 ${VDPAS_LEVERS_SOLO} PVX=${_vdpas_pvx_8} KV8=0 ${TP_FA_HEADS}
                              ${_swd}
                      OPTIONS ${VDPAS_OPTIONS})
          if(B70_KV8)
            b70_variant(attention SET tp NAME attention_rows_M8_T8_Q12KV2_KV8${_sw} SOURCE ${VDPAS_CL}
                        DEFINES ${CTRL_DEFINES} M=8 TGT=8 ${VDPAS_LEVERS_SOLO} PVX=${_vdpas_pvx_8} KV8=1
                                ${TP_FA_HEADS} ${_swd}
                        OPTIONS ${VDPAS_OPTIONS})
          endif()
        endforeach()
        if(B70_KV8)
          b70_variant(attention SET tp NAME attention_step_walk_M8_T8_Q12KV2_KV8 SOURCE ${KV8_CL}
                      DEFINES ${CTRL_DEFINES} KV8_DEC=1 M=8 TGT=8 ${TP_FA_HEADS})
        endif()
      endif()
    endif()
  endforeach()
  b70_variant(attention SET tp NAME attention_step_prep_M16_Q12KV2 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=16 ${TP_FA_HEADS})
  if(B70_VERIFY_DPAS)
    b70_variant(attention SET tp NAME attention_rows_M16_T${POOL_ATTN_TGT}_Q12KV2 SOURCE ${VDPAS_CL}
                DEFINES ${CTRL_DEFINES} M=8 RCHUNK=16 TGT=${POOL_ATTN_TGT} ${VDPAS_LEVERS_SOLO} PVX=${_vdpas_pvx_8}
                        KV8=0 ${TP_FA_HEADS}
                OPTIONS ${VDPAS_OPTIONS})
    b70_variant(attention SET tp NAME attention_step_walk_M16_T${POOL_ATTN_TGT}_Q12KV2 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/step_walk.cl
                DEFINES ${CTRL_DEFINES} M=16 TGT=${POOL_ATTN_TGT} EXP2=${ATTN_V2_EXP2} REDUCE_ONLY=1 ${TP_FA_HEADS})
  endif()
  # the list's v2 binary at 16 rows, built beside the one form
  b70_variant(attention SET tp NAME attention_step_walk_M16_T${ATTN_V2_TGT}_Q12KV2 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/step_walk.cl
              DEFINES ${CTRL_DEFINES} M=16 TGT=${ATTN_V2_TGT} EXP2=${ATTN_V2_EXP2} ${TP_FA_HEADS})
endif()
add_ocloc_kernel(attention_step_fp32_M1_T34_Q32KV2_W2048_R8192 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/step_fp32.cl
                 DEFINES ${CTRL_DEFINES} M=1 TGT=34 Q_HEADS=32 KV_HEADS=2 WINDOW=2048 RING=8192
                 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(attention_prompt_fp32_Q32KV2_W2048_R8192 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_fp32.cl
                 DEFINES KT=64 RPW=2 Q_HEADS=32 KV_HEADS=2 PF_C=4096 WINDOW=2048 RING=8192 EXP2=1 Q_REG=1 PIPE_QK=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(attention_prompt_fp32_Q32KV2_F SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_fp32.cl
                 DEFINES KT=64 RPW=2 Q_HEADS=32 KV_HEADS=2 PF_C=4096 WINDOW=0 RING=0 EXP2=1 Q_REG=1 PIPE_QK=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(attention_prompt_fp32_Q32KV2_F_SPLIT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_fp32.cl
                 DEFINES KT=64 RPW=2 Q_HEADS=32 KV_HEADS=2 PF_C=4096 WINDOW=0 RING=0 EXP2=1 Q_REG=1 PIPE_QK=1 SPLIT=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(attention_step_fp32_M1_T128_Q32KV2_F SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/step_fp32.cl
                 DEFINES ${CTRL_DEFINES} M=1 TGT=128 Q_HEADS=32 KV_HEADS=2 WINDOW=0 RING=0
                 OPTIONS -cl-intel-256-GRF-per-thread)

foreach(_m 2 4 8 16)
  add_ocloc_kernel(attention_step_fp32_M${_m}_T34_Q32KV2_W2048_R8192 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/step_fp32.cl
                   DEFINES ${CTRL_DEFINES} M=${_m} TGT=34 Q_HEADS=32 KV_HEADS=2 WINDOW=2048 RING=8192
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(attention_step_fp32_M${_m}_T128_Q32KV2_F SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/step_fp32.cl
                   DEFINES ${CTRL_DEFINES} M=${_m} TGT=128 Q_HEADS=32 KV_HEADS=2 WINDOW=0 RING=0
                   OPTIONS -cl-intel-256-GRF-per-thread)
  list(APPEND _muse_verify_kernels kernel_attention_step_fp32_M${_m}_T34_Q32KV2_W2048_R8192
                                   kernel_attention_step_fp32_M${_m}_T128_Q32KV2_F)
endforeach()
set_property(GLOBAL APPEND PROPERTY B70_MUSE_VERIFY_KERNELS ${_muse_verify_kernels})
foreach(_m 1 2 4 8 16)
  add_ocloc_kernel(attention_step_fp32_M${_m}_T34_Q16KV1_W2048_R8192 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/step_fp32.cl
                   DEFINES ${CTRL_DEFINES} M=${_m} TGT=34 Q_HEADS=16 KV_HEADS=1 WINDOW=2048 RING=8192
                   OPTIONS -cl-intel-256-GRF-per-thread)
  # A global layer's keys in 128 blocks at every row count: a row's block cut is the one-row step's.
  add_ocloc_kernel(attention_step_fp32_M${_m}_T128_Q16KV1_F SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/step_fp32.cl
                   DEFINES ${CTRL_DEFINES} M=${_m} TGT=128 Q_HEADS=16 KV_HEADS=1 WINDOW=0 RING=0
                   OPTIONS -cl-intel-256-GRF-per-thread)
  list(APPEND _muse_tp_kernels kernel_attention_step_fp32_M${_m}_T34_Q16KV1_W2048_R8192
                               kernel_attention_step_fp32_M${_m}_T128_Q16KV1_F)
endforeach()
add_ocloc_kernel(attention_prompt_fp32_Q16KV1_W2048_R8192 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_fp32.cl
                 DEFINES KT=64 RPW=2 Q_HEADS=16 KV_HEADS=1 PF_C=4096 WINDOW=2048 RING=8192 EXP2=1 Q_REG=1 PIPE_QK=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(attention_prompt_fp32_Q16KV1_F SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_fp32.cl
                 DEFINES KT=64 RPW=2 Q_HEADS=16 KV_HEADS=1 PF_C=4096 WINDOW=0 RING=0 EXP2=1 Q_REG=1 PIPE_QK=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(attention_prompt_fp32_Q16KV1_F_SPLIT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_fp32.cl
                 DEFINES KT=64 RPW=2 Q_HEADS=16 KV_HEADS=1 PF_C=4096 WINDOW=0 RING=0 EXP2=1 Q_REG=1 PIPE_QK=1 SPLIT=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
list(APPEND _muse_tp_kernels kernel_attention_prompt_fp32_Q16KV1_W2048_R8192 kernel_attention_prompt_fp32_Q16KV1_F
                             kernel_attention_prompt_fp32_Q16KV1_F_SPLIT)
set_property(GLOBAL APPEND PROPERTY B70_MUSE_TP_KERNELS ${_muse_tp_kernels})

function(add_attention_decode_rows MM)
  add_ocloc_kernel(attention_step_prep_M${MM}_Q24KV2 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM} ${Q4_FA_HEADS})
  add_ocloc_kernel(attention_step_prep_M${MM}_Q24KV2_S1 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM} QKV_S=1 ${Q4_FA_HEADS})
  # the target's M-RoPE twin (MROPE_DECODE_DEFINES; the MTP head's _S1 keeps index positions)
  add_ocloc_kernel(attention_step_prep_M${MM}_Q24KV2_MR SOURCE ${ATTN_CL}
                   DEFINES ${ATTN_DEFINES} M=${MM} ${Q4_FA_HEADS} ${MROPE_DECODE_DEFINES})
endfunction()

if(B70_Q4EXP)
  set(Q4_FA_HEADS FA_Q_HEADS=24 FA_KV_HEADS=2)
  add_attention_decode_rows(1)
  add_ocloc_kernel(attention_step_walk_M1_T${ATTN_V2_TGT}_Q24KV2 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/step_walk.cl
                   DEFINES ${CTRL_DEFINES} M=1 TGT=${ATTN_V2_TGT} EXP2=${ATTN_V2_EXP2} ${Q4_FA_HEADS})
endif()

if(B70_Q4EXP AND B70_TP)
  add_ocloc_kernel(attention_step_prep_M1_Q12KV1 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=1 FA_Q_HEADS=12 FA_KV_HEADS=1)
  add_ocloc_kernel(attention_step_prep_M1_Q12KV1_MR SOURCE ${ATTN_CL}
                   DEFINES ${ATTN_DEFINES} M=1 FA_Q_HEADS=12 FA_KV_HEADS=1 ${MROPE_DECODE_DEFINES})
endif()

if(B70_Q4EXP AND B70_TP AND B70_MTP)
  foreach(MM 1 2 3 4)
    if(MM GREATER 1)
      add_ocloc_kernel(attention_step_prep_M${MM}_Q12KV1 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM} FA_Q_HEADS=12 FA_KV_HEADS=1)
      add_ocloc_kernel(attention_step_prep_M${MM}_Q12KV1_MR SOURCE ${ATTN_CL}
                       DEFINES ${ATTN_DEFINES} M=${MM} FA_Q_HEADS=12 FA_KV_HEADS=1 ${MROPE_DECODE_DEFINES})
    endif()
  endforeach()
endif()

if(B70_Q4EXP)
  # the attention: q16 prep, the gate, the dense flash (rows <= 2050) at 24 / 2 heads; the sparse flash and its eager
  # twin (B70_Q4_ATTN=eager: one switch for decode and prefill)
  set(Q4_PF_FA FA_Q_HEADS=24 FA_KV_HEADS=2)
  add_ocloc_kernel(attention_prompt_prep_q16_Q24KV2 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_prep.cl
                   DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 Q_BF16=1 ${Q4_PF_FA})
  add_ocloc_kernel(attention_prompt_prep_q16_Q24KV2_MR SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_prep.cl
                   DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 Q_BF16=1 ${Q4_PF_FA} ${MROPE_ROWS_DEFINES})
  add_ocloc_kernel(attention_prompt_composed_Q24KV2 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_composed.cl DEFINES ${Q4_PF_FA})
  # attention_prompt_gate_quant rotating and quantising the gate's fp32 product (HAD_F32, fp32_operands.h); `_DUMP` test-only
  add_ocloc_kernel(attention_prompt_composed_Q24KV2_F32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_composed.cl DEFINES ${Q4_PF_FA} HAD_F32=1)
  add_ocloc_kernel(attention_prompt_composed_Q24KV2_F32_DUMP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_composed.cl DEFINES ${Q4_PF_FA} HAD_F32=1 RQ_DUMP=1)
  add_ocloc_kernel(attention_prompt_Q24KV2 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt.cl
                   DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${Q4_PF_FA} OPTIONS -cl-intel-256-GRF-per-thread)
endif()

if(B70_Q4EXP AND B70_TP)
  set(Q4_TP_PF_FA FA_Q_HEADS=12 FA_KV_HEADS=1)
  add_ocloc_kernel(attention_prompt_prep_q16_Q12KV1 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_prep.cl
                   DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 Q_BF16=1 ${Q4_TP_PF_FA})
  add_ocloc_kernel(attention_prompt_prep_q16_Q12KV1_MR SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_prep.cl
                   DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 Q_BF16=1 ${Q4_TP_PF_FA} ${MROPE_ROWS_DEFINES})
  add_ocloc_kernel(attention_prompt_composed_Q12KV1 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_composed.cl DEFINES ${Q4_TP_PF_FA})
  add_ocloc_kernel(attention_prompt_composed_Q12KV1_F32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_composed.cl DEFINES ${Q4_TP_PF_FA} HAD_F32=1)
  add_ocloc_kernel(attention_prompt_composed_Q12KV1_F32_DUMP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_composed.cl
                   DEFINES ${Q4_TP_PF_FA} HAD_F32=1 RQ_DUMP=1)
  add_ocloc_kernel(attention_prompt_Q12KV1 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt.cl
                   DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${Q4_TP_PF_FA} OPTIONS -cl-intel-256-GRF-per-thread)
endif()

if(B70_Q4EXP AND B70_MTP)
  foreach(MM 1 2 3 4)
    if(MM GREATER 1)
      add_attention_decode_rows(${MM})
    endif()
  endforeach()
  # the prefill's head pass (kernels::mtp_prefill_variants; binaries otherwise)
  # the head's attention_step_prep over the kv heads only (attention/prompt_prep.cl KV_ONLY, as Qwen3.8's head)
  add_ocloc_kernel(attention_prompt_prep_q16_Q24KV2_KVO SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_prep.cl
                   DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 Q_BF16=1 ${Q4_PF_FA} KV_ONLY=1)
endif()

if(B70_Q4EXP AND B70_MTP AND B70_VERIFY_M8)
  set(_wc CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=32 CTRL_OUT=48 CTRL_DEBUG=18)
  add_ocloc_kernel(attention_step_prep_M16_Q24KV2 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=16 ${Q4_FA_HEADS})
  add_ocloc_kernel(attention_step_prep_M16_Q24KV2_S1 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=16 QKV_S=1 ${Q4_FA_HEADS})
  add_ocloc_kernel(attention_step_prep_M16_Q24KV2_MR SOURCE ${ATTN_CL}
                   DEFINES ${ATTN_DEFINES} M=16 ${Q4_FA_HEADS} ${MROPE_DECODE_DEFINES})
  if(B70_KV8)
    set(_kv8w ${_wc} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1)
    add_ocloc_kernel(attention_step_prep_M16_Q24KV2_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                     DEFINES ${_kv8w} M=16 QKV_S=2 ${Q4_FA_HEADS})
    add_ocloc_kernel(attention_step_prep_M16_Q24KV2_S1_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                     DEFINES ${_kv8w} M=16 QKV_S=1 ${Q4_FA_HEADS})
    add_ocloc_kernel(attention_step_prep_M16_Q24KV2_MR_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                     DEFINES ${_kv8w} M=16 QKV_S=2 ${Q4_FA_HEADS} ${MROPE_DECODE_DEFINES})
  endif()
endif()

if(B70_Q4EXP AND B70_MTP AND B70_VERIFY_M8)
  set(_q4e "")
  macro(_q4e_add NAME)
    add_ocloc_kernel(${NAME} ${ARGN})
    list(APPEND _q4e kernel_${NAME})
  endmacro()
  foreach(MM 5 6 7 8)
    _q4e_add(attention_step_prep_M${MM}_Q24KV2 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM} ${Q4_FA_HEADS})
    _q4e_add(attention_step_prep_M${MM}_Q24KV2_S1 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM} QKV_S=1 ${Q4_FA_HEADS})
    _q4e_add(attention_step_prep_M${MM}_Q24KV2_MR SOURCE ${ATTN_CL}
             DEFINES ${ATTN_DEFINES} M=${MM} ${Q4_FA_HEADS} ${MROPE_DECODE_DEFINES})
    if(B70_KV8)
      set(_kv8e ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1)
      _q4e_add(attention_step_prep_M${MM}_Q24KV2_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
               DEFINES ${_kv8e} M=${MM} QKV_S=2 ${Q4_FA_HEADS})
      _q4e_add(attention_step_prep_M${MM}_Q24KV2_S1_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
               DEFINES ${_kv8e} M=${MM} QKV_S=1 ${Q4_FA_HEADS})
      _q4e_add(attention_step_prep_M${MM}_Q24KV2_MR_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
               DEFINES ${_kv8e} M=${MM} QKV_S=2 ${Q4_FA_HEADS} ${MROPE_DECODE_DEFINES})
    endif()
  endforeach()
  set_property(GLOBAL APPEND PROPERTY B70_Q4EXP_EIGHT_KERNELS ${_q4e})
endif()

if(B70_Q4EXP AND B70_TP AND B70_MTP AND B70_VERIFY_M8)
  set(_wc CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=32 CTRL_OUT=48 CTRL_DEBUG=18)
  add_ocloc_kernel(attention_step_prep_M16_Q12KV1 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=16 FA_Q_HEADS=12 FA_KV_HEADS=1)
  add_ocloc_kernel(attention_step_prep_M16_Q12KV1_MR SOURCE ${ATTN_CL}
                   DEFINES ${ATTN_DEFINES} M=16 FA_Q_HEADS=12 FA_KV_HEADS=1 ${MROPE_DECODE_DEFINES})
  if(B70_KV8)
    add_ocloc_kernel(attention_step_prep_M16_Q12KV1_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                     DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1 M=16 QKV_S=2 FA_Q_HEADS=12
                             FA_KV_HEADS=1)
    add_ocloc_kernel(attention_step_prep_M16_Q12KV1_MR_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                     DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1 M=16 QKV_S=2 FA_Q_HEADS=12
                             FA_KV_HEADS=1 ${MROPE_DECODE_DEFINES})
  endif()
endif()

if(B70_Q4EXP AND B70_TP AND B70_MTP AND B70_VERIFY_M8)
  add_ocloc_kernel(attention_step_prep_M32_Q12KV1 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=32 FA_Q_HEADS=12 FA_KV_HEADS=1)
  add_ocloc_kernel(attention_step_prep_M32_Q12KV1_MR SOURCE ${ATTN_CL}
                   DEFINES ${ATTN_DEFINES} M=32 FA_Q_HEADS=12 FA_KV_HEADS=1 ${MROPE_DECODE_DEFINES})
  if(B70_KV8)
    add_ocloc_kernel(attention_step_prep_M32_Q12KV1_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                     DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1 M=32 QKV_S=2 FA_Q_HEADS=12
                             FA_KV_HEADS=1)
    add_ocloc_kernel(attention_step_prep_M32_Q12KV1_MR_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                     DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1 M=32 QKV_S=2 FA_Q_HEADS=12
                             FA_KV_HEADS=1 ${MROPE_DECODE_DEFINES})
  endif()
endif()

if(B70_Q4EXP AND B70_TP AND B70_MTP AND B70_VERIFY_M8)
  add_ocloc_kernel(attention_step_prep_M64_Q12KV1 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=64 FA_Q_HEADS=12 FA_KV_HEADS=1)
  add_ocloc_kernel(attention_step_prep_M64_Q12KV1_MR SOURCE ${ATTN_CL}
                   DEFINES ${ATTN_DEFINES} M=64 FA_Q_HEADS=12 FA_KV_HEADS=1 ${MROPE_DECODE_DEFINES})
  if(B70_KV8)
    add_ocloc_kernel(attention_step_prep_M64_Q12KV1_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                     DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1 M=64 QKV_S=2 FA_Q_HEADS=12
                             FA_KV_HEADS=1)
    add_ocloc_kernel(attention_step_prep_M64_Q12KV1_MR_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                     DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1 M=64 QKV_S=2 FA_Q_HEADS=12
                             FA_KV_HEADS=1 ${MROPE_DECODE_DEFINES})
  endif()
endif()

if(B70_Q4EXP AND B70_TP AND B70_MTP AND B70_VERIFY_M8)
  set(_q4te "")
  macro(_q4te_add NAME)
    add_ocloc_kernel(${NAME} ${ARGN})
    list(APPEND _q4te kernel_${NAME})
  endmacro()
  foreach(MM 5 6 7 8)
    _q4te_add(attention_step_prep_M${MM}_Q12KV1 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM} FA_Q_HEADS=12 FA_KV_HEADS=1)
    _q4te_add(attention_step_prep_M${MM}_Q12KV1_MR SOURCE ${ATTN_CL}
              DEFINES ${ATTN_DEFINES} M=${MM} FA_Q_HEADS=12 FA_KV_HEADS=1 ${MROPE_DECODE_DEFINES})
    if(B70_KV8)
      _q4te_add(attention_step_prep_M${MM}_Q12KV1_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1 M=${MM} QKV_S=2 FA_Q_HEADS=12
                        FA_KV_HEADS=1)
      _q4te_add(attention_step_prep_M${MM}_Q12KV1_MR_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1 M=${MM} QKV_S=2 FA_Q_HEADS=12
                        FA_KV_HEADS=1 ${MROPE_DECODE_DEFINES})
    endif()
  endforeach()
  set_property(GLOBAL APPEND PROPERTY B70_Q4EXP_TP_EIGHT_KERNELS ${_q4te})
endif()

# --- Qwen3.8-Flash-Next's int8 KV cache (`--kv-cache int8`) ---
# The writer and the dense prefill flash and gate are attention/cache_int8.cl's (rotkv, Qwen3.8's
# text) at this family's heads; the QSA readers are sparse_attention/step.cl / sparse_attention/prompt.cl with KV8=1 (unset in every other
# binary). One card / pp at 24 q / 2 kv heads, tensor parallel's card at 12 / 1:
#   attention_step_prep_M<M>_Q24KV2[_S1]_KV8, attention_step_prep_M<M>_Q12KV1_KV8   the decode / verify writers (_S1: the MTP head's)
#   sparse_attention_step_M<M>_T32[_Q12KV1]_KV8                           the decode / verify attention and its un-rotating reduce
#   attention_prompt_prep_kv8_Q24KV2[_KVO] / _Q12KV1, attention_prompt_kv8_*, attention_prompt_gate_kv8_*   the prompt pass's writer (_KVO:
#                                                               the MTP head's, kv heads only), dense rows' flash
#                                                               (attention_prompt's tiling) and gate
#   sparse_attention_prompt_Q24KV2_KV8 / _Q12KV1_KV8                  the sparse rows' flash over the int8 rows
if(B70_Q4EXP AND B70_KV8)
  set(_kv8 ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl)
  set(_kv8_prep ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1)
  foreach(MM 1 2 3 4)
    add_ocloc_kernel(attention_step_prep_M${MM}_Q24KV2_KV8 SOURCE ${_kv8} DEFINES ${_kv8_prep} M=${MM} QKV_S=2 ${Q4_FA_HEADS})
    add_ocloc_kernel(attention_step_prep_M${MM}_Q24KV2_S1_KV8 SOURCE ${_kv8} DEFINES ${_kv8_prep} M=${MM} QKV_S=1 ${Q4_FA_HEADS})
    add_ocloc_kernel(attention_step_prep_M${MM}_Q24KV2_MR_KV8 SOURCE ${_kv8}
                     DEFINES ${_kv8_prep} M=${MM} QKV_S=2 ${Q4_FA_HEADS} ${MROPE_DECODE_DEFINES})
    if(B70_TP)
      add_ocloc_kernel(attention_step_prep_M${MM}_Q12KV1_KV8 SOURCE ${_kv8}
                       DEFINES ${_kv8_prep} M=${MM} QKV_S=2 FA_Q_HEADS=12 FA_KV_HEADS=1)
      add_ocloc_kernel(attention_step_prep_M${MM}_Q12KV1_MR_KV8 SOURCE ${_kv8}
                       DEFINES ${_kv8_prep} M=${MM} QKV_S=2 FA_Q_HEADS=12 FA_KV_HEADS=1 ${MROPE_DECODE_DEFINES})
    endif()
  endforeach()
  set(_tags Q24KV2)
  if(B70_TP)
    list(APPEND _tags Q12KV1)
  endif()
  foreach(TAG ${_tags})
    if(TAG STREQUAL "Q24KV2")
      set(_fa FA_Q_HEADS=24 FA_KV_HEADS=2)
    else()
      set(_fa FA_Q_HEADS=12 FA_KV_HEADS=1)
    endif()
    add_ocloc_kernel(attention_prompt_prep_kv8_${TAG} SOURCE ${_kv8} DEFINES ${_kv8_prep} PF=1 ${_fa})
    add_ocloc_kernel(attention_prompt_prep_kv8_${TAG}_MR SOURCE ${_kv8} DEFINES ${_kv8_prep} PF=1 ${_fa} ${MROPE_ROWS_DEFINES})
    if(TAG STREQUAL "Q24KV2")   # the MTP head's prompt pass: the kv heads only (KV_ONLY)
      add_ocloc_kernel(attention_prompt_prep_kv8_${TAG}_KVO SOURCE ${_kv8} DEFINES ${_kv8_prep} PF=1 ${_fa} KV_ONLY=1)
    endif()
    add_ocloc_kernel(attention_prompt_kv8_${TAG} SOURCE ${_kv8}
                     DEFINES KV8_FLASH=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${_fa} OPTIONS -cl-intel-256-GRF-per-thread)
    add_ocloc_kernel(attention_prompt_gate_kv8_${TAG} SOURCE ${_kv8} DEFINES KV8_GATE=1 ${_fa})
    # attention_prompt_gate_kv8_quant rotating and quantising the gate's fp32 product (HAD_F32, fp32_operands.h); `_DUMP` test-only
    add_ocloc_kernel(attention_prompt_gate_kv8_${TAG}_F32 SOURCE ${_kv8} DEFINES KV8_GATE=1 ${_fa} HAD_F32=1)
    add_ocloc_kernel(attention_prompt_gate_kv8_${TAG}_F32_DUMP SOURCE ${_kv8} DEFINES KV8_GATE=1 ${_fa} HAD_F32=1 RQ_DUMP=1)
    # the int8 prompt pass (`--prefill-backend l0-int8`) on a chunk without dense rows: the writer's int8 q and the
    # sparse rows' int8 scores (attention/cache_int8.cl KV8_I8S, sparse_attention/prompt.cl KV8_I8S)
    add_ocloc_kernel(attention_prompt_prep_kv8_${TAG}_I8S SOURCE ${_kv8} DEFINES ${_kv8_prep} PF=1 KV8_I8S=1 ${_fa})
    add_ocloc_kernel(attention_prompt_prep_kv8_${TAG}_MR_I8S SOURCE ${_kv8}
                     DEFINES ${_kv8_prep} PF=1 KV8_I8S=1 ${_fa} ${MROPE_ROWS_DEFINES})
  endforeach()
endif()

# --- Qwen3.8-Flash-Next on the KV page pool (`--max-num-seqs`) ---
# Several requests share one KV page pool a device (mqb/mnemosyne/kv_pool.h; the QSA layers' K / V,
# their int8 scales and the indexer's compressed keys, the MTP head's too, in pages of KV_PAGE positions), so every list
# of a request in the pool form binds the paged twin of each binary that reads or writes them: the name `_PG<page>`
# after the contiguous one's (kernels::kv_paged), the same command line plus -DKV_PAGED=<page>, and the request's page
# table as a last argument. The sources' KV_PAGED blocks are undefined on every other command line:
#   attention/step.cl / attention/cache_int8.cl      attention_step_prep / attention_step_prep_kv8 at 24 / 2 heads (_S1: the MTP head's) and a tp card's 12 / 1
#   sparse_attention/select.cl             sparse_attention_select_prep (a completing block's key into its page's slot) and sparse_attention_select_score (every complete
#                         block's key through the table; the scores stay by block)
#   sparse_attention/step.cl        sparse_attention_step (each list entry's K / V row through the table)
#   attention/prompt_prep.cl / attention/cache_int8.cl   the prompt pass's writers (_KVO: the head's kv heads), attention_prompt (the dense rows,
#                         its non-split r8 form), attention_prompt_kv8, sparse_attention_prompt (the sparse rows' gathered keys)
# at every row count a list of the pool form binds: decode and verify M = 1..4, the 8-row lists 5..8 and the 16-row list
# (B70_VERIFY_M8), the prompt pass at 2048..16384 rows. The target's attention and indexer preps also as their _MR
# twins' paged forms (a start with a vision tower binds those; the MTP head's _S1, _KVO and indexer prompt pass have
# none). B70_Q4EXP_POOL_KERNELS lists them.
if(B70_Q4EXP)
  set(_q4p "")
  function(_q4p_add NAME)   # NAME's command line (SOURCE, DEFINES, OPTIONS) + KV_PAGED, as NAME_PG<page>
    cmake_parse_arguments(P "" "SOURCE" "DEFINES;OPTIONS" ${ARGN})
    add_ocloc_kernel(${NAME}_PG${KV_PAGE} SOURCE ${P_SOURCE} DEFINES ${P_DEFINES} KV_PAGED=${KV_PAGE} OPTIONS ${P_OPTIONS})
    set(_q4p ${_q4p} kernel_${NAME}_PG${KV_PAGE} PARENT_SCOPE)
  endfunction()
  # the rows of a decode / verify list: 1 always, 2..4 with the MTP head, 5..8 and 16 with the wide lists
  set(_rows 1)
  if(B70_MTP)
    list(APPEND _rows 2 3 4)
  endif()
  if(B70_MTP AND B70_VERIFY_M8)
    list(APPEND _rows 5 6 7 8 16)
  endif()
  set(_wc CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=32 CTRL_OUT=48 CTRL_DEBUG=18)
  set(_kv8d ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1)
  foreach(MM ${_rows})
    # the 16-row list reads its ids from wide_cur (CTRL_CUR 32): its QSA binaries' Control words
    # (and the one-card int8 writers at 16 rows were built on those words too)
    if(MM EQUAL 16)
      set(_kv8a ${_wc} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1)
    else()
      set(_kv8a ${_kv8d})
    endif()
    _q4p_add(attention_step_prep_M${MM}_Q24KV2 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM} ${Q4_FA_HEADS})
    _q4p_add(attention_step_prep_M${MM}_Q24KV2_MR SOURCE ${ATTN_CL}
             DEFINES ${ATTN_DEFINES} M=${MM} ${Q4_FA_HEADS} ${MROPE_DECODE_DEFINES})
    _q4p_add(attention_step_prep_M${MM}_Q24KV2_S1 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM} QKV_S=1 ${Q4_FA_HEADS})
    if(B70_KV8)
      _q4p_add(attention_step_prep_M${MM}_Q24KV2_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
               DEFINES ${_kv8a} M=${MM} QKV_S=2 ${Q4_FA_HEADS})
      _q4p_add(attention_step_prep_M${MM}_Q24KV2_MR_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
               DEFINES ${_kv8a} M=${MM} QKV_S=2 ${Q4_FA_HEADS} ${MROPE_DECODE_DEFINES})
      _q4p_add(attention_step_prep_M${MM}_Q24KV2_S1_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
               DEFINES ${_kv8a} M=${MM} QKV_S=1 ${Q4_FA_HEADS})
    endif()
    if(MM EQUAL 16 OR MM EQUAL 8)   # the list over several requests' verifies (16 rows, and 8 for two at 4 rows
                      # beside the drafter): the K / V write, the indexer and selection of runs of at most 4 rows (each
                      # run's Control words) and the attention one launch (RUNS), the target's preps also as _MR twins
                      # (each run roped at its own request's shift); at 16 the MTP head's K / V write too (_S1, index
                      # positions)
      _q4p_add(attention_step_prep_M${MM}_Q24KV2_RUNS4 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM} ${Q4_FA_HEADS} RUNS=4)
      _q4p_add(attention_step_prep_M${MM}_Q24KV2_MR_RUNS4 SOURCE ${ATTN_CL}
               DEFINES ${ATTN_DEFINES} M=${MM} ${Q4_FA_HEADS} RUNS=4 ${MROPE_DECODE_DEFINES})
      if(MM EQUAL 16)
        _q4p_add(attention_step_prep_M16_Q24KV2_S1_RUNS4 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=16 QKV_S=1 ${Q4_FA_HEADS} RUNS=4)
      endif()
      if(B70_KV8)
        _q4p_add(attention_step_prep_M${MM}_Q24KV2_KV8_RUNS4 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                 DEFINES ${_kv8a} M=${MM} QKV_S=2 ${Q4_FA_HEADS} RUNS=4)
        _q4p_add(attention_step_prep_M${MM}_Q24KV2_MR_KV8_RUNS4 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                 DEFINES ${_kv8a} M=${MM} QKV_S=2 ${Q4_FA_HEADS} RUNS=4 ${MROPE_DECODE_DEFINES})
        if(MM EQUAL 16)
          _q4p_add(attention_step_prep_M16_Q24KV2_S1_KV8_RUNS4 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                   DEFINES ${_kv8a} M=16 QKV_S=1 ${Q4_FA_HEADS} RUNS=4)
        endif()
      endif()
    endif()
    if(B70_TP)   # a tp card's 12 q / 1 kv heads
      _q4p_add(attention_step_prep_M${MM}_Q12KV1 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM} FA_Q_HEADS=12 FA_KV_HEADS=1)
      _q4p_add(attention_step_prep_M${MM}_Q12KV1_MR SOURCE ${ATTN_CL}
               DEFINES ${ATTN_DEFINES} M=${MM} FA_Q_HEADS=12 FA_KV_HEADS=1 ${MROPE_DECODE_DEFINES})
      if(B70_KV8)
        _q4p_add(attention_step_prep_M${MM}_Q12KV1_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                 DEFINES ${_kv8d} M=${MM} QKV_S=2 FA_Q_HEADS=12 FA_KV_HEADS=1)
        _q4p_add(attention_step_prep_M${MM}_Q12KV1_MR_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                 DEFINES ${_kv8d} M=${MM} QKV_S=2 FA_Q_HEADS=12 FA_KV_HEADS=1 ${MROPE_DECODE_DEFINES})
      endif()
      if(MM EQUAL 16 OR MM EQUAL 8)   # the card's lists over several requests' verifies (the indexer's: the one above)
        _q4p_add(attention_step_prep_M${MM}_Q12KV1_RUNS4 SOURCE ${ATTN_CL}
                 DEFINES ${ATTN_DEFINES} M=${MM} FA_Q_HEADS=12 FA_KV_HEADS=1 RUNS=4)
        _q4p_add(attention_step_prep_M${MM}_Q12KV1_MR_RUNS4 SOURCE ${ATTN_CL}
                 DEFINES ${ATTN_DEFINES} M=${MM} FA_Q_HEADS=12 FA_KV_HEADS=1 RUNS=4 ${MROPE_DECODE_DEFINES})
        if(B70_KV8)
          _q4p_add(attention_step_prep_M${MM}_Q12KV1_KV8_RUNS4 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                   DEFINES ${_kv8d} M=${MM} QKV_S=2 FA_Q_HEADS=12 FA_KV_HEADS=1 RUNS=4)
          _q4p_add(attention_step_prep_M${MM}_Q12KV1_MR_KV8_RUNS4 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                   DEFINES ${_kv8d} M=${MM} QKV_S=2 FA_Q_HEADS=12 FA_KV_HEADS=1 RUNS=4 ${MROPE_DECODE_DEFINES})
        endif()
      endif()
    endif()
  endforeach()
  if(B70_TP AND B70_MTP AND B70_VERIFY_M8)   # the tp card's 32-row list over five to eight requests: up to 8 runs
    _q4p_add(attention_step_prep_M32_Q12KV1_RUNS8 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=32 FA_Q_HEADS=12 FA_KV_HEADS=1 RUNS=8)
    _q4p_add(attention_step_prep_M32_Q12KV1_MR_RUNS8 SOURCE ${ATTN_CL}
             DEFINES ${ATTN_DEFINES} M=32 FA_Q_HEADS=12 FA_KV_HEADS=1 RUNS=8 ${MROPE_DECODE_DEFINES})
    if(B70_KV8)
      _q4p_add(attention_step_prep_M32_Q12KV1_KV8_RUNS8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
               DEFINES ${_kv8d} M=32 QKV_S=2 FA_Q_HEADS=12 FA_KV_HEADS=1 RUNS=8)
      _q4p_add(attention_step_prep_M32_Q12KV1_MR_KV8_RUNS8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
               DEFINES ${_kv8d} M=32 QKV_S=2 FA_Q_HEADS=12 FA_KV_HEADS=1 RUNS=8 ${MROPE_DECODE_DEFINES})
    endif()
    # the tp card's 64-row list over nine to sixteen requests: the same binaries at 64 rows over up to 16 runs
    _q4p_add(attention_step_prep_M64_Q12KV1_RUNS16 SOURCE ${ATTN_CL}
             DEFINES ${ATTN_DEFINES} M=64 FA_Q_HEADS=12 FA_KV_HEADS=1 RUNS=16)
    _q4p_add(attention_step_prep_M64_Q12KV1_MR_RUNS16 SOURCE ${ATTN_CL}
             DEFINES ${ATTN_DEFINES} M=64 FA_Q_HEADS=12 FA_KV_HEADS=1 RUNS=16 ${MROPE_DECODE_DEFINES})
    if(B70_KV8)
      _q4p_add(attention_step_prep_M64_Q12KV1_KV8_RUNS16 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
               DEFINES ${_kv8d} M=64 QKV_S=2 FA_Q_HEADS=12 FA_KV_HEADS=1 RUNS=16)
      _q4p_add(attention_step_prep_M64_Q12KV1_MR_KV8_RUNS16 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
               DEFINES ${_kv8d} M=64 QKV_S=2 FA_Q_HEADS=12 FA_KV_HEADS=1 RUNS=16 ${MROPE_DECODE_DEFINES})
    endif()
    # the narrow lists beside the 32- and 64-row ones (every request at 1 or 2 rows): the same binaries at 8 rows over
    # up to 8 runs, 16 over up to 8 and 16, 32 over up to 16 (the 16-row ones read wide_cur, the 32-row one deep_cur)
    foreach(_nr 8:8 16:8 16:16 32:16)
      string(REPLACE ":" ";" _nr ${_nr})
      list(GET _nr 0 MM)
      list(GET _nr 1 R)
      _q4p_add(attention_step_prep_M${MM}_Q12KV1_RUNS${R} SOURCE ${ATTN_CL}
               DEFINES ${ATTN_DEFINES} M=${MM} FA_Q_HEADS=12 FA_KV_HEADS=1 RUNS=${R})
      _q4p_add(attention_step_prep_M${MM}_Q12KV1_MR_RUNS${R} SOURCE ${ATTN_CL}
               DEFINES ${ATTN_DEFINES} M=${MM} FA_Q_HEADS=12 FA_KV_HEADS=1 RUNS=${R} ${MROPE_DECODE_DEFINES})
      if(B70_KV8)
        _q4p_add(attention_step_prep_M${MM}_Q12KV1_KV8_RUNS${R} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                 DEFINES ${_kv8d} M=${MM} QKV_S=2 FA_Q_HEADS=12 FA_KV_HEADS=1 RUNS=${R})
        _q4p_add(attention_step_prep_M${MM}_Q12KV1_MR_KV8_RUNS${R} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                 DEFINES ${_kv8d} M=${MM} QKV_S=2 FA_Q_HEADS=12 FA_KV_HEADS=1 RUNS=${R} ${MROPE_DECODE_DEFINES})
      endif()
    endforeach()
  endif()
  set(_tags Q24KV2)
  if(B70_TP)
    list(APPEND _tags Q12KV1)
  endif()
  foreach(TAG ${_tags})
    if(TAG STREQUAL "Q24KV2")
      set(_fa FA_Q_HEADS=24 FA_KV_HEADS=2)
    else()
      set(_fa FA_Q_HEADS=12 FA_KV_HEADS=1)
    endif()
    _q4p_add(attention_prompt_prep_q16_${TAG} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_prep.cl
             DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 Q_BF16=1 ${_fa})
    _q4p_add(attention_prompt_prep_q16_${TAG}_MR SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_prep.cl
             DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 Q_BF16=1 ${_fa} ${MROPE_ROWS_DEFINES})
    _q4p_add(attention_prompt_${TAG} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt.cl
             DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${_fa} OPTIONS -cl-intel-256-GRF-per-thread)
    if(B70_KV8)
      _q4p_add(attention_prompt_prep_kv8_${TAG} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl DEFINES ${_kv8d} PF=1 ${_fa})
      _q4p_add(attention_prompt_prep_kv8_${TAG}_I8S SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
               DEFINES ${_kv8d} PF=1 KV8_I8S=1 ${_fa})
      _q4p_add(attention_prompt_prep_kv8_${TAG}_MR SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
               DEFINES ${_kv8d} PF=1 ${_fa} ${MROPE_ROWS_DEFINES})
      _q4p_add(attention_prompt_prep_kv8_${TAG}_MR_I8S SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
               DEFINES ${_kv8d} PF=1 KV8_I8S=1 ${_fa} ${MROPE_ROWS_DEFINES})
      _q4p_add(attention_prompt_kv8_${TAG} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
               DEFINES KV8_FLASH=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${_fa} OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
  endforeach()
  if(B70_MTP)   # the MTP head's prompt pass: its kv heads only (KV_ONLY)
    _q4p_add(attention_prompt_prep_q16_Q24KV2_KVO SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_prep.cl
             DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 Q_BF16=1 ${Q4_PF_FA} KV_ONLY=1)
    if(B70_KV8)
      _q4p_add(attention_prompt_prep_kv8_Q24KV2_KVO SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
               DEFINES ${_kv8d} PF=1 ${Q4_PF_FA} KV_ONLY=1)
    endif()
  endif()
  set_property(GLOBAL APPEND PROPERTY B70_Q4EXP_POOL_KERNELS ${_q4p})
endif()

# --- hidden 2048: the q4m shape set's verify rows (B70_Q4M and B70_MTP) ---
# The generic kernels Qwen4-35B-A3B's verify lists bind at M = 2..4 (B70_Q4_SET_q4m):
# the bf16 GEMVs (a||b, the router || shared gate, the head), the int8 head, embedding_step and attention_step_prep at 16 q / 2 kv;
# and at M = 1..4 the MTP head's bf16 q||k||v and attention_step_prep over an S = 1 qkv (QKV_S = 1); at M = 1 the head's bf16
# fc 4096 -> 2048. With B70_VERIFY_M8, the 16-row list's embedding_step and attention_step_prep (and its S1).
if(B70_Q4M AND B70_MTP)
  foreach(MM 2 3 4)
    add_ocloc_kernel(attention_step_prep_M${MM}_Q16KV2 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM} ${Q4M_FA_HEADS})
  endforeach()
  foreach(MM 1 2 3 4)
    add_ocloc_kernel(attention_step_prep_M${MM}_Q16KV2_S1 SOURCE ${ATTN_CL}
                     DEFINES ${ATTN_DEFINES} M=${MM} QKV_S=1 ${Q4M_FA_HEADS})
  endforeach()
  if(B70_VERIFY_M8)
    add_ocloc_kernel(attention_step_prep_M16_Q16KV2 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=16 ${Q4M_FA_HEADS})
    add_ocloc_kernel(attention_step_prep_M16_Q16KV2_S1 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=16 QKV_S=1 ${Q4M_FA_HEADS})
  endif()
endif()

if(B70_MTP AND B70_VERIFY_M8 AND B70_KV8)
  set(BROW_DEFINES BATCH_ROWS=1 BROW_WORDS=8 BROW_POS=0 BROW_KVB=1 BROW_SRC=2 BROW_DST=3 BROW_SLOT=4)
  foreach(MM 1 2 3 4 5 6 7 8)
    add_ocloc_kernel(attention_step_prep_M${MM}_ROWS SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} ${BROW_DEFINES} M=${MM})
    add_ocloc_kernel(attention_step_prep_M${MM}_S1_ROWS SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} ${BROW_DEFINES} M=${MM} QKV_S=1)
    add_ocloc_kernel(attention_step_walk_M${MM}_T${ATTN_V2_TGT}_ROWS SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/step_walk.cl
                     DEFINES ${CTRL_DEFINES} ${BROW_DEFINES} M=${MM} TGT=${ATTN_V2_TGT} EXP2=${ATTN_V2_EXP2})
    add_ocloc_kernel(attention_step_prep_M${MM}_KV8_ROWS SOURCE ${KV8_CL}
                     DEFINES ${KV8_PREP_DEFINES} ${BROW_DEFINES} M=${MM} QKV_S=2)
    add_ocloc_kernel(attention_step_prep_M${MM}_S1_KV8_ROWS SOURCE ${KV8_CL}
                     DEFINES ${KV8_PREP_DEFINES} ${BROW_DEFINES} M=${MM} QKV_S=1)
    add_ocloc_kernel(attention_step_walk_M${MM}_T${ATTN_V2_TGT}_KV8_ROWS SOURCE ${KV8_CL}
                     DEFINES ${CTRL_DEFINES} ${BROW_DEFINES} KV8_DEC=1 M=${MM} TGT=${ATTN_V2_TGT})
  endforeach()
endif()

# --- the slots' KV in pages ---
# An engine with sequence slots holds every
# slot's full-attention KV in pages of KV_PAGE positions behind a page table (mqb/mnemosyne/kv_form.h, SlotDims), and its
# lists - every slot's, slot 0's too, and the row lists - bind these paged twins of the binaries that read or write the
# KV: the name `_PG<page>` after the unpaged one's (kernels::kv_paged), -DKV_PAGED=<page>, and the table as a last
# argument; a one-slot engine binds none of these. The prefill twins are in
# the folders' CMakeLists.txt.
#   attention_step_prep_M<M>[_S1][_KV8]_PG<page>          the per-slot lists' writers (M = 1..4: plain, verify, the head's)
#   attention_step_walk_M<M>_T32[_KV8]_PG<page>             their decode attention (and the head's draft attention)
#   attention_step_prep_M<M>[_S1][_KV8]_ROWS_PG<page>     the row lists' (M = 2..8)
#   attention_step_walk_M<M>_T32[_KV8]_ROWS_PG<page>
#   attention_rows_M<M>_T32[_KV8]_PG<page>    the verify lists' DPAS attention (M = 2..4, VDPAS_LEVERS_PAIR)
if(B70_MTP AND B70_VERIFY_M8 AND B70_KV8)
  set(PG _PG${KV_PAGE})
  # M = 1..4; slot 0 beside the DFlash drafter verifies at M = 5..8 too (its tap verify lists).
  foreach(MM 1 2 3 4 5 6 7 8)
    add_ocloc_kernel(attention_step_prep_M${MM}${PG} SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM} KV_PAGED=${KV_PAGE})
    add_ocloc_kernel(attention_step_prep_M${MM}_S1${PG} SOURCE ${ATTN_CL}
                     DEFINES ${ATTN_DEFINES} M=${MM} QKV_S=1 KV_PAGED=${KV_PAGE})
    add_ocloc_kernel(attention_step_walk_M${MM}_T${ATTN_V2_TGT}${PG} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/step_walk.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} TGT=${ATTN_V2_TGT} EXP2=${ATTN_V2_EXP2} KV_PAGED=${KV_PAGE})
    add_ocloc_kernel(attention_step_prep_M${MM}_KV8${PG} SOURCE ${KV8_CL}
                     DEFINES ${KV8_PREP_DEFINES} M=${MM} QKV_S=2 KV_PAGED=${KV_PAGE})
    add_ocloc_kernel(attention_step_prep_M${MM}_S1_KV8${PG} SOURCE ${KV8_CL}
                     DEFINES ${KV8_PREP_DEFINES} M=${MM} QKV_S=1 KV_PAGED=${KV_PAGE})
    add_ocloc_kernel(attention_step_walk_M${MM}_T${ATTN_V2_TGT}_KV8${PG} SOURCE ${KV8_CL}
                     DEFINES ${CTRL_DEFINES} KV8_DEC=1 M=${MM} TGT=${ATTN_V2_TGT} KV_PAGED=${KV_PAGE})
  endforeach()
  foreach(MM 2 3 4 5 6 7 8)
    add_ocloc_kernel(attention_step_prep_M${MM}_ROWS${PG} SOURCE ${ATTN_CL}
                     DEFINES ${ATTN_DEFINES} ${BROW_DEFINES} M=${MM} KV_PAGED=${KV_PAGE})
    add_ocloc_kernel(attention_step_prep_M${MM}_S1_ROWS${PG} SOURCE ${ATTN_CL}
                     DEFINES ${ATTN_DEFINES} ${BROW_DEFINES} M=${MM} QKV_S=1 KV_PAGED=${KV_PAGE})
    add_ocloc_kernel(attention_step_walk_M${MM}_T${ATTN_V2_TGT}_ROWS${PG} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/step_walk.cl
                     DEFINES ${CTRL_DEFINES} ${BROW_DEFINES} M=${MM} TGT=${ATTN_V2_TGT} EXP2=${ATTN_V2_EXP2}
                             KV_PAGED=${KV_PAGE})
    add_ocloc_kernel(attention_step_prep_M${MM}_KV8_ROWS${PG} SOURCE ${KV8_CL}
                     DEFINES ${KV8_PREP_DEFINES} ${BROW_DEFINES} M=${MM} QKV_S=2 KV_PAGED=${KV_PAGE})
    add_ocloc_kernel(attention_step_prep_M${MM}_S1_KV8_ROWS${PG} SOURCE ${KV8_CL}
                     DEFINES ${KV8_PREP_DEFINES} ${BROW_DEFINES} M=${MM} QKV_S=1 KV_PAGED=${KV_PAGE})
    add_ocloc_kernel(attention_step_walk_M${MM}_T${ATTN_V2_TGT}_KV8_ROWS${PG} SOURCE ${KV8_CL}
                     DEFINES ${CTRL_DEFINES} ${BROW_DEFINES} KV8_DEC=1 M=${MM} TGT=${ATTN_V2_TGT} KV_PAGED=${KV_PAGE})
  endforeach()
  # the 16- and 32-row lists' KV writers, main and head (their attention runs the 8-row builds above
  # on groups of 8 rows; every other per-row build is the one-sequence 16- / 32-row lists')
  foreach(MM 16 32)
    add_ocloc_kernel(attention_step_prep_M${MM}_ROWS${PG} SOURCE ${ATTN_CL}
                     DEFINES ${ATTN_DEFINES} ${BROW_DEFINES} M=${MM} KV_PAGED=${KV_PAGE})
    add_ocloc_kernel(attention_step_prep_M${MM}_S1_ROWS${PG} SOURCE ${ATTN_CL}
                     DEFINES ${ATTN_DEFINES} ${BROW_DEFINES} M=${MM} QKV_S=1 KV_PAGED=${KV_PAGE})
    add_ocloc_kernel(attention_step_prep_M${MM}_KV8_ROWS${PG} SOURCE ${KV8_CL}
                     DEFINES ${KV8_PREP_DEFINES} ${BROW_DEFINES} M=${MM} QKV_S=2 KV_PAGED=${KV_PAGE})
    add_ocloc_kernel(attention_step_prep_M${MM}_S1_KV8_ROWS${PG} SOURCE ${KV8_CL}
                     DEFINES ${KV8_PREP_DEFINES} ${BROW_DEFINES} M=${MM} QKV_S=1 KV_PAGED=${KV_PAGE})
  endforeach()
  # their attention - attention_rows at the one-sequence M 8 lines' levers (SOLO), a run of up to 8 rows a work-group (BATCH_ROWS, grid dimension 2), the partials of attention_step_walk's 8-row groups
  # (ROWS_W: the widest list) for their reduce (attention_step_walk_M8_T32[_KV8]_ROWS_PG<page> above)
  if(B70_VERIFY_DPAS)
    foreach(KV8 0 1)
      set(_kv "")
      if(KV8)
        set(_kv _KV8)
      endif()
      # at the pool's key blocks a run (kPoolAttnBlocks, 8: every list of the
      # pool at one count, so a row's bits do not depend on its list), their reduce the v2 row build at the same
      # blocks below
      add_ocloc_kernel(attention_rows_M8_T${POOL_ATTN_TGT}${_kv}_ROWS${PG} SOURCE ${VDPAS_CL}
                       DEFINES ${CTRL_DEFINES} ${BROW_DEFINES} M=8 TGT=${POOL_ATTN_TGT} ${VDPAS_LEVERS_SOLO}
                               PVX=${_vdpas_pvx_8} KV8=${KV8}
                               KV_PAGED=${KV_PAGE} ROWS_W=32
                       OPTIONS ${VDPAS_OPTIONS})
    endforeach()
    add_ocloc_kernel(attention_step_walk_M8_T${POOL_ATTN_TGT}_ROWS${PG} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/step_walk.cl
                     DEFINES ${CTRL_DEFINES} ${BROW_DEFINES} M=8 TGT=${POOL_ATTN_TGT} EXP2=${ATTN_V2_EXP2}
                             KV_PAGED=${KV_PAGE})
    add_ocloc_kernel(attention_step_walk_M8_T${POOL_ATTN_TGT}_KV8_ROWS${PG} SOURCE ${KV8_CL}
                     DEFINES ${CTRL_DEFINES} ${BROW_DEFINES} KV8_DEC=1 M=8 TGT=${POOL_ATTN_TGT} KV_PAGED=${KV_PAGE})
  endif()
  # a slot's own lists in the pool (model/qwen38/verify_attn.h, pool_attn): attention_rows at the pool's key blocks at
  # M = 1..7 and its reduce, both KV forms, paged (M = 8: the one-sequence 8-row lines'
  # attention_rows_M8_T8[_KV8]_PG<page>). The levers move who computes a value, not the value: M = 1 the plain split
  # (no row-block pair at one row), 2..4 PAIR, 5..7 SOLO, as the one-sequence lines.
  if(B70_VERIFY_DPAS)
    foreach(MM 1 2 3 4 5 6 7)
      if(MM EQUAL 1)
        set(_pl_lv KT=32 PACK_H=0 KS=4 DSPLIT=256 QSPLIT=1 PSPLIT=1)
      elseif(MM LESS_EQUAL 4)
        set(_pl_lv ${VDPAS_LEVERS_PAIR} PVX=${_vdpas_pvx_${MM}})
      else()
        set(_pl_lv ${VDPAS_LEVERS_SOLO} PVX=${_vdpas_pvx_${MM}})
      endif()
      foreach(KV8 0 1)
        set(_kv "")
        if(KV8)
          set(_kv _KV8)
        endif()
        add_ocloc_kernel(attention_rows_M${MM}_T${POOL_ATTN_TGT}${_kv}${PG} SOURCE ${VDPAS_CL}
                         DEFINES ${CTRL_DEFINES} M=${MM} TGT=${POOL_ATTN_TGT} ${_pl_lv} KV8=${KV8} KV_PAGED=${KV_PAGE}
                         OPTIONS ${VDPAS_OPTIONS})
      endforeach()
      add_ocloc_kernel(attention_step_walk_M${MM}_T${POOL_ATTN_TGT}${PG} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/step_walk.cl
                       DEFINES ${CTRL_DEFINES} M=${MM} TGT=${POOL_ATTN_TGT} EXP2=${ATTN_V2_EXP2} KV_PAGED=${KV_PAGE})
      add_ocloc_kernel(attention_step_walk_M${MM}_T${POOL_ATTN_TGT}_KV8${PG} SOURCE ${KV8_CL}
                       DEFINES ${CTRL_DEFINES} KV8_DEC=1 M=${MM} TGT=${POOL_ATTN_TGT} KV_PAGED=${KV_PAGE})
    endforeach()
  endif()
endif()
# ==== the slots' KV in pages ==== (end; the DPAS twins follow block) ====

# --- tensor parallel sequence slots (`--parallel tp --max-num-seqs`, Qwen3.8) ---
# At a tp card's shapes (model::tp_card_desc: FA 12 q / 2 kv heads, GDN 8 k / 24 v heads over
# conv 5120), each the command line of its unpaged tp twin (the tp blocks above) or of its one-card row twin (the row
# block) plus KV_PAGED and the card's shape defines; no source is copied, and a one-sequence tp engine binds none of
# these. What a slot's lists and the row lists bind on a card (model::q38::tp_decode_names):
#   attention_step_prep_M<M>_Q12KV2[_KV8]_PG2048          a slot's plain, MTP verify and tap verify lists' KV writers (M = 1..8)
#   attention_step_walk_M<M>_T32_Q12KV2[_KV8]_PG2048        their decode attention, and attention_rows at the tp lines' levers
#   attention_rows_M<M>_T<T>_Q12KV2[_KV8]_PG2048 (with the 8-row lists' reduce attention_step_walk_M8_T8 at 8 key blocks)
#   delta_step_rows_M<M>_GK8V24                   the row lists' delta-net step (M = 2..8): BR_GDN_TP's strides are one
#                                               whole-model state of the card (48 x 24 x 128 x 128 floats) and ring
#                                               (48 x 32 x 5120 ushorts)
#   attention_step_prep_M<M>_Q12KV2[_KV8]_ROWS_PG2048     the row lists' KV writers and attention (M = 2..8)
#   attention_step_walk_M<M>_T32_Q12KV2[_KV8]_ROWS_PG2048
# The MTP head is whole on each card at one card's shapes: its paged and row binaries are the one-card blocks above.
if(B70_TP AND B70_MTP AND B70_VERIFY_M8 AND B70_KV8)
  foreach(MM 1 2 3 4 5 6 7 8)
    b70_variant(attention SET tp NAME attention_step_prep_M${MM}_Q12KV2${PG} SOURCE ${ATTN_CL}
                DEFINES ${ATTN_DEFINES} M=${MM} ${TP_FA_HEADS} KV_PAGED=${KV_PAGE})
    b70_variant(attention SET tp NAME attention_step_walk_M${MM}_T${ATTN_V2_TGT}_Q12KV2${PG} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/step_walk.cl
                DEFINES ${CTRL_DEFINES} M=${MM} TGT=${ATTN_V2_TGT} EXP2=${ATTN_V2_EXP2} ${TP_FA_HEADS}
                        KV_PAGED=${KV_PAGE})
    b70_variant(attention SET tp NAME attention_step_prep_M${MM}_Q12KV2_KV8${PG} SOURCE ${KV8_CL}
                DEFINES ${KV8_PREP_DEFINES} M=${MM} QKV_S=2 ${TP_FA_HEADS} KV_PAGED=${KV_PAGE})
    b70_variant(attention SET tp NAME attention_step_walk_M${MM}_T${ATTN_V2_TGT}_Q12KV2_KV8${PG} SOURCE ${KV8_CL}
                DEFINES ${CTRL_DEFINES} KV8_DEC=1 M=${MM} TGT=${ATTN_V2_TGT} ${TP_FA_HEADS} KV_PAGED=${KV_PAGE})
  endforeach()
  if(B70_VERIFY_DPAS)
    foreach(MM 2 3 4 5 6 7)   # 8 rows bind 8 key blocks (below)
      if(MM LESS_EQUAL 4)
        set(_tpg_lv ${VDPAS_LEVERS_PAIR} PVX=${_vdpas_pvx_${MM}})
      else()
        set(_tpg_lv ${VDPAS_LEVERS_SOLO} PVX=${_vdpas_pvx_${MM}})
      endif()
      foreach(KV8 0 1)
        set(_kv "")
        if(KV8)
          set(_kv _KV8)
        endif()
        b70_variant(attention SET tp NAME attention_rows_M${MM}_T${ATTN_V2_TGT}_Q12KV2${_kv}${PG} SOURCE ${VDPAS_CL}
                    DEFINES ${CTRL_DEFINES} M=${MM} TGT=${ATTN_V2_TGT} ${_tpg_lv} KV8=${KV8} ${TP_FA_HEADS}
                            KV_PAGED=${KV_PAGE}
                    OPTIONS ${VDPAS_OPTIONS})
      endforeach()
    endforeach()
    b70_variant(attention SET tp NAME attention_step_walk_M8_T8_Q12KV2${PG} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/step_walk.cl
                DEFINES ${CTRL_DEFINES} M=8 TGT=8 EXP2=${ATTN_V2_EXP2} ${TP_FA_HEADS} KV_PAGED=${KV_PAGE})
    b70_variant(attention SET tp NAME attention_step_walk_M8_T8_Q12KV2_KV8${PG} SOURCE ${KV8_CL}
                DEFINES ${CTRL_DEFINES} KV8_DEC=1 M=8 TGT=8 ${TP_FA_HEADS} KV_PAGED=${KV_PAGE})
    foreach(KV8 0 1)
      set(_kv "")
      if(KV8)
        set(_kv _KV8)
      endif()
      # the _SW2 twin is what the lists bind (the unpaged block's note); the plain one attn_slice_wg_test's reference
      foreach(SW "" 2)
        set(_sw "")
        set(_swd "")
        if(SW)
          set(_sw _SW${SW})
          set(_swd SLICE_WG=${SW})
        endif()
        b70_variant(attention SET tp NAME attention_rows_M8_T8_Q12KV2${_kv}${_sw}${PG} SOURCE ${VDPAS_CL}
                    DEFINES ${CTRL_DEFINES} M=8 TGT=8 ${VDPAS_LEVERS_SOLO} PVX=${_vdpas_pvx_8} KV8=${KV8} ${TP_FA_HEADS}
                            KV_PAGED=${KV_PAGE} ${_swd}
                    OPTIONS ${VDPAS_OPTIONS})
      endforeach()
    endforeach()
    # a slot's own lists in the pool at the card's heads (the one-card block's pool lines): M = 1..7 at the pool's key
    # blocks and their reduce, both KV forms (M = 8: the lines above)
    foreach(MM 1 2 3 4 5 6 7)
      if(MM EQUAL 1)
        set(_tpl_lv KT=32 PACK_H=0 KS=4 DSPLIT=256 QSPLIT=1 PSPLIT=1)
      elseif(MM LESS_EQUAL 4)
        set(_tpl_lv ${VDPAS_LEVERS_PAIR} PVX=${_vdpas_pvx_${MM}})
      else()
        set(_tpl_lv ${VDPAS_LEVERS_SOLO} PVX=${_vdpas_pvx_${MM}})
      endif()
      foreach(KV8 0 1)
        set(_kv "")
        if(KV8)
          set(_kv _KV8)
        endif()
        b70_variant(attention SET tp NAME attention_rows_M${MM}_T${POOL_ATTN_TGT}_Q12KV2${_kv}${PG} SOURCE ${VDPAS_CL}
                    DEFINES ${CTRL_DEFINES} M=${MM} TGT=${POOL_ATTN_TGT} ${_tpl_lv} KV8=${KV8} ${TP_FA_HEADS}
                            KV_PAGED=${KV_PAGE}
                    OPTIONS ${VDPAS_OPTIONS})
      endforeach()
      b70_variant(attention SET tp NAME attention_step_walk_M${MM}_T${POOL_ATTN_TGT}_Q12KV2${PG} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/step_walk.cl
                  DEFINES ${CTRL_DEFINES} M=${MM} TGT=${POOL_ATTN_TGT} EXP2=${ATTN_V2_EXP2} ${TP_FA_HEADS}
                          KV_PAGED=${KV_PAGE})
      b70_variant(attention SET tp NAME attention_step_walk_M${MM}_T${POOL_ATTN_TGT}_Q12KV2_KV8${PG} SOURCE ${KV8_CL}
                  DEFINES ${CTRL_DEFINES} KV8_DEC=1 M=${MM} TGT=${POOL_ATTN_TGT} ${TP_FA_HEADS} KV_PAGED=${KV_PAGE})
    endforeach()
  endif()
  foreach(MM 2 3 4 5 6 7 8)
    b70_variant(attention SET tp NAME attention_step_prep_M${MM}_Q12KV2_ROWS${PG} SOURCE ${ATTN_CL}
                DEFINES ${ATTN_DEFINES} ${BROW_DEFINES} M=${MM} ${TP_FA_HEADS} KV_PAGED=${KV_PAGE})
    b70_variant(attention SET tp NAME attention_step_prep_M${MM}_Q12KV2_KV8_ROWS${PG} SOURCE ${KV8_CL}
                DEFINES ${KV8_PREP_DEFINES} ${BROW_DEFINES} M=${MM} QKV_S=2 ${TP_FA_HEADS} KV_PAGED=${KV_PAGE})
    b70_variant(attention SET tp NAME attention_step_walk_M${MM}_T${ATTN_V2_TGT}_Q12KV2_ROWS${PG} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/step_walk.cl
                DEFINES ${CTRL_DEFINES} ${BROW_DEFINES} M=${MM} TGT=${ATTN_V2_TGT} EXP2=${ATTN_V2_EXP2}
                        ${TP_FA_HEADS} KV_PAGED=${KV_PAGE})
    b70_variant(attention SET tp NAME attention_step_walk_M${MM}_T${ATTN_V2_TGT}_Q12KV2_KV8_ROWS${PG} SOURCE ${KV8_CL}
                DEFINES ${CTRL_DEFINES} ${BROW_DEFINES} KV8_DEC=1 M=${MM} TGT=${ATTN_V2_TGT} ${TP_FA_HEADS}
                        KV_PAGED=${KV_PAGE})
  endforeach()
  foreach(MM 16 32)
    b70_variant(attention SET tp NAME attention_step_prep_M${MM}_Q12KV2_ROWS${PG} SOURCE ${ATTN_CL}
                DEFINES ${ATTN_DEFINES} ${BROW_DEFINES} M=${MM} ${TP_FA_HEADS} KV_PAGED=${KV_PAGE})
    b70_variant(attention SET tp NAME attention_step_prep_M${MM}_Q12KV2_KV8_ROWS${PG} SOURCE ${KV8_CL}
                DEFINES ${KV8_PREP_DEFINES} ${BROW_DEFINES} M=${MM} QKV_S=2 ${TP_FA_HEADS} KV_PAGED=${KV_PAGE})
  endforeach()
  if(B70_VERIFY_DPAS)
    foreach(KV8 0 1)
      set(_kv "")
      if(KV8)
        set(_kv _KV8)
      endif()
      b70_variant(attention SET tp NAME attention_rows_M8_T${POOL_ATTN_TGT}_Q12KV2${_kv}_ROWS${PG} SOURCE ${VDPAS_CL}
                  DEFINES ${CTRL_DEFINES} ${BROW_DEFINES} M=8 TGT=${POOL_ATTN_TGT} ${VDPAS_LEVERS_SOLO}
                          PVX=${_vdpas_pvx_8} KV8=${KV8}
                          ${TP_FA_HEADS}
                          KV_PAGED=${KV_PAGE} ROWS_W=32
                  OPTIONS ${VDPAS_OPTIONS})
    endforeach()
    b70_variant(attention SET tp NAME attention_step_walk_M8_T${POOL_ATTN_TGT}_Q12KV2_ROWS${PG} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/step_walk.cl
                DEFINES ${CTRL_DEFINES} ${BROW_DEFINES} M=8 TGT=${POOL_ATTN_TGT} EXP2=${ATTN_V2_EXP2} ${TP_FA_HEADS}
                        KV_PAGED=${KV_PAGE})
    b70_variant(attention SET tp NAME attention_step_walk_M8_T${POOL_ATTN_TGT}_Q12KV2_KV8_ROWS${PG} SOURCE ${KV8_CL}
                DEFINES ${CTRL_DEFINES} ${BROW_DEFINES} KV8_DEC=1 M=8 TGT=${POOL_ATTN_TGT} ${TP_FA_HEADS}
                        KV_PAGED=${KV_PAGE})
  endif()
endif()

# --- tensor parallel `--deterministic` (Qwen3.8) ---
# What a card's lists bind under TpLink::deterministic beyond the blocks above (model::q38::tp_decode_names'
# det walks), so a row's bits do not depend on the list that computes it:
#   cards_step_M<M>_K5120_G20_S4_F_R<R>_BF16   the 1..8-row lists' crossing with the 16- and 32-row lists' wire: the folded
#                                            row rounded to bf16 on the wire and in the fold (TP_WIRE_BF16), sent by
#                                            cards_step_send after the plain linear (no fold-send tail)
#   residual_step_silu_mul_M32_I8704                  the 32-row step's SiLU after gate||up at its S 8, as every other list's
#   attention_rows_M<M>_T8_Q12KV2[_KV8]    one sequence's lists in the pool's attention form, unpaged (M = 1..7; the
#   attention_step_walk_M<M>_T8_Q12KV2[_KV8]             8-row line and its reduce are the 8-row verify's), each the command line of
#                                            its _PG2048 twin above without KV_PAGED
if(B70_TP AND B70_MTP AND B70_VERIFY_M8 AND B70_KV8)
  if(B70_VERIFY_DPAS)
    foreach(MM 1 2 3 4 5 6 7)
      if(MM EQUAL 1)
        set(_tpl_lv KT=32 PACK_H=0 KS=4 DSPLIT=256 QSPLIT=1 PSPLIT=1)
      elseif(MM LESS_EQUAL 4)
        set(_tpl_lv ${VDPAS_LEVERS_PAIR} PVX=${_vdpas_pvx_${MM}})
      else()
        set(_tpl_lv ${VDPAS_LEVERS_SOLO} PVX=${_vdpas_pvx_${MM}})
      endif()
      foreach(KV8 0 1)
        set(_kv "")
        if(KV8)
          set(_kv _KV8)
        endif()
        b70_variant(attention SET tp NAME attention_rows_M${MM}_T${POOL_ATTN_TGT}_Q12KV2${_kv} SOURCE ${VDPAS_CL}
                    DEFINES ${CTRL_DEFINES} M=${MM} TGT=${POOL_ATTN_TGT} ${_tpl_lv} KV8=${KV8} ${TP_FA_HEADS}
                    OPTIONS ${VDPAS_OPTIONS})
      endforeach()
      b70_variant(attention SET tp NAME attention_step_walk_M${MM}_T${POOL_ATTN_TGT}_Q12KV2 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/step_walk.cl
                  DEFINES ${CTRL_DEFINES} M=${MM} TGT=${POOL_ATTN_TGT} EXP2=${ATTN_V2_EXP2} ${TP_FA_HEADS})
      b70_variant(attention SET tp NAME attention_step_walk_M${MM}_T${POOL_ATTN_TGT}_Q12KV2_KV8 SOURCE ${KV8_CL}
                  DEFINES ${CTRL_DEFINES} KV8_DEC=1 M=${MM} TGT=${POOL_ATTN_TGT} ${TP_FA_HEADS})
    endforeach()
  endif()
endif()

# --- hidden 2048: the q4m shape set's 5..8-row, paged and int8 KV rows ---
# The generic kernels Qwen4-35B-A3B's lists bind beyond the verify rows above: the bf16 GEMVs (a||b, the router ||
# shared gate, the head, the MTP head's q||k||v) and embedding_step at M = 5..8; the KV writers attention_step_prep at 16 q / 2 kv
# heads on the KV page pool (M = 1..4, plain and the head's S1: its pool names test) and over the int8 cache (attention/cache_int8.cl's
# writer: one sequence's and the pool's).
if(B70_Q4M AND B70_MTP AND B70_VERIFY_M8 AND B70_KV8)
  foreach(MM 1 2 3 4)
    add_ocloc_kernel(attention_step_prep_M${MM}_Q16KV2${PG} SOURCE ${ATTN_CL}
                     DEFINES ${ATTN_DEFINES} M=${MM} ${Q4M_FA_HEADS} KV_PAGED=${KV_PAGE})
    add_ocloc_kernel(attention_step_prep_M${MM}_Q16KV2_S1${PG} SOURCE ${ATTN_CL}
                     DEFINES ${ATTN_DEFINES} M=${MM} QKV_S=1 ${Q4M_FA_HEADS} KV_PAGED=${KV_PAGE})
  endforeach()
endif()
if(B70_Q4M AND B70_KV8)
  foreach(MM 1 2 3 4)
    add_ocloc_kernel(attention_step_prep_M${MM}_Q16KV2_KV8 SOURCE ${KV8_CL}
                     DEFINES ${KV8_PREP_DEFINES} M=${MM} QKV_S=2 ${Q4M_FA_HEADS})
    if(B70_MTP)
      add_ocloc_kernel(attention_step_prep_M${MM}_Q16KV2_S1_KV8 SOURCE ${KV8_CL}
                       DEFINES ${KV8_PREP_DEFINES} M=${MM} QKV_S=1 ${Q4M_FA_HEADS})
    endif()
  endforeach()
  if(B70_MTP AND B70_VERIFY_M8)
    foreach(MM 1 2 3 4)
      add_ocloc_kernel(attention_step_prep_M${MM}_Q16KV2_KV8_PG${KV_PAGE} SOURCE ${KV8_CL}
                       DEFINES ${KV8_PREP_DEFINES} M=${MM} QKV_S=2 ${Q4M_FA_HEADS} KV_PAGED=${KV_PAGE})
      add_ocloc_kernel(attention_step_prep_M${MM}_Q16KV2_S1_KV8_PG${KV_PAGE} SOURCE ${KV8_CL}
                       DEFINES ${KV8_PREP_DEFINES} M=${MM} QKV_S=1 ${Q4M_FA_HEADS} KV_PAGED=${KV_PAGE})
    endforeach()
  endif()
endif()

# --- the M-RoPE builds of the Qwen3.8 attention writers ---
# Each is the command line of its plain binary (add_mr_twin) plus -DMROPE (kernels/attention/mrope.h) - the
# images (Qwen3.8-27B 24 / 4 heads, a tensor-parallel Qwen3.8 card 12 / 2).
# The name is the plain one with `_MR` after its shape suffix (kernels::attention::attn_prep_variant's `mr`): attention_step_prep_M<M>[_Q<q>KV<kv>]
# _MR[_KV8][_ROWS][_PG<page>][_TREE] at every M, KV form, row build, page and draft tree those shapes have, the MTP
# head's `_S1` writers aside (the head keeps index positions). Every list the engine captures binds these in place of
# the plain ones; the 16 / 2 ones at M 1..8 and 16 are the Qwen4-35B-A3B set's too (the same command line, built here
# first).
get_property(_mr_decode DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} PROPERTY BUILDSYSTEM_TARGETS)
list(FILTER _mr_decode INCLUDE REGEX "^kernel_attention_step_prep_M[0-9]+(_Q16KV2|_Q12KV2)?(_KV8)?(_ROWS)?(_PG[0-9]+)?(_TREE)?$")
foreach(_t IN LISTS _mr_decode)
  string(REGEX REPLACE "^kernel_" "" _n "${_t}")
  string(REGEX REPLACE "^(attention_step_prep_M[0-9]+(_Q16KV2|_Q12KV2)?)(.*)$" "\\1_MR\\3" _mr "${_n}")
  add_mr_twin(${_n} ${_mr} 0)
endforeach()

function(add_attention_shape_set HIDDEN LOW QH KVH GK GV IDXH IDXD E K INTER PLEH PLED DENSE DN_S SILU MR)
  q4_shape_set_widths()

  # --- the decode rows (M 1..4: decode and the verify lists), the 8-row lists (5..8, their ids in the 8 slots of
  # CTRL_DEFINES) and the 16-row list; the 8-row lists are the 16-row list's form (the ring writes at the commit) --------
  foreach(MM IN LISTS ROWS WIDE)
    if(MM EQUAL 16)
      set(_c ${_wc})
    else()
      set(_c ${CTRL_DEFINES})
    endif()
    # the attention prep (int4 S2 and the head's bf16 S1) and the sparse decode attention at the set's heads
    q4_set_kernel(attention_step_prep_M${MM}${_fs} SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM} ${_fh})
    if(MR)
      q4_set_kernel(attention_step_prep_M${MM}${_fs}_MR SOURCE ${ATTN_CL}
                    DEFINES ${ATTN_DEFINES} M=${MM} ${_fh} ${MROPE_DECODE_DEFINES})
    endif()
    q4_set_kernel(attention_step_prep_M${MM}${_fs}_S1 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM} QKV_S=1 ${_fh})
    # --kv-cache int8 (a MoE set): the writers (attention/cache_int8.cl, the int4 S2 and the head's S1) and the attention over the int8
    # rows (KV8=1) - Flash-Next's int8 KV block at the set's heads
    if(B70_KV8 AND E GREATER 0)
      q4_set_kernel(attention_step_prep_M${MM}${_fs}_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                    DEFINES ${_c} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1 M=${MM} QKV_S=2 ${_fh})
      if(MR)
        q4_set_kernel(attention_step_prep_M${MM}${_fs}_MR_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                      DEFINES ${_c} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1 M=${MM} QKV_S=2 ${_fh} ${MROPE_DECODE_DEFINES})
      endif()
      q4_set_kernel(attention_step_prep_M${MM}${_fs}_S1_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                    DEFINES ${_c} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1 M=${MM} QKV_S=1 ${_fh})
    endif()
  endforeach()
  q4_set_bind(attention_prompt_prep_q16${_fs})
  if(MR)
    q4_set_kernel(attention_prompt_prep_q16${_fs}_MR SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_prep.cl
                  DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 Q_BF16=1 ${_fh} ${MROPE_ROWS_DEFINES})
  endif()
  q4_set_bind(attention_prompt_prep_q16${_fs}_KVO)   # the head pass: the kv heads only
  q4_set_bind(attention_prompt${_fs})
  q4_set_bind(attention_prompt_composed${_fs})
  # a MoE set's mixer operand from the fin's fp32 rows and gate operand from its fp32 product (fp32_operands.h)
  if(E GREATER 0)
    q4_set_bind(attention_prompt_composed${_fs}_F32)
  endif()
  # --kv-cache int8 (a MoE set): the prompt pass's writer (_KVO the head's kv heads, _I8S the int8 walk's int8 q), the
  # dense rows' flash and gate over the int8 rows, the sparse rows' flash (_I8S: int8 scores) - Flash-Next's int8 KV
  # block at the set's heads (the flash's HPW: kernels::attention::pf_flash_hpw)
  if(B70_KV8 AND E GREATER 0)
    math(EXPR _hpw1 "${_gqa} % 6")
    if(_hpw1 EQUAL 0)
      set(_hpw1 6)
    else()
      set(_hpw1 ${_gqa})
    endif()
    set(_kp ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1 PF=1 ${_fh})
    q4_set_kernel(attention_prompt_prep_kv8${_fs} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl DEFINES ${_kp})
    q4_set_kernel(attention_prompt_prep_kv8${_fs}_KVO SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl DEFINES ${_kp} KV_ONLY=1)
    q4_set_kernel(attention_prompt_prep_kv8${_fs}_I8S SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl DEFINES ${_kp} KV8_I8S=1)
    if(MR)
      q4_set_kernel(attention_prompt_prep_kv8${_fs}_MR SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                    DEFINES ${_kp} ${MROPE_ROWS_DEFINES})
      q4_set_kernel(attention_prompt_prep_kv8${_fs}_MR_I8S SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                    DEFINES ${_kp} KV8_I8S=1 ${MROPE_ROWS_DEFINES})
    endif()
    q4_set_kernel(attention_prompt_kv8${_fs} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                  DEFINES KV8_FLASH=1 KT=64 RPW=8 HPW=${_hpw1} QREG=0 EXP2=1 ${_fh} OPTIONS -cl-intel-256-GRF-per-thread)
    q4_set_kernel(attention_prompt_gate_kv8${_fs} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl DEFINES KV8_GATE=1 ${_fh})
    # the gate rotating and quantising its fp32 product (HAD_F32, fp32_operands.h); `_DUMP` test-only
    q4_set_moe_kernel(attention_prompt_gate_kv8${_fs}_F32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                      DEFINES KV8_GATE=1 ${_fh} HAD_F32=1)
    q4_set_test_kernel(attention_prompt_gate_kv8${_fs}_F32_DUMP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                       DEFINES KV8_GATE=1 ${_fh} HAD_F32=1 RQ_DUMP=1)
  endif()
endfunction()

function(add_attention_shape_set_tp HIDDEN LOW QH KVH GK GV E K INTER PLEH SILU MR)
  q4_shape_set_tp_widths()

  # --- the decode (M 1) and verify (M 1..4) lists ---------------------------------------------------------------------
  # the linears and the head's half on linear_rows at every M, as the 8- and 16-row lists (GEMM_SM_Q4SETS_TP16's rows and
  # GEMM_SM_Q4_TP_HEAD's: the linear_rows block builds them), o_proj / out_proj with the send into the one-slice landing
  foreach(MM IN LISTS ROWS)
    q4_tp_kernel(attention_step_prep_M${MM}${_ft} SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM} ${_fa})
    if(MR)   # add_q4_shape_set's MR: the card's attention preps' M-RoPE twins
      q4_tp_kernel(attention_step_prep_M${MM}${_ft}_MR SOURCE ${ATTN_CL}
                   DEFINES ${ATTN_DEFINES} M=${MM} ${_fa} ${MROPE_DECODE_DEFINES})
    endif()
    if(B70_KV8)   # --kv-cache int8: the card's writer and attention over the int8 rows
      q4_tp_kernel(attention_step_prep_M${MM}${_ft}_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                   DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1 M=${MM} QKV_S=2 ${_fa})
      if(MR)
        q4_tp_kernel(attention_step_prep_M${MM}${_ft}_MR_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                     DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1 M=${MM} QKV_S=2 ${_fa}
                             ${MROPE_DECODE_DEFINES})
      endif()
    endif()
  endforeach()

  # --- the 16-row list a card (Flash-Next's tp 16-row block at the set's card) and the drafter's 8-row lists (M 5..8,
  # Flash-Next's tp 8-row block at the set's card): GDN, attention, the MoE's union read with its schedule at the half
  # width and the card's own combine, the [M][2 x hidden] crossing (fold groups 2 hidden / 128), cards_step_sum over the
  # send-folded linear_rows's one slice, the head's half - the crossings over the 16-row list's landings (TP_MROWS 16: a
  # list of fewer rows advances the counters of the rows it skips); the linear_rows rows are GEMM_SM_Q4SETS_TP16's
  # (kernels::linear::kSmallMTuning's kSmWide16 rows). The 16-row list's QSA attention reads its ids from wide_cur (CTRL_CUR 32).
  if(B70_MTP AND B70_VERIFY_M8)
    foreach(MM 5 6 7 8 16)
      q4_tp_kernel(attention_step_prep_M${MM}${_ft} SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM} ${_fa})
      if(MR)
        q4_tp_kernel(attention_step_prep_M${MM}${_ft}_MR SOURCE ${ATTN_CL}
                     DEFINES ${ATTN_DEFINES} M=${MM} ${_fa} ${MROPE_DECODE_DEFINES})
      endif()
      if(B70_KV8)
        q4_tp_kernel(attention_step_prep_M${MM}${_ft}_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                     DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1 M=${MM} QKV_S=2 ${_fa})
        if(MR)
          q4_tp_kernel(attention_step_prep_M${MM}${_ft}_MR_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                       DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1 M=${MM} QKV_S=2 ${_fa}
                               ${MROPE_DECODE_DEFINES})
        endif()
      endif()
    endforeach()
    # q4m's 32-row list over five to eight requests (kernels::tp_wide_variants / tp_rows_variants at kTpRows):
    # every request's 4 rows at slot x 4, the per-request launches over up to 8 runs (RUNS 8, src/kernels/runs_table.h),
    # the linears linear_rows_wide's row chunk (kSmWide16W64; its send on the 32-row landing, TP_MROWS 32), the rows form's
    # MoE above, no HC tails; the replicated rows' one-card forms at 32 rows (the embedding from Control::deep_cur)
    if(Q4_SET STREQUAL "q4m")
      q4_tp_kernel(attention_step_prep_M32${_ft} SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=32 ${_fa})
      if(MR)
        q4_tp_kernel(attention_step_prep_M32${_ft}_MR SOURCE ${ATTN_CL}
                     DEFINES ${ATTN_DEFINES} M=32 ${_fa} ${MROPE_DECODE_DEFINES})
      endif()
      if(B70_KV8)
        q4_tp_kernel(attention_step_prep_M32${_ft}_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                     DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1 M=32 QKV_S=2 ${_fa})
        if(MR)
          q4_tp_kernel(attention_step_prep_M32${_ft}_MR_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                       DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1 M=32 QKV_S=2 ${_fa}
                               ${MROPE_DECODE_DEFINES})
        endif()
      endif()
      q4_tp_kernel(attention_step_prep_M64${_ft} SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=64 ${_fa})
      if(MR)
        q4_tp_kernel(attention_step_prep_M64${_ft}_MR SOURCE ${ATTN_CL}
                     DEFINES ${ATTN_DEFINES} M=64 ${_fa} ${MROPE_DECODE_DEFINES})
      endif()
      if(B70_KV8)
        q4_tp_kernel(attention_step_prep_M64${_ft}_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                     DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1 M=64 QKV_S=2 ${_fa})
        if(MR)
          q4_tp_kernel(attention_step_prep_M64${_ft}_MR_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                       DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1 M=64 QKV_S=2 ${_fa}
                               ${MROPE_DECODE_DEFINES})
        endif()
      endif()
    endif()
  endif()
  # the attention at the card's heads: the writer, the dense rows' flash (HPW the GQA group), the gate, the sparse rows
  math(EXPR _hpw "${_gqa} % 6")   # kernels::attention::pf_flash_hpw
  if(_hpw EQUAL 0)
    set(_hpw 6)
  else()
    set(_hpw ${_gqa})
  endif()
  q4_tp_kernel(attention_prompt_prep_q16${_ft} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_prep.cl
               DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 Q_BF16=1 ${_fa})
  if(MR)
    q4_tp_kernel(attention_prompt_prep_q16${_ft}_MR SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_prep.cl
                 DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 Q_BF16=1 ${_fa} ${MROPE_ROWS_DEFINES})
  endif()
  q4_tp_kernel(attention_prompt_composed${_ft} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_composed.cl DEFINES ${_fa})
  q4_tp_kernel(attention_prompt_composed${_ft}_F32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_composed.cl DEFINES ${_fa} HAD_F32=1)
  q4_set_test_kernel(attention_prompt_composed${_ft}_F32_DUMP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_composed.cl DEFINES ${_fa} HAD_F32=1 RQ_DUMP=1)
  q4_tp_kernel(attention_prompt${_ft} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt.cl
               DEFINES KT=64 RPW=8 HPW=${_hpw} QREG=0 EXP2=1 ${_fa} OPTIONS -cl-intel-256-GRF-per-thread)
  if(B70_KV8)   # --kv-cache int8 at the card's heads, as one card's
    set(_kp ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1 PF=1 ${_fa})
    q4_tp_kernel(attention_prompt_prep_kv8${_ft} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl DEFINES ${_kp})
    q4_tp_kernel(attention_prompt_prep_kv8${_ft}_I8S SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl DEFINES ${_kp} KV8_I8S=1)
    if(MR)
      q4_tp_kernel(attention_prompt_prep_kv8${_ft}_MR SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                   DEFINES ${_kp} ${MROPE_ROWS_DEFINES})
      q4_tp_kernel(attention_prompt_prep_kv8${_ft}_MR_I8S SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                   DEFINES ${_kp} KV8_I8S=1 ${MROPE_ROWS_DEFINES})
    endif()
    q4_tp_kernel(attention_prompt_kv8${_ft} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                 DEFINES KV8_FLASH=1 KT=64 RPW=8 HPW=${_hpw} QREG=0 EXP2=1 ${_fa} OPTIONS -cl-intel-256-GRF-per-thread)
    q4_tp_kernel(attention_prompt_gate_kv8${_ft} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl DEFINES KV8_GATE=1 ${_fa})
    q4_tp_kernel(attention_prompt_gate_kv8${_ft}_F32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                 DEFINES KV8_GATE=1 ${_fa} HAD_F32=1)
    q4_set_test_kernel(attention_prompt_gate_kv8${_ft}_F32_DUMP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/cache_int8.cl
                       DEFINES KV8_GATE=1 ${_fa} HAD_F32=1 RQ_DUMP=1)
  endif()
endfunction()
if(B70_Q4EXP)
  if("q4d" IN_LIST B70_Q4_SHAPES)
    set(Q4_SET q4d)
    add_attention_shape_set(5120 640 24 4 16 48 16 256 0 0 0 0 0 17408 4 1 0)
  endif()
  if("q4m" IN_LIST B70_Q4_SHAPES)
    set(Q4_SET q4m)
    add_attention_shape_set(2048 256 16 2 16 32 4 128 256 8 512 16 128 0 0 0 1)
    if(B70_TP)
      add_attention_shape_set_tp(2048 256 16 2 16 32 256 8 512 16 0 1)
    endif()
  endif()
endif()
# CTRL_DEFINES is set in src/kernels/CMakeLists.txt, which adds this directory
# AFTER that line, so the variable is in scope (add_subdirectory inherits the
# parent scope). QNORM_OFF / KNORM_OFF are q_norm's and k_norm's places in
# floats, exactly as ATTN_DEFINES sets them.
add_ocloc_kernel(attention_prompt_prep SOURCE ${B70_KERNEL_SRC_DIR}/attention/prompt_prep.cl
                 DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256)
# The bf16 `attn_q`, for the composed attention path. ONE
# `-D` apart from the binary above, which is the point: everything before the
# store is the same text, so pf_attn_test's bit-identity to `attention_step_prep_M1`
# covers the norm, the tree, the rstd and the RoPE of BOTH.
add_ocloc_kernel(attention_prompt_prep_q16 SOURCE ${B70_KERNEL_SRC_DIR}/attention/prompt_prep.cl
                 DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 Q_BF16=1)
# The composed attention path's two own kernels: the causal row softmax between
# the inherited QK^T and PV GEMMs, and the output gate. No `C`, no `L`, no depth in the name -- every extent is a
# runtime
# argument or a grid dimension.
add_ocloc_kernel(attention_prompt_composed SOURCE ${B70_KERNEL_SRC_DIR}/attention/prompt_composed.cl)
# attention_prompt_gate_quant rotating and quantising the gate's fp32 product (HAD_F32, fp32_operands.h); `_DUMP` test-only.
add_ocloc_kernel(attention_prompt_composed_F32 SOURCE ${B70_KERNEL_SRC_DIR}/attention/prompt_composed.cl DEFINES HAD_F32=1)
add_ocloc_kernel(attention_prompt_composed_F32_DUMP SOURCE ${B70_KERNEL_SRC_DIR}/attention/prompt_composed.cl DEFINES HAD_F32=1 RQ_DUMP=1)

# the fused flash attention: RPW 8 (6 sub-groups per work-group) and EXP2=1 (exp2 with the scale folded).
add_ocloc_kernel(attention_prompt SOURCE ${B70_KERNEL_SRC_DIR}/attention/prompt.cl
                 DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 OPTIONS -cl-intel-256-GRF-per-thread)
# The PAIR form (two sub-groups share 16 rows of a head, so each K / V operand feeds two row blocks; bitwise the line
# above). attn_chunk
# binds it for whole chunks; the split and paged forms stay on the line above.
add_ocloc_kernel(attention_prompt_pair SOURCE ${B70_KERNEL_SRC_DIR}/attention/prompt.cl
                 DEFINES KT=64 RPW=16 HPW=2 QREG=0 EXP2=1 PAIR=1 HEAVY_FIRST=1 OPTIONS -cl-intel-256-GRF-per-thread)
# The split-K form for short chunks deep in the cache (SPLIT=1: spans of the key range into
# their own scratch, PrefillScratch::pf_split_buffer) and the merge that folds the spans into pf_o. Additive: attention_prompt's
# command line and token stream are unchanged.
add_ocloc_kernel(attention_prompt_split SOURCE ${B70_KERNEL_SRC_DIR}/attention/prompt.cl
                 DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 SPLIT=1 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(attention_prompt_merge SOURCE ${B70_KERNEL_SRC_DIR}/attention/prompt.cl
                 DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 FLASH_MERGE=1)
# The span-fold builds (attention/prompt_fold.h, FOLD=1, names `_FOLD`): a row's keys in fixed absolute spans, each span from
# fresh accumulators, one fold - the pair walk folds at every span boundary, the split runs a work-group a span and the
# merge folds them the same way, so a row's output is bitwise the same in a whole chunk and in a short one
# (flash_split_test --fold). Additive: every line above keeps its command line and token stream.
add_ocloc_kernel(attention_prompt_pair_FOLD SOURCE ${B70_KERNEL_SRC_DIR}/attention/prompt.cl
                 DEFINES KT=64 RPW=16 HPW=2 QREG=0 EXP2=1 PAIR=1 HEAVY_FIRST=1 FOLD=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(attention_prompt_split_FOLD SOURCE ${B70_KERNEL_SRC_DIR}/attention/prompt.cl
                 DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 SPLIT=1 FOLD=1 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(attention_prompt_merge_FOLD SOURCE ${B70_KERNEL_SRC_DIR}/attention/prompt.cl
                 DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 FLASH_MERGE=1 FOLD=1)

if(B70_MTP)
  add_ocloc_kernel(attention_prompt_prep_q16_KVO SOURCE ${B70_KERNEL_SRC_DIR}/attention/prompt_prep.cl
                   DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 Q_BF16=1 KV_ONLY=1)
endif()

# `--kv-cache int8`: the prefill path over the int8 KV cache, from the same
# attention/cache_int8.cl as the decode variants (KV8_CL, set in the parent directory): the writer
# (attention_prompt_prep_q16's chain, PF = 1, then rotate + quantise), the flash attention reading
# int8 + scales (attention_prompt's tiling and exp2, 256 GRF), and the gate that un-rotates
# each head first. A bf16 engine binds none of them; the composed path
# has no int8 form and refuses --kv-cache int8 (model/qwen38/attn.cc).
if(B70_KV8)
  add_ocloc_kernel(attention_prompt_prep_kv8 SOURCE ${KV8_CL} DEFINES ${KV8_PREP_DEFINES} PF=1)
  add_ocloc_kernel(attention_prompt_kv8 SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(attention_prompt_kv8_raw SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_RAW=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
  # The raw form's pair (KV8_PAIR, attention_prompt_pair's structure with each key atom's scales in its own sub-group;
  # bitwise the line above): attn_chunk_kv8 binds it for whole chunks over the widened rows.
  add_ocloc_kernel(attention_prompt_kv8_raw_pair SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_RAW=1 KT=64 RPW=16 HPW=2 QREG=0 EXP2=1 KV8_PAIR=1 HEAVY_FIRST=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
  # The split forms over int8 (in place, and raw after attention_cache_widen); attention_prompt_merge folds them.
  add_ocloc_kernel(attention_prompt_kv8_split SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_SPLIT=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(attention_prompt_kv8_raw_split SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_RAW=1 KV8_SPLIT=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(attention_prompt_gate_kv8 SOURCE ${KV8_CL} DEFINES KV8_GATE=1)
  # attention_prompt_gate_kv8_quant rotating and quantising the gate's fp32 product (HAD_F32, fp32_operands.h); `_DUMP` test-only
  add_ocloc_kernel(attention_prompt_gate_kv8_F32 SOURCE ${KV8_CL} DEFINES KV8_GATE=1 HAD_F32=1)
  add_ocloc_kernel(attention_prompt_gate_kv8_F32_DUMP SOURCE ${KV8_CL} DEFINES KV8_GATE=1 HAD_F32=1 RQ_DUMP=1)
  # the int8 prompt pass, attention/cache_int8.cl KV8_I8S: int8 attention scores in the prompt pass - the writer with int8 q and its
  # fp32 scales, and the pair flash (with its attention_cache_widen, K kept int8) scoring by int8 DPAS. Additive only.
  add_ocloc_kernel(attention_prompt_prep_kv8_I8S SOURCE ${KV8_CL} DEFINES ${KV8_PREP_DEFINES} PF=1 KV8_I8S=1)
  add_ocloc_kernel(attention_prompt_kv8_raw_pair_I8S SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_RAW=1 KT=64 RPW=16 HPW=2 QREG=0 EXP2=1 KV8_PAIR=1 KV8_I8S=1 HEAVY_FIRST=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
  # The span-fold builds over int8 (FOLD=1, as attention_prompt's above; attention_prompt_merge_FOLD folds the splits): the
  # bf16-score pair and splits, and the int8 pass's int8-score pair with its splits (KV8_I8S with KV8_SPLIT: a short
  # chunk scores as a whole one does). Additive only.
  add_ocloc_kernel(attention_prompt_kv8_raw_pair_FOLD SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_RAW=1 KT=64 RPW=16 HPW=2 QREG=0 EXP2=1 KV8_PAIR=1 HEAVY_FIRST=1 FOLD=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(attention_prompt_kv8_split_FOLD SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_SPLIT=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 FOLD=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(attention_prompt_kv8_raw_split_FOLD SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_RAW=1 KV8_SPLIT=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 FOLD=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(attention_prompt_kv8_raw_pair_I8S_FOLD SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_RAW=1 KT=64 RPW=16 HPW=2 QREG=0 EXP2=1 KV8_PAIR=1 KV8_I8S=1 HEAVY_FIRST=1
                   FOLD=1 OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(attention_prompt_kv8_split_I8S_FOLD SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_SPLIT=1 KV8_I8S=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 FOLD=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(attention_prompt_kv8_raw_split_I8S_FOLD SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_RAW=1 KV8_SPLIT=1 KV8_I8S=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 FOLD=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
endif()

# src/kernels/CMakeLists.txt's block of that name: a slot's prefill over its paged KV - the writers
# and the flash forms Qwen3.8's slots run, each its unpaged twin's command line plus KV_PAGED (the name `_PG<page>`).
# The merge and the gates read no KV. Additive only.
if(B70_MTP AND B70_VERIFY_M8 AND B70_KV8)
  add_ocloc_kernel(attention_prompt_prep_q16_PG${KV_PAGE} SOURCE ${B70_KERNEL_SRC_DIR}/attention/prompt_prep.cl
                   DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 Q_BF16=1 KV_PAGED=${KV_PAGE})
  add_ocloc_kernel(attention_prompt_prep_q16_PG${KV_PAGE}_KVO SOURCE ${B70_KERNEL_SRC_DIR}/attention/prompt_prep.cl
                   DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 Q_BF16=1 KV_PAGED=${KV_PAGE} KV_ONLY=1)
  add_ocloc_kernel(attention_prompt_PG${KV_PAGE} SOURCE ${B70_KERNEL_SRC_DIR}/attention/prompt.cl
                   DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 KV_PAGED=${KV_PAGE} OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(attention_prompt_split_PG${KV_PAGE} SOURCE ${B70_KERNEL_SRC_DIR}/attention/prompt.cl
                   DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 SPLIT=1 KV_PAGED=${KV_PAGE}
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(attention_prompt_prep_kv8_PG${KV_PAGE} SOURCE ${KV8_CL} DEFINES ${KV8_PREP_DEFINES} PF=1 KV_PAGED=${KV_PAGE})
  add_ocloc_kernel(attention_prompt_kv8_raw_PG${KV_PAGE} SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_RAW=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 KV_PAGED=${KV_PAGE}
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(attention_prompt_kv8_split_PG${KV_PAGE} SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_SPLIT=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 KV_PAGED=${KV_PAGE}
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(attention_prompt_kv8_raw_split_PG${KV_PAGE} SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_RAW=1 KV8_SPLIT=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 KV_PAGED=${KV_PAGE}
                   OPTIONS -cl-intel-256-GRF-per-thread)
  # the int8-score writer and pair over a slot's paged KV (the pair reads the widened rows, its scales by page).
  add_ocloc_kernel(attention_prompt_prep_kv8_I8S_PG${KV_PAGE} SOURCE ${KV8_CL}
                   DEFINES ${KV8_PREP_DEFINES} PF=1 KV8_I8S=1 KV_PAGED=${KV_PAGE})
  add_ocloc_kernel(attention_prompt_kv8_raw_pair_I8S_PG${KV_PAGE} SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_RAW=1 KT=64 RPW=16 HPW=2 QREG=0 EXP2=1 KV8_PAIR=1 KV8_I8S=1
                   KV_PAGED=${KV_PAGE} OPTIONS -cl-intel-256-GRF-per-thread)
  # the span-fold builds over a slot's paged KV (FOLD=1; names `_PG<page>_FOLD`): the r8 walk, the splits, and over
  # int8 the raw r8 walk, both splits and the int8-score pair with its splits.
  add_ocloc_kernel(attention_prompt_PG${KV_PAGE}_FOLD SOURCE ${B70_KERNEL_SRC_DIR}/attention/prompt.cl
                   DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 KV_PAGED=${KV_PAGE} FOLD=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(attention_prompt_split_PG${KV_PAGE}_FOLD SOURCE ${B70_KERNEL_SRC_DIR}/attention/prompt.cl
                   DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 SPLIT=1 KV_PAGED=${KV_PAGE} FOLD=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(attention_prompt_kv8_raw_PG${KV_PAGE}_FOLD SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_RAW=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 KV_PAGED=${KV_PAGE} FOLD=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(attention_prompt_kv8_split_PG${KV_PAGE}_FOLD SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_SPLIT=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 KV_PAGED=${KV_PAGE} FOLD=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(attention_prompt_kv8_raw_split_PG${KV_PAGE}_FOLD SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_RAW=1 KV8_SPLIT=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 KV_PAGED=${KV_PAGE} FOLD=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(attention_prompt_kv8_raw_pair_I8S_PG${KV_PAGE}_FOLD SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_RAW=1 KT=64 RPW=16 HPW=2 QREG=0 EXP2=1 KV8_PAIR=1 KV8_I8S=1
                   KV_PAGED=${KV_PAGE} FOLD=1 OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(attention_prompt_kv8_split_I8S_PG${KV_PAGE}_FOLD SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_SPLIT=1 KV8_I8S=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 KV_PAGED=${KV_PAGE} FOLD=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(attention_prompt_kv8_raw_split_I8S_PG${KV_PAGE}_FOLD SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_RAW=1 KV8_SPLIT=1 KV8_I8S=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 KV_PAGED=${KV_PAGE}
                   FOLD=1 OPTIONS -cl-intel-256-GRF-per-thread)
endif()

# --- hidden 2048, 16 q / 2 kv heads, GDN 16 k / 32 v: the q4m shape set's reused prompt-pass binaries ----------
# Qwen4-35B-A3B (the q4m shape set, B70_Q4M) reuses these generic prompt-pass kernels at its widths
# (src/kernels/CMakeLists.txt binds them through B70_Q4_SET_q4m):
#   embed     embedding_prompt at hidden 2048; a||b linear_prompt_rows_bf16 at K 2048 ({16, 16}); the router and a||b slabs at the
#             GEMM's row pitch (linear/prompt_rows_bf16_wide.cl)
#   linears   the slab dequant of q||k||v 2048 x 9216 L0 (and its block-store form) and o_proj 4096 x 2048 L0; the h8
#             quantiser at K 2048 / 4096
#   GDN       delta_prompt_conv (and its AB_STRIDE 256 form), delta_prompt_intra at 16 k / 32 v heads; negA / dt_bias at
#             32768 / 32800 floats (mqb::blocks::DeltaBlock::of(8192, 32))
#   FA        attention_prompt_prep_q16 (and the MTP head's KV_ONLY form, the paged writer), attention_prompt_composed and attention_prompt at 16 q /
#             2 kv heads; flash at HPW 8 = the GQA group, so its grid.z stays 1; the int8 cache's paged writer
#   MoE       the router GEMV over the chunk (N 272, {16, 16}), experts/prompt_sort.cl and the grouped GEMMs read straight
#             from the int4 blocks (kernels::experts::pf_moe::kQ4WgN columns a work-group, kItemM rows a work item - the sort's
#             MI) at the spill-free register plan E1 (no register double buffer, the weights 2 groups and A one step
#             ahead prefetched into L1, A read per k16 half; bitwise); l0-int8's W4A8 gate||up (per-token-and-group int8
#             rows x the s4 blocks).
if(B70_Q4M)
  set(PF_Q4M_FA FA_Q_HEADS=16 FA_KV_HEADS=2)
  add_ocloc_kernel(attention_prompt_prep_q16_Q16KV2 SOURCE ${B70_KERNEL_SRC_DIR}/attention/prompt_prep.cl
                   DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 Q_BF16=1 ${PF_Q4M_FA})
  add_ocloc_kernel(attention_prompt_composed_Q16KV2 SOURCE ${B70_KERNEL_SRC_DIR}/attention/prompt_composed.cl
                   DEFINES ${PF_Q4M_FA})
  # attention_prompt_gate_quant rotating and quantising the gate's fp32 product (HAD_F32, fp32_operands.h); `_DUMP` test-only
  add_ocloc_kernel(attention_prompt_composed_Q16KV2_F32 SOURCE ${B70_KERNEL_SRC_DIR}/attention/prompt_composed.cl DEFINES ${PF_Q4M_FA} HAD_F32=1)
  add_ocloc_kernel(attention_prompt_composed_Q16KV2_F32_DUMP SOURCE ${B70_KERNEL_SRC_DIR}/attention/prompt_composed.cl
                   DEFINES ${PF_Q4M_FA} HAD_F32=1 RQ_DUMP=1)
  add_ocloc_kernel(attention_prompt_Q16KV2 SOURCE ${B70_KERNEL_SRC_DIR}/attention/prompt.cl
                   DEFINES KT=64 RPW=8 HPW=8 QREG=0 EXP2=1 ${PF_Q4M_FA}
                   OPTIONS -cl-intel-256-GRF-per-thread)
  if(B70_MTP)
    # the MTP head's KV fill: attention_step_prep over the kv heads only (KV_ONLY)
    add_ocloc_kernel(attention_prompt_prep_q16_Q16KV2_KVO SOURCE ${B70_KERNEL_SRC_DIR}/attention/prompt_prep.cl
                     DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 Q_BF16=1 ${PF_Q4M_FA} KV_ONLY=1)
  endif()
  if(B70_MTP AND B70_VERIFY_M8 AND B70_KV8)
    # the paged writer (its unpaged twin's command line plus KV_PAGED)
    add_ocloc_kernel(attention_prompt_prep_q16_Q16KV2_PG${KV_PAGE} SOURCE ${B70_KERNEL_SRC_DIR}/attention/prompt_prep.cl
                     DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 Q_BF16=1 ${PF_Q4M_FA} KV_PAGED=${KV_PAGE})
  endif()
  if(B70_KV8 AND B70_MTP AND B70_VERIFY_M8)
    # the int8 cache's paged writer
    add_ocloc_kernel(attention_prompt_prep_kv8_Q16KV2_PG${KV_PAGE} SOURCE ${KV8_CL}
                     DEFINES ${KV8_PREP_DEFINES} PF=1 ${PF_Q4M_FA} KV_PAGED=${KV_PAGE})
  endif()
endif()

# --- tensor parallel PREFILL over two cards (`--parallel tp --prefill`, Qwen3.8) ---
# Additive only: new names (every binary above keeps its name and command line) and one new source, cards/prompt_fold.cl (the
# fold of the two cards' halves). What a card's chunk binds (model/qwen38/step.cc step_tp_unit / step_tp_head) at
# model::tp_card_desc's shapes - GDN 8 k / 24 v heads (NEGA_OFF / DTBIAS_OFF 20480 / 20504 floats, as the tensor-parallel
# delta_step_M1_GK8V24), FA 12 q / 2 kv heads (GQA 6: attention_prompt's HPW 6 as one card's), MLP 8704:
#   linears  the slab dequant at the card's (K, N, layout): qkv||z 5120 x 8192 L1, q||k||v 5120 x 7168 L0, gate||up
#            5120 x 17408 L0 (column-parallel), out_proj / o_proj 3072 x 5120 and down 8704 x 5120 L0 (row-parallel);
#            linear_prompt_bf16 / linear_prompt_bf16_short / linear_prompt_int4 are shape-free
#   GDN, FA  the delta_prompt_* chain and delta_prompt_head at 8 / 24; attention_prompt_prep_q16, attention_prompt_composed (the gate) and attention_prompt at
#            12 / 2; with B70_KV8 the int8 cache's writer, widening flash and gate at 12 / 2
#   fold     cards_prompt_fold at K 5120, FOLD_G 20 (residual_prompt_fold's grid) over the halves' bf16 words, cards_prompt_fold_pack
# Reused: embedding_prompt, residual_prompt_fold SP0 (layer 0), residual_prompt_norm, linear_prompt_rows_bf16_wide_slab and the a||b's GEMM (zero-padded to
# 128 columns, 48 real), and the head's tensor-parallel binaries (linear_step_int8_M1_K5120_N124160, cards_step_argmax_M1_*). The l0-int8 backend adds
# the 3072/8704 quantisers and zero-padded requant variants below.
if(B70_TP)
  set(PF_TP_FA FA_Q_HEADS=12 FA_KV_HEADS=2)
  b70_variant(attention SET tp NAME attention_prompt_prep_q16_Q12KV2 SOURCE ${B70_KERNEL_SRC_DIR}/attention/prompt_prep.cl
              DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 Q_BF16=1 ${PF_TP_FA})
  b70_variant(attention SET tp NAME attention_prompt_composed_Q12KV2 SOURCE ${B70_KERNEL_SRC_DIR}/attention/prompt_composed.cl DEFINES ${PF_TP_FA})
  add_ocloc_kernel(attention_prompt_composed_Q12KV2_F32 SOURCE ${B70_KERNEL_SRC_DIR}/attention/prompt_composed.cl DEFINES ${PF_TP_FA} HAD_F32=1)
  add_ocloc_kernel(attention_prompt_composed_Q12KV2_F32_DUMP SOURCE ${B70_KERNEL_SRC_DIR}/attention/prompt_composed.cl
                   DEFINES ${PF_TP_FA} HAD_F32=1 RQ_DUMP=1)
  add_ocloc_kernel(attention_prompt_Q12KV2 SOURCE ${B70_KERNEL_SRC_DIR}/attention/prompt.cl
                   DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${PF_TP_FA} OPTIONS -cl-intel-256-GRF-per-thread)
  # The short-chunk split and its merge at the card's heads.
  add_ocloc_kernel(attention_prompt_split_Q12KV2 SOURCE ${B70_KERNEL_SRC_DIR}/attention/prompt.cl
                   DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 SPLIT=1 ${PF_TP_FA} OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(attention_prompt_merge_Q12KV2 SOURCE ${B70_KERNEL_SRC_DIR}/attention/prompt.cl
                   DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 FLASH_MERGE=1 ${PF_TP_FA})
  if(B70_KV8)
    b70_variant(attention SET tp NAME attention_prompt_prep_kv8_Q12KV2 SOURCE ${KV8_CL} DEFINES ${KV8_PREP_DEFINES} PF=1 ${PF_TP_FA})
    add_ocloc_kernel(attention_prompt_kv8_raw_Q12KV2 SOURCE ${KV8_CL}
                     DEFINES KV8_FLASH=1 KV8_RAW=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${PF_TP_FA}
                     OPTIONS -cl-intel-256-GRF-per-thread)
    b70_variant(attention SET tp NAME attention_prompt_gate_kv8_Q12KV2 SOURCE ${KV8_CL} DEFINES KV8_GATE=1 ${PF_TP_FA})
    add_ocloc_kernel(attention_prompt_gate_kv8_Q12KV2_F32 SOURCE ${KV8_CL} DEFINES KV8_GATE=1 ${PF_TP_FA} HAD_F32=1)
    add_ocloc_kernel(attention_prompt_gate_kv8_Q12KV2_F32_DUMP SOURCE ${KV8_CL}
                     DEFINES KV8_GATE=1 ${PF_TP_FA} HAD_F32=1 RQ_DUMP=1)
    add_ocloc_kernel(attention_prompt_kv8_split_Q12KV2 SOURCE ${KV8_CL}
                     DEFINES KV8_FLASH=1 KV8_SPLIT=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${PF_TP_FA}
                     OPTIONS -cl-intel-256-GRF-per-thread)
    add_ocloc_kernel(attention_prompt_kv8_raw_split_Q12KV2 SOURCE ${KV8_CL}
                     DEFINES KV8_FLASH=1 KV8_RAW=1 KV8_SPLIT=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${PF_TP_FA}
                     OPTIONS -cl-intel-256-GRF-per-thread)
    # the int8 pass's int8 attention scores at the card's 12 / 2 heads (attention/cache_int8.cl KV8_I8S, the pair form).
    b70_variant(attention SET tp NAME attention_prompt_prep_kv8_I8S_Q12KV2 SOURCE ${KV8_CL}
                DEFINES ${KV8_PREP_DEFINES} PF=1 KV8_I8S=1 ${PF_TP_FA})
    add_ocloc_kernel(attention_prompt_kv8_raw_pair_I8S_Q12KV2 SOURCE ${KV8_CL}
                     DEFINES KV8_FLASH=1 KV8_RAW=1 KT=64 RPW=16 HPW=2 QREG=0 EXP2=1 KV8_PAIR=1 KV8_I8S=1 ${PF_TP_FA}
                     OPTIONS -cl-intel-256-GRF-per-thread)
    # the span-fold builds over int8 at the card's heads (FOLD=1, the one-card block's), the forms a tp card's prompt
    # pass binds (model/qwen38/attn.cc): the raw r8 walk, both splits, the int8-score pair and its splits: a
    # split chunk reads the rows and scores as a whole chunk does. The plain builds above stay as flash_split_test's references.
    b70_variant(attention SET tp NAME attention_prompt_kv8_raw_Q12KV2_FOLD SOURCE ${KV8_CL}
                DEFINES KV8_FLASH=1 KV8_RAW=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${PF_TP_FA} FOLD=1
                OPTIONS -cl-intel-256-GRF-per-thread)
    b70_variant(attention SET tp NAME attention_prompt_kv8_split_Q12KV2_FOLD SOURCE ${KV8_CL}
                DEFINES KV8_FLASH=1 KV8_SPLIT=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${PF_TP_FA} FOLD=1
                OPTIONS -cl-intel-256-GRF-per-thread)
    b70_variant(attention SET tp NAME attention_prompt_kv8_raw_split_Q12KV2_FOLD SOURCE ${KV8_CL}
                DEFINES KV8_FLASH=1 KV8_RAW=1 KV8_SPLIT=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${PF_TP_FA} FOLD=1
                OPTIONS -cl-intel-256-GRF-per-thread)
    b70_variant(attention SET tp NAME attention_prompt_kv8_raw_pair_I8S_Q12KV2_FOLD SOURCE ${KV8_CL}
                DEFINES KV8_FLASH=1 KV8_RAW=1 KT=64 RPW=16 HPW=2 QREG=0 EXP2=1 KV8_PAIR=1 KV8_I8S=1 ${PF_TP_FA}
                FOLD=1 OPTIONS -cl-intel-256-GRF-per-thread)
    b70_variant(attention SET tp NAME attention_prompt_kv8_split_I8S_Q12KV2_FOLD SOURCE ${KV8_CL}
                DEFINES KV8_FLASH=1 KV8_SPLIT=1 KV8_I8S=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${PF_TP_FA} FOLD=1
                OPTIONS -cl-intel-256-GRF-per-thread)
    b70_variant(attention SET tp NAME attention_prompt_kv8_raw_split_I8S_Q12KV2_FOLD SOURCE ${KV8_CL}
                DEFINES KV8_FLASH=1 KV8_RAW=1 KV8_SPLIT=1 KV8_I8S=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${PF_TP_FA}
                FOLD=1 OPTIONS -cl-intel-256-GRF-per-thread)
  endif()
  # the span-fold builds at the card's heads (FOLD=1), the forms a tp card's prompt pass binds: the r8 walk, the split
  # and its merge (the plain builds above stay as flash_split_test's references).
  b70_variant(attention SET tp NAME attention_prompt_Q12KV2_FOLD SOURCE ${B70_KERNEL_SRC_DIR}/attention/prompt.cl
              DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${PF_TP_FA} FOLD=1 OPTIONS -cl-intel-256-GRF-per-thread)
  b70_variant(attention SET tp NAME attention_prompt_split_Q12KV2_FOLD SOURCE ${B70_KERNEL_SRC_DIR}/attention/prompt.cl
              DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 SPLIT=1 ${PF_TP_FA} FOLD=1 OPTIONS -cl-intel-256-GRF-per-thread)
  b70_variant(attention SET tp NAME attention_prompt_merge_Q12KV2_FOLD SOURCE ${B70_KERNEL_SRC_DIR}/attention/prompt.cl
              DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 FLASH_MERGE=1 ${PF_TP_FA} FOLD=1)
endif()

# --- a tp sequence slot's prompt pass (`--parallel tp --max-num-seqs`, Qwen3.8) ---
# Additive only: the writers and flash forms over a slot's paged KV at a tp card's 12 / 2 heads, each its unpaged tp
# twin's command line (block above) plus KV_PAGED (the name `_PG<page>`); the merge and the gates read no KV. The MTP
# head's writers at its own 24 / 4 heads are the one-card paged block's.
if(B70_TP AND B70_MTP AND B70_VERIFY_M8 AND B70_KV8)
  set(_tpg KV_PAGED=${KV_PAGE})
  b70_variant(attention SET tp NAME attention_prompt_prep_q16_Q12KV2_PG${KV_PAGE} SOURCE ${B70_KERNEL_SRC_DIR}/attention/prompt_prep.cl
              DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 Q_BF16=1 ${PF_TP_FA} ${_tpg})
  add_ocloc_kernel(attention_prompt_Q12KV2_PG${KV_PAGE} SOURCE ${B70_KERNEL_SRC_DIR}/attention/prompt.cl
                   DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${PF_TP_FA} ${_tpg} OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(attention_prompt_split_Q12KV2_PG${KV_PAGE} SOURCE ${B70_KERNEL_SRC_DIR}/attention/prompt.cl
                   DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 SPLIT=1 ${PF_TP_FA} ${_tpg} OPTIONS -cl-intel-256-GRF-per-thread)
  b70_variant(attention SET tp NAME attention_prompt_prep_kv8_Q12KV2_PG${KV_PAGE} SOURCE ${KV8_CL}
              DEFINES ${KV8_PREP_DEFINES} PF=1 ${PF_TP_FA} ${_tpg})
  add_ocloc_kernel(attention_prompt_kv8_raw_Q12KV2_PG${KV_PAGE} SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_RAW=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${PF_TP_FA} ${_tpg}
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(attention_prompt_kv8_split_Q12KV2_PG${KV_PAGE} SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_SPLIT=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${PF_TP_FA} ${_tpg}
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(attention_prompt_kv8_raw_split_Q12KV2_PG${KV_PAGE} SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_RAW=1 KV8_SPLIT=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${PF_TP_FA} ${_tpg}
                   OPTIONS -cl-intel-256-GRF-per-thread)
  b70_variant(attention SET tp NAME attention_prompt_prep_kv8_I8S_Q12KV2_PG${KV_PAGE} SOURCE ${KV8_CL}
              DEFINES ${KV8_PREP_DEFINES} PF=1 KV8_I8S=1 ${PF_TP_FA} ${_tpg})
  add_ocloc_kernel(attention_prompt_kv8_raw_pair_I8S_Q12KV2_PG${KV_PAGE} SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_RAW=1 KT=64 RPW=16 HPW=2 QREG=0 EXP2=1 KV8_PAIR=1 KV8_I8S=1 ${PF_TP_FA} ${_tpg}
                   OPTIONS -cl-intel-256-GRF-per-thread)
  # the span-fold builds over a tp slot's paged KV (FOLD=1; the one-card paged block's set at 12 / 2), the forms a tp
  # slot's prompt pass binds (the plain paged flash builds above stay as flash_split_test's references).
  b70_variant(attention SET tp NAME attention_prompt_Q12KV2_PG${KV_PAGE}_FOLD SOURCE ${B70_KERNEL_SRC_DIR}/attention/prompt.cl
              DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${PF_TP_FA} ${_tpg} FOLD=1 OPTIONS -cl-intel-256-GRF-per-thread)
  b70_variant(attention SET tp NAME attention_prompt_split_Q12KV2_PG${KV_PAGE}_FOLD SOURCE ${B70_KERNEL_SRC_DIR}/attention/prompt.cl
              DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 SPLIT=1 ${PF_TP_FA} ${_tpg} FOLD=1
              OPTIONS -cl-intel-256-GRF-per-thread)
  b70_variant(attention SET tp NAME attention_prompt_kv8_raw_Q12KV2_PG${KV_PAGE}_FOLD SOURCE ${KV8_CL}
              DEFINES KV8_FLASH=1 KV8_RAW=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${PF_TP_FA} ${_tpg} FOLD=1
              OPTIONS -cl-intel-256-GRF-per-thread)
  b70_variant(attention SET tp NAME attention_prompt_kv8_split_Q12KV2_PG${KV_PAGE}_FOLD SOURCE ${KV8_CL}
              DEFINES KV8_FLASH=1 KV8_SPLIT=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${PF_TP_FA} ${_tpg} FOLD=1
              OPTIONS -cl-intel-256-GRF-per-thread)
  b70_variant(attention SET tp NAME attention_prompt_kv8_raw_split_Q12KV2_PG${KV_PAGE}_FOLD SOURCE ${KV8_CL}
              DEFINES KV8_FLASH=1 KV8_RAW=1 KV8_SPLIT=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${PF_TP_FA} ${_tpg} FOLD=1
              OPTIONS -cl-intel-256-GRF-per-thread)
  b70_variant(attention SET tp NAME attention_prompt_kv8_raw_pair_I8S_Q12KV2_PG${KV_PAGE}_FOLD SOURCE ${KV8_CL}
              DEFINES KV8_FLASH=1 KV8_RAW=1 KT=64 RPW=16 HPW=2 QREG=0 EXP2=1 KV8_PAIR=1 KV8_I8S=1 ${PF_TP_FA} ${_tpg}
              FOLD=1 OPTIONS -cl-intel-256-GRF-per-thread)
  b70_variant(attention SET tp NAME attention_prompt_kv8_split_I8S_Q12KV2_PG${KV_PAGE}_FOLD SOURCE ${KV8_CL}
              DEFINES KV8_FLASH=1 KV8_SPLIT=1 KV8_I8S=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${PF_TP_FA} ${_tpg} FOLD=1
              OPTIONS -cl-intel-256-GRF-per-thread)
  b70_variant(attention SET tp NAME attention_prompt_kv8_raw_split_I8S_Q12KV2_PG${KV_PAGE}_FOLD SOURCE ${KV8_CL}
              DEFINES KV8_FLASH=1 KV8_RAW=1 KV8_SPLIT=1 KV8_I8S=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${PF_TP_FA} ${_tpg}
              FOLD=1 OPTIONS -cl-intel-256-GRF-per-thread)
endif()

# --- the M-RoPE builds of the Qwen3.8 prompt-pass writers ---
# Additive only: the decode block's rule (src/kernels/CMakeLists.txt) for the prompt pass: attention_prompt_prep_q16 and
# attention_prompt_prep_kv8 (and their `_I8S` forms) at 24 / 4, 16 / 2 and a tensor-parallel card's 12 / 2 heads
# and their paged twins, each also as `_MR` after the shape suffix with -DMROPE_ROWS: a last argument holds the chunk's
# (t, h, w) rotary positions. The MTP head's kv-only writers (`_KVO`) are not twinned: the head keeps index positions.
get_property(_mr_pf DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} PROPERTY BUILDSYSTEM_TARGETS)
list(FILTER _mr_pf INCLUDE REGEX "^kernel_attention_prompt_prep_(q16|kv8)(_I8S)?(_Q16KV2|_Q12KV2)?(_PG[0-9]+)?$")
foreach(_t IN LISTS _mr_pf)
  string(REGEX REPLACE "^kernel_" "" _n "${_t}")
  string(REGEX REPLACE "^(attention_prompt_prep_(q16|kv8)(_I8S)?(_Q16KV2|_Q12KV2)?)(.*)$" "\\1_MR\\5" _mr "${_n}")
  add_mr_twin(${_n} ${_mr} 1)
endforeach()
# Muse Glimmer 1.5's global layers on the pool, one card's widths and a card of two's: the kernels that read or write
# the cache by position (residual/step_fp32.cl's residual_step_fp32_prep and residual_step_fp32_kv_widen, attention/step_fp32.cl).
foreach(_m 1 2 4 8 16)
  foreach(_n attention_step_fp32_M${_m}_T128_Q32KV2_F attention_step_fp32_M${_m}_T128_Q16KV1_F)
    add_paged_twin(${_n} B70_MUSE_POOL_KERNELS)
  endforeach()
endforeach()

function(add_attention_shape_set_pool SET QH KVH IDX TPQ TPKV KV8 MR RUNS)
  if(NOT B70_KV8)
    set(KV8 0)
  endif()
  set(_mr "")   # add_q4_shape_set's MR: the target's M-RoPE binaries carry the _MR tag
  if(MR)
    set(_mr _MR)
  endif()
  set(_p B70_Q4EXP_POOL_KERNELS_${SET})
  set(_a "")
  if(NOT (QH EQUAL 24 AND KVH EQUAL 2))
    set(_a _Q${QH}KV${KVH})
  endif()
  set(_f "")
  if(NOT (QH EQUAL 24 AND KVH EQUAL 4))
    set(_f _Q${QH}KV${KVH})
  endif()
  set(_rows 1)
  if(B70_MTP)
    list(APPEND _rows 2 3 4)
    if(B70_VERIFY_M8)
      list(APPEND _rows 16)
      # the drafter's 8-row verify lists (M = 5..8) where the set builds them (q4m: its DFlash 2 drafter)
      get_property(_v8 GLOBAL PROPERTY B70_OCLOC_ARGS_sparse_attention_step_M8_T32${_a})
      if(_v8 AND NOT _a STREQUAL "")
        list(APPEND _rows 5 6 7 8)
      endif()
    endif()
  endif()
  foreach(MM IN LISTS _rows)
    foreach(n attention_step_prep_M${MM}${_f}${_mr} attention_step_prep_M${MM}${_f}_S1)
      add_paged_twin(${n} ${_p})
    endforeach()
    if(KV8)   # the int8 forms; a set with a heads tag binds the attention's DPAS one (kernels::sparse_attention::qsa_kv8_dpas)
      foreach(n attention_step_prep_M${MM}${_f}${_mr}_KV8 attention_step_prep_M${MM}${_f}_S1_KV8)
        add_paged_twin(${n} ${_p})
      endforeach()
    endif()
    # the card's 5..8-row forms where its 8-row lists are built (q4m tp beside its drafter, several requests)
    set(_tp8 "")
    if(MM GREATER 4 AND MM LESS 9)
      get_property(_tp8 GLOBAL PROPERTY B70_OCLOC_ARGS_attention_step_prep_M${MM}_Q${TPQ}KV${TPKV}${_mr})
    endif()
    if(TPQ GREATER 0 AND B70_TP AND (MM LESS 5 OR MM EQUAL 16 OR _tp8))
      foreach(n attention_step_prep_M${MM}_Q${TPQ}KV${TPKV}${_mr})
        add_paged_twin(${n} ${_p})
      endforeach()
      if(KV8)
        add_paged_twin(attention_step_prep_M${MM}_Q${TPQ}KV${TPKV}${_mr}_KV8 ${_p})
      endif()
    endif()
    # a MoE set's lists over several requests' verifies (16 rows, and 8 for two at 4 rows beside the drafter): the
    # K / V write, the indexer and selection (runs of at most 4 rows) and the attention one launch over every run
    # (RUNS), one card and its tp card
    if(RUNS AND (MM EQUAL 16 OR (MM EQUAL 8 AND _v8)))
      set(_r attention_step_prep_M${MM}${_f}${_mr})
      if(KV8)
        list(APPEND _r attention_step_prep_M${MM}${_f}${_mr}_KV8)
      endif()
      if(MM EQUAL 16)   # the MTP head's K / V write over the 16-row list's runs (its q||gate||k||v bf16: _S1)
        list(APPEND _r attention_step_prep_M16${_f}_S1)
        if(KV8)
          list(APPEND _r attention_step_prep_M16${_f}_S1_KV8)
        endif()
      endif()
      if(TPQ GREATER 0 AND B70_TP AND (MM EQUAL 16 OR _tp8))
        list(APPEND _r attention_step_prep_M${MM}_Q${TPQ}KV${TPKV}${_mr})
        if(KV8)
          list(APPEND _r attention_step_prep_M${MM}_Q${TPQ}KV${TPKV}${_mr}_KV8)
        endif()
      endif()
      foreach(n IN LISTS _r)
        add_runs_twin(${n} ${_p} 4)
      endforeach()
    endif()
  endforeach()
  # q4m's tp card's 32-row list over five to eight requests: the same three over up to 8 runs
  get_property(_tp32 GLOBAL PROPERTY B70_OCLOC_ARGS_attention_step_prep_M32_Q${TPQ}KV${TPKV}${_mr})
  if(RUNS AND _tp32)
    set(_r attention_step_prep_M32_Q${TPQ}KV${TPKV}${_mr})
    if(KV8)
      list(APPEND _r attention_step_prep_M32_Q${TPQ}KV${TPKV}${_mr}_KV8)
    endif()
    foreach(n IN LISTS _r)
      add_runs_twin(${n} ${_p} 8)
      string(REPLACE "_M32" "_M64" _n64 ${n})   # its 64-row list over nine to sixteen requests: up to 16 runs
      add_runs_twin(${_n64} ${_p} 16 ${n})
    endforeach()
  endif()
  # q4m's one-card 32-row list over five to eight requests beside the drafter: the same three at one card's heads,
  # each its 16-row list's command line at 32 rows over up to 8 runs (the indexer's twin is the tp card's: one name)
  if(RUNS AND SET STREQUAL "q4m" AND B70_MTP AND B70_VERIFY_M8)
    set(_r attention_step_prep_M16${_f}${_mr})
    if(KV8)
      list(APPEND _r attention_step_prep_M16${_f}${_mr}_KV8)
    endif()
    foreach(n IN LISTS _r)
      string(REPLACE "_M16" "_M32" _n32 ${n})
      add_runs_twin(${_n32} ${_p} 8 ${n})
    endforeach()
  endif()
  # q4m's narrow lists beside those (every request at 1 or 2 rows): one card's 8 and 16 rows over up to 8 runs, the tp
  # card's 8 and 16 over up to 8, 16 and 32 over up to 16 - each its M-row command line over more runs
  if(RUNS AND SET STREQUAL "q4m" AND B70_MTP AND B70_VERIFY_M8)
    foreach(_mr_r 8:8 16:8 16:16 32:16)
      string(REPLACE ":" ";" _mr_r ${_mr_r})
      list(GET _mr_r 0 MM)
      list(GET _mr_r 1 R)
      set(_r "")
      if(R EQUAL 8 AND MM LESS 32)   # one card's
        list(APPEND _r attention_step_prep_M${MM}${_f}${_mr})
        if(KV8)
          list(APPEND _r attention_step_prep_M${MM}${_f}${_mr}_KV8)
        endif()
      endif()
      if(TPQ GREATER 0 AND B70_TP)
        list(APPEND _r attention_step_prep_M${MM}_Q${TPQ}KV${TPKV}${_mr})
        if(KV8)
          list(APPEND _r attention_step_prep_M${MM}_Q${TPQ}KV${TPKV}${_mr}_KV8)
        endif()
      endif()
      foreach(n IN LISTS _r)
        add_runs_twin(${n} ${_p} ${R})
      endforeach()
    endforeach()
  endif()
  set(_pf attention_prompt_prep_q16${_f}${_mr} attention_prompt${_f})
  if(B70_MTP)
    list(APPEND _pf attention_prompt_prep_q16${_f}_KVO)
  endif()
  if(TPQ GREATER 0 AND B70_TP)
    list(APPEND _pf attention_prompt_prep_q16_Q${TPQ}KV${TPKV}${_mr} attention_prompt_Q${TPQ}KV${TPKV})
  endif()
  foreach(n IN LISTS _pf)
    add_paged_twin(${n} ${_p})
  endforeach()
  if(KV8)   # the int8 forms of the prompt pass's (kernels::kv8_variant's names)
    set(_t ${_f})
    if(TPQ GREATER 0 AND B70_TP)
      list(APPEND _t _Q${TPQ}KV${TPKV})
    endif()
    foreach(t IN LISTS _t)
      foreach(n attention_prompt_prep_kv8${t}${_mr} attention_prompt_prep_kv8${t}${_mr}_I8S attention_prompt_kv8${t})
        add_paged_twin(${n} ${_p})
      endforeach()
    endforeach()
    if(B70_MTP)
      add_paged_twin(attention_prompt_prep_kv8${_f}_KVO ${_p})
    endif()
  endif()
endfunction()
if(B70_Q4EXP)
  if("q4d" IN_LIST B70_Q4_SHAPES)
    add_attention_shape_set_pool(q4d 24 4 _H16D256 0 0 0 0 0 4352)
  endif()
  if("q4m" IN_LIST B70_Q4_SHAPES)
    add_attention_shape_set_pool(q4m 16 2 "" 8 1 1 0 1 640)
    add_attention_shape_set_pool(q4m 16 2 "" 8 1 1 1 1 640)   # the M-RoPE twins' (a start with a vision tower binds them)
  endif()
endif()
foreach(window "W1024_R4096;1024;4096;1" "F;0;0;0")
  list(GET window 0 tag)
  list(GET window 1 w)
  list(GET window 2 ring)
  list(GET window 3 local)
  b70_variant(attention SET inkling_prompt ROLE prefill_attn ${local} NAME attention_prompt_window_Q24KV8_REL16_SINK_GATE_${tag}
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_window.cl
              DEFINES KT=64 RPW=8 HPW=1 Q_HEADS=24 KV_HEADS=8 EXP2=0 EAGER=0 WINDOW=${w} RING=${ring} INK_PREFILL=1
              OPTIONS -cl-intel-256-GRF-per-thread)
  # the gated output as fp32 rows for o_proj's quantiser (OUT_F32, `_F32`: the int8 prompt pass's operands from fp32);
  # the `_F32` forms below likewise, bound by no table
  add_ocloc_kernel(attention_prompt_window_Q24KV8_REL16_SINK_GATE_${tag}_F32
                   SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_window.cl
                   DEFINES KT=64 RPW=8 HPW=1 Q_HEADS=24 KV_HEADS=8 EXP2=0 EAGER=0 WINDOW=${w} RING=${ring} INK_PREFILL=1
                           OUT_F32=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
endforeach()
b70_variant(attention SET inkling_prompt ROLE prefill_prep NAME attention_prep_relative_Q24KV8_D128_REL16_PREFILL
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prep_relative.cl
            DEFINES INK_FUSED_PREP=1 INK_PREFILL=1)
# the full visits' prompt prep and flash over the int8 cache (`--kv-cache int8`).
b70_variant(attention SET inkling_prompt NAME attention_prep_relative_Q24KV8_D128_REL16_PREFILL_KV8
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prep_relative.cl
            DEFINES INK_FUSED_PREP=1 INK_PREFILL=1 INK_KV8=1)
# Several requests: a prompt chunk's full visits written into the request's pages.
b70_variant(attention SET inkling_prompt NAME attention_prep_relative_Q24KV8_D128_REL16_PREFILL_PAGED
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prep_relative.cl
            DEFINES INK_FUSED_PREP=1 INK_PREFILL=1 KV_PAGED=2048)
b70_variant(attention SET inkling_prompt NAME attention_prep_relative_Q24KV8_D128_REL16_PREFILL_KV8_PAGED
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prep_relative.cl
            DEFINES INK_FUSED_PREP=1 INK_PREFILL=1 INK_KV8=1 KV_PAGED=2048)
b70_variant(attention SET inkling_prompt NAME attention_prompt_window_Q24KV8_REL16_SINK_GATE_F_KV8
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_window.cl
            DEFINES KT=64 RPW=8 HPW=1 Q_HEADS=24 KV_HEADS=8 EXP2=0 EAGER=0 WINDOW=0 RING=0 INK_PREFILL=1 KV8=1
            OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(attention_prompt_window_Q24KV8_REL16_SINK_GATE_F_KV8_F32
                 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_window.cl
                 DEFINES KT=64 RPW=8 HPW=1 Q_HEADS=24 KV_HEADS=8 EXP2=0 EAGER=0 WINDOW=0 RING=0 INK_PREFILL=1 KV8=1
                         OUT_F32=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
# the PAIR form of the prompt flash, the one the prompt pass binds (two sub-groups on
# 16 rows of a head, each K / V tile feeding both row blocks; a kv head's three q heads a work-group), bitwise the 8-row
# form above (inkling2_pf_attn_test, inkling2_kv8_test).
# KV8_SHARE (int8 cache only): the three heads share one widened K / V tile in SLM.
# HEAVY_FIRST on the full visits: the causal walk's longest row blocks first.
foreach(window "W1024_R4096;1024;4096;0;0" "F;0;0;1;1")
  list(GET window 0 tag)
  list(GET window 1 w)
  list(GET window 2 ring)
  list(GET window 3 exp2)   # the log2 domain where the relative bias is rare (full visits)
  list(GET window 4 heavy)
  b70_variant(attention SET inkling_prompt NAME attention_prompt_window_Q24KV8_REL16_SINK_GATE_${tag}_PAIR
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_window.cl
              DEFINES KT=64 RPW=16 HPW=3 Q_HEADS=24 KV_HEADS=8 EXP2=${exp2} EAGER=0 WINDOW=${w} RING=${ring}
                           INK_PREFILL=1 PAIR=1 PAIR_K2D=1 PAIR_V2D=1 PV_ONE=1 HEAVY_FIRST=${heavy}
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(attention_prompt_window_Q24KV8_REL16_SINK_GATE_${tag}_PAIR_F32
                   SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_window.cl
                   DEFINES KT=64 RPW=16 HPW=3 Q_HEADS=24 KV_HEADS=8 EXP2=${exp2} EAGER=0 WINDOW=${w} RING=${ring}
                           INK_PREFILL=1 PAIR=1 PAIR_K2D=1 PAIR_V2D=1 PV_ONE=1 HEAVY_FIRST=${heavy} OUT_F32=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
endforeach()
b70_variant(attention SET inkling_prompt NAME attention_prompt_window_Q24KV8_REL16_SINK_GATE_F_KV8_PAIR
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_window.cl
            DEFINES KT=64 RPW=16 HPW=3 Q_HEADS=24 KV_HEADS=8 EXP2=1 EAGER=0 WINDOW=0 RING=0 INK_PREFILL=1 KV8=1
                         PAIR=1 KV8_SHARE=1 PV_ONE=1 HEAVY_FIRST=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(attention_prompt_window_Q24KV8_REL16_SINK_GATE_F_KV8_PAIR_F32
                 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_window.cl
                 DEFINES KT=64 RPW=16 HPW=3 Q_HEADS=24 KV_HEADS=8 EXP2=1 EAGER=0 WINDOW=0 RING=0 INK_PREFILL=1 KV8=1
                         PAIR=1 KV8_SHARE=1 PV_ONE=1 HEAVY_FIRST=1 OUT_F32=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
# the int8 prompt pass, `--prefill-backend l0-int8`: the same form with int8 scores (KV8_I8S).
b70_variant(attention SET inkling_prompt NAME attention_prompt_window_Q24KV8_REL16_SINK_GATE_F_KV8_I8S_PAIR
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_window.cl
            DEFINES KT=64 RPW=16 HPW=3 Q_HEADS=24 KV_HEADS=8 EXP2=1 EAGER=0 WINDOW=0 RING=0 INK_PREFILL=1 KV8=1
                         PAIR=1 KV8_SHARE=1 KV8_I8S=1 PV_ONE=1 HEAVY_FIRST=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(attention_prompt_window_Q24KV8_REL16_SINK_GATE_F_KV8_I8S_PAIR_F32
                 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_window.cl
                 DEFINES KT=64 RPW=16 HPW=3 Q_HEADS=24 KV_HEADS=8 EXP2=1 EAGER=0 WINDOW=0 RING=0 INK_PREFILL=1 KV8=1
                         PAIR=1 KV8_SHARE=1 KV8_I8S=1 PV_ONE=1 HEAVY_FIRST=1 OUT_F32=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
# the bf16 and int8-cache split forms as the verify lists' full-visit attention at depth, P as one bf16 operand as
# in the prompt forms.
foreach(v "F_PAIR|PAIR=1;PAIR_K2D=1;PAIR_V2D=1;PV_ONE=1" "F_KV8_PAIR|KV8=1;PAIR=1;KV8_SHARE=1;PV_ONE=1")
  string(REPLACE "|" ";" v "${v}")
  list(GET v 0 tag)
  list(REMOVE_AT v 0)
  b70_variant(attention SET inkling NAME attention_prompt_window_Q24KV8_REL16_SINK_GATE_${tag}_VERIFY
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_window.cl
              DEFINES KT=64 RPW=16 HPW=3 Q_HEADS=24 KV_HEADS=8 EXP2=0 EAGER=0 WINDOW=0 RING=0 INK_PREFILL=1 ${v}
                           SPLIT=1 VERIFY=1 ${CTRL_DEFINES}
                   OPTIONS -cl-intel-256-GRF-per-thread)
  b70_variant(attention SET inkling NAME attention_prompt_window_Q24KV8_REL16_SINK_GATE_${tag}_VERIFY_PAGED
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_window.cl
              DEFINES KT=64 RPW=16 HPW=3 Q_HEADS=24 KV_HEADS=8 EXP2=0 EAGER=0 WINDOW=0 RING=0 INK_PREFILL=1 ${v}
                           SPLIT=1 VERIFY=1 ${CTRL_DEFINES} KV_PAGED=2048
                   OPTIONS -cl-intel-256-GRF-per-thread)
endforeach()
# A row step's attention on DPAS (several requests' runs, any row count up to kStepRows: one build a visit kind): the
# verify form over the row table, the window visits on their requests' rings, the full ones through the page table.
# q and P as hi + lo halves (QSPLIT 1, PV_ONE 0): against attention_step_window's fp32 q and P the outputs' cosine is 1 - 2e-10 (one
# bf16 q and P: 1 - 2e-7).
foreach(v "W1024_R4096|WINDOW=1024;RING=4096;PAIR_K2D=1;PAIR_V2D=1" "F|WINDOW=0;RING=0;PAIR_K2D=1;PAIR_V2D=1;KV_PAGED=2048"
          "F_KV8|WINDOW=0;RING=0;KV8=1;KV8_SHARE=1;KV_PAGED=2048")
  string(REPLACE "|" ";" v "${v}")
  list(GET v 0 tag)
  list(REMOVE_AT v 0)
  foreach(heads "Q24KV8|Q_HEADS=24;KV_HEADS=8" "Q12KV4|Q_HEADS=12;KV_HEADS=4")
    string(REPLACE "|" ";" heads "${heads}")
    list(GET heads 0 htag)
    list(REMOVE_AT heads 0)
    b70_variant(attention SET inkling NAME attention_prompt_window_${htag}_REL16_SINK_GATE_${tag}_PAIR_ROWS
                SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_window.cl
                DEFINES KT=64 RPW=16 HPW=3 ${heads} EXP2=0 EAGER=0 INK_PREFILL=1 PAIR=1 PV_ONE=0 QSPLIT=1 SPLIT=1 VERIFY=1
                        ${v} ${CTRL_DEFINES} ${INK_BROW_DEFINES}
                OPTIONS -cl-intel-256-GRF-per-thread)
  endforeach()
endforeach()
# Several requests: the full visits' bound prompt forms reading a request's pages.
foreach(v "F_PAIR|EXP2=1;PAIR=1;PAIR_K2D=1;PAIR_V2D=1;PV_ONE=1;HEAVY_FIRST=1"
          "F_KV8_PAIR|EXP2=1;KV8=1;PAIR=1;KV8_SHARE=1;PV_ONE=1;HEAVY_FIRST=1"
          "F_KV8_I8S_PAIR|EXP2=1;KV8=1;PAIR=1;KV8_SHARE=1;KV8_I8S=1;PV_ONE=1;HEAVY_FIRST=1")
  string(REPLACE "|" ";" v "${v}")
  list(GET v 0 tag)
  list(REMOVE_AT v 0)
  b70_variant(attention SET inkling_prompt NAME attention_prompt_window_Q24KV8_REL16_SINK_GATE_${tag}_PAGED
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_window.cl
              DEFINES KT=64 RPW=16 HPW=3 Q_HEADS=24 KV_HEADS=8 EAGER=0 WINDOW=0 RING=0 INK_PREFILL=1 ${v}
                      KV_PAGED=2048
              OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(attention_prompt_window_Q24KV8_REL16_SINK_GATE_${tag}_PAGED_F32
                   SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_window.cl
                   DEFINES KT=64 RPW=16 HPW=3 Q_HEADS=24 KV_HEADS=8 EAGER=0 WINDOW=0 RING=0 INK_PREFILL=1 ${v}
                           KV_PAGED=2048 OUT_F32=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
endforeach()

foreach(M RANGE 1 8)
  set(ink_attn_split)
  if(M GREATER 1)
    set(ink_attn_split ATTN_SPLIT=1)
  endif()
  # The attention's partials: 32 a row (kernels::attention::kWindowPartitions, a role number); the window visits' local 1.
  foreach(window "W1024_R4096;1024;4096;1" "F;0;0;0")
    list(GET window 0 tag)
    list(GET window 1 w)
    list(GET window 2 ring)
    list(GET window 3 local)
    b70_variant(attention SET inkling ROLE attn ${M} ${local} 32 NAME attention_step_window_M${M}_T32_Q24KV8_REL16E1024_SINK_GATE_${tag}
                SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/step_window.cl
                DEFINES ${CTRL_DEFINES} M=${M} TGT=32 Q_HEADS=24 KV_HEADS=8 WINDOW=${w} RING=${ring}
                        REL_BIAS=1024 REL_DIM=16 SINK_TOK=1 SINK_PITCH=64 GATE=1 ${ink_attn_split})
  endforeach()
  # the full visits' reader over the int8 cache (`--kv-cache int8`).
  b70_variant(attention SET inkling NAME attention_step_window_M${M}_T32_Q24KV8_REL16E1024_SINK_GATE_F_KV8
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/step_window.cl
              DEFINES ${CTRL_DEFINES} M=${M} TGT=32 Q_HEADS=24 KV_HEADS=8 WINDOW=0 RING=0
                      REL_BIAS=1024 REL_DIM=16 SINK_TOK=1 SINK_PITCH=64 GATE=1 KV8=1 ${ink_attn_split})
  # 4..8 rows: a (kv head, block)'s rows over two work-groups (kernels::attention::kOneCardAttnRowSplitFrom), as tp's
  if(M GREATER_EQUAL 4)
    foreach(window "W1024_R4096;1024;4096;KV8=0" "F;0;0;KV8=0" "F_KV8;0;0;KV8=1")
      list(GET window 0 tag)
      list(GET window 1 w)
      list(GET window 2 ring)
      list(GET window 3 kv8)
      b70_variant(attention SET inkling NAME attention_step_window_M${M}_T32_Q24KV8_REL16E1024_SINK_GATE_${tag}_RS2
                  SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/step_window.cl
                  DEFINES ${CTRL_DEFINES} M=${M} TGT=32 Q_HEADS=24 KV_HEADS=8 WINDOW=${w} RING=${ring}
                          REL_BIAS=1024 REL_DIM=16 SINK_TOK=1 SINK_PITCH=64 GATE=1 ${kv8} ${ink_attn_split} ATTN_RSPLIT=2)
      if(NOT w EQUAL 1024)
        b70_variant(attention SET inkling NAME attention_step_window_M${M}_T32_Q24KV8_REL16E1024_SINK_GATE_${tag}_RS2_PAGED
                    SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/step_window.cl
                    DEFINES ${CTRL_DEFINES} M=${M} TGT=32 Q_HEADS=24 KV_HEADS=8 WINDOW=${w} RING=${ring}
                            REL_BIAS=1024 REL_DIM=16 SINK_TOK=1 SINK_PITCH=64 GATE=1 ${kv8} ${ink_attn_split}
                            ATTN_RSPLIT=2 KV_PAGED=2048)
      endif()
    endforeach()
  endif()
  # Several requests on the KV page pool (`--max-num-seqs`): a request's own lists read its full visits through its
  # page table (_PAGED); a row step's attention is the prompt flash's row form (attention_prompt_window_..._PAIR_ROWS).
  foreach(kv "" "_KV8")
    set(kv_def)
    if(kv)
      set(kv_def KV8=1)
    endif()
    b70_variant(attention SET inkling NAME attention_step_window_M${M}_T32_Q24KV8_REL16E1024_SINK_GATE_F${kv}_PAGED
                SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/step_window.cl
                DEFINES ${CTRL_DEFINES} M=${M} TGT=32 Q_HEADS=24 KV_HEADS=8 WINDOW=0 RING=0
                        REL_BIAS=1024 REL_DIM=16 SINK_TOK=1 SINK_PITCH=64 GATE=1 ${kv_def} ${ink_attn_split}
                        KV_PAGED=2048)
  endforeach()
endforeach()
# A row step's forms that keep a row's one-request bits (2..16 rows of several requests):
#   attention_step_window_..._ROWS            the decode attention over the row table (attention/step_window.cl BATCH_ROWS: a work-group a run of
#                                one request's rows, its blocks, waves and sums the one-request build's, the 32 partials
#                                merged by attention_step_window_reduce) - the window visits on the requests' rings (ATTN_SPLIT 1),
#                                the full ones through the page table, bf16 and int8 cache (ATTN_SPLIT 2: one barrier a
#                                wave, a pair's weights by its owner sub-group and read as one block, 256 registers)
#   linear_rows_int8_..._CONV_ROWS o_proj with the output convolution and partial sum in its epilogue at every row (a
#                                row's earlier rows of its run from the same work-group's sums, then its request's
#                                history): the one-row build's values
foreach(M RANGE 2 16)
  foreach(v "W1024_R4096|1|0|WINDOW=1024;RING=4096;ATTN_SPLIT=1" "F|0|0|WINDOW=0;RING=0;KV_PAGED=2048;ATTN_SPLIT=2"
            "F_KV8|0|1|WINDOW=0;RING=0;KV_PAGED=2048;KV8=1;ATTN_SPLIT=2")
    string(REPLACE "|" ";" v "${v}")
    list(GET v 0 tag)
    list(GET v 1 local)
    list(GET v 2 kv_bit)
    list(SUBLIST v 3 -1 visit)
    set(grf)
    if(NOT local)
      set(grf OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
    b70_variant(attention SET inkling ROLE attn_rows ${M} ${local} ${kv_bit} NAME attention_step_window_M${M}_T32_Q24KV8_REL16E1024_SINK_GATE_${tag}_ROWS
                SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/step_window.cl
                DEFINES ${CTRL_DEFINES} M=${M} TGT=32 Q_HEADS=24 KV_HEADS=8 ${visit}
                        REL_BIAS=1024 REL_DIM=16 SINK_TOK=1 SINK_PITCH=64 GATE=1 ${INK_BROW_DEFINES}
                ${grf})
  endforeach()
endforeach()
b70_variant(attention SET inkling ROLE prep NAME attention_prep_relative_Q24KV8_D128_REL16 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prep_relative.cl
            DEFINES ${CTRL_DEFINES})
b70_variant(attention SET inkling NAME attention_prep_relative_Q24KV8_D128_REL16_FUSED SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prep_relative.cl
            DEFINES ${CTRL_DEFINES} INK_FUSED_PREP=1)
b70_variant(attention SET inkling NAME attention_prep_relative_Q24KV8_D128_REL16_FUSED_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prep_relative.cl
            DEFINES ${CTRL_DEFINES} INK_FUSED_PREP=1 INK_KV8=1)
# Several requests: a request's own lists write its full visits through its page table (_PAGED); a row step's the
# rows of several requests (_ROWS); the glue's convolutions and commit over a row step's runs.
foreach(kv "" "_KV8")
  set(kv_def)
  if(kv)
    set(kv_def INK_KV8=1)
  endif()
  b70_variant(attention SET inkling NAME attention_prep_relative_Q24KV8_D128_REL16_FUSED${kv}_PAGED
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prep_relative.cl
              DEFINES ${CTRL_DEFINES} INK_FUSED_PREP=1 ${kv_def} KV_PAGED=2048)
  b70_variant(attention SET inkling NAME attention_prep_relative_Q24KV8_D128_REL16_FUSED${kv}_ROWS
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prep_relative.cl
              DEFINES ${CTRL_DEFINES} INK_FUSED_PREP=1 ${kv_def} KV_PAGED=2048 ${INK_BROW_DEFINES})
endforeach()
# Inkling 2 Mini under `--parallel tp`: a card's half of every visit's heads (12 q / 4 kv: the fused q / k
# / v / gate / relative projection at its rows, o_proj at its K) and of every expert's width (576), then the all-reduce
# after o_proj and after the experts' down projection (cards/step.cl, the slices form at one slice: cards_step_send, then cards_step_sum into
# fp32; the verify rows M > 1 take the bf16 wire's _sum_BF16 variants). The I576 MoE builds are tp's alone, so their
# union finish stops at the card's part of the sum (INK_MOE_TP_SUM).
foreach(M RANGE 1 8)
  set(ink_attn_split)
  if(M GREATER 1)
    set(ink_attn_split ATTN_SPLIT=1)
  endif()
  foreach(window "W1024_R4096;1024;4096;KV8=0;1" "F;0;0;KV8=0;0" "F_KV8;0;0;KV8=1;")
    list(GET window 0 tag)
    list(GET window 1 w)
    list(GET window 2 ring)
    list(GET window 3 kv8)
    list(GET window 4 local)
    set(role)
    if(NOT local STREQUAL "")   # the int8 cache's build is tp_attn(m, false) + "_KV8"
      set(role ROLE tp_attn ${M} ${local} 32)
    endif()
    set(name attention_step_window_M${M}_T32_Q12KV4_REL16E1024_SINK_GATE_${tag})
    set(g256 "")
    if(M EQUAL 1)   # 256 registers at one row, bitwise
      set(g256 OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
    b70_variant(attention SET inkling ${role} NAME ${name} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/step_window.cl
                DEFINES ${CTRL_DEFINES} M=${M} TGT=32 Q_HEADS=12 KV_HEADS=4 WINDOW=${w} RING=${ring}
                        REL_BIAS=1024 REL_DIM=16 SINK_TOK=1 SINK_PITCH=64 GATE=1 ${kv8} ${ink_attn_split} ${g256})
    if(M GREATER 1)   # a (kv head, block)'s rows over two work-groups (kernels::attention::kTpAttnRowSplit)
      b70_variant(attention SET inkling NAME ${name}_RS2 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/step_window.cl
                  DEFINES ${CTRL_DEFINES} M=${M} TGT=32 Q_HEADS=12 KV_HEADS=4 WINDOW=${w} RING=${ring}
                          REL_BIAS=1024 REL_DIM=16 SINK_TOK=1 SINK_PITCH=64 GATE=1 ${kv8} ${ink_attn_split} ATTN_RSPLIT=2)
    endif()
    # Several requests: a request's own lists' full visits through its page table (_PAGED, with the row split at
    # 2..8 rows as above).
    if(NOT w EQUAL 1024)
      b70_variant(attention SET inkling NAME ${name}_PAGED SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/step_window.cl
                  DEFINES ${CTRL_DEFINES} M=${M} TGT=32 Q_HEADS=12 KV_HEADS=4 WINDOW=${w} RING=${ring}
                          REL_BIAS=1024 REL_DIM=16 SINK_TOK=1 SINK_PITCH=64 GATE=1 ${kv8} ${ink_attn_split} KV_PAGED=2048)
      if(M GREATER 1)
        b70_variant(attention SET inkling NAME ${name}_RS2_PAGED SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/step_window.cl
                    DEFINES ${CTRL_DEFINES} M=${M} TGT=32 Q_HEADS=12 KV_HEADS=4 WINDOW=${w} RING=${ring}
                            REL_BIAS=1024 REL_DIM=16 SINK_TOK=1 SINK_PITCH=64 GATE=1 ${kv8} ${ink_attn_split}
                            ATTN_RSPLIT=2 KV_PAGED=2048)
      endif()
    endif()
  endforeach()
endforeach()
# tp's row steps' forms that keep a row's one-request bits (2..16 rows of several requests): the card's heads' decode
# attention over the row table (attention/step_window.cl BATCH_ROWS, as one card's above), and the all-reduce's crossing on the fp32
# wire at every row count (the one-row crossing's two fp32 parts and sum a row; 9..16 rows on the 16-row landing).
foreach(M RANGE 2 16)
  foreach(v "W1024_R4096|1|0|WINDOW=1024;RING=4096;ATTN_SPLIT=1" "F|0|0|WINDOW=0;RING=0;KV_PAGED=2048;ATTN_SPLIT=2"
            "F_KV8|0|1|WINDOW=0;RING=0;KV_PAGED=2048;KV8=1;ATTN_SPLIT=2")
    string(REPLACE "|" ";" v "${v}")
    list(GET v 0 tag)
    list(GET v 1 local)
    list(GET v 2 kv_bit)
    list(SUBLIST v 3 -1 visit)
    set(grf)
    if(NOT local)
      set(grf OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
    b70_variant(attention SET inkling ROLE tp_attn_rows ${M} ${local} ${kv_bit} NAME attention_step_window_M${M}_T32_Q12KV4_REL16E1024_SINK_GATE_${tag}_ROWS
                SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/step_window.cl
                DEFINES ${CTRL_DEFINES} M=${M} TGT=32 Q_HEADS=12 KV_HEADS=4 ${visit}
                        REL_BIAS=1024 REL_DIM=16 SINK_TOK=1 SINK_PITCH=64 GATE=1 ${INK_BROW_DEFINES}
                ${grf})
  endforeach()
endforeach()
b70_variant(attention SET inkling ROLE tp_prep NAME attention_prep_relative_Q12KV4_D128_REL16_FUSED
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prep_relative.cl
            DEFINES ${CTRL_DEFINES} INK_FUSED_PREP=1 INK_TP=1)
b70_variant(attention SET inkling NAME attention_prep_relative_Q12KV4_D128_REL16_FUSED_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prep_relative.cl
            DEFINES ${CTRL_DEFINES} INK_FUSED_PREP=1 INK_KV8=1 INK_TP=1)
# Several requests under tp: the prep's and the glue's forms at the card's 12 q / 4 kv heads (one card's above).
foreach(kv "" "_KV8")
  set(kv_def)
  if(kv)
    set(kv_def INK_KV8=1)
  endif()
  b70_variant(attention SET inkling NAME attention_prep_relative_Q12KV4_D128_REL16_FUSED${kv}_PAGED
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prep_relative.cl
              DEFINES ${CTRL_DEFINES} INK_FUSED_PREP=1 ${kv_def} INK_TP=1 KV_PAGED=2048)
  b70_variant(attention SET inkling NAME attention_prep_relative_Q12KV4_D128_REL16_FUSED${kv}_ROWS
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prep_relative.cl
              DEFINES ${CTRL_DEFINES} INK_FUSED_PREP=1 ${kv_def} INK_TP=1 KV_PAGED=2048 ${INK_BROW_DEFINES})
endforeach()
b70_variant(attention SET inkling_prompt ROLE tp_prefill_prep NAME attention_prep_relative_Q12KV4_D128_REL16_PREFILL
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prep_relative.cl DEFINES INK_FUSED_PREP=1 INK_PREFILL=1 INK_TP=1)
b70_variant(attention SET inkling_prompt NAME attention_prep_relative_Q12KV4_D128_REL16_PREFILL_KV8
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prep_relative.cl
            DEFINES INK_FUSED_PREP=1 INK_PREFILL=1 INK_KV8=1 INK_TP=1)
foreach(kv "" "_KV8")   # several requests: a chunk's full visits into the request's pages
  set(kv_def)
  if(kv)
    set(kv_def INK_KV8=1)
  endif()
  b70_variant(attention SET inkling_prompt NAME attention_prep_relative_Q12KV4_D128_REL16_PREFILL${kv}_PAGED
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prep_relative.cl
              DEFINES INK_FUSED_PREP=1 INK_PREFILL=1 ${kv_def} INK_TP=1 KV_PAGED=2048)
endforeach()
# HEAVY_FIRST on the full visits: the causal walk's longest row blocks first (the one-card forms' define).
foreach(window "W1024_R4096;1024;4096;0;0" "F;0;0;1;1")   # tp_prefill_attn(local) + "_PAIR"
  list(GET window 0 tag)
  list(GET window 1 w)
  list(GET window 2 ring)
  list(GET window 3 exp2)   # the log2 domain where the relative bias is rare (full visits)
  list(GET window 4 heavy)
  b70_variant(attention SET inkling_prompt NAME attention_prompt_window_Q12KV4_REL16_SINK_GATE_${tag}_PAIR
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_window.cl
              DEFINES KT=64 RPW=16 HPW=3 Q_HEADS=12 KV_HEADS=4 EXP2=${exp2} EAGER=0 WINDOW=${w} RING=${ring}
                      INK_PREFILL=1 PAIR=1 PAIR_K2D=1 PAIR_V2D=1 PV_ONE=1 HEAVY_FIRST=${heavy}
              OPTIONS -cl-intel-256-GRF-per-thread)
  # the card's gated output as fp32 rows for o_proj's quantiser (OUT_F32, `_F32`; bound by no table), below likewise
  add_ocloc_kernel(attention_prompt_window_Q12KV4_REL16_SINK_GATE_${tag}_PAIR_F32
                   SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_window.cl
                   DEFINES KT=64 RPW=16 HPW=3 Q_HEADS=12 KV_HEADS=4 EXP2=${exp2} EAGER=0 WINDOW=${w} RING=${ring}
                           INK_PREFILL=1 PAIR=1 PAIR_K2D=1 PAIR_V2D=1 PV_ONE=1 HEAVY_FIRST=${heavy} OUT_F32=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
endforeach()
b70_variant(attention SET inkling_prompt NAME attention_prompt_window_Q12KV4_REL16_SINK_GATE_F_KV8_PAIR
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_window.cl
            DEFINES KT=64 RPW=16 HPW=3 Q_HEADS=12 KV_HEADS=4 EXP2=1 EAGER=0 WINDOW=0 RING=0 INK_PREFILL=1 KV8=1
                    PAIR=1 KV8_SHARE=1 PV_ONE=1 HEAVY_FIRST=1
            OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(attention_prompt_window_Q12KV4_REL16_SINK_GATE_F_KV8_PAIR_F32
                 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_window.cl
                 DEFINES KT=64 RPW=16 HPW=3 Q_HEADS=12 KV_HEADS=4 EXP2=1 EAGER=0 WINDOW=0 RING=0 INK_PREFILL=1 KV8=1
                         PAIR=1 KV8_SHARE=1 PV_ONE=1 HEAVY_FIRST=1 OUT_F32=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
b70_variant(attention SET inkling_prompt NAME attention_prompt_window_Q12KV4_REL16_SINK_GATE_F_KV8_I8S_PAIR
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_window.cl
            DEFINES KT=64 RPW=16 HPW=3 Q_HEADS=12 KV_HEADS=4 EXP2=1 EAGER=0 WINDOW=0 RING=0 INK_PREFILL=1 KV8=1
                    PAIR=1 KV8_SHARE=1 KV8_I8S=1 PV_ONE=1 HEAVY_FIRST=1
            OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(attention_prompt_window_Q12KV4_REL16_SINK_GATE_F_KV8_I8S_PAIR_F32
                 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_window.cl
                 DEFINES KT=64 RPW=16 HPW=3 Q_HEADS=12 KV_HEADS=4 EXP2=1 EAGER=0 WINDOW=0 RING=0 INK_PREFILL=1 KV8=1
                         PAIR=1 KV8_SHARE=1 KV8_I8S=1 PV_ONE=1 HEAVY_FIRST=1 OUT_F32=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
# several requests under tp: the full visits' prompt flash forms over a request's pages
foreach(v "F_PAIR|PAIR=1;PAIR_K2D=1;PAIR_V2D=1;PV_ONE=1;HEAVY_FIRST=1"
          "F_KV8_PAIR|KV8=1;PAIR=1;KV8_SHARE=1;PV_ONE=1;HEAVY_FIRST=1"
          "F_KV8_I8S_PAIR|KV8=1;PAIR=1;KV8_SHARE=1;KV8_I8S=1;PV_ONE=1;HEAVY_FIRST=1")
  string(REPLACE "|" ";" v "${v}")
  list(GET v 0 tag)
  list(REMOVE_AT v 0)
  b70_variant(attention SET inkling_prompt NAME attention_prompt_window_Q12KV4_REL16_SINK_GATE_${tag}_PAGED
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_window.cl
              DEFINES KT=64 RPW=16 HPW=3 Q_HEADS=12 KV_HEADS=4 EXP2=1 EAGER=0 WINDOW=0 RING=0 INK_PREFILL=1 ${v}
                      KV_PAGED=2048
              OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(attention_prompt_window_Q12KV4_REL16_SINK_GATE_${tag}_PAGED_F32
                   SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_window.cl
                   DEFINES KT=64 RPW=16 HPW=3 Q_HEADS=12 KV_HEADS=4 EXP2=1 EAGER=0 WINDOW=0 RING=0 INK_PREFILL=1 ${v}
                           KV_PAGED=2048 OUT_F32=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
endforeach()
foreach(SL 1 0)
  if(SL)
    set(_n attention_prompt_window_Q16KV4_W256)
    set(_w WINDOW=256)
  else()
    set(_n attention_prompt_window_Q16KV4_SET)
    set(_w WINDOW=0)
  endif()
  b70_variant(attention SET lfm3 ROLE flash ${SL} NAME ${_n} BUILD_IF B70_LFM3 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_window.cl
              DEFINES KT=64 RPW=8 HPW=4 Q_HEADS=16 KV_HEADS=4 EXP2=0 EAGER=0 RING=0 LFM3=1 ${_w}
              OPTIONS -cl-intel-256-GRF-per-thread)
endforeach()
b70_variant(attention SET lfm3 ROLE flash 1 1 NAME attention_prompt_window_Q16KV4_W256_SEGS BUILD_IF B70_LFM3 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_window.cl
            DEFINES KT=64 RPW=8 HPW=4 Q_HEADS=16 KV_HEADS=4 EXP2=0 EAGER=0 RING=0 LFM3=1 WINDOW=256 SEGS=1
            OPTIONS -cl-intel-256-GRF-per-thread)
# the full layers' `set` mask on the transposed walk (attention/prompt_window.cl QLANE: the query in the lane, 16 rows a sub-group,
# key tile 32): P as hi + lo bf16 halves (0, the pass's), or as one bf16 (1, PV_ONE)
foreach(P1 0 1)
  if(P1)
    set(_n attention_prompt_window_Q16KV4_SET_QL_PV1)
  else()
    set(_n attention_prompt_window_Q16KV4_SET_QL)
  endif()
  b70_variant(attention SET lfm3 ROLE flash_set ${P1} NAME ${_n} BUILD_IF B70_LFM3 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_window.cl
              DEFINES KT=32 RPW=16 HPW=4 Q_HEADS=16 KV_HEADS=4 EXP2=0 EAGER=0 RING=0 LFM3=1 WINDOW=0 QLANE=1
                      PV_ONE=${P1} CVT=1
              OPTIONS -cl-intel-256-GRF-per-thread)
  b70_variant(attention SET lfm3 ROLE flash_set ${P1} 1 NAME ${_n}_SEGS BUILD_IF B70_LFM3 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_window.cl
              DEFINES KT=32 RPW=16 HPW=4 Q_HEADS=16 KV_HEADS=4 EXP2=0 EAGER=0 RING=0 LFM3=1 WINDOW=0 QLANE=1
                      PV_ONE=${P1} CVT=1 SEGS=1
              OPTIONS -cl-intel-256-GRF-per-thread)
endforeach()
# the sliding layers' window of 256 on the same transposed walk (QLANE, P hi + lo; key tile 64).
# CVT 1 in both: the hardware bf16 convert (bitwise)
b70_variant(attention SET lfm3 ROLE flash_window NAME attention_prompt_window_Q16KV4_W256_QL BUILD_IF B70_LFM3 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_window.cl
            DEFINES KT=32 RPW=16 HPW=4 Q_HEADS=16 KV_HEADS=4 EXP2=0 EAGER=0 RING=0 LFM3=1 WINDOW=256 QLANE=1 PV_ONE=0
                    CVT=1
            OPTIONS -cl-intel-256-GRF-per-thread)
b70_variant(attention SET lfm3 ROLE flash_window 1 NAME attention_prompt_window_Q16KV4_W256_QL_SEGS BUILD_IF B70_LFM3
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_window.cl
            DEFINES KT=32 RPW=16 HPW=4 Q_HEADS=16 KV_HEADS=4 EXP2=0 EAGER=0 RING=0 LFM3=1 WINDOW=256 QLANE=1 PV_ONE=0
                    CVT=1 SEGS=1
            OPTIONS -cl-intel-256-GRF-per-thread)
b70_variant(attention SET lfm3 ROLE audio_flash NAME attention_prompt_window_Q8KV4_W32_QL BUILD_IF B70_LFM3
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attention/prompt_window.cl
            DEFINES KT=32 RPW=16 HPW=2 Q_HEADS=8 KV_HEADS=4 HD=96 EXP2=0 EAGER=0 RING=0 LFM3=1 LFM2=1 WINDOW=32 QLANE=1
                    PV_ONE=0 CVT=1
            OPTIONS -cl-intel-256-GRF-per-thread)
