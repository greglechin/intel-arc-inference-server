# The binaries of embedding/: token embeddings and the n-gram tables.
# Included by src/kernels/CMakeLists.txt, whose builders and shared settings it uses.

# embedding_step and argmax are pure compare-and-copy: no divide, no sqrt, no
# rounding, so the project-wide correctly-rounded flag changes nothing in
# their code -- which is what keeps the flag safe as a default.
add_ocloc_kernel(embedding_step_M1 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/step.cl
                 DEFINES ${CTRL_DEFINES} M=1 HIDDEN=5120 VOCAB=248320)

if(B70_MTP)
  foreach(MM 2 3 4)
    add_ocloc_kernel(embedding_step_M${MM} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/step.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} HIDDEN=5120 VOCAB=248320)
  endforeach()
endif()

if(B70_VERIFY_M8 AND B70_MTP)
  # M = 16: wide list (its own ids, argmax and attention in its block below) shares the rest.
  foreach(MM 5 6 7 8 16)
    if(MM LESS 16)
      add_ocloc_kernel(embedding_step_M${MM} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/step.cl
                       DEFINES ${CTRL_DEFINES} M=${MM} HIDDEN=5120 VOCAB=248320)
    endif()
  endforeach()
endif()

if(B70_Q4M)
  add_ocloc_kernel(embedding_step_M1_D2048 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/step.cl
                   DEFINES ${CTRL_DEFINES} M=1 HIDDEN=2048 VOCAB=248320)
endif()

if(B70_MTP AND B70_VERIFY_M8)
  set(WIDE_CTRL_DEFINES CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=32 CTRL_OUT=48 CTRL_DEBUG=18)
  add_ocloc_kernel(embedding_step_M16 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/step.cl
                   DEFINES ${WIDE_CTRL_DEFINES} M=16 HIDDEN=5120 VOCAB=248320)
endif()

if(B70_MTP AND B70_VERIFY_M8)
  set(DEEP_CTRL_DEFINES CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=64 CTRL_OUT=128 CTRL_DEBUG=18)
  foreach(MM ${DEEP_W})
    add_ocloc_kernel(embedding_step_M${MM} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/step.cl
                     DEFINES ${DEEP_CTRL_DEFINES} M=${MM} HIDDEN=5120 VOCAB=248320)
  endforeach()
endif()
add_ocloc_kernel(embedding_int4_offset SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/int4_offset.cl
                 DEFINES H=6656 CTRL_CUR=32)

set_property(GLOBAL APPEND PROPERTY B70_MUSE_DFLASH_KERNELS kernel_embedding_int4_offset)
add_ocloc_kernel(embedding_int4_offset_TP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/int4_offset.cl
                 DEFINES H=6656 CTRL_CUR=32 TP_WORLD=2)

list(APPEND _muse_tp_kernels kernel_embedding_int4_offset_TP)

set_property(GLOBAL APPEND PROPERTY B70_MUSE_TP_KERNELS ${_muse_tp_kernels})

function(add_embedding_decode_rows MM)
  add_ocloc_kernel(embedding_step_M${MM}_D2560 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/step.cl
                   DEFINES ${CTRL_DEFINES} M=${MM} HIDDEN=2560 VOCAB=248320)
  # embedding/ngram_step.cl: the gather from host USM by the table's scale dtype (+ embedding_ngram_step_check).
  add_ocloc_kernel(embedding_ngram_step_gather_M${MM}_BF16 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/ngram_step.cl
                   DEFINES ${CTRL_DEFINES} M=${MM} PLE_GATHER=1 PLE_EOS=248044 PLE_SCALE_BF16=1)
  # _ST: the q rows staged by the host (--n-gram-location ssd), the table form's arithmetic
  add_ocloc_kernel(embedding_ngram_step_gather_M${MM}_BF16_ST SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/ngram_step.cl
                   DEFINES ${CTRL_DEFINES} M=${MM} PLE_GATHER=1 PLE_EOS=248044 PLE_SCALE_BF16=1 PLE_STAGED=1)
  add_ocloc_kernel(embedding_ngram_step_gather_M${MM}_F32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/ngram_step.cl
                   DEFINES ${CTRL_DEFINES} M=${MM} PLE_GATHER=1 PLE_EOS=248044 PLE_SCALE_BF16=0)
endfunction()

if(B70_Q4EXP)
  add_embedding_decode_rows(1)
  add_ocloc_kernel(embedding_ngram_step_block_M1 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/ngram_step.cl DEFINES ${CTRL_DEFINES} M=1 PLE_BLOCK=1)   # the PLE block
endif()

if(B70_Q4EXP)
  # delta_prompt_conv_AB256 (delta_prompt_gate at pitch 256) is Qwen3.8's binary: the folders' CMakeLists.txt builds it.
  add_ocloc_kernel(embedding_prompt_D2560 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/prompt.cl DEFINES HIDDEN=2560 VOCAB=248320)
  add_ocloc_kernel(embedding_ngram_step_gather_M2048_BF16_PF SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/ngram_step.cl
                   DEFINES ${CTRL_DEFINES} M=2048 PLE_GATHER=1 PLE_EOS=248044 PLE_SCALE_BF16=1 PLE_PF=1)
  add_ocloc_kernel(embedding_ngram_step_gather_M2048_BF16_PF_ST SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/ngram_step.cl
                   DEFINES ${CTRL_DEFINES} M=2048 PLE_GATHER=1 PLE_EOS=248044 PLE_SCALE_BF16=1 PLE_PF=1 PLE_STAGED=1)
  add_ocloc_kernel(embedding_ngram_step_gather_M2048_F32_PF SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/ngram_step.cl
                   DEFINES ${CTRL_DEFINES} M=2048 PLE_GATHER=1 PLE_EOS=248044 PLE_SCALE_BF16=0 PLE_PF=1)
  # the binaries above that bake M, again at M = 4096, 8192 and 16384 (up to kernels::kPfCMax, the wide
  # chunks) - M only bounds a launch's rows, so a row's arithmetic is the M = 2048 build's - and the whole int4 slabs'
  # block-store form for the wide chunk's N-fastest walk (Qwen3.8's wide-chunk pair with linear_prompt_bf16_T0_R, bit-identical
  # to the plain one)
  foreach(MM 4096 8192 16384)
    add_ocloc_kernel(embedding_ngram_step_gather_M${MM}_BF16_PF SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/ngram_step.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} PLE_GATHER=1 PLE_EOS=248044 PLE_SCALE_BF16=1 PLE_PF=1)
    add_ocloc_kernel(embedding_ngram_step_gather_M${MM}_BF16_PF_ST SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/ngram_step.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} PLE_GATHER=1 PLE_EOS=248044 PLE_SCALE_BF16=1 PLE_PF=1 PLE_STAGED=1)
    add_ocloc_kernel(embedding_ngram_step_gather_M${MM}_F32_PF SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/ngram_step.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} PLE_GATHER=1 PLE_EOS=248044 PLE_SCALE_BF16=0 PLE_PF=1)
    add_ocloc_kernel(embedding_ngram_prompt_C${MM} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/ngram_prompt.cl DEFINES ${CTRL_DEFINES} PF_C=${MM})
  endforeach()
  # the PLE block over a chunk
  add_ocloc_kernel(embedding_ngram_prompt_C2048 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/ngram_prompt.cl DEFINES ${CTRL_DEFINES} PF_C=2048)
endif()

if(B70_Q4EXP AND B70_MTP)
  foreach(MM 1 2 3 4)
    if(MM GREATER 1)
      add_embedding_decode_rows(${MM})
    endif()
  endforeach()
  add_ocloc_kernel(embedding_ngram_prompt_C4 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/ngram_prompt.cl DEFINES ${CTRL_DEFINES} PF_C=4)
endif()

if(B70_Q4EXP AND B70_MTP AND B70_VERIFY_M8)
  set(_wc CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=32 CTRL_OUT=48 CTRL_DEBUG=18)
  add_ocloc_kernel(embedding_step_M16_D2560 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/step.cl
                   DEFINES ${_wc} M=16 HIDDEN=2560 VOCAB=248320)
  add_ocloc_kernel(embedding_ngram_step_gather_M16_BF16_PF SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/ngram_step.cl
                   DEFINES ${_wc} M=16 PLE_GATHER=1 PLE_EOS=248044 PLE_SCALE_BF16=1 PLE_PF=1)
  add_ocloc_kernel(embedding_ngram_step_gather_M16_BF16_PF_ST SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/ngram_step.cl
                   DEFINES ${_wc} M=16 PLE_GATHER=1 PLE_EOS=248044 PLE_SCALE_BF16=1 PLE_PF=1 PLE_STAGED=1)
  add_ocloc_kernel(embedding_ngram_step_gather_M16_F32_PF SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/ngram_step.cl
                   DEFINES ${_wc} M=16 PLE_GATHER=1 PLE_EOS=248044 PLE_SCALE_BF16=0 PLE_PF=1)
  add_ocloc_kernel(embedding_ngram_prompt_C16 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/ngram_prompt.cl DEFINES ${_wc} PF_C=16)
endif()

if(B70_Q4EXP AND B70_MTP AND B70_VERIFY_M8)
  set(_q4e "")
  macro(_q4e_add NAME)
    add_ocloc_kernel(${NAME} ${ARGN})
    list(APPEND _q4e kernel_${NAME})
  endmacro()
  foreach(MM 5 6 7 8)
    _q4e_add(embedding_step_M${MM}_D2560 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/step.cl
             DEFINES ${CTRL_DEFINES} M=${MM} HIDDEN=2560 VOCAB=248320)
    _q4e_add(embedding_ngram_step_gather_M${MM}_BF16_PF SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/ngram_step.cl
             DEFINES ${CTRL_DEFINES} M=${MM} PLE_GATHER=1 PLE_EOS=248044 PLE_SCALE_BF16=1 PLE_PF=1)
    _q4e_add(embedding_ngram_step_gather_M${MM}_BF16_PF_ST SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/ngram_step.cl
             DEFINES ${CTRL_DEFINES} M=${MM} PLE_GATHER=1 PLE_EOS=248044 PLE_SCALE_BF16=1 PLE_PF=1 PLE_STAGED=1)
    _q4e_add(embedding_ngram_step_gather_M${MM}_F32_PF SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/ngram_step.cl
             DEFINES ${CTRL_DEFINES} M=${MM} PLE_GATHER=1 PLE_EOS=248044 PLE_SCALE_BF16=0 PLE_PF=1)
    _q4e_add(embedding_ngram_prompt_C${MM} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/ngram_prompt.cl DEFINES ${CTRL_DEFINES} PF_C=${MM})
  endforeach()
  set_property(GLOBAL APPEND PROPERTY B70_Q4EXP_EIGHT_KERNELS ${_q4e})
endif()

if(B70_Q4EXP AND B70_TP AND B70_MTP AND B70_VERIFY_M8)
  set(_wc CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=32 CTRL_OUT=48 CTRL_DEBUG=18)
endif()

if(B70_Q4EXP AND B70_TP AND B70_MTP AND B70_VERIFY_M8)
  set(_dc CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=64 CTRL_OUT=128 CTRL_DEBUG=18)
  # the replicated rows
  add_ocloc_kernel(embedding_step_M32_D2560 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/step.cl
                   DEFINES ${_dc} M=32 HIDDEN=2560 VOCAB=248320)
endif()

if(B70_Q4EXP AND B70_TP AND B70_MTP AND B70_VERIFY_M8)
  set(_dc CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=64 CTRL_OUT=128 CTRL_DEBUG=18)
  # the replicated rows
  add_ocloc_kernel(embedding_step_M64_D2560 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/step.cl
                   DEFINES ${_dc} M=64 HIDDEN=2560 VOCAB=248320)
endif()

if(B70_Q4EXP)
  set(_wc CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=32 CTRL_OUT=48 CTRL_DEBUG=18)
endif()

if(B70_Q4M AND B70_MTP)
  foreach(MM 2 3 4)
    add_ocloc_kernel(embedding_step_M${MM}_D2048 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/step.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} HIDDEN=2048 VOCAB=248320)
  endforeach()
  if(B70_VERIFY_M8)
    add_ocloc_kernel(embedding_step_M16_D2048 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/step.cl
                     DEFINES ${WIDE_CTRL_DEFINES} M=16 HIDDEN=2048 VOCAB=248320)
  endif()
endif()

if(B70_Q4M AND B70_MTP AND B70_VERIFY_M8 AND B70_KV8)
  foreach(MM 5 6 7 8)
    add_ocloc_kernel(embedding_step_M${MM}_D2048 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/step.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} HIDDEN=2048 VOCAB=248320)
  endforeach()
endif()

function(add_embedding_shape_set HIDDEN LOW QH KVH GK GV IDXH IDXD E K INTER PLEH PLED DENSE DN_S SILU MR)
  q4_shape_set_widths()

  # --- the decode rows (M 1..4: decode and the verify lists), the 8-row lists (5..8, their ids in the 8 slots of
  # CTRL_DEFINES) and the 16-row list; the 8-row lists are the 16-row list's form (the ring writes at the commit) --------
  foreach(MM IN LISTS ROWS WIDE)
    if(MM EQUAL 16)
      set(_c ${_wc})
    else()
      set(_c ${CTRL_DEFINES})
    endif()
    q4_set_bind(embedding_step_M${MM}${_hs})
    if(NOT TARGET kernel_embedding_step_M${MM}${_hs})
      add_ocloc_kernel(embedding_step_M${MM}${_hs} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/step.cl
                       DEFINES ${_c} M=${MM} HIDDEN=${HIDDEN} VOCAB=248320)
    endif()
    # the PLE gather by the table's scale dtype (+ the host-staged rows, --n-gram-location ssd); the block at one row,
    # its three-launch cut at more (embedding_ngram_prompt at C = 4 or 16); the 16-row list's gather is the prefill form
    if(PLEH GREATER 0)
      set(_pg PLE_GATHER=1 PLE_EOS=248044 ${_ple_defs})
      if(MM GREATER 4)
        foreach(f "BF16_PF;PLE_SCALE_BF16=1 PLE_PF=1" "F32_PF;PLE_SCALE_BF16=0 PLE_PF=1"
                  "BF16_PF_ST;PLE_SCALE_BF16=1 PLE_PF=1 PLE_STAGED=1")
          list(GET f 0 _t)
          list(GET f 1 _fd)
          separate_arguments(_fd UNIX_COMMAND "${_fd}")
          q4_set_kernel(embedding_ngram_step_gather_M${MM}_${_t}${_p} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/ngram_step.cl DEFINES ${_c} M=${MM} ${_pg} ${_fd})
        endforeach()
        q4_set_kernel(embedding_ngram_prompt_C${MM}${_p} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/ngram_prompt.cl DEFINES ${_c} PF_C=${MM} HIDDEN=${HIDDEN})
      else()
        foreach(f "BF16;PLE_SCALE_BF16=1" "F32;PLE_SCALE_BF16=0" "BF16_ST;PLE_SCALE_BF16=1 PLE_STAGED=1")
          list(GET f 0 _t)
          list(GET f 1 _fd)
          separate_arguments(_fd UNIX_COMMAND "${_fd}")
          q4_set_kernel(embedding_ngram_step_gather_M${MM}_${_t}${_p} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/ngram_step.cl DEFINES ${_c} M=${MM} ${_pg} ${_fd})
        endforeach()
        if(MM EQUAL 1)
          q4_set_kernel(embedding_ngram_step_block_M1${_p} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/ngram_step.cl DEFINES ${_c} M=1 PLE_BLOCK=1 ${_ple_defs})
        else()
          q4_set_kernel(embedding_ngram_prompt_C4${_p} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/ngram_prompt.cl DEFINES ${_c} PF_C=4 HIDDEN=${HIDDEN})
        endif()
      endif()
    endif()
  endforeach()
  # --- q4m's one-card 32-row list over five to eight requests beside the drafter (the tp card's 32-row list at one
  # card's shapes): every request's 4 rows at slot x 4, the embedding from Control::deep_cur, the per-request launches
  # over up to 8 runs (RUNS 8, src/kernels/runs_table.h; the attention's and the indexer's are the pool block's twins),
  # the MoE the rows form on the 16-row list's 8-row DPAS chunks (PL_ROWS PL_DPAS; its plan's work-group 512 past 255
  # routed pairs). Each is its 16-row list's form at 32 rows, so a row's bits do not depend on the list. The linears
  # are the small-M block's (linear_rows_wide's row chunk, the int8 head's linear_rows_int8 at 256 GRF), the bf16 GEMVs the
  # 16-row list's row groups, the PLE gather and block each request's own 4 rows' ------------------------------------
  if(Q4_SET STREQUAL "q4m" AND B70_MTP AND B70_VERIFY_M8)
    set(_dc CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=64 CTRL_OUT=128 CTRL_DEBUG=18)
    q4_set_kernel(embedding_step_M32${_hs} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/step.cl
                  DEFINES ${_dc} M=32 HIDDEN=${HIDDEN} VOCAB=248320)
  endif()

  # --- the prompt pass (one card, `l0` and `l0-int8`) and its head pass at the chunk widths ---------------------------
  foreach(C IN LISTS CHUNKS)
    if(PLEH GREATER 0)
      set(_pg PLE_GATHER=1 PLE_EOS=248044 PLE_PF=1 ${_ple_defs})
      q4_set_kernel(embedding_ngram_step_gather_M${C}_BF16_PF${_p} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/ngram_step.cl
                    DEFINES ${CTRL_DEFINES} M=${C} ${_pg} PLE_SCALE_BF16=1)
      q4_set_kernel(embedding_ngram_step_gather_M${C}_F32_PF${_p} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/ngram_step.cl
                    DEFINES ${CTRL_DEFINES} M=${C} ${_pg} PLE_SCALE_BF16=0)
      q4_set_kernel(embedding_ngram_step_gather_M${C}_BF16_PF_ST${_p} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/ngram_step.cl   # --n-gram-location ssd
                    DEFINES ${CTRL_DEFINES} M=${C} ${_pg} PLE_SCALE_BF16=1 PLE_STAGED=1)
      q4_set_kernel(embedding_ngram_prompt_C${C}${_p} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/ngram_prompt.cl DEFINES ${CTRL_DEFINES} PF_C=${C} HIDDEN=${HIDDEN})
    endif()
  endforeach()
  q4_set_bind(embedding_prompt${_hs})
endfunction()

function(add_embedding_shape_set_tp HIDDEN LOW QH KVH GK GV E K INTER PLEH SILU MR)
  q4_shape_set_tp_widths()

  # --- the 16-row list a card (Flash-Next's tp 16-row block at the set's card) and the drafter's 8-row lists (M 5..8,
  # Flash-Next's tp 8-row block at the set's card): GDN, attention, the MoE's union read with its schedule at the half
  # width and the card's own combine, the [M][2 x hidden] crossing (fold groups 2 hidden / 128), cards_step_sum over the
  # send-folded linear_rows's one slice, the head's half - the crossings over the 16-row list's landings (TP_MROWS 16: a
  # list of fewer rows advances the counters of the rows it skips); the linear_rows rows are GEMM_SM_Q4SETS_TP16's
  # (kernels::linear::kSmallMTuning's kSmWide16 rows). The 16-row list's QSA attention reads its ids from wide_cur (CTRL_CUR 32).
  if(B70_MTP AND B70_VERIFY_M8)
    # q4m's 32-row list over five to eight requests (kernels::tp_wide_variants / tp_rows_variants at kTpRows):
    # every request's 4 rows at slot x 4, the per-request launches over up to 8 runs (RUNS 8, src/kernels/runs_table.h),
    # the linears linear_rows_wide's row chunk (kSmWide16W64; its send on the 32-row landing, TP_MROWS 32), the rows form's
    # MoE above, no HC tails; the replicated rows' one-card forms at 32 rows (the embedding from Control::deep_cur)
    if(Q4_SET STREQUAL "q4m")
      set(_dc CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=64 CTRL_OUT=128 CTRL_DEBUG=18)
      # the replicated rows
      q4_tp_kernel(embedding_step_M32_D${HIDDEN} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/step.cl
                   DEFINES ${_dc} M=32 HIDDEN=${HIDDEN} VOCAB=248320)
      # the replicated rows
      q4_tp_kernel(embedding_step_M64_D${HIDDEN} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/step.cl
                   DEFINES ${_dc} M=64 HIDDEN=${HIDDEN} VOCAB=248320)
    endif()
  endif()
endfunction()

if(B70_Q4EXP)
  if("q4d" IN_LIST B70_Q4_SHAPES)
    set(Q4_SET q4d)
    add_embedding_shape_set(5120 640 24 4 16 48 16 256 0 0 0 0 0 17408 4 1 0)
  endif()
  if("q4m" IN_LIST B70_Q4_SHAPES)
    set(Q4_SET q4m)
    add_embedding_shape_set(2048 256 16 2 16 32 4 128 256 8 512 16 128 0 0 0 1)
    if(B70_TP)
      add_embedding_shape_set_tp(2048 256 16 2 16 32 256 8 512 16 0 1)
    endif()
  endif()
endif()
add_ocloc_kernel(embedding_prompt SOURCE ${B70_KERNEL_SRC_DIR}/embedding/prompt.cl
                 DEFINES HIDDEN=5120 VOCAB=248320)

if(B70_Q4M)
  add_ocloc_kernel(embedding_prompt_D2048 SOURCE ${B70_KERNEL_SRC_DIR}/embedding/prompt.cl
                   DEFINES HIDDEN=2048 VOCAB=248320)
endif()

foreach(M RANGE 1 8)
  b70_variant(embedding SET inkling ROLE embed ${M} NAME embedding_step_M${M}_D2304_V201024
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/step.cl DEFINES ${CTRL_DEFINES} M=${M} HIDDEN=2304 VOCAB=201024)
endforeach()
b70_variant(embedding SET lfm3 ROLE window_embed NAME embedding_prompt_D2048_V128000 BUILD_IF B70_LFM3
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embedding/prompt.cl DEFINES HIDDEN=2048 VOCAB=128000)
