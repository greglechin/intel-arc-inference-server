# The binaries of sparse_attention/: attention over selected keys: the selection and the walk of its list.
# Included by src/kernels/CMakeLists.txt, whose builders and shared settings it uses.

function(add_sparse_attention_decode_rows MM)
  # sparse_attention/select.cl (prep, score, select), sparse_attention/step.cl (attn + reduce).
  # _I4H: the indexer scored in int4 x int4 on DPAS after the 128-point Hadamard - the engine's form
  add_ocloc_kernel(sparse_attention_select_M${MM}_T512_W1024_I4H SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/select.cl
                   DEFINES ${CTRL_DEFINES} M=${MM} TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_I4H=1)
  add_ocloc_kernel(sparse_attention_select_M${MM}_T512_W1024_MR_I4H SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/select.cl
                   DEFINES ${CTRL_DEFINES} M=${MM} TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_I4H=1
                   ${MROPE_DECODE_DEFINES})
  if(MM EQUAL 1)   # the bf16 form: the kernel test's and bench's reference
    add_ocloc_kernel(sparse_attention_select_M${MM}_T512_W1024 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/select.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES})
  endif()
  add_ocloc_kernel(sparse_attention_step_M${MM}_T32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
                   DEFINES ${CTRL_DEFINES} M=${MM} TGT=32 ${Q4_LIST_DEFINES})
endfunction()

if(B70_Q4EXP)
  # LIST_ROW / COUNT_W / LISTMAX: kernels::sparse_attention::kListRow / kCountWord / kListMax; TGT: kAttnTgt.
  set(Q4_LIST_DEFINES LIST_ROW=2064 COUNT_W=2052)
  add_sparse_attention_decode_rows(1)
endif()

if(B70_Q4EXP AND B70_TP)
  add_ocloc_kernel(sparse_attention_step_M1_T32_Q12KV1 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
                   DEFINES ${CTRL_DEFINES} M=1 TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1)
endif()

if(B70_Q4EXP AND B70_TP AND B70_MTP)
  foreach(MM 1 2 3 4)
    if(MM GREATER 1)
      add_ocloc_kernel(sparse_attention_step_M${MM}_T32_Q12KV1 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
                       DEFINES ${CTRL_DEFINES} M=${MM} TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1)
    endif()
  endforeach()
endif()

if(B70_Q4EXP)
  # the prompt pass's select at 256 lanes a row (kernels::sparse_attention::kPfSelectWg; decode keeps 1024)
  add_ocloc_kernel(sparse_attention_select_M2048_T512_W256_PF SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/select.cl
                   DEFINES ${CTRL_DEFINES} M=2048 TOPB=512 SEL_WG=256 ${Q4_LIST_DEFINES} QSA_PF=1 SCORE_R=4)
  add_ocloc_kernel(sparse_attention_select_M2048_T512_W256_PF_I4H SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/select.cl
                   DEFINES ${CTRL_DEFINES} M=2048 TOPB=512 SEL_WG=256 ${Q4_LIST_DEFINES} QSA_PF=1 SCORE_R=4 QSA_I4H=1)
  # the target's: the chunk's rotary positions in a last argument (the plain binary above is the MTP head's). The
  # indexer is the 4 x 128 one Qwen4-35B-A3B's shape set shares, so this name (and its _PG twin) is its binary too:
  # IDX_LD=768 spelled out, as its block does.
  add_ocloc_kernel(sparse_attention_select_M2048_T512_W256_MR_PF_I4H SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/select.cl
                   DEFINES ${CTRL_DEFINES} M=2048 TOPB=512 SEL_WG=256 ${Q4_LIST_DEFINES} QSA_PF=1 SCORE_R=4 QSA_I4H=1
                           IDX_LD=768 ${MROPE_ROWS_DEFINES})
  # the binaries above that bake M, again at M = 4096, 8192 and 16384 (up to kernels::kPfCMax, the wide
  # chunks) - M only bounds a launch's rows, so a row's arithmetic is the M = 2048 build's - and the whole int4 slabs'
  # block-store form for the wide chunk's N-fastest walk (Qwen3.8's wide-chunk pair with linear_prompt_bf16_T0_R, bit-identical
  # to the plain one)
  foreach(MM 4096 8192 16384)
    add_ocloc_kernel(sparse_attention_select_M${MM}_T512_W256_PF_I4H SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/select.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} TOPB=512 SEL_WG=256 ${Q4_LIST_DEFINES} QSA_PF=1 SCORE_R=4 QSA_I4H=1)
    add_ocloc_kernel(sparse_attention_select_M${MM}_T512_W256_MR_PF_I4H SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/select.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} TOPB=512 SEL_WG=256 ${Q4_LIST_DEFINES} QSA_PF=1 SCORE_R=4 QSA_I4H=1
                             IDX_LD=768 ${MROPE_ROWS_DEFINES})
  endforeach()
  add_ocloc_kernel(sparse_attention_prompt_Q24KV2 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/prompt.cl DEFINES KT=32 EAGER=0 ${Q4_LIST_DEFINES}
                   OPTIONS -cl-intel-256-GRF-per-thread)
endif()

if(B70_Q4EXP AND B70_TP)
  add_ocloc_kernel(sparse_attention_prompt_Q12KV1 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/prompt.cl
                   DEFINES KT=32 EAGER=0 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
endif()

if(B70_Q4EXP AND B70_MTP)
  foreach(MM 1 2 3 4)
    if(MM GREATER 1)
      add_sparse_attention_decode_rows(${MM})
    endif()
  endforeach()
endif()

if(B70_Q4EXP AND B70_MTP AND B70_VERIFY_M8)
  set(_wc CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=32 CTRL_OUT=48 CTRL_DEBUG=18)
  add_ocloc_kernel(sparse_attention_select_M16_T512_W1024_PF_I4H_LD640 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/select.cl
                   DEFINES ${_wc} M=16 TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_PF=1 SCORE_R=4 QSA_I4H=1
                           QSA_IDX_LD=640)
  add_ocloc_kernel(sparse_attention_select_M16_T512_W1024_MR_PF_I4H_LD640 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/select.cl
                   DEFINES ${_wc} M=16 TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_PF=1 SCORE_R=4 QSA_I4H=1
                           QSA_IDX_LD=640 ${MROPE_DECODE_DEFINES})
  add_ocloc_kernel(sparse_attention_step_M16_T32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl DEFINES ${_wc} M=16 TGT=32 ${Q4_LIST_DEFINES})
  if(B70_KV8)
    add_ocloc_kernel(sparse_attention_step_M16_T32_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
                     DEFINES ${_wc} M=16 TGT=32 ${Q4_LIST_DEFINES} KV8=1)
  endif()
endif()

if(B70_Q4EXP AND B70_MTP AND B70_VERIFY_M8)
  set(_q4e "")
  macro(_q4e_add NAME)
    add_ocloc_kernel(${NAME} ${ARGN})
    list(APPEND _q4e kernel_${NAME})
  endmacro()
  foreach(MM 5 6 7 8)
    _q4e_add(sparse_attention_select_M${MM}_T512_W1024_PF_I4H_LD640 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/select.cl
             DEFINES ${CTRL_DEFINES} M=${MM} TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_PF=1 SCORE_R=4 QSA_I4H=1
                     QSA_IDX_LD=640)
    _q4e_add(sparse_attention_select_M${MM}_T512_W1024_MR_PF_I4H_LD640 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/select.cl
             DEFINES ${CTRL_DEFINES} M=${MM} TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_PF=1 SCORE_R=4 QSA_I4H=1
                     QSA_IDX_LD=640 ${MROPE_DECODE_DEFINES})
    _q4e_add(sparse_attention_step_M${MM}_T32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl DEFINES ${CTRL_DEFINES} M=${MM} TGT=32 ${Q4_LIST_DEFINES})
    if(B70_KV8)
      _q4e_add(sparse_attention_step_M${MM}_T32_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
               DEFINES ${CTRL_DEFINES} M=${MM} TGT=32 ${Q4_LIST_DEFINES} KV8=1)
    endif()
  endforeach()
  set_property(GLOBAL APPEND PROPERTY B70_Q4EXP_EIGHT_KERNELS ${_q4e})
endif()
# The sparse attention's dots on the bf16 DPAS (sparse_attention/step.cl QSA_DPAS, lossy, opt-in: the _DP builds, no list binds
# them) at Flash-Next's heads, 1, 2, 4, 8 rows, both KV forms (qwen4exp_kernels_test --bench-qsa-dpas flash-next);
# B70_QSA_DP_KERNELS lists them and the shape sets' twins.
if(B70_Q4EXP AND B70_MTP AND B70_VERIFY_M8)
  foreach(MM 1 2 4 8)
    add_ocloc_kernel(sparse_attention_step_M${MM}_T32_DP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} TGT=32 ${Q4_LIST_DEFINES} QSA_DPAS=1
                     OPTIONS -cl-intel-256-GRF-per-thread)
    set_property(GLOBAL APPEND PROPERTY B70_QSA_DP_KERNELS kernel_sparse_attention_step_M${MM}_T32_DP)
    if(B70_KV8)
      add_ocloc_kernel(sparse_attention_step_M${MM}_T32_KV8_DP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
                       DEFINES ${CTRL_DEFINES} M=${MM} TGT=32 ${Q4_LIST_DEFINES} KV8=1 QSA_DPAS=1
                       OPTIONS -cl-intel-256-GRF-per-thread)
      set_property(GLOBAL APPEND PROPERTY B70_QSA_DP_KERNELS kernel_sparse_attention_step_M${MM}_T32_KV8_DP)
    endif()
  endforeach()
endif()
# The int8 cache's per-wave attention (sparse_attention/step.cl QSA_SYNC) at Flash-Next's 2-, 4- and 8-row lists, a tp card's
# heads: the lists' build with QSA_SYNC=1 and nothing else changed, the reference qwen4exp_kernels_test
# --bench-qsa-sync flash-next holds the lists' form bitwise against and times it with (one card's lists bind it).
if(B70_Q4EXP AND B70_MTP AND B70_VERIFY_M8 AND B70_KV8 AND B70_TP)
  foreach(MM 2 4 8)
    add_ocloc_kernel(sparse_attention_step_M${MM}_T32_Q12KV1_KV8_SYNC SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1 KV8=1
                             QSA_SYNC=1)
    set_property(GLOBAL APPEND PROPERTY B70_Q4_MOE_KS_KERNELS kernel_sparse_attention_step_M${MM}_T32_Q12KV1_KV8_SYNC)
  endforeach()
endif()

if(B70_Q4EXP AND B70_TP AND B70_MTP AND B70_VERIFY_M8)
  set(_wc CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=32 CTRL_OUT=48 CTRL_DEBUG=18)
  add_ocloc_kernel(sparse_attention_step_M16_T32_Q12KV1 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
                   DEFINES ${_wc} M=16 TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1)
  if(B70_KV8)
    add_ocloc_kernel(sparse_attention_step_M16_T32_Q12KV1_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
                     DEFINES ${_wc} M=16 TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1 KV8=1)
  endif()
endif()

if(B70_Q4EXP AND B70_TP AND B70_MTP AND B70_VERIFY_M8)
  set(_dc CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=64 CTRL_OUT=128 CTRL_DEBUG=18)
  add_ocloc_kernel(sparse_attention_step_M32_T32_Q12KV1 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
                   DEFINES ${_dc} M=32 TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1)
  if(B70_KV8)
    add_ocloc_kernel(sparse_attention_step_M32_T32_Q12KV1_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
                     DEFINES ${_dc} M=32 TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1 KV8=1)
  endif()
endif()

if(B70_Q4EXP AND B70_TP AND B70_MTP AND B70_VERIFY_M8)
  set(_dc CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=64 CTRL_OUT=128 CTRL_DEBUG=18)
  add_ocloc_kernel(sparse_attention_step_M64_T32_Q12KV1 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
                   DEFINES ${_dc} M=64 TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1)
  if(B70_KV8)
    add_ocloc_kernel(sparse_attention_step_M64_T32_Q12KV1_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
                     DEFINES ${_dc} M=64 TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1 KV8=1)
  endif()
endif()

if(B70_Q4EXP AND B70_TP AND B70_MTP AND B70_VERIFY_M8)
  set(_q4te "")
  macro(_q4te_add NAME)
    add_ocloc_kernel(${NAME} ${ARGN})
    list(APPEND _q4te kernel_${NAME})
  endmacro()
  foreach(MM 5 6 7 8)
    _q4te_add(sparse_attention_step_M${MM}_T32_Q12KV1 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
              DEFINES ${CTRL_DEFINES} M=${MM} TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1)
    if(B70_KV8)
      _q4te_add(sparse_attention_step_M${MM}_T32_Q12KV1_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
                DEFINES ${CTRL_DEFINES} M=${MM} TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1 KV8=1)
    endif()
  endforeach()
  set_property(GLOBAL APPEND PROPERTY B70_Q4EXP_TP_EIGHT_KERNELS ${_q4te})
endif()

if(B70_Q4EXP AND B70_KV8)
  foreach(MM 1 2 3 4)
    add_ocloc_kernel(sparse_attention_step_M${MM}_T32_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} TGT=32 ${Q4_LIST_DEFINES} KV8=1)
    if(B70_TP)
      add_ocloc_kernel(sparse_attention_step_M${MM}_T32_Q12KV1_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
                       DEFINES ${CTRL_DEFINES} M=${MM} TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1 KV8=1)
    endif()
  endforeach()
  set(_tags Q24KV2)
  if(B70_TP)
    list(APPEND _tags Q12KV1)
  endif()
  foreach(TAG ${_tags})
    if(TAG STREQUAL "Q24KV2")
      set(_q4 "")
    else()
      set(_q4 Q4_Q_HEADS=12 Q4_KV_HEADS=1)
    endif()
    add_ocloc_kernel(sparse_attention_prompt_${TAG}_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/prompt.cl
                     DEFINES KT=32 EAGER=0 ${Q4_LIST_DEFINES} ${_q4} KV8=1 QSA_IDX4=1
                     OPTIONS -cl-intel-256-GRF-per-thread)
    add_ocloc_kernel(sparse_attention_prompt_${TAG}_KV8_I8S SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/prompt.cl
                     DEFINES KT=32 EAGER=0 ${Q4_LIST_DEFINES} ${_q4} KV8=1 KV8_I8S=1
                     OPTIONS -cl-intel-256-GRF-per-thread)
    # a chunk with dense rows (the bf16 q): the sparse rows' int8 scores on q quantised in the kernel (KV8_I8S_QIN)
    add_ocloc_kernel(sparse_attention_prompt_${TAG}_KV8_I8SQ SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/prompt.cl
                     DEFINES KT=32 EAGER=0 ${Q4_LIST_DEFINES} ${_q4} KV8=1 KV8_I8S=1 KV8_I8S_QIN=1 QSA_IDX4=1
                     OPTIONS -cl-intel-256-GRF-per-thread)
  endforeach()
endif()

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
  foreach(MM ${_rows})
    # the 16-row list reads its ids from wide_cur (CTRL_CUR 32): its QSA binaries' Control words
    # (and the one-card int8 writers at 16 rows were built on those words too)
    if(MM EQUAL 16)
      set(_ac ${_wc})
    else()
      set(_ac ${CTRL_DEFINES})
    endif()
    if(MM LESS 5)
      _q4p_add(sparse_attention_select_M${MM}_T512_W1024_I4H SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/select.cl
               DEFINES ${CTRL_DEFINES} M=${MM} TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_I4H=1)
      _q4p_add(sparse_attention_select_M${MM}_T512_W1024_MR_I4H SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/select.cl
               DEFINES ${CTRL_DEFINES} M=${MM} TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_I4H=1
               ${MROPE_DECODE_DEFINES})
    else()
      _q4p_add(sparse_attention_select_M${MM}_T512_W1024_PF_I4H_LD640 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/select.cl
               DEFINES ${_ac} M=${MM} TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_PF=1 SCORE_R=4 QSA_I4H=1
                       QSA_IDX_LD=640)
      _q4p_add(sparse_attention_select_M${MM}_T512_W1024_MR_PF_I4H_LD640 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/select.cl
               DEFINES ${_ac} M=${MM} TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_PF=1 SCORE_R=4 QSA_I4H=1
                       QSA_IDX_LD=640 ${MROPE_DECODE_DEFINES})
    endif()
    _q4p_add(sparse_attention_step_M${MM}_T32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl DEFINES ${_ac} M=${MM} TGT=32 ${Q4_LIST_DEFINES})
    if(B70_KV8)
      _q4p_add(sparse_attention_step_M${MM}_T32_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
               DEFINES ${_ac} M=${MM} TGT=32 ${Q4_LIST_DEFINES} KV8=1)
    endif()
    if(MM EQUAL 16 OR MM EQUAL 8)   # the list over several requests' verifies (16 rows, and 8 for two at 4 rows
      _q4p_add(sparse_attention_select_M${MM}_T512_W1024_I4H_RUNS4 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/select.cl
               DEFINES ${CTRL_DEFINES} M=${MM} TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_I4H=1 RUNS=4)
      _q4p_add(sparse_attention_select_M${MM}_T512_W1024_MR_I4H_RUNS4 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/select.cl
               DEFINES ${CTRL_DEFINES} M=${MM} TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_I4H=1 RUNS=4
                       ${MROPE_DECODE_DEFINES})
      _q4p_add(sparse_attention_step_M${MM}_T32_RUNS4 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
               DEFINES ${_ac} M=${MM} TGT=32 ${Q4_LIST_DEFINES} RUNS=4)
      if(B70_KV8)
        _q4p_add(sparse_attention_step_M${MM}_T32_KV8_RUNS4 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
                 DEFINES ${_ac} M=${MM} TGT=32 ${Q4_LIST_DEFINES} KV8=1 RUNS=4)
      endif()
    endif()
    if(B70_TP)   # a tp card's 12 q / 1 kv heads
      _q4p_add(sparse_attention_step_M${MM}_T32_Q12KV1 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
               DEFINES ${_ac} M=${MM} TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1)
      if(B70_KV8)
        _q4p_add(sparse_attention_step_M${MM}_T32_Q12KV1_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
                 DEFINES ${_ac} M=${MM} TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1 KV8=1)
      endif()
      if(MM EQUAL 16 OR MM EQUAL 8)   # the card's lists over several requests' verifies (the indexer's: the one above)
        _q4p_add(sparse_attention_step_M${MM}_T32_Q12KV1_RUNS4 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
                 DEFINES ${_ac} M=${MM} TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1 RUNS=4)
        if(B70_KV8)
          _q4p_add(sparse_attention_step_M${MM}_T32_Q12KV1_KV8_RUNS4 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
                   DEFINES ${_ac} M=${MM} TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1 KV8=1 RUNS=4)
        endif()
      endif()
    endif()
  endforeach()
  if(B70_TP AND B70_MTP AND B70_VERIFY_M8)   # the tp card's 32-row list over five to eight requests: up to 8 runs
    set(_dc CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=64 CTRL_OUT=128 CTRL_DEBUG=18)
    _q4p_add(sparse_attention_step_M32_T32_Q12KV1_RUNS8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
             DEFINES ${_dc} M=32 TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1 RUNS=8)
    # the indexer's: q4m's block builds the same name (its indexer is this one)
    _q4p_add(sparse_attention_select_M32_T512_W1024_I4H_RUNS8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/select.cl
             DEFINES ${CTRL_DEFINES} M=32 TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_I4H=1 RUNS=8)
    _q4p_add(sparse_attention_select_M32_T512_W1024_MR_I4H_RUNS8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/select.cl
             DEFINES ${CTRL_DEFINES} M=32 TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_I4H=1 RUNS=8 ${MROPE_DECODE_DEFINES})
    if(B70_KV8)
      _q4p_add(sparse_attention_step_M32_T32_Q12KV1_KV8_RUNS8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
               DEFINES ${_dc} M=32 TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1 KV8=1 RUNS=8)
    endif()
    _q4p_add(sparse_attention_step_M64_T32_Q12KV1_RUNS16 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
             DEFINES ${_dc} M=64 TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1 RUNS=16)
    _q4p_add(sparse_attention_select_M64_T512_W1024_I4H_RUNS16 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/select.cl
             DEFINES ${CTRL_DEFINES} M=64 TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_I4H=1 RUNS=16)
    _q4p_add(sparse_attention_select_M64_T512_W1024_MR_I4H_RUNS16 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/select.cl
             DEFINES ${CTRL_DEFINES} M=64 TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_I4H=1 RUNS=16
                     ${MROPE_DECODE_DEFINES})
    if(B70_KV8)
      _q4p_add(sparse_attention_step_M64_T32_Q12KV1_KV8_RUNS16 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
               DEFINES ${_dc} M=64 TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1 KV8=1 RUNS=16)
    endif()
    # the narrow lists beside the 32- and 64-row ones (every request at 1 or 2 rows): the same binaries at 8 rows over
    # up to 8 runs, 16 over up to 8 and 16, 32 over up to 16 (the 16-row ones read wide_cur, the 32-row one deep_cur)
    foreach(_nr 8:8 16:8 16:16 32:16)
      string(REPLACE ":" ";" _nr ${_nr})
      list(GET _nr 0 MM)
      list(GET _nr 1 R)
      if(MM EQUAL 32)
        set(_ac ${_dc})
      elseif(MM EQUAL 16)
        set(_ac ${_wc})
      else()
        set(_ac ${CTRL_DEFINES})
      endif()
      _q4p_add(sparse_attention_step_M${MM}_T32_Q12KV1_RUNS${R} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
               DEFINES ${_ac} M=${MM} TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1 RUNS=${R})
      _q4p_add(sparse_attention_select_M${MM}_T512_W1024_I4H_RUNS${R} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/select.cl
               DEFINES ${CTRL_DEFINES} M=${MM} TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_I4H=1 RUNS=${R})
      _q4p_add(sparse_attention_select_M${MM}_T512_W1024_MR_I4H_RUNS${R} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/select.cl
               DEFINES ${CTRL_DEFINES} M=${MM} TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_I4H=1 RUNS=${R}
                       ${MROPE_DECODE_DEFINES})
      if(B70_KV8)
        _q4p_add(sparse_attention_step_M${MM}_T32_Q12KV1_KV8_RUNS${R} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
                 DEFINES ${_ac} M=${MM} TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1 KV8=1 RUNS=${R})
      endif()
    endforeach()
  endif()
  # the prompt pass: the indexer at every chunk width, the writers, the dense flash and the sparse rows' flash
  foreach(MM 2048 4096 8192 16384)
    _q4p_add(sparse_attention_select_M${MM}_T512_W256_PF_I4H SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/select.cl
             DEFINES ${CTRL_DEFINES} M=${MM} TOPB=512 SEL_WG=256 ${Q4_LIST_DEFINES} QSA_PF=1 SCORE_R=4 QSA_I4H=1)
    _q4p_add(sparse_attention_select_M${MM}_T512_W256_MR_PF_I4H SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/select.cl
             DEFINES ${CTRL_DEFINES} M=${MM} TOPB=512 SEL_WG=256 ${Q4_LIST_DEFINES} QSA_PF=1 SCORE_R=4 QSA_I4H=1
                     IDX_LD=768 ${MROPE_ROWS_DEFINES})
  endforeach()
  set(_tags Q24KV2)
  if(B70_TP)
    list(APPEND _tags Q12KV1)
  endif()
  foreach(TAG ${_tags})
    if(TAG STREQUAL "Q24KV2")
      set(_q4 "")
    else()
      set(_q4 Q4_Q_HEADS=12 Q4_KV_HEADS=1)
    endif()
    _q4p_add(sparse_attention_prompt_${TAG} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/prompt.cl DEFINES KT=32 EAGER=0 ${Q4_LIST_DEFINES} ${_q4}
             OPTIONS -cl-intel-256-GRF-per-thread)
    if(B70_KV8)
      _q4p_add(sparse_attention_prompt_${TAG}_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/prompt.cl
               DEFINES KT=32 EAGER=0 ${Q4_LIST_DEFINES} ${_q4} KV8=1 QSA_IDX4=1 OPTIONS -cl-intel-256-GRF-per-thread)
      _q4p_add(sparse_attention_prompt_${TAG}_KV8_I8S SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/prompt.cl
               DEFINES KT=32 EAGER=0 ${Q4_LIST_DEFINES} ${_q4} KV8=1 KV8_I8S=1
               OPTIONS -cl-intel-256-GRF-per-thread)
      _q4p_add(sparse_attention_prompt_${TAG}_KV8_I8SQ SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/prompt.cl
               DEFINES KT=32 EAGER=0 ${Q4_LIST_DEFINES} ${_q4} KV8=1 KV8_I8S=1 KV8_I8S_QIN=1 QSA_IDX4=1
               OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
  endforeach()
  set_property(GLOBAL APPEND PROPERTY B70_Q4EXP_POOL_KERNELS ${_q4p})
endif()

function(add_sparse_attention_shape_set HIDDEN LOW QH KVH GK GV IDXH IDXD E K INTER PLEH PLED DENSE DN_S SILU MR)
  q4_shape_set_widths()

  # --- the decode rows (M 1..4: decode and the verify lists), the 8-row lists (5..8, their ids in the 8 slots of
  # CTRL_DEFINES) and the 16-row list; the 8-row lists are the 16-row list's form (the ring writes at the commit) --------
  foreach(MM IN LISTS ROWS WIDE)
    if(MM EQUAL 16)
      set(_c ${_wc})
    else()
      set(_c ${CTRL_DEFINES})
    endif()
    if(_a STREQUAL "")
      q4_set_bind(sparse_attention_step_M${MM}_T32)
    else()
      q4_set_kernel(sparse_attention_step_M${MM}_T32${_a} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
                    DEFINES ${_c} M=${MM} TGT=32 ${Q4_LIST_DEFINES} ${_aq}
                    OPTIONS -cl-intel-256-GRF-per-thread)
      if(MM EQUAL 1)   # the kernels test's --bench-qsa-tgt: the one-row attention over more slices
        foreach(_t 64 128)
          q4_set_test_kernel(sparse_attention_step_M1_T${_t}${_a} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
                             DEFINES ${_c} M=1 TGT=${_t} ${Q4_LIST_DEFINES} ${_aq})
          set_property(GLOBAL APPEND PROPERTY B70_Q4_MOE_KS_KERNELS kernel_sparse_attention_step_M1_T${_t}${_a})
        endforeach()
      endif()
      if(MM EQUAL 1 OR MM EQUAL 2 OR MM EQUAL 4 OR MM EQUAL 8 OR MM EQUAL 16)   # the dots on the DPAS over bf16 KV
        # (QSA_DPAS, lossy, bound by no list: --bench-qsa-dpas); the int8 KV form is the lists' (below)
        q4_set_test_kernel(sparse_attention_step_M${MM}_T32${_a}_DP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
                           DEFINES ${_c} M=${MM} TGT=32 ${Q4_LIST_DEFINES} ${_aq} QSA_DPAS=1
                           OPTIONS -cl-intel-256-GRF-per-thread)
        set_property(GLOBAL APPEND PROPERTY B70_QSA_DP_KERNELS kernel_sparse_attention_step_M${MM}_T32${_a}_DP)
      endif()
      if(MM LESS 5 OR MM EQUAL 8 OR MM EQUAL 16)   # the per-wave form (QSA_SYNC): the kernels test's --bench-qsa-sync reference
        q4_set_test_kernel(sparse_attention_step_M${MM}_T32${_a}_SYNC SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
                           DEFINES ${_c} M=${MM} TGT=32 ${Q4_LIST_DEFINES} ${_aq} QSA_SYNC=1)
        set_property(GLOBAL APPEND PROPERTY B70_Q4_MOE_KS_KERNELS kernel_sparse_attention_step_M${MM}_T32${_a}_SYNC)
      endif()
    endif()
    # --kv-cache int8 (a MoE set): the writers (attention/cache_int8.cl, the int4 S2 and the head's S1) and the attention over the int8
    # rows (KV8=1) - Flash-Next's int8 KV block at the set's heads
    if(B70_KV8 AND E GREATER 0)
      if(_a STREQUAL "")
        q4_set_kernel(sparse_attention_step_M${MM}_T32${_a}_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
                      DEFINES ${_c} M=${MM} TGT=32 ${Q4_LIST_DEFINES} ${_aq} KV8=1
                      OPTIONS -cl-intel-256-GRF-per-thread)
      else()   # the lists' form over int8 KV: the dots on the bf16 DPAS (kernels::sparse_attention::qsa_kv8_dpas); the fp32
        # form the kernels test's --bench-qsa-dpas arm
        q4_set_test_kernel(sparse_attention_step_M${MM}_T32${_a}_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
                           DEFINES ${_c} M=${MM} TGT=32 ${Q4_LIST_DEFINES} ${_aq} KV8=1
                           OPTIONS -cl-intel-256-GRF-per-thread)
        set_property(GLOBAL APPEND PROPERTY B70_QSA_DP_KERNELS kernel_sparse_attention_step_M${MM}_T32${_a}_KV8)
        q4_set_kernel(sparse_attention_step_M${MM}_T32${_a}_KV8_DP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
                      DEFINES ${_c} M=${MM} TGT=32 ${Q4_LIST_DEFINES} ${_aq} KV8=1 QSA_DPAS=1
                      OPTIONS -cl-intel-256-GRF-per-thread)
        set_property(GLOBAL APPEND PROPERTY B70_QSA_DP_KERNELS kernel_sparse_attention_step_M${MM}_T32${_a}_KV8_DP)
      endif()
      if(NOT _a STREQUAL "" AND MM EQUAL 1)   # the per-wave form, as above (several rows bind it)
        q4_set_test_kernel(sparse_attention_step_M${MM}_T32${_a}_KV8_SYNC SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
                           DEFINES ${_c} M=${MM} TGT=32 ${Q4_LIST_DEFINES} ${_aq} KV8=1 QSA_SYNC=1)
        set_property(GLOBAL APPEND PROPERTY B70_Q4_MOE_KS_KERNELS kernel_sparse_attention_step_M${MM}_T32${_a}_KV8_SYNC)
      endif()
    endif()
    # the indexer: the int4 form; the 8- and 16-row lists' prefill form at the GEMV's pitch (its ring write at the commit)
    if(MM GREATER 4)
      q4_set_kernel(sparse_attention_select_M${MM}_T512_W1024${_qt}_PF_I4H_LD${_idx_n} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/select.cl
                    DEFINES ${_c} M=${MM} TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_PF=1 SCORE_R=4 QSA_I4H=1
                            QSA_IDX_LD=${_idx_n} ${_qsa_defs})
      if(MR)
        q4_set_kernel(sparse_attention_select_M${MM}_T512_W1024${_qt}_MR_PF_I4H_LD${_idx_n} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/select.cl
                      DEFINES ${_c} M=${MM} TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_PF=1 SCORE_R=4 QSA_I4H=1
                              QSA_IDX_LD=${_idx_n} ${_qsa_defs} ${MROPE_DECODE_DEFINES})
      endif()
    else()
      q4_set_kernel(sparse_attention_select_M${MM}_T512_W1024${_qt}_I4H SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/select.cl
                    DEFINES ${_c} M=${MM} TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_I4H=1 ${_qsa_defs})
      if(MR)
        q4_set_kernel(sparse_attention_select_M${MM}_T512_W1024${_qt}_MR_I4H SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/select.cl
                      DEFINES ${_c} M=${MM} TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_I4H=1 ${_qsa_defs}
                              ${MROPE_DECODE_DEFINES})
      endif()
    endif()
  endforeach()
  # the bf16 form of the indexer at one row: the kernels test's reference
  if(NOT _qt STREQUAL "")
    q4_set_test_kernel(sparse_attention_select_M1_T512_W1024${_qt} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/select.cl
                       DEFINES ${CTRL_DEFINES} M=1 TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} ${_qsa_defs})
    q4_set_test_kernel(sparse_attention_select_M2048_T512_W256${_qt}_PF SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/select.cl
                       DEFINES ${CTRL_DEFINES} M=2048 TOPB=512 SEL_WG=256 ${Q4_LIST_DEFINES} QSA_PF=1 SCORE_R=4
                               ${_qsa_defs} IDX_LD=${_idx_ld})
  endif()

  # --- the prompt pass (one card, `l0` and `l0-int8`) and its head pass at the chunk widths ---------------------------
  foreach(C IN LISTS CHUNKS)
    q4_set_kernel(sparse_attention_select_M${C}_T512_W256${_qt}_PF_I4H SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/select.cl
                  DEFINES ${CTRL_DEFINES} M=${C} TOPB=512 SEL_WG=256 ${Q4_LIST_DEFINES} QSA_PF=1 SCORE_R=4 QSA_I4H=1
                          ${_qsa_defs} IDX_LD=${_idx_ld})
    if(MR)   # with a tower: the chunk's rotary positions in a last argument (the MTP head binds the plain one)
      q4_set_kernel(sparse_attention_select_M${C}_T512_W256${_qt}_MR_PF_I4H SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/select.cl
                    DEFINES ${CTRL_DEFINES} M=${C} TOPB=512 SEL_WG=256 ${Q4_LIST_DEFINES} QSA_PF=1 SCORE_R=4 QSA_I4H=1
                            ${_qsa_defs} IDX_LD=${_idx_ld} ${MROPE_ROWS_DEFINES})
    endif()
  endforeach()
  q4_set_kernel(sparse_attention_prompt_Q${QH}KV${KVH} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/prompt.cl
                DEFINES KT=32 EAGER=0 ${Q4_LIST_DEFINES} ${_aq} OPTIONS -cl-intel-256-GRF-per-thread)
  # --kv-cache int8 (a MoE set): the prompt pass's writer (_KVO the head's kv heads, _I8S the int8 walk's int8 q), the
  # dense rows' flash and gate over the int8 rows, the sparse rows' flash (_I8S: int8 scores) - Flash-Next's int8 KV
  # block at the set's heads (the flash's HPW: kernels::attention::pf_flash_hpw)
  if(B70_KV8 AND E GREATER 0)
    q4_set_kernel(sparse_attention_prompt_Q${QH}KV${KVH}_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/prompt.cl
                  DEFINES KT=32 EAGER=0 ${Q4_LIST_DEFINES} ${_aq} KV8=1 QSA_IDX4=1 OPTIONS -cl-intel-256-GRF-per-thread)
    q4_set_kernel(sparse_attention_prompt_Q${QH}KV${KVH}_KV8_I8S SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/prompt.cl
                  DEFINES KT=32 EAGER=0 ${Q4_LIST_DEFINES} ${_aq} KV8=1 KV8_I8S=1
                  OPTIONS -cl-intel-256-GRF-per-thread)
    q4_set_kernel(sparse_attention_prompt_Q${QH}KV${KVH}_KV8_I8SQ SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/prompt.cl
                  DEFINES KT=32 EAGER=0 ${Q4_LIST_DEFINES} ${_aq} KV8=1 KV8_I8S=1 KV8_I8S_QIN=1
                  OPTIONS -cl-intel-256-GRF-per-thread)
  endif()
endfunction()

function(add_sparse_attention_shape_set_tp HIDDEN LOW QH KVH GK GV E K INTER PLEH SILU MR)
  q4_shape_set_tp_widths()

  # --- the decode (M 1) and verify (M 1..4) lists ---------------------------------------------------------------------
  # the linears and the head's half on linear_rows at every M, as the 8- and 16-row lists (GEMM_SM_Q4SETS_TP16's rows and
  # GEMM_SM_Q4_TP_HEAD's: the linear_rows block builds them), o_proj / out_proj with the send into the one-slice landing
  foreach(MM IN LISTS ROWS)
    q4_tp_kernel(sparse_attention_step_M${MM}_T32${_ft} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
                 DEFINES ${CTRL_DEFINES} M=${MM} TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=${_qh} Q4_KV_HEADS=${_kvh} GQA=${_gqa})
    if(B70_KV8)   # --kv-cache int8: the card's writer and attention over the int8 rows
      # the attention over the int8 rows with its dots on the bf16 DPAS (kernels::sparse_attention::qsa_kv8_dpas)
      q4_tp_kernel(sparse_attention_step_M${MM}_T32${_ft}_KV8_DP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
                   DEFINES ${CTRL_DEFINES} M=${MM} TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=${_qh} Q4_KV_HEADS=${_kvh}
                           GQA=${_gqa} KV8=1 QSA_DPAS=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
  endforeach()

  # --- the 16-row list a card (Flash-Next's tp 16-row block at the set's card) and the drafter's 8-row lists (M 5..8,
  # Flash-Next's tp 8-row block at the set's card): GDN, attention, the MoE's union read with its schedule at the half
  # width and the card's own combine, the [M][2 x hidden] crossing (fold groups 2 hidden / 128), cards_step_sum over the
  # send-folded linear_rows's one slice, the head's half - the crossings over the 16-row list's landings (TP_MROWS 16: a
  # list of fewer rows advances the counters of the rows it skips); the linear_rows rows are GEMM_SM_Q4SETS_TP16's
  # (kernels::linear::kSmallMTuning's kSmWide16 rows). The 16-row list's QSA attention reads its ids from wide_cur (CTRL_CUR 32).
  if(B70_MTP AND B70_VERIFY_M8)
    set(_wc CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=32 CTRL_OUT=48 CTRL_DEBUG=18)
    foreach(MM 5 6 7 8 16)
      set(_ac ${CTRL_DEFINES})
      if(MM EQUAL 16)
        set(_ac ${_wc})
      endif()
      q4_tp_kernel(sparse_attention_step_M${MM}_T32${_ft} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
                   DEFINES ${_ac} M=${MM} TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=${_qh} Q4_KV_HEADS=${_kvh} GQA=${_gqa})
      if(B70_KV8)
        q4_tp_kernel(sparse_attention_step_M${MM}_T32${_ft}_KV8_DP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
                     DEFINES ${_ac} M=${MM} TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=${_qh} Q4_KV_HEADS=${_kvh} GQA=${_gqa}
                             KV8=1 QSA_DPAS=1
                     OPTIONS -cl-intel-256-GRF-per-thread)
      endif()
    endforeach()
    # q4m's 32-row list over five to eight requests (kernels::tp_wide_variants / tp_rows_variants at kTpRows):
    # every request's 4 rows at slot x 4, the per-request launches over up to 8 runs (RUNS 8, src/kernels/runs_table.h),
    # the linears linear_rows_wide's row chunk (kSmWide16W64; its send on the 32-row landing, TP_MROWS 32), the rows form's
    # MoE above, no HC tails; the replicated rows' one-card forms at 32 rows (the embedding from Control::deep_cur)
    if(Q4_SET STREQUAL "q4m")
      set(_dc CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=64 CTRL_OUT=128 CTRL_DEBUG=18)
      q4_tp_kernel(sparse_attention_step_M32_T32${_ft} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
                   DEFINES ${_dc} M=32 TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=${_qh} Q4_KV_HEADS=${_kvh} GQA=${_gqa})
      if(B70_KV8)
        q4_tp_kernel(sparse_attention_step_M32_T32${_ft}_KV8_DP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
                     DEFINES ${_dc} M=32 TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=${_qh} Q4_KV_HEADS=${_kvh} GQA=${_gqa}
                             KV8=1 QSA_DPAS=1
                     OPTIONS -cl-intel-256-GRF-per-thread)
      endif()
      q4_tp_kernel(sparse_attention_step_M64_T32${_ft} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
                   DEFINES ${_dc} M=64 TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=${_qh} Q4_KV_HEADS=${_kvh} GQA=${_gqa})
      if(B70_KV8)
        q4_tp_kernel(sparse_attention_step_M64_T32${_ft}_KV8_DP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/step.cl
                     DEFINES ${_dc} M=64 TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=${_qh} Q4_KV_HEADS=${_kvh} GQA=${_gqa}
                             KV8=1 QSA_DPAS=1
                     OPTIONS -cl-intel-256-GRF-per-thread)
      endif()
    endif()
  endif()
  q4_tp_kernel(sparse_attention_prompt${_ft} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/prompt.cl
               DEFINES KT=32 EAGER=0 ${Q4_LIST_DEFINES} Q4_Q_HEADS=${_qh} Q4_KV_HEADS=${_kvh} GQA=${_gqa}
               OPTIONS -cl-intel-256-GRF-per-thread)
  if(B70_KV8)   # --kv-cache int8 at the card's heads, as one card's
    foreach(_i8 "" _I8S _I8SQ)
      set(_i8d QSA_IDX4=1)
      if(_i8 STREQUAL "_I8S")
        set(_i8d KV8_I8S=1)
      elseif(_i8 STREQUAL "_I8SQ")
        set(_i8d KV8_I8S=1 KV8_I8S_QIN=1)
      endif()
      q4_tp_kernel(sparse_attention_prompt${_ft}_KV8${_i8} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/prompt.cl
                   DEFINES KT=32 EAGER=0 ${Q4_LIST_DEFINES} Q4_Q_HEADS=${_qh} Q4_KV_HEADS=${_kvh} GQA=${_gqa}
                           KV8=1 ${_i8d} OPTIONS -cl-intel-256-GRF-per-thread)
    endforeach()
  endif()
endfunction()

if(B70_Q4EXP)
  if("q4d" IN_LIST B70_Q4_SHAPES)
    set(Q4_SET q4d)
    add_sparse_attention_shape_set(5120 640 24 4 16 48 16 256 0 0 0 0 0 17408 4 1 0)
  endif()
  if("q4m" IN_LIST B70_Q4_SHAPES)
    set(Q4_SET q4m)
    add_sparse_attention_shape_set(2048 256 16 2 16 32 4 128 256 8 512 16 128 0 0 0 1)
    if(B70_TP)
      add_sparse_attention_shape_set_tp(2048 256 16 2 16 32 256 8 512 16 0 1)
    endif()
  endif()
endif()

function(add_sparse_attention_shape_set_pool SET QH KVH IDX TPQ TPKV KV8 MR RUNS)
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
    foreach(n sparse_attention_step_M${MM}_T32${_a})
      add_paged_twin(${n} ${_p})
    endforeach()
    if(KV8)   # the int8 forms; a set with a heads tag binds the attention's DPAS one (kernels::sparse_attention::qsa_kv8_dpas)
      set(_qa sparse_attention_step_M${MM}_T32${_a}_KV8)
      if(NOT _a STREQUAL "")
        set(_qa ${_qa}_DP)
      endif()
      foreach(n ${_qa})
        add_paged_twin(${n} ${_p})
      endforeach()
    endif()
    if(MM GREATER 4)
      add_paged_twin(sparse_attention_select_M${MM}_T512_W1024${IDX}${_mr}_PF_I4H_LD${ARGN} ${_p})
    else()
      add_paged_twin(sparse_attention_select_M${MM}_T512_W1024${IDX}${_mr}_I4H ${_p})
    endif()
    # the card's 5..8-row forms where its 8-row lists are built (q4m tp beside its drafter, several requests)
    set(_tp8 "")
    if(MM GREATER 4 AND MM LESS 9)
      get_property(_tp8 GLOBAL PROPERTY B70_OCLOC_ARGS_sparse_attention_step_M${MM}_T32_Q${TPQ}KV${TPKV})
    endif()
    if(TPQ GREATER 0 AND B70_TP AND (MM LESS 5 OR MM EQUAL 16 OR _tp8))
      foreach(n sparse_attention_step_M${MM}_T32_Q${TPQ}KV${TPKV})
        add_paged_twin(${n} ${_p})
      endforeach()
      if(KV8)
        add_paged_twin(sparse_attention_step_M${MM}_T32_Q${TPQ}KV${TPKV}_KV8_DP ${_p})
      endif()
    endif()
    # a MoE set's lists over several requests' verifies (16 rows, and 8 for two at 4 rows beside the drafter): the
    # K / V write, the indexer and selection (runs of at most 4 rows) and the attention one launch over every run
    # (RUNS), one card and its tp card
    if(RUNS AND (MM EQUAL 16 OR (MM EQUAL 8 AND _v8)))
      set(_r sparse_attention_step_M${MM}_T32${_a})
      if(KV8)
        list(APPEND _r sparse_attention_step_M${MM}_T32${_a}_KV8_DP)
      endif()
      if(TPQ GREATER 0 AND B70_TP AND (MM EQUAL 16 OR _tp8))
        list(APPEND _r sparse_attention_step_M${MM}_T32_Q${TPQ}KV${TPKV})
        if(KV8)
          list(APPEND _r sparse_attention_step_M${MM}_T32_Q${TPQ}KV${TPKV}_KV8_DP)
        endif()
      endif()
      foreach(n IN LISTS _r)
        add_runs_twin(${n} ${_p} 4)
      endforeach()
      add_runs_twin(sparse_attention_select_M${MM}_T512_W1024${IDX}${_mr}_I4H ${_p} 4 sparse_attention_select_M4_T512_W1024${IDX}${_mr}_I4H)
    endif()
  endforeach()
  # q4m's tp card's 32-row list over five to eight requests: the same three over up to 8 runs
  get_property(_tp32 GLOBAL PROPERTY B70_OCLOC_ARGS_sparse_attention_step_M32_T32_Q${TPQ}KV${TPKV})
  if(RUNS AND _tp32)
    set(_r sparse_attention_step_M32_T32_Q${TPQ}KV${TPKV})
    if(KV8)
      list(APPEND _r sparse_attention_step_M32_T32_Q${TPQ}KV${TPKV}_KV8_DP)
    endif()
    foreach(n IN LISTS _r)
      add_runs_twin(${n} ${_p} 8)
      string(REPLACE "_M32" "_M64" _n64 ${n})   # its 64-row list over nine to sixteen requests: up to 16 runs
      add_runs_twin(${_n64} ${_p} 16 ${n})
    endforeach()
    add_runs_twin(sparse_attention_select_M32_T512_W1024${IDX}${_mr}_I4H ${_p} 8 sparse_attention_select_M4_T512_W1024${IDX}${_mr}_I4H)
    add_runs_twin(sparse_attention_select_M64_T512_W1024${IDX}${_mr}_I4H ${_p} 16 sparse_attention_select_M4_T512_W1024${IDX}${_mr}_I4H)
  endif()
  # q4m's one-card 32-row list over five to eight requests beside the drafter: the same three at one card's heads,
  # each its 16-row list's command line at 32 rows over up to 8 runs (the indexer's twin is the tp card's: one name)
  if(RUNS AND SET STREQUAL "q4m" AND B70_MTP AND B70_VERIFY_M8)
    set(_r sparse_attention_step_M16_T32${_a})
    if(KV8)
      list(APPEND _r sparse_attention_step_M16_T32${_a}_KV8_DP)
    endif()
    foreach(n IN LISTS _r)
      string(REPLACE "_M16" "_M32" _n32 ${n})
      add_runs_twin(${_n32} ${_p} 8 ${n})
    endforeach()
    add_runs_twin(sparse_attention_select_M32_T512_W1024${IDX}${_mr}_I4H ${_p} 8 sparse_attention_select_M4_T512_W1024${IDX}${_mr}_I4H)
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
        list(APPEND _r sparse_attention_step_M${MM}_T32${_a})
        if(KV8)
          list(APPEND _r sparse_attention_step_M${MM}_T32${_a}_KV8_DP)
        endif()
      endif()
      if(TPQ GREATER 0 AND B70_TP)
        list(APPEND _r sparse_attention_step_M${MM}_T32_Q${TPQ}KV${TPKV})
        if(KV8)
          list(APPEND _r sparse_attention_step_M${MM}_T32_Q${TPQ}KV${TPKV}_KV8_DP)
        endif()
      endif()
      foreach(n IN LISTS _r)
        add_runs_twin(${n} ${_p} ${R})
      endforeach()
      if(_r)
        add_runs_twin(sparse_attention_select_M${MM}_T512_W1024${IDX}${_mr}_I4H ${_p} ${R} sparse_attention_select_M4_T512_W1024${IDX}${_mr}_I4H)
      endif()
    endforeach()
  endif()
  foreach(C 2048 4096 8192 16384)   # the set's walk widths
    add_paged_twin(sparse_attention_select_M${C}_T512_W256${IDX}${_mr}_PF_I4H ${_p})
  endforeach()
  set(_pf sparse_attention_prompt_Q${QH}KV${KVH})
  if(TPQ GREATER 0 AND B70_TP)
    list(APPEND _pf sparse_attention_prompt_Q${TPQ}KV${TPKV})
  endif()
  foreach(n IN LISTS _pf)
    add_paged_twin(${n} ${_p})
  endforeach()
  if(KV8)   # the int8 forms of the prompt pass's (kernels::kv8_variant's names)
    foreach(t Q${QH}KV${KVH} Q${TPQ}KV${TPKV})
      if(NOT t STREQUAL "Q0KV0" AND (t STREQUAL "Q${QH}KV${KVH}" OR B70_TP))
        add_paged_twin(sparse_attention_prompt_${t}_KV8 ${_p})
        add_paged_twin(sparse_attention_prompt_${t}_KV8_I8S ${_p})
        add_paged_twin(sparse_attention_prompt_${t}_KV8_I8SQ ${_p})
      endif()
    endforeach()
  endif()
endfunction()

if(B70_Q4EXP)
  if("q4d" IN_LIST B70_Q4_SHAPES)
    add_sparse_attention_shape_set_pool(q4d 24 4 _H16D256 0 0 0 0 0 4352)
  endif()
  if("q4m" IN_LIST B70_Q4_SHAPES)
    add_sparse_attention_shape_set_pool(q4m 16 2 "" 8 1 1 0 1 640)
    add_sparse_attention_shape_set_pool(q4m 16 2 "" 8 1 1 1 1 640)   # the M-RoPE twins' (a start with a vision tower binds them)
  endif()
endif()

# Any number of rows in one binary
foreach(kv 0 1)   # K and V as E4M3 codes, or bf16
  set(_tags fp8 bf16)
  list(GET _tags ${kv} tag)
  add_ocloc_kernel(sparse_attention_tokens_${tag} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/sparse_attention/tokens.cl
                   DEFINES QH=16 HD=256 IH=4 ID=128 TOP=2048 BF16_KV=${kv}
                   DEPENDS ${_any_rows_h} OPTIONS -cl-intel-256-GRF-per-thread)
endforeach()
