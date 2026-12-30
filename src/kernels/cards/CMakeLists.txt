# The binaries of cards/: what two cards exchange: the all-reduce, its mailboxes and the split vocabulary's argmax.
# Included by src/kernels/CMakeLists.txt, whose builders and shared settings it uses.

if(B70_TP)
  set(TP_CL ${CMAKE_CURRENT_SOURCE_DIR}/cards/step.cl)
  # cards_step_M<M>_K<hidden>_G<fold groups>_S<local slices>_F_R<rank> (kernels::cards::tp_cross_variant).
  foreach(R 0 1)
    b70_variant(cards SET tp NAME cards_step_M1_K5120_G20_S4_F_R${R} SOURCE ${TP_CL}
                DEFINES TP_CROSS=1 M=1 K=5120 FOLD_G=20 S_LOC=4 FOLDED=1 RANK=${R})
  endforeach()
  # cards_step_argmax_M<M>_N<rows>_U<real rows>_B<first id> (kernels::cards::tp_argmax_variant): card 0 ids 0..124159 (all real),
  # card 1 ids 124160..248319 of which 248077 - 124160 = 123917 real (head/argmax.cl's VOCAB_USED mask, per half).
  set(TP_ARGMAX_DEFINES ${CTRL_DEFINES} CTRL_OUTV=20 TP_ARGMAX=1 M=1 VOCAB=124160)
  b70_variant(cards SET tp NAME cards_step_argmax_M1_N124160_U124160_B0 SOURCE ${TP_CL}
              DEFINES ${TP_ARGMAX_DEFINES} VOCAB_USED=124160 ID_BASE=0)
  b70_variant(cards SET tp NAME cards_step_argmax_M1_N124160_U123917_B124160 SOURCE ${TP_CL}
              DEFINES ${TP_ARGMAX_DEFINES} VOCAB_USED=123917 ID_BASE=124160)
endif()

if(B70_TP AND B70_MTP)
  foreach(MM 2 3 4)
    foreach(R 0 1)
      b70_variant(cards SET tp NAME cards_step_M${MM}_K5120_G20_S4_F_R${R} SOURCE ${TP_CL}
                  DEFINES TP_CROSS=1 M=${MM} K=5120 FOLD_G=20 S_LOC=4 FOLDED=1 RANK=${R})
    endforeach()
    set(_tp_am ${CTRL_DEFINES} CTRL_OUTV=20 TP_ARGMAX=1 M=${MM} VOCAB=124160)
    b70_variant(cards SET tp NAME cards_step_argmax_M${MM}_N124160_U124160_B0 SOURCE ${TP_CL}
                DEFINES ${_tp_am} VOCAB_USED=124160 ID_BASE=0)
    b70_variant(cards SET tp NAME cards_step_argmax_M${MM}_N124160_U123917_B124160 SOURCE ${TP_CL}
                DEFINES ${_tp_am} VOCAB_USED=123917 ID_BASE=124160)
  endforeach()
endif()

if(B70_TP AND B70_MTP AND B70_VERIFY_M8)
  foreach(MM 5 6 7 8)
    foreach(R 0 1)
      b70_variant(cards SET tp NAME cards_step_M${MM}_K5120_G20_S4_F_R${R} SOURCE ${TP_CL}
                  DEFINES TP_CROSS=1 M=${MM} K=5120 FOLD_G=20 S_LOC=4 FOLDED=1 RANK=${R})
    endforeach()
    set(_tp_am ${CTRL_DEFINES} CTRL_OUTV=20 TP_ARGMAX=1 M=${MM} VOCAB=124160)
    b70_variant(cards SET tp NAME cards_step_argmax_M${MM}_N124160_U124160_B0 SOURCE ${TP_CL}
                DEFINES ${_tp_am} VOCAB_USED=124160 ID_BASE=0)
    b70_variant(cards SET tp NAME cards_step_argmax_M${MM}_N124160_U123917_B124160 SOURCE ${TP_CL}
                DEFINES ${_tp_am} VOCAB_USED=123917 ID_BASE=124160)
  endforeach()
  # tp_kernels_test stress: the crossing with its trailers packed 16 to a line (TP_TRAILER_STRIDE 1), a layout that can
  # lose stamps, against the production binaries. Test-only names (_T1); nothing binds them.
  foreach(MM 1 2 3 4 5 6 7 8)
    foreach(R 0 1)
      b70_variant(cards SET tp NAME cards_step_M${MM}_K5120_G20_S4_F_T1_R${R} SOURCE ${TP_CL}
                  DEFINES TP_CROSS=1 M=${MM} K=5120 FOLD_G=20 S_LOC=4 FOLDED=1 RANK=${R} TP_TRAILER_STRIDE=1)
    endforeach()
  endforeach()
endif()
foreach(S 1 4)
  foreach(R 0 1)
    b70_variant(cards SET dflash ROLE cards_step_sum ${S} ${R} NAME cards_step_M8_K5120_G20_S${S}_F_R${R}_sum BUILD_IF DFLASH_TP_BUILT SOURCE ${TP_CL}
                     DEFINES TP_CROSS=1 M=8 K=5120 FOLD_G=20 S_LOC=${S} FOLDED=1 RANK=${R} TP_SUM=${S})
  endforeach()
endforeach()
foreach(R 0 1)
  b70_variant(cards SET dflash ROLE cards_step_sum 4 ${R} 32 NAME cards_step_M32_K5120_G20_S4_F_R${R}_sum_MR32 BUILD_IF DFLASH_TP_BUILT
                   SOURCE ${TP_CL} DEFINES TP_CROSS=1 M=32 K=5120 FOLD_G=20 S_LOC=4 FOLDED=1 RANK=${R} TP_SUM=4
                                           TP_MROWS=32 TP_CHUNK_FLAG=1)
endforeach()
foreach(R 0 1)
  b70_variant(cards SET dflash ROLE cards_step_sum 4 ${R} 16 NAME cards_step_M16_K5120_G20_S4_F_R${R}_sum_MR32 BUILD_IF DFLASH_TP_BUILT
                   SOURCE ${TP_CL} DEFINES TP_CROSS=1 M=16 K=5120 FOLD_G=20 S_LOC=4 FOLDED=1 RANK=${R} TP_SUM=4
                                           TP_MROWS=32 TP_CHUNK_FLAG=1)
endforeach()
foreach(_b 0 101024)
  add_ocloc_kernel(cards_step_argmax_N101024_B${_b} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/cards/step.cl
                   DEFINES ${CTRL_DEFINES} CTRL_OUTV=20 TP_ARGMAX=1 VOCAB=101024 VOCAB_USED=101024 ID_BASE=${_b})
  add_ocloc_kernel(cards_step_argmax_N101024_W16_B${_b} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/cards/step.cl
                   DEFINES CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=32 CTRL_OUT=48 CTRL_OUTV=128 TP_ARGMAX=1 VOCAB=101024
                           VOCAB_USED=101024 ID_BASE=${_b})
  list(APPEND _muse_tp_kernels kernel_cards_step_argmax_N101024_B${_b} kernel_cards_step_argmax_N101024_W16_B${_b})
endforeach()

set_property(GLOBAL APPEND PROPERTY B70_MUSE_TP_KERNELS ${_muse_tp_kernels})

if(B70_Q4EXP AND B70_TP)
  foreach(R 0 1)
    # what the list binds: out_proj / o_proj's linear_rows with the send (the 8- and 16-row lists' form, the linear_rows block)
    # and cards_step_sum over its one slice, card 0's first, on the 16-row landing
    add_ocloc_kernel(cards_step_M1_K2560_G20_S1_X_R${R}_sum_W32 SOURCE ${TP_CL}
                     DEFINES TP_CROSS=1 M=1 K=2560 FOLD_G=20 S_LOC=1 FOLDED=0 RANK=${R} TP_SUM=1 TP_WIRE_COLS=32
                             TP_MROWS=16)
  endforeach()
endif()

if(B70_Q4EXP AND B70_TP AND B70_MTP)
  foreach(MM 1 2 3 4)
    if(MM GREATER 1)
      foreach(R 0 1)
        add_ocloc_kernel(cards_step_M${MM}_K2560_G20_S1_X_R${R}_sum_W32 SOURCE ${TP_CL}   # the list's (as at M = 1)
                         DEFINES TP_CROSS=1 M=${MM} K=2560 FOLD_G=20 S_LOC=1 FOLDED=0 RANK=${R} TP_SUM=1
                                 TP_WIRE_COLS=32 TP_MROWS=16)
      endforeach()
    endif()
  endforeach()
endif()

if(B70_Q4EXP AND B70_TP)
  # the partial sums crossing as int8 rows (mqb/fiber/ubers_meer_fiber.h): the two cards' halves added, folded by _Y
  add_ocloc_kernel(cards_prompt_int8_rows_K2560 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/cards/prompt_int8_rows.cl DEFINES K=2560)
endif()

if(B70_Q4EXP AND B70_TP AND B70_MTP AND B70_VERIFY_M8)
  foreach(R 0 1)
    add_ocloc_kernel(cards_step_M16_K2560_G20_S1_X_R${R}_sum_W32 SOURCE ${TP_CL}
                     DEFINES TP_CROSS=1 M=16 K=2560 FOLD_G=20 S_LOC=1 FOLDED=0 RANK=${R} TP_SUM=1 TP_WIRE_COLS=32
                             TP_MROWS=16)
    add_ocloc_kernel(cards_step_M16_K2560_G20_S1_X_R${R}_sum_W32_HCT SOURCE ${TP_CL}
                     DEFINES TP_CROSS=1 M=16 K=2560 FOLD_G=20 S_LOC=1 FOLDED=0 RANK=${R} TP_SUM=1 TP_WIRE_COLS=32
                             TP_MROWS=16 ${CTRL_DEFINES} HC_TAIL=1)
    add_ocloc_kernel(cards_step_M16_K5120_G40_S1_X_R${R}_sum SOURCE ${TP_CL}
                     DEFINES TP_CROSS=1 M=16 K=5120 FOLD_G=40 S_LOC=1 FOLDED=0 RANK=${R} TP_SUM=1 TP_MROWS=16)
  endforeach()
  set(_tp_am CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=32 CTRL_OUT=48 CTRL_DEBUG=18 CTRL_OUTV=128 TP_ARGMAX=1 M=16 VOCAB=124160)
  add_ocloc_kernel(cards_step_argmax_M16_N124160_U124160_B0 SOURCE ${TP_CL} DEFINES ${_tp_am} VOCAB_USED=124160 ID_BASE=0)
  add_ocloc_kernel(cards_step_argmax_M16_N124160_U123917_B124160 SOURCE ${TP_CL}
                   DEFINES ${_tp_am} VOCAB_USED=123917 ID_BASE=124160)
endif()

if(B70_Q4EXP AND B70_TP AND B70_MTP AND B70_VERIFY_M8)
  foreach(R 0 1)
    add_ocloc_kernel(cards_step_M32_K2560_G20_S1_X_R${R}_sum_W32 SOURCE ${TP_CL}
                     DEFINES TP_CROSS=1 M=32 K=2560 FOLD_G=20 S_LOC=1 FOLDED=0 RANK=${R} TP_SUM=1 TP_WIRE_COLS=32
                             TP_MROWS=32)
  endforeach()
endif()

if(B70_Q4EXP AND B70_TP AND B70_MTP AND B70_VERIFY_M8)
  foreach(R 0 1)
    add_ocloc_kernel(cards_step_M64_K2560_G20_S1_X_R${R}_sum_W32 SOURCE ${TP_CL}
                     DEFINES TP_CROSS=1 M=64 K=2560 FOLD_G=20 S_LOC=1 FOLDED=0 RANK=${R} TP_SUM=1 TP_WIRE_COLS=32
                             TP_MROWS=64)
  endforeach()
endif()

if(B70_Q4EXP AND B70_TP AND B70_MTP AND B70_VERIFY_M8)
  set(_q4te "")
  macro(_q4te_add NAME)
    add_ocloc_kernel(${NAME} ${ARGN})
    list(APPEND _q4te kernel_${NAME})
  endmacro()
  foreach(MM 5 6 7 8)
    foreach(R 0 1)
      _q4te_add(cards_step_M${MM}_K2560_G20_S1_X_R${R}_sum_W32 SOURCE ${TP_CL}
                DEFINES TP_CROSS=1 M=${MM} K=2560 FOLD_G=20 S_LOC=1 FOLDED=0 RANK=${R} TP_SUM=1 TP_WIRE_COLS=32
                        TP_MROWS=16)
      _q4te_add(cards_step_M${MM}_K2560_G20_S1_X_R${R}_sum_W32_HCT SOURCE ${TP_CL}
                DEFINES TP_CROSS=1 M=${MM} K=2560 FOLD_G=20 S_LOC=1 FOLDED=0 RANK=${R} TP_SUM=1 TP_WIRE_COLS=32
                        TP_MROWS=16 ${CTRL_DEFINES} HC_TAIL=1)
      _q4te_add(cards_step_M${MM}_K5120_G40_S1_X_R${R}_sum SOURCE ${TP_CL}
                DEFINES TP_CROSS=1 M=${MM} K=5120 FOLD_G=40 S_LOC=1 FOLDED=0 RANK=${R} TP_SUM=1 TP_MROWS=16)
      list(APPEND _q4te kernel_cards_step_argmax_M${MM}_N124160_U124160_B0 kernel_cards_step_argmax_M${MM}_N124160_U123917_B124160)
    endforeach()
  endforeach()
  set_property(GLOBAL APPEND PROPERTY B70_Q4EXP_TP_EIGHT_KERNELS ${_q4te})
endif()

if(B70_TP AND B70_MTP AND B70_VERIFY_M8 AND B70_KV8)
  foreach(MM 16 32)
    foreach(R 0 1)
      # their folded rows in bf16 on the wire (cards/step.cl TP_WIRE_BF16, half the bytes), a flag a chunk (TP_CHUNK_FLAG)
      b70_variant(cards SET tp NAME cards_step_M${MM}_K5120_G20_S4_F_R${R}_MR32_BF16 SOURCE ${TP_CL}
                  DEFINES TP_CROSS=1 M=${MM} K=5120 FOLD_G=20 S_LOC=4 FOLDED=1 RANK=${R} TP_MROWS=32 TP_WIRE_BF16=1
                          TP_CHUNK_FLAG=1)
    endforeach()
  endforeach()
  set(_tp_am16 CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=32 CTRL_OUT=48 CTRL_DEBUG=18 CTRL_OUTV=128 TP_ARGMAX=1 M=16
               VOCAB=124160)
  set(_tp_am32 CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=64 CTRL_OUT=128 CTRL_DEBUG=18 CTRL_OUTV=160 TP_ARGMAX=1 M=32
               VOCAB=124160)
  foreach(MM 16 32)
    foreach(half "124160 0" "123917 124160")
      separate_arguments(half)
      list(GET half 0 _u)
      list(GET half 1 _b)
      set(_am cards_step_argmax_M${MM}_N124160_U${_u}_B${_b})
      if(TARGET kernel_${_am})
        b70_variant(cards SET tp NAME ${_am})
      else()
        b70_variant(cards SET tp NAME ${_am} SOURCE ${TP_CL} DEFINES ${_tp_am${MM}} VOCAB_USED=${_u} ID_BASE=${_b})
      endif()
    endforeach()
  endforeach()
endif()

if(B70_TP AND B70_MTP AND B70_VERIFY_M8 AND B70_KV8)
  foreach(MM 1 2 3 4 5 6 7 8)
    foreach(R 0 1)
      b70_variant(cards SET tp NAME cards_step_M${MM}_K5120_G20_S4_F_R${R}_BF16 SOURCE ${TP_CL}
                  DEFINES TP_CROSS=1 M=${MM} K=5120 FOLD_G=20 S_LOC=4 FOLDED=1 RANK=${R} TP_WIRE_BF16=1)
    endforeach()
  endforeach()
endif()

function(add_cards_shape_set_tp HIDDEN LOW QH KVH GK GV E K INTER PLEH SILU MR)
  q4_shape_set_tp_widths()

  # --- the decode (M 1) and verify (M 1..4) lists ---------------------------------------------------------------------
  # the linears and the head's half on linear_rows at every M, as the 8- and 16-row lists (GEMM_SM_Q4SETS_TP16's rows and
  # GEMM_SM_Q4_TP_HEAD's: the linear_rows block builds them), o_proj / out_proj with the send into the one-slice landing
  foreach(MM IN LISTS ROWS)
    q4_tp_bind(cards_step_argmax_M${MM}_N124160_U124160_B0)   # Qwen3.8's vocabulary halves
    q4_tp_bind(cards_step_argmax_M${MM}_N124160_U123917_B124160)
    foreach(R 0 1)
      q4_tp_kernel(cards_step_M${MM}_K${HIDDEN}_G${_fold}_S1_X_R${R}_sum_W32 SOURCE ${TP_CL}
                   DEFINES TP_CROSS=1 M=${MM} K=${HIDDEN} FOLD_G=${_fold} S_LOC=1 FOLDED=0 RANK=${R} TP_SUM=1
                           TP_WIRE_COLS=32 TP_MROWS=16)
    endforeach()
  endforeach()

  # --- the 16-row list a card (Flash-Next's tp 16-row block at the set's card) and the drafter's 8-row lists (M 5..8,
  # Flash-Next's tp 8-row block at the set's card): GDN, attention, the MoE's union read with its schedule at the half
  # width and the card's own combine, the [M][2 x hidden] crossing (fold groups 2 hidden / 128), cards_step_sum over the
  # send-folded linear_rows's one slice, the head's half - the crossings over the 16-row list's landings (TP_MROWS 16: a
  # list of fewer rows advances the counters of the rows it skips); the linear_rows rows are GEMM_SM_Q4SETS_TP16's
  # (kernels::linear::kSmallMTuning's kSmWide16 rows). The 16-row list's QSA attention reads its ids from wide_cur (CTRL_CUR 32).
  if(B70_MTP AND B70_VERIFY_M8)
    math(EXPR _fold2 "2 * ${HIDDEN} / 128")   # kernels::experts::tp_wide_moe_fold_g
    math(EXPR _h2 "2 * ${HIDDEN}")
    foreach(MM 5 6 7 8 16)
      q4_tp_bind(cards_step_argmax_M${MM}_N124160_U124160_B0)
      q4_tp_bind(cards_step_argmax_M${MM}_N124160_U123917_B124160)
      foreach(R 0 1)
        q4_tp_kernel(cards_step_M${MM}_K${HIDDEN}_G${_fold}_S1_X_R${R}_sum_W32 SOURCE ${TP_CL}
                     DEFINES TP_CROSS=1 M=${MM} K=${HIDDEN} FOLD_G=${_fold} S_LOC=1 FOLDED=0 RANK=${R} TP_SUM=1
                             TP_WIRE_COLS=32 TP_MROWS=16)
        q4_tp_kernel(cards_step_M${MM}_K${HIDDEN}_G${_fold}_S1_X_R${R}_sum_W32_HCT SOURCE ${TP_CL}
                     DEFINES TP_CROSS=1 M=${MM} K=${HIDDEN} FOLD_G=${_fold} S_LOC=1 FOLDED=0 RANK=${R} TP_SUM=1
                             TP_WIRE_COLS=32 TP_MROWS=16 ${CTRL_DEFINES} HC_TAIL=1)
        q4_tp_kernel(cards_step_M${MM}_K${_h2}_G${_fold2}_S1_X_R${R}_sum SOURCE ${TP_CL}
                     DEFINES TP_CROSS=1 M=${MM} K=${_h2} FOLD_G=${_fold2} S_LOC=1 FOLDED=0 RANK=${R} TP_SUM=1 TP_MROWS=16)
      endforeach()
    endforeach()
    # q4m's 32-row list over five to eight requests (kernels::tp_wide_variants / tp_rows_variants at kTpRows):
    # every request's 4 rows at slot x 4, the per-request launches over up to 8 runs (RUNS 8, src/kernels/runs_table.h),
    # the linears linear_rows_wide's row chunk (kSmWide16W64; its send on the 32-row landing, TP_MROWS 32), the rows form's
    # MoE above, no HC tails; the replicated rows' one-card forms at 32 rows (the embedding from Control::deep_cur)
    if(Q4_SET STREQUAL "q4m")
      set(_dc CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=64 CTRL_OUT=128 CTRL_DEBUG=18)
      foreach(half "124160 0" "123917 124160")
        separate_arguments(half)
        list(GET half 0 _u)
        list(GET half 1 _b)
        q4_tp_kernel(cards_step_argmax_M32_N124160_U${_u}_B${_b} SOURCE ${TP_CL}
                     DEFINES ${_dc} CTRL_OUTV=160 TP_ARGMAX=1 M=32 VOCAB=124160 VOCAB_USED=${_u} ID_BASE=${_b})
      endforeach()
      foreach(R 0 1)
        q4_tp_kernel(cards_step_M32_K${HIDDEN}_G${_fold}_S1_X_R${R}_sum_W32 SOURCE ${TP_CL}
                     DEFINES TP_CROSS=1 M=32 K=${HIDDEN} FOLD_G=${_fold} S_LOC=1 FOLDED=0 RANK=${R} TP_SUM=1
                             TP_WIRE_COLS=32 TP_MROWS=32)
      endforeach()
      # only stage 1 is bound at 64 rows (each run's stage 2 is the 8-row build's, into its own Control), so
      # CTRL_OUTV past deep_out is never written
      foreach(half "124160 0" "123917 124160")
        separate_arguments(half)
        list(GET half 0 _u)
        list(GET half 1 _b)
        q4_tp_kernel(cards_step_argmax_M64_N124160_U${_u}_B${_b} SOURCE ${TP_CL}
                     DEFINES ${_dc} CTRL_OUTV=192 TP_ARGMAX=1 M=64 VOCAB=124160 VOCAB_USED=${_u} ID_BASE=${_b})
      endforeach()
      foreach(R 0 1)
        q4_tp_kernel(cards_step_M64_K${HIDDEN}_G${_fold}_S1_X_R${R}_sum_W32 SOURCE ${TP_CL}
                     DEFINES TP_CROSS=1 M=64 K=${HIDDEN} FOLD_G=${_fold} S_LOC=1 FOLDED=0 RANK=${R} TP_SUM=1
                             TP_WIRE_COLS=32 TP_MROWS=64)
      endforeach()
    endif()
  endif()
  # the partial sums crossing as int8 rows (mqb/fiber/ubers_meer_fiber.h): the two cards' halves added, folded by _Y
  if(E GREATER 0)
    q4_tp_kernel(cards_prompt_int8_rows_K${HIDDEN} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/cards/prompt_int8_rows.cl DEFINES K=${HIDDEN})
  endif()
endfunction()

if(B70_Q4EXP)
  if("q4m" IN_LIST B70_Q4_SHAPES)
    set(Q4_SET q4m)
    if(B70_TP)
      add_cards_shape_set_tp(2048 256 16 2 16 32 256 8 512 16 0 1)
    endif()
  endif()
endif()

if(B70_TP)
  b70_variant(cards SET tp NAME cards_prompt_fold_K5120_G20 SOURCE ${B70_KERNEL_SRC_DIR}/cards/prompt_fold.cl DEFINES K=5120 FOLD_G=20)
  # the halves as int8 rows (mqb/fiber/ubers_meer_fiber.h): packed from bf16, added in fp32 for residual_prompt_fold
  b70_variant(cards SET tp NAME cards_prompt_int8_rows_K5120_OF32 SOURCE ${B70_KERNEL_SRC_DIR}/cards/prompt_int8_rows.cl DEFINES K=5120 OUT_F32=1)
endif()

foreach(M RANGE 1 8)
  # The all-reduce's crossing at 9 chunks a row (kernels::cards::kTpMailFoldG, a role number). The verify rows' bf16
  # wire (cards/step.cl TP_WIRE_BF16): half the crossing's bytes, the landing's layout unchanged, the sums' order kept but not
  # bitwise the fp32 wire. One row keeps the fp32 wire.
  set(wire "")
  set(wire_def "")
  if(M GREATER 1)
    set(wire _BF16)
    set(wire_def TP_WIRE_BF16=1)
  endif()
  foreach(R 0 1)
    b70_variant(cards SET inkling ROLE mail_cross ${M} ${R} 9 NAME cards_step_M${M}_K2304_G9_S1_X_R${R}_sum${wire}
                SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/cards/step.cl
                DEFINES TP_CROSS=1 M=${M} K=2304 FOLD_G=9 S_LOC=1 FOLDED=0 RANK=${R} TP_SUM=1 TP_MAIL=1 ${wire_def})
  endforeach()
endforeach()

foreach(M RANGE 9 16)
  foreach(R 0 1)
    b70_variant(cards SET inkling ROLE mail_cross ${M} ${R} 9 NAME cards_step_M${M}_K2304_G9_S1_X_R${R}_sum_BF16_W16
                SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/cards/step.cl
                DEFINES TP_CROSS=1 M=${M} K=2304 FOLD_G=9 S_LOC=1 FOLDED=0 RANK=${R} TP_SUM=1 TP_WIRE_BF16=1 TP_MROWS=16
                        TP_MAIL=1)
  endforeach()
endforeach()

foreach(M RANGE 2 16)
  set(wide "")
  set(wide_def "")
  if(M GREATER 8)
    set(wide _W16)
    set(wide_def TP_MROWS=16)
  endif()
  foreach(R 0 1)
    b70_variant(cards SET inkling ROLE tp_cross_f32 ${M} ${R} 9 NAME cards_step_M${M}_K2304_G9_S1_X_R${R}_sum${wide}
                SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/cards/step.cl
                DEFINES TP_CROSS=1 M=${M} K=2304 FOLD_G=9 S_LOC=1 FOLDED=0 RANK=${R} TP_SUM=1 TP_MAIL=1 ${wide_def})
  endforeach()
endforeach()
# the partial sums as int8 rows (mqb/fiber/ubers_meer_fiber.h): fp32 rows packed, the halves added in fp32
b70_variant(cards SET inkling_prompt ROLE tp_prefill_sums_i8 NAME cards_prompt_int8_rows_K2304_IF32_OF32
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/cards/prompt_int8_rows.cl DEFINES K=2304 IN_F32=1 OUT_F32=1)
# ... Muse Glimmer 1.5's: bf16 rows packed, the halves added to bf16 rows
add_ocloc_kernel(cards_prompt_int8_rows_K6656 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/cards/prompt_int8_rows.cl DEFINES K=6656)
set_property(GLOBAL APPEND PROPERTY B70_MUSE_TP_KERNELS kernel_cards_prompt_int8_rows_K6656)

if(DFLASH_BUILT)
  foreach(R 0 1)
    b70_variant(cards SET dflash ROLE merge_cross 2304 ${R} NAME cards_step_M1_K2304_G9_S1_X_R${R}_sum)
  endforeach()
endif()
