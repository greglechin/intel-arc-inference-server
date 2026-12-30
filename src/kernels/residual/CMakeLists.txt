# The binaries of residual/: norms, folds and gates between the layers' products.
# Included by src/kernels/CMakeLists.txt, whose builders and shared settings it uses.

# The between-GEMV kernels: three entry points in one file (residual/step.cl), so each
# binary carries all three and the runtime loads the one it asked for. Only
# residual_step_fold_norm has a shape to vary; the other two bake the model's dimensions.
#
# `-cl-fp32-correctly-rounded-divide-sqrt` is the project-wide default in cmake/ocloc.cmake -- prep's references are
# compared bit-exactly, and OpenCL's default 2.5 ulp on `/` and `sqrt` breaks
# that (docs/12-kernels.md, "Rounding discipline").
set(PREP_CL ${CMAKE_CURRENT_SOURCE_DIR}/residual/step.cl)
function(add_prep_res_norm M K SP)
  add_ocloc_kernel(residual_step_fold_norm_M${M}_K${K}_SP${SP} SOURCE ${PREP_CL}
                   DEFINES M=${M} K=${K} S_PREV=${SP})
endfunction()
add_prep_res_norm(1 5120 0)    # first norm of a layer: no mixer partials to fold in
add_prep_res_norm(1 5120 4)    # after out_proj / o_proj / down (S = 4)

# The two-stage split of residual_step_fold_norm. The runtime binds
# THIS pair at all 129 sites; the single-WG `residual_step_fold_norm` above stays compiled
# and stays run by prep_test, which grades the pair against it (`resid`
# bit-identical, `x` to the ulp bar for the reordered Sigma). That is the same
# arrangement the bf16 GEMV retiling left behind for `linear_step_bf16`'s two tilings.
#
# G is in the NAME on both sides: stage A's FOLD_G is how many fp32 partial
# sums-of-squares it writes and stage B's NORM_G is how many it folds, so a host
# that pairs mismatched grids names a binary that does not exist and throws at
# capture instead of reducing the wrong number of slices. `W` is stage B's own
# work-group count, and W=1 is the plan's literal single-work-group finish, kept
# compiled as the measurement control for W=20.
function(add_prep_res_fold M K SP G)
  add_ocloc_kernel(residual_step_fold_M${M}_K${K}_SP${SP}_G${G} SOURCE ${PREP_CL}
                   DEFINES M=${M} K=${K} S_PREV=${SP} FOLD_G=${G})
endfunction()
function(add_prep_norm_finish M K G W)
  add_ocloc_kernel(residual_step_norm_M${M}_K${K}_G${G}_W${W} SOURCE ${PREP_CL}
                   DEFINES M=${M} K=${K} NORM_G=${G} NORM_WGS=${W})
endfunction()
# G = 20 at K = 5120 is one element per lane in a 256-lane work-group, which is
# 320 subgroups against the single-WG kernel's 16.
add_prep_res_fold(1 5120 0 20)
add_prep_res_fold(1 5120 4 20)     # production mixer/down split
add_prep_res_fold(1 5120 16 20)
# Test-only: prefill path folds ONE slice, and
# tests/kernels/prefill/pf_prep_test.cc grades `residual_prompt_fold` bit-identical to a decode
# binary at M = 1. That control has to exist at S_PREV = 1, which no decode site
# binds; record.cc names none.
add_prep_res_fold(1 5120 1 20)
add_prep_res_fold(2 5120 16 20)    # the M loop must compile at M=2
add_prep_norm_finish(1 5120 20 20)
add_prep_norm_finish(1 5120 20 1)  # the single-work-group finish
add_prep_norm_finish(2 5120 20 20)
add_ocloc_kernel(residual_step_silu_mul_M1 SOURCE ${PREP_CL} DEFINES M=1)
add_ocloc_kernel(residual_step_gated_head_M1 SOURCE ${PREP_CL} DEFINES M=1)

if(B70_MTP)
  foreach(MM 2 3 4)
    add_prep_res_fold(${MM} 5120 0 20)
    add_prep_res_fold(${MM} 5120 4 20)
    add_ocloc_kernel(residual_step_silu_mul_M${MM} SOURCE ${PREP_CL} DEFINES M=${MM})
    add_ocloc_kernel(residual_step_gated_head_M${MM} SOURCE ${PREP_CL} DEFINES M=${MM})
    if(NOT MM EQUAL 2)   # the M = 2 ones already exist above
      add_prep_norm_finish(${MM} 5120 20 20)
    endif()
  endforeach()
endif()

# what the MTP lists bind beyond the M = 2..4 decode list above.
#   delta_step_slots_M<M>   delta_step with SPEC_SLOTS: the state after row m into slot
#                         (live + m) % 4 (delta/step.cl), M = 1..4. SPEC_SLOT_STRIDE is one
#                         slot of MtpBuffers::gdn_spec in floats, 48 x 48 x 128 x 128.
#   the head (draft at M = 1, the verify list's KV fill at M = 1..4): fc and q||k||v at
#   every M; the two pre-fc norms into one [M][10240] row (X_STRIDE); the fold that starts
#   the head's residual at fc's output (ZERO_RESID); attention_step_prep over an S = 1 bf16 qkv;
#   and, at M = 1 only, the draft's o / gate||up (SILU_S = 1) / down.
if(B70_MTP)
  foreach(MM 1 2 3 4)
    # the head's two pre-fc norms, one fold and one finish over both sources
    add_ocloc_kernel(residual_step_fold_M${MM}_K5120_SP0_G20_P2 SOURCE ${PREP_CL}
                     DEFINES M=${MM} K=5120 S_PREV=0 FOLD_G=20 PRE_FC_PAIR=1)
    add_ocloc_kernel(residual_step_norm_M${MM}_K5120_G20_W20_X10240_P2 SOURCE ${PREP_CL}
                     DEFINES M=${MM} K=5120 NORM_G=20 NORM_WGS=20 X_STRIDE=10240 PRE_FC_PAIR=1)
    add_ocloc_kernel(residual_step_fold_M${MM}_K5120_SP1_G20_Z SOURCE ${PREP_CL}
                     DEFINES M=${MM} K=5120 S_PREV=1 FOLD_G=20 ZERO_RESID=1)
  endforeach()
  add_ocloc_kernel(residual_step_silu_mul_M1_S1 SOURCE ${PREP_CL} DEFINES M=1 SILU_S=1)
endif()

if(B70_VERIFY_M8 AND B70_MTP)
  # M = 16: wide list (its own ids, argmax and attention in its block below) shares the rest.
  foreach(MM 5 6 7 8 16)
    add_prep_res_fold(${MM} 5120 0 20)
    add_prep_res_fold(${MM} 5120 4 20)
    add_prep_norm_finish(${MM} 5120 20 20)
    add_ocloc_kernel(residual_step_silu_mul_M${MM} SOURCE ${PREP_CL} DEFINES M=${MM})
    add_ocloc_kernel(residual_step_gated_head_M${MM} SOURCE ${PREP_CL} DEFINES M=${MM})
    # the head's two pre-fc norms, one fold and one finish over both sources
    add_ocloc_kernel(residual_step_fold_M${MM}_K5120_SP0_G20_P2 SOURCE ${PREP_CL}
                     DEFINES M=${MM} K=5120 S_PREV=0 FOLD_G=20 PRE_FC_PAIR=1)
    add_ocloc_kernel(residual_step_norm_M${MM}_K5120_G20_W20_X10240_P2 SOURCE ${PREP_CL}
                     DEFINES M=${MM} K=5120 NORM_G=20 NORM_WGS=20 X_STRIDE=10240 PRE_FC_PAIR=1)
    add_ocloc_kernel(residual_step_fold_M${MM}_K5120_SP1_G20_Z SOURCE ${PREP_CL}
                     DEFINES M=${MM} K=5120 S_PREV=1 FOLD_G=20 ZERO_RESID=1)
  endforeach()
endif()

if(B70_TP)
  b70_variant(residual SET tp NAME residual_step_silu_mul_M1_I8704 SOURCE ${PREP_CL} DEFINES M=1 INTERMEDIATE=8704)
  set(TP_GDN_HEADS GDN_K_HEADS=8 GDN_V_HEADS=24)
  b70_variant(residual SET tp NAME residual_step_gated_head_M1_GK8V24 SOURCE ${PREP_CL} DEFINES M=1 ${TP_GDN_HEADS})
endif()
if(B70_MTP AND B70_VERIFY_M8)
  foreach(MM ${DEEP_W})
    add_prep_res_fold(${MM} 5120 0 20)
    add_prep_res_fold(${MM} 5120 4 20)
    add_prep_norm_finish(${MM} 5120 20 20)
    add_ocloc_kernel(residual_step_gated_head_M${MM} SOURCE ${PREP_CL} DEFINES M=${MM})
    # the MTP head's KV fill of W rows (its fc and q||k||v: the 16-row builds, in 16-row launches)
    # the head's two pre-fc norms, one fold and one finish over both sources
    add_ocloc_kernel(residual_step_fold_M${MM}_K5120_SP0_G20_P2 SOURCE ${PREP_CL}
                     DEFINES M=${MM} K=5120 S_PREV=0 FOLD_G=20 PRE_FC_PAIR=1)
    add_ocloc_kernel(residual_step_norm_M${MM}_K5120_G20_W20_X10240_P2 SOURCE ${PREP_CL}
                     DEFINES M=${MM} K=5120 NORM_G=20 NORM_WGS=20 X_STRIDE=10240 PRE_FC_PAIR=1)
    add_ocloc_kernel(residual_step_fold_M${MM}_K5120_SP1_G20_Z SOURCE ${PREP_CL}
                     DEFINES M=${MM} K=5120 S_PREV=1 FOLD_G=20 ZERO_RESID=1)
  endforeach()
endif()

if(B70_TP AND B70_MTP)
  foreach(MM 2 3 4)
    b70_variant(residual SET tp NAME residual_step_gated_head_M${MM}_GK8V24 SOURCE ${PREP_CL} DEFINES M=${MM} ${TP_GDN_HEADS})
    b70_variant(residual SET tp NAME residual_step_silu_mul_M${MM}_I8704 SOURCE ${PREP_CL} DEFINES M=${MM} INTERMEDIATE=8704)
  endforeach()
endif()

if(B70_TP AND B70_MTP AND B70_VERIFY_M8)
  foreach(MM 5 6 7 8)
    b70_variant(residual SET tp NAME residual_step_gated_head_M${MM}_GK8V24 SOURCE ${PREP_CL} DEFINES M=${MM} ${TP_GDN_HEADS})
    b70_variant(residual SET tp NAME residual_step_silu_mul_M${MM}_I8704 SOURCE ${PREP_CL} DEFINES M=${MM} INTERMEDIATE=8704)
  endforeach()
endif()

# Muse Glimmer 1.5's kernels between the GEMVs (residual/step_fp32.cl), a sliding layer's build (RoPE, the 8192-row ring)
# and a global one's (NoPE, the 4-bit K/V round trip, the cache by position); and its decode attention
# (attention/step_fp32.cl) at 32 / 2 heads - the 2048-key window including the query in 34 blocks of 64 over the 8192-row
# ring, the global layers over every key.
set(MUSE_PREP_DEFINES ${CTRL_DEFINES} M=1 HIDDEN=6656 INTER=19968 Q_HEADS=32 KV_HEADS=2 VOCAB=202048
    RMS_EPS=1e-5f POST_EPS=1e-8f QK_SCALE=3.87f)
add_ocloc_kernel(residual_step_fp32_M1_W2048_R8192 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/step_fp32.cl
                 DEFINES ${MUSE_PREP_DEFINES} WINDOW=2048 RING=8192)
add_ocloc_kernel(residual_step_fp32_M1_W0 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/step_fp32.cl
                 DEFINES ${MUSE_PREP_DEFINES} WINDOW=0 RING=0)
# The prompt pass, a chunk of up to 4096 rows (PF_C): residual/step_fp32.cl at M 4096 (each linear's output one fp32 slice, the
# linear_prompt_bf16_T0 GEMM's; residual_step_fp32_dequant makes its bf16 weights), and attention/prompt_fp32.cl's flash attention at 32 / 2 heads -
# the 2048-key window over the 8192-row ring (a chunk's 4096 rows and the window before them fit it), the global
# layers over the cache.
add_ocloc_kernel(residual_step_fp32_M4096_W2048_R8192 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/step_fp32.cl
                 DEFINES ${CTRL_DEFINES} M=4096 PART_BF16=1 HIDDEN=6656 INTER=19968 Q_HEADS=32 KV_HEADS=2 VOCAB=202048
                         RMS_EPS=1e-5f POST_EPS=1e-8f QK_SCALE=3.87f WINDOW=2048 RING=8192)
add_ocloc_kernel(residual_step_fp32_M4096_W0 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/step_fp32.cl
                 DEFINES ${CTRL_DEFINES} M=4096 PART_BF16=1 HIDDEN=6656 INTER=19968 Q_HEADS=32 KV_HEADS=2 VOCAB=202048
                         RMS_EPS=1e-5f POST_EPS=1e-8f QK_SCALE=3.87f WINDOW=0 RING=0)
add_ocloc_kernel(residual_step_fp32_M4096_I8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/step_fp32.cl
                 DEFINES ${CTRL_DEFINES} M=4096 PART_BF16=1 OUT_I8=1 HIDDEN=6656 INTER=19968 Q_HEADS=32 KV_HEADS=2
                         VOCAB=202048 RMS_EPS=1e-5f POST_EPS=1e-8f QK_SCALE=3.87f WINDOW=2048 RING=8192)

foreach(_m 2 4 8 16)
  add_ocloc_kernel(residual_step_fp32_M${_m}_W2048_R8192 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/step_fp32.cl
                   DEFINES ${CTRL_DEFINES} M=${_m} HIDDEN=6656 INTER=19968 Q_HEADS=32 KV_HEADS=2 VOCAB=202048
                           RMS_EPS=1e-5f POST_EPS=1e-8f QK_SCALE=3.87f WINDOW=2048 RING=8192)
  add_ocloc_kernel(residual_step_fp32_M${_m}_W0 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/step_fp32.cl
                   DEFINES ${CTRL_DEFINES} M=${_m} HIDDEN=6656 INTER=19968 Q_HEADS=32 KV_HEADS=2 VOCAB=202048
                           RMS_EPS=1e-5f POST_EPS=1e-8f QK_SCALE=3.87f WINDOW=0 RING=0)
  list(APPEND _muse_verify_kernels kernel_residual_step_fp32_M${_m}_W2048_R8192 kernel_residual_step_fp32_M${_m}_W0)
endforeach()

set_property(GLOBAL APPEND PROPERTY B70_MUSE_VERIFY_KERNELS ${_muse_verify_kernels})

foreach(_m 1 2 4 8 16)
  add_ocloc_kernel(residual_step_fp32_M${_m}_W2048_R8192_TP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/step_fp32.cl
                   DEFINES ${CTRL_DEFINES} M=${_m} HIDDEN=6656 INTER=9984 Q_HEADS=16 KV_HEADS=1 VOCAB=101024
                           RMS_EPS=1e-5f POST_EPS=1e-8f QK_SCALE=3.87f WINDOW=2048 RING=8192 TP_WORLD=2)
  add_ocloc_kernel(residual_step_fp32_M${_m}_W0_TP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/step_fp32.cl
                   DEFINES ${CTRL_DEFINES} M=${_m} HIDDEN=6656 INTER=9984 Q_HEADS=16 KV_HEADS=1 VOCAB=101024
                           RMS_EPS=1e-5f POST_EPS=1e-8f QK_SCALE=3.87f WINDOW=0 RING=0 TP_WORLD=2)
  list(APPEND _muse_tp_kernels kernel_residual_step_fp32_M${_m}_W2048_R8192_TP kernel_residual_step_fp32_M${_m}_W0_TP)
endforeach()
add_ocloc_kernel(residual_step_fp32_M4096_W2048_R8192_TP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/step_fp32.cl
                 DEFINES ${CTRL_DEFINES} M=4096 PART_BF16=1 HIDDEN=6656 INTER=9984 Q_HEADS=16 KV_HEADS=1 VOCAB=101024
                         RMS_EPS=1e-5f POST_EPS=1e-8f QK_SCALE=3.87f WINDOW=2048 RING=8192 TP_WORLD=2)
add_ocloc_kernel(residual_step_fp32_M4096_W0_TP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/step_fp32.cl
                 DEFINES ${CTRL_DEFINES} M=4096 PART_BF16=1 HIDDEN=6656 INTER=9984 Q_HEADS=16 KV_HEADS=1 VOCAB=101024
                         RMS_EPS=1e-5f POST_EPS=1e-8f QK_SCALE=3.87f WINDOW=0 RING=0 TP_WORLD=2)
add_ocloc_kernel(residual_step_fp32_M4096_I8_TP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/step_fp32.cl
                 DEFINES ${CTRL_DEFINES} M=4096 PART_BF16=1 OUT_I8=1 HIDDEN=6656 INTER=9984 Q_HEADS=16 KV_HEADS=1
                         VOCAB=101024 RMS_EPS=1e-5f POST_EPS=1e-8f QK_SCALE=3.87f WINDOW=2048 RING=8192 TP_WORLD=2)

list(APPEND _muse_tp_kernels kernel_residual_step_fp32_M4096_W2048_R8192_TP kernel_residual_step_fp32_M4096_W0_TP
                             kernel_residual_step_fp32_M4096_I8_TP)

set_property(GLOBAL APPEND PROPERTY B70_MUSE_TP_KERNELS ${_muse_tp_kernels})

# --- Qwen3.8-Flash-Next decode (model::qwen4exp()) ---
# residual/step.cl takes -DGDN_GATE_SIGMOID (residual_step_gated_head's sigmoid gate, the `_SIG`
# binary). Family-only kernels are named `q4_*` with
# every shape define in the name (src/kernels/lists.h is the host half); the reused sources run at this
# family's shapes:
#   linear/step_int4.cl         qkv||z 2560x16384 (S1 L0: delta_step / residual_step_gated_head read S 1), q||gate||k||v 2560x13312 (S2 L0),
#                   out_proj / o_proj 6144x2560 (S8 L0) - int4 g64
#   linear/step_bf16.cl    the MTP head's bf16 dense rows (13312, 6144x2560 at M = 1), the HC down||inject {10240, 336} and the
#                   final mixer's down {10240, 320} (the kernels test's bf16 comparison), the indexer 2560 -> 640, the router + shared gate 2560 -> 528, a||b
#                   2560 -> 128, the PLE key||value 2560 -> 12800, lm_head 2560 -> 248320
#   linear/step_int8.cl     the int8 lm_head
#   delta/step.cl / head/argmax.cl   Qwen3.8's own binaries (delta_step_M1: 16 / 48 heads, 10240 conv rows; head_argmax_stage1_M1:
#                   vocab 248320 / 248077 used) - bound by name, nothing built here
#   attention/step.cl         attention_step_prep at 24 q / 2 kv heads (q / k (1 + w) norms, partial RoPE 64, the KV write, the gate),
#                   QKV_S 2 (int4) and 1 (bf16: the MTP head)
#   attention/step_walk.cl      at 24 / 2 for bench only (qwen4exp_kernels_test --bench-attn); never bound
#   embedding/step.cl at hidden 2560, vocab 248320
# What a decode list binds (model/qwen4/record.cc): 15 launches a GDN layer, 19 a QSA layer (18
# under B70_Q4_ATTN=eager), + 4 on the PLE layer, + embed + 6 at the head: 779 at 48 layers (derived).
# One row count's decode set: at M = 1 and verify lists at M = 2..4, by the same names and defines.
# residual_hyper_combine_norm's decode form with a barrier a tree step (residual/hyper.cl HC_TREE 0; qwen4exp_kernels_test
# --bench-hc-norm-tree): the mixer's (_S8) and, WITH_Y, the MoE's (_Y) combine + norm at MM rows, named + _T0 before the
# shape tag H; ARGN: the Control and shape defines. B70_Q4_HC_T0_KERNELS lists them.
function(add_hc_norm_t0 MM WITH_Y H)
  set(_tags S8)
  if(WITH_Y)
    list(APPEND _tags Y)
  endif()
  foreach(_tag IN LISTS _tags)
    set(_src HC_SRC=1 SRC_S=8)
    if(_tag STREQUAL Y)
      set(_src HC_SRC=2)
    endif()
    set(_name residual_hyper_combine_norm_M${MM}_${_tag}_T0${H})
    if(NOT TARGET kernel_${_name})
      add_ocloc_kernel(${_name} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl DEFINES ${ARGN} M=${MM} ${_src} HC_NORM=1 HC_TREE=0)
    endif()
    set_property(GLOBAL APPEND PROPERTY B70_Q4_HC_T0_KERNELS kernel_${_name})
  endforeach()
endfunction()

function(add_residual_decode_rows MM)
  add_ocloc_kernel(residual_step_gated_head_M${MM}_SIG SOURCE ${PREP_CL} DEFINES M=${MM} GDN_GATE_SIGMOID=1)
  # residual/hyper.cl: the combine + grouped norm by what it folds (_E embedding, _S<S> the mixer's slices, _Y the MoE's y,
  # _X nothing; _NN without the norm) and the up-mix (_I with the 4 inject rows; the final mixer without).
  add_ocloc_kernel(residual_hyper_combine_norm_M${MM}_E SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl DEFINES ${CTRL_DEFINES} M=${MM} HC_SRC=0 HC_NORM=1)
  foreach(S 1 8)
    add_ocloc_kernel(residual_hyper_combine_norm_M${MM}_S${S} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} HC_SRC=1 SRC_S=${S} HC_NORM=1)
  endforeach()
  add_ocloc_kernel(residual_hyper_combine_norm_M${MM}_Y SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl DEFINES ${CTRL_DEFINES} M=${MM} HC_SRC=2 HC_NORM=1)
  add_ocloc_kernel(residual_hyper_combine_norm_M${MM}_Y_NN SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                   DEFINES ${CTRL_DEFINES} M=${MM} HC_SRC=2 HC_NORM=0)
  add_ocloc_kernel(residual_hyper_combine_norm_M${MM}_X SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl DEFINES ${CTRL_DEFINES} M=${MM} HC_SRC=3 HC_NORM=1)
  # The up-mix on sub-group block reads (_B), a work-group a row - at one row its 10 k-groups over 5 sub-groups
  # (UP_KSL 5), at the verify rows three k-groups read ahead (UP_PF 3), both bitwise (residual/hyper.cl); int8 form (the lists'
  # only one;
  # the bf16 _B builds are the kernels test's comparison) - the up-mix over int8 up tiles (_Q8) and the down||inject /
  # final mixer's down GEMV (residual_hyper_down_i8, in linear_step_bf16's place; KS32: 32 sub-groups split a tile's K,
  # kernels::residual::kHcDownI8Ks)
  add_ocloc_kernel(residual_hyper_up_mix_M${MM}_I_B SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                   DEFINES ${CTRL_DEFINES} M=${MM} UP_DOWN=336 UP_INJECT=1 UP_BLK=1)
  add_ocloc_kernel(residual_hyper_up_mix_M${MM}_B SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                   DEFINES ${CTRL_DEFINES} M=${MM} UP_DOWN=320 UP_INJECT=0 UP_BLK=1)
  if(MM EQUAL 1)
    set(_upf UP_KSL=5)
  else()
    set(_upf UP_PF=3)
  endif()
  add_ocloc_kernel(residual_hyper_up_mix_M${MM}_I_Q8_B SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                   DEFINES ${CTRL_DEFINES} M=${MM} UP_DOWN=336 UP_INJECT=1 UP_I8=1 UP_BLK=1 ${_upf})
  add_ocloc_kernel(residual_hyper_up_mix_M${MM}_Q8_B SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                   DEFINES ${CTRL_DEFINES} M=${MM} UP_DOWN=320 UP_INJECT=0 UP_I8=1 UP_BLK=1 ${_upf})
  foreach(N 336 320)
    add_ocloc_kernel(residual_hyper_down_i8_M${MM}_N${N}_KS32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} HC_DOWN_I8=${N} DN_KS=32)
    if(MM EQUAL 4)   # the rows split over work-groups (DN_MR): the lists' R2 (hc_down_i8_mr), R1 --bench-hc-rows's
      foreach(MR 1 2)
        add_ocloc_kernel(residual_hyper_down_i8_M4_N${N}_KS32_R${MR} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                         DEFINES ${CTRL_DEFINES} M=4 HC_DOWN_I8=${N} DN_KS=32 DN_MR=${MR})
      endforeach()
    endif()
  endforeach()
  # the down writes the activations (_A), the up-mix reads them: at one row the gated residual's pair (UP_KSL 5);
  # at 2..4 rows bench only (qwen4exp_kernels_test --bench-hc8: in lead 2's _R<M>C16 form)
  if(MM EQUAL 1)
    add_ocloc_kernel(residual_hyper_up_mix_M1_I_Q8_B_A SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                     DEFINES ${CTRL_DEFINES} M=1 UP_DOWN=336 UP_INJECT=1 UP_I8=1 UP_BLK=1 UP_ACT=1 ${_upf})
  else()
    add_ocloc_kernel(residual_hyper_up_mix_M${MM}_I_R${MM}C16_Q8_B_A SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} UP_DOWN=336 UP_INJECT=1 UP_I8=1 UP_BLK=1 UP_ACT=1
                             UP_ROWS=${MM} UP_COLS=16)
  endif()
  add_ocloc_kernel(residual_hyper_down_i8_M${MM}_N336_KS32_A SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                   DEFINES ${CTRL_DEFINES} M=${MM} HC_DOWN_I8=336 DN_KS=32 DN_ACT=1)
endfunction()

if(B70_Q4EXP)
  add_residual_decode_rows(1)
endif()

if(B70_Q4EXP AND B70_TP)
  add_ocloc_kernel(residual_step_gated_head_M1_GK8V24_SIG SOURCE ${PREP_CL}
                   DEFINES M=1 GDN_GATE_SIGMOID=1 GDN_K_HEADS=8 GDN_V_HEADS=24)
endif()

if(B70_Q4EXP AND B70_TP AND B70_MTP)
  foreach(MM 1 2 3 4)
    if(MM GREATER 1)
      add_ocloc_kernel(residual_step_gated_head_M${MM}_GK8V24_SIG SOURCE ${PREP_CL}
                       DEFINES M=${MM} GDN_GATE_SIGMOID=1 GDN_K_HEADS=8 GDN_V_HEADS=24)
    endif()
  endforeach()
endif()

if(B70_Q4EXP)
  foreach(MM 2048 4096 8192 16384)
    add_ocloc_kernel(residual_hyper_combine_norm_M${MM}_Y_MOE SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} HC_SRC=2 HC_NORM=1 HC_MOE_K=10)
  endforeach()
  add_ocloc_kernel(residual_hyper_combine_norm_M4096_Y_MOE_RS SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                   DEFINES ${CTRL_DEFINES} M=4096 HC_SRC=2 HC_NORM=1 HC_MOE_K=10 HC_RSTD=1)
  add_ocloc_kernel(residual_hyper_combine_norm_M4096_Y_RS SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                   DEFINES ${CTRL_DEFINES} M=4096 HC_SRC=2 HC_NORM=1 HC_RSTD=1)
  # sources at M = 2048 (kernels::kPfC)
  add_ocloc_kernel(residual_hyper_combine_norm_M2048_E SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl DEFINES ${CTRL_DEFINES} M=2048 HC_SRC=0 HC_NORM=1)
  add_ocloc_kernel(residual_hyper_combine_norm_M2048_S1 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                   DEFINES ${CTRL_DEFINES} M=2048 HC_SRC=1 SRC_S=1 HC_NORM=1)
  add_ocloc_kernel(residual_hyper_combine_norm_M2048_Y SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl DEFINES ${CTRL_DEFINES} M=2048 HC_SRC=2 HC_NORM=1)
  add_ocloc_kernel(residual_hyper_combine_norm_M2048_Y_NN SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                   DEFINES ${CTRL_DEFINES} M=2048 HC_SRC=2 HC_NORM=0)
  add_ocloc_kernel(residual_hyper_combine_norm_M2048_X SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl DEFINES ${CTRL_DEFINES} M=2048 HC_SRC=3 HC_NORM=1)
  add_ocloc_kernel(residual_hyper_up_mix_M2048_I_D512_R4C64 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl   # bf16: the prefill kernels test's
                   DEFINES ${CTRL_DEFINES} M=2048 UP_DOWN=512 UP_INJECT=1 UP_ROWS=4 UP_COLS=64)
  # the int8 form - the up-mix over int8 up tiles and the down||inject slab dequantised from int8
  add_ocloc_kernel(residual_hyper_up_mix_M2048_I_D512_R4C64_Q8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                   DEFINES ${CTRL_DEFINES} M=2048 UP_DOWN=512 UP_INJECT=1 UP_ROWS=4 UP_COLS=64 UP_I8=1)
  add_ocloc_kernel(residual_hyper_slab_i8_N336 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl DEFINES ${CTRL_DEFINES} HC_SLAB_I8=336)
  # the up-mix on the matrix engine: residual_hyper_up_act / residual_hyper_up_slab_i8 / residual_hyper_up_fin around the walk's linear_prompt_bf16
  foreach(MM 2048 4096 8192 16384)
    add_ocloc_kernel(residual_hyper_up_gemm_M${MM}_D512 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl DEFINES ${CTRL_DEFINES} M=${MM} UP_GEMM=512 UP_ROW_I8=1)
    # residual_hyper_up_fin also storing x's fp32 rows (FIN_F32), and each row's 64-column groups quantised from them (FIN_Q64)
    add_ocloc_kernel(residual_hyper_up_gemm_M${MM}_D512_F32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} UP_GEMM=512 UP_ROW_I8=1 FIN_F32=1)
    add_ocloc_kernel(residual_hyper_up_gemm_M${MM}_D512_F32_Q64 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} UP_GEMM=512 UP_ROW_I8=1 FIN_F32=1 FIN_Q64=1)
  endforeach()
  # the binaries above that bake M, again at M = 4096, 8192 and 16384 (up to kernels::kPfCMax, the wide
  # chunks) - M only bounds a launch's rows, so a row's arithmetic is the M = 2048 build's - and the whole int4 slabs'
  # block-store form for the wide chunk's N-fastest walk (Qwen3.8's wide-chunk pair with linear_prompt_bf16_T0_R, bit-identical
  # to the plain one)
  foreach(MM 4096 8192 16384)
    add_ocloc_kernel(residual_hyper_combine_norm_M${MM}_E SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl DEFINES ${CTRL_DEFINES} M=${MM} HC_SRC=0 HC_NORM=1)
    add_ocloc_kernel(residual_hyper_combine_norm_M${MM}_S1 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} HC_SRC=1 SRC_S=1 HC_NORM=1)
    add_ocloc_kernel(residual_hyper_combine_norm_M${MM}_Y SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl DEFINES ${CTRL_DEFINES} M=${MM} HC_SRC=2 HC_NORM=1)
    add_ocloc_kernel(residual_hyper_combine_norm_M${MM}_Y_NN SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} HC_SRC=2 HC_NORM=0)
    add_ocloc_kernel(residual_hyper_combine_norm_M${MM}_X SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl DEFINES ${CTRL_DEFINES} M=${MM} HC_SRC=3 HC_NORM=1)
    if(MM EQUAL 4096)   # the kernels test's --bench-hc-norm: the 256-lane twins (HC_SG 0)
      foreach(f "E;HC_SRC=0;HC_NORM=1" "S1;HC_SRC=1;SRC_S=1;HC_NORM=1" "X;HC_SRC=3;HC_NORM=1" "Y;HC_SRC=2;HC_NORM=1"
                "Y_NN;HC_SRC=2;HC_NORM=0")
        list(POP_FRONT f _tag)
        add_ocloc_kernel(residual_hyper_combine_norm_M${MM}_${_tag}_W256 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                         DEFINES ${CTRL_DEFINES} M=${MM} ${f} HC_SG=0)
      endforeach()
    endif()
    add_ocloc_kernel(residual_hyper_up_mix_M${MM}_I_D512_R4C64_Q8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl   # int8 form
                     DEFINES ${CTRL_DEFINES} M=${MM} UP_DOWN=512 UP_INJECT=1 UP_ROWS=4 UP_COLS=64 UP_I8=1)
  endforeach()
endif()

if(B70_Q4EXP AND B70_TP)
  add_ocloc_kernel(residual_hyper_combine_norm_M1_B2 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl DEFINES ${CTRL_DEFINES} M=1 HC_SRC=4 SRC_S=2 HC_NORM=1)
  # the fold at M = 2048, 4096, 8192 and 16384 (its two slices sit M rows apart: the wide chunks' slots): _S2 the
  # mixers' fp32 partials, _B2 the MoE's bf16 ones
  foreach(MM 2048 4096 8192 16384)
    foreach(src "S2 1 1" "B2 4 0")
      separate_arguments(f UNIX_COMMAND "${src}")
      list(GET f 0 tag)
      list(GET f 1 hs)
      list(GET f 2 rne)   # _S2 rounds each card's fp32 partial first: _B2's fold (residual/hyper.cl SRC_RNE)
      add_ocloc_kernel(residual_hyper_combine_norm_M${MM}_${tag} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                       DEFINES ${CTRL_DEFINES} M=${MM} HC_SRC=${hs} SRC_RNE=${rne} SRC_S=2 HC_NORM=1)
      add_ocloc_kernel(residual_hyper_combine_norm_M${MM}_${tag}_NN SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                       DEFINES ${CTRL_DEFINES} M=${MM} HC_SRC=${hs} SRC_RNE=${rne} SRC_S=2 HC_NORM=0)
      if(MM EQUAL 4096)   # the kernels test's --bench-hc-norm twin
        add_ocloc_kernel(residual_hyper_combine_norm_M${MM}_${tag}_W256 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                         DEFINES ${CTRL_DEFINES} M=${MM} HC_SRC=${hs} SRC_RNE=${rne} SRC_S=2 HC_NORM=1 HC_SG=0)
      endif()
    endforeach()
  endforeach()
endif()

if(B70_Q4EXP AND B70_MTP)
  foreach(MM 1 2 3 4)
    if(MM GREATER 1)
      add_residual_decode_rows(${MM})
    endif()
  endforeach()
endif()

# --- Qwen3.8-Flash-Next: the 16-row verify list (long prompt-lookup runs) ---
# One list at M = 16 (model::qwen4::kWideRows), its ids through Control::wide_cur /
# wide_out (CTRL_CUR 32 / CTRL_OUT 48: embedding_step, drafter_mtp_fuse and head_argmax_stage2_W16 - the same binaries as Qwen3.8's
# 16-row list for the argmax, the vocabulary is one). The decode kernels at 16 rows, except where a row may be
# rejected after it wrote a ring slot the next step reads: the indexer prep is sparse_attention/select.cl's QSA_PF form at the GEMV's
# pitch (_LD640: no tail write; sparse_attention_select_ring writes the accepted rows' raw keys after the commit), the PLE gather its
# PLE_PF form (ids from wide_cur, no id-ring write) and the PLE block embedding_ngram_prompt at C = 16 (gate, conv; its ring launch
# after the commit). The GDN step is the DEFERRED build at 16 rows (the conv ring is 32 deep: 16 + 3 fit), the MoE the
# union read at 16 rows with its schedule written once a layer (and the CPU route's build), the linears linear_rows's 16-row rows (the linear_rows block below).
if(B70_Q4EXP AND B70_MTP AND B70_VERIFY_M8)
  set(_wc CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=32 CTRL_OUT=48 CTRL_DEBUG=18)
  add_ocloc_kernel(residual_hyper_combine_norm_M16_E SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl DEFINES ${_wc} M=16 HC_SRC=0 HC_NORM=1)
  foreach(S 1 8)
    add_ocloc_kernel(residual_hyper_combine_norm_M16_S${S} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                     DEFINES ${_wc} M=16 HC_SRC=1 SRC_S=${S} HC_NORM=1)
  endforeach()
  add_ocloc_kernel(residual_hyper_combine_norm_M16_Y SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl DEFINES ${_wc} M=16 HC_SRC=2 HC_NORM=1)
  add_ocloc_kernel(residual_hyper_combine_norm_M16_Y_NN SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl DEFINES ${_wc} M=16 HC_SRC=2 HC_NORM=0)
  add_ocloc_kernel(residual_hyper_combine_norm_M16_X SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl DEFINES ${_wc} M=16 HC_SRC=3 HC_NORM=1)
  add_ocloc_kernel(residual_hyper_up_mix_M16_I_Q8_B SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                   DEFINES ${_wc} M=16 UP_DOWN=336 UP_INJECT=1 UP_I8=1 UP_BLK=1 UP_PF=3)
  add_ocloc_kernel(residual_hyper_up_mix_M16_Q8_B SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                   DEFINES ${_wc} M=16 UP_DOWN=320 UP_INJECT=0 UP_I8=1 UP_BLK=1 UP_PF=3)
  # the up-mix's _KR16_A and the down's _A_R8 (kernels::residual::up_mix_kr, hc_down_i8_mr): the list's; the PF form
  # above, the raw down and the _KR8_A + _A_R2 pair they replaced --bench-hc-rows's references
  foreach(KR 8 16)
    add_ocloc_kernel(residual_hyper_up_mix_M16_I_Q8_B_KR${KR}_A SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                     DEFINES ${_wc} M=16 UP_DOWN=336 UP_INJECT=1 UP_I8=1 UP_BLK=1 UP_KSL=10 UP_KR=${KR} UP_ACT=1)
    add_ocloc_kernel(residual_hyper_up_mix_M16_Q8_B_KR${KR}_A SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                     DEFINES ${_wc} M=16 UP_DOWN=320 UP_INJECT=0 UP_I8=1 UP_BLK=1 UP_KSL=10 UP_KR=${KR} UP_ACT=1)
  endforeach()
  foreach(N 336 320)
    add_ocloc_kernel(residual_hyper_down_i8_M16_N${N}_KS32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl DEFINES ${_wc} M=16 HC_DOWN_I8=${N} DN_KS=32)
    foreach(MR 1 2 4 8)   # the rows split over work-groups (DN_MR): the lists' R2 (hc_down_i8_mr), the rest the bench's
      add_ocloc_kernel(residual_hyper_down_i8_M16_N${N}_KS32_R${MR} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                       DEFINES ${_wc} M=16 HC_DOWN_I8=${N} DN_KS=32 DN_MR=${MR})
    endforeach()
    foreach(MR 2 8)
      add_ocloc_kernel(residual_hyper_down_i8_M16_N${N}_KS32_A_R${MR} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                       DEFINES ${_wc} M=16 HC_DOWN_I8=${N} DN_KS=32 DN_MR=${MR} DN_ACT=1
                       INTERNAL_OPTIONS -cl-intel-no-prera-scheduling)   # bitwise, faster (add_q4_shape_set's note)
    endforeach()
  endforeach()
  add_ocloc_kernel(residual_step_gated_head_M16_SIG SOURCE ${PREP_CL} DEFINES M=16 GDN_GATE_SIGMOID=1)
endif()

# --- Qwen3.8-Flash-Next: the 8-row verify lists (the DFlash drafter's up to 7 drafts) ---
# The 16-row list's form (the block above) at M = 5..8 (model::qwen4::kDfRows): a
# launch of more than 4 rows would overwrite tail-ring slots of the open block, so the ring writes move to the commit
# list - the indexer prep is sparse_attention/select.cl's QSA_PF form at the GEMV's pitch (_LD640), the PLE gather its PLE_PF form (ids
# from wide_cur, which the engine fills), the PLE block embedding_ngram_prompt at C = M; the GDN step is the DEFERRED build, the MoE
# the union read with its schedule written once a layer (UNION_PLAN; its gate||up the scalar chain, PL_ROWS),
# the linears linear_rows's rows at 5..8 (the linear_rows block below). The ids are Control::cur_token / out_token (8 slots:
# CTRL_DEFINES), so argmax is Qwen3.8's head_argmax_stage1_M<M> and head_argmax_stage2 by name. The MTP head's KV pass at M
# (drafter_mtp_fuse, its fc and q||gate||k||v, attention_step_prep _S1) is built for the head engine's check of these lists;
# the drafter's lists have no head pass. B70_Q4EXP_EIGHT_KERNELS lists them.
# residual_hyper_combine_norm's form before the two-barrier sum at Flash-Next's widths (add_hc_norm_t0), 1, 2, 4, 8, 16 rows
if(B70_Q4EXP AND B70_MTP AND B70_VERIFY_M8)
  foreach(MM 1 2 4 8)
    add_hc_norm_t0(${MM} ON "" ${CTRL_DEFINES})
  endforeach()
  add_hc_norm_t0(16 ON "" CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=32 CTRL_OUT=48 CTRL_DEBUG=18)
endif()
if(B70_Q4EXP AND B70_MTP AND B70_VERIFY_M8)
  set(_q4e "")
  macro(_q4e_add NAME)
    add_ocloc_kernel(${NAME} ${ARGN})
    list(APPEND _q4e kernel_${NAME})
  endmacro()
  foreach(MM 5 6 7 8)
    _q4e_add(residual_hyper_combine_norm_M${MM}_E SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl DEFINES ${CTRL_DEFINES} M=${MM} HC_SRC=0 HC_NORM=1)
    foreach(S 1 8)
      _q4e_add(residual_hyper_combine_norm_M${MM}_S${S} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
               DEFINES ${CTRL_DEFINES} M=${MM} HC_SRC=1 SRC_S=${S} HC_NORM=1)
    endforeach()
    _q4e_add(residual_hyper_combine_norm_M${MM}_Y SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl DEFINES ${CTRL_DEFINES} M=${MM} HC_SRC=2 HC_NORM=1)
    _q4e_add(residual_hyper_combine_norm_M${MM}_Y_NN SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl DEFINES ${CTRL_DEFINES} M=${MM} HC_SRC=2 HC_NORM=0)
    _q4e_add(residual_hyper_combine_norm_M${MM}_X SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl DEFINES ${CTRL_DEFINES} M=${MM} HC_SRC=3 HC_NORM=1)
    # the up-mix's _KR8_A and the down's _A (kernels::residual::up_mix_kr); the forms they replaced --bench-hc-rows's
    _q4e_add(residual_hyper_up_mix_M${MM}_I_Q8_B_KR8_A SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
             DEFINES ${CTRL_DEFINES} M=${MM} UP_DOWN=336 UP_INJECT=1 UP_I8=1 UP_BLK=1 UP_KSL=10 UP_KR=8 UP_ACT=1)
    _q4e_add(residual_hyper_up_mix_M${MM}_Q8_B_KR8_A SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
             DEFINES ${CTRL_DEFINES} M=${MM} UP_DOWN=320 UP_INJECT=0 UP_I8=1 UP_BLK=1 UP_KSL=10 UP_KR=8 UP_ACT=1)
    add_ocloc_kernel(residual_hyper_up_mix_M${MM}_I_Q8_B SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} UP_DOWN=336 UP_INJECT=1 UP_I8=1 UP_BLK=1 UP_PF=3)
    add_ocloc_kernel(residual_hyper_up_mix_M${MM}_Q8_B SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} UP_DOWN=320 UP_INJECT=0 UP_I8=1 UP_BLK=1 UP_PF=3)
    # the rows split over work-groups (DN_MR): the lists bind kernels::residual::hc_down_i8_mr's (two rows a
    # work-group at 6 rows, four at 8; the one-group build the reference), the others --bench-hc-rows's arms
    set(_hmr 0)
    if(MM EQUAL 6)
      set(_hmr 2)
    elseif(MM EQUAL 8)
      set(_hmr 4)
    endif()
    foreach(N 336 320)
      add_ocloc_kernel(residual_hyper_down_i8_M${MM}_N${N}_KS32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                       DEFINES ${CTRL_DEFINES} M=${MM} HC_DOWN_I8=${N} DN_KS=32)
      if(_hmr EQUAL 0)
        _q4e_add(residual_hyper_down_i8_M${MM}_N${N}_KS32_A SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                 DEFINES ${CTRL_DEFINES} M=${MM} HC_DOWN_I8=${N} DN_KS=32 DN_ACT=1)
      endif()
      foreach(MR 1 2 4)
        math(EXPR _mrr "${MM} % ${MR}")
        if(MR EQUAL _hmr)
          _q4e_add(residual_hyper_down_i8_M${MM}_N${N}_KS32_A_R${MR} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                   DEFINES ${CTRL_DEFINES} M=${MM} HC_DOWN_I8=${N} DN_KS=32 DN_MR=${MR} DN_ACT=1
                   INTERNAL_OPTIONS -cl-intel-no-prera-scheduling)
        endif()
        if(MR LESS MM AND _mrr EQUAL 0)
          add_ocloc_kernel(residual_hyper_down_i8_M${MM}_N${N}_KS32_R${MR} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                           DEFINES ${CTRL_DEFINES} M=${MM} HC_DOWN_I8=${N} DN_KS=32 DN_MR=${MR})
        endif()
      endforeach()
      if(MM EQUAL 8)   # the scalar chain (DN_DPAS=0): qwen4exp_kernels_test --bench-hc-dpas flash-next's reference
        add_ocloc_kernel(residual_hyper_down_i8_M8_N${N}_KS32_A_R4_SC SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                         DEFINES ${CTRL_DEFINES} M=8 HC_DOWN_I8=${N} DN_KS=32 DN_MR=4 DN_ACT=1 DN_DPAS=0
                         INTERNAL_OPTIONS -cl-intel-no-prera-scheduling)
      endif()
    endforeach()
    _q4e_add(residual_step_gated_head_M${MM}_SIG SOURCE ${PREP_CL} DEFINES M=${MM} GDN_GATE_SIGMOID=1)
  endforeach()
  set_property(GLOBAL APPEND PROPERTY B70_Q4EXP_EIGHT_KERNELS ${_q4e})
endif()

if(B70_Q4EXP AND B70_TP AND B70_MTP AND B70_VERIFY_M8)
  set(_wc CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=32 CTRL_OUT=48 CTRL_DEBUG=18)
  add_ocloc_kernel(residual_step_gated_head_M16_GK8V24_SIG SOURCE ${PREP_CL}
                   DEFINES M=16 GDN_GATE_SIGMOID=1 GDN_K_HEADS=8 GDN_V_HEADS=24)
endif()

# --- Qwen3.8-Flash-Next: the 32-row verify list under tensor parallel (five to eight requests) ---
# A card's list over both groups of requests (kernels::tp_wide_variants /
# tp_rows_variants at kTpRows), every request's 4 rows at slot x 4, its ids through Control::deep_cur / deep_out (CTRL_CUR
# 64 / CTRL_OUT 128), as q4m's 32-row list:
#   linears  linear_rows_wide's row chunk for qkv||z, q||gate||k||v and out_proj / o_proj with the send (kSmWide16W64,
#            the linear_rows block below), linear_rows_int8 for the head's vocabulary half at 256 GRF (its g256_from 32)
#   GDN      the DEFERRED step over up to 8 runs of 4 rows (RUNS 8, src/kernels/runs_table.h), residual_step_gated_head _SIG
#   QSA      attention_step_prep and sparse_attention_step at 12 q / 1 kv heads (and their int8 KV builds); the pool block's RUNS 8 twins
#   MoE      the union read's rows form at 32 rows (the block above), the int3 SwiGLU rows' rotation
#   cards/step.cl    cards_step_sum over the send-folded one slice at 32 rows (S1 _W32, TP_MROWS 32); cards_step_argmax at 32 is q4m's (the
#            same vocabulary halves)
#   the replicated rows' one-card forms at 32 rows: the embedding, the combines and norms, the HC up-mix / down pairs,
#   the route
if(B70_Q4EXP AND B70_TP AND B70_MTP AND B70_VERIFY_M8)
  add_ocloc_kernel(residual_step_gated_head_M32_GK8V24_SIG SOURCE ${PREP_CL}
                   DEFINES M=32 GDN_GATE_SIGMOID=1 GDN_K_HEADS=8 GDN_V_HEADS=24)
  foreach(f "E;HC_SRC=0;HC_NORM=1" "S1;HC_SRC=1;SRC_S=1;HC_NORM=1" "Y;HC_SRC=2;HC_NORM=1" "Y_NN;HC_SRC=2;HC_NORM=0"
            "X;HC_SRC=3;HC_NORM=1")
    list(POP_FRONT f _tag)
    add_ocloc_kernel(residual_hyper_combine_norm_M32_${_tag} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl DEFINES ${CTRL_DEFINES} M=32 ${f})
  endforeach()
  add_ocloc_kernel(residual_hyper_up_mix_M32_I_Q8_B_KR16_A SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                   DEFINES ${CTRL_DEFINES} M=32 UP_DOWN=336 UP_INJECT=1 UP_I8=1 UP_BLK=1 UP_KSL=10 UP_KR=16 UP_ACT=1)
  add_ocloc_kernel(residual_hyper_up_mix_M32_Q8_B_KR16_A SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                   DEFINES ${CTRL_DEFINES} M=32 UP_DOWN=320 UP_INJECT=0 UP_I8=1 UP_BLK=1 UP_KSL=10 UP_KR=16 UP_ACT=1)
  foreach(N 336 320)
    add_ocloc_kernel(residual_hyper_down_i8_M32_N${N}_KS32_A_R8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                     DEFINES ${CTRL_DEFINES} M=32 HC_DOWN_I8=${N} DN_KS=32 DN_MR=8 DN_ACT=1
                     INTERNAL_OPTIONS -cl-intel-no-prera-scheduling)
  endforeach()
endif()

# --- Qwen3.8-Flash-Next: the 64-row verify list under tensor parallel (nine to sixteen requests) ---
# The 32-row list's form (the block above) at 64 rows (kernels::tp_wide_variants /
# tp_rows_variants at kTpRows64): every request's 4 rows at slot x 4, its ids through Control::deep_cur / deep_out. The
# linears and the head's half are the linear_rows block's 64-row builds; the per-request launches over up to 16 runs (RUNS
# 16) and the rows form's MoE at 64 rows are the pool and q4_moe_union blocks'. cards_step_argmax at 64 is q4m's: only its stage
# 1 is bound (each run's stage 2 is the 8-row build's, into its own Control).
if(B70_Q4EXP AND B70_TP AND B70_MTP AND B70_VERIFY_M8)
  add_ocloc_kernel(residual_step_gated_head_M64_GK8V24_SIG SOURCE ${PREP_CL}
                   DEFINES M=64 GDN_GATE_SIGMOID=1 GDN_K_HEADS=8 GDN_V_HEADS=24)
  foreach(f "E;HC_SRC=0;HC_NORM=1" "S1;HC_SRC=1;SRC_S=1;HC_NORM=1" "Y;HC_SRC=2;HC_NORM=1" "Y_NN;HC_SRC=2;HC_NORM=0"
            "X;HC_SRC=3;HC_NORM=1")
    list(POP_FRONT f _tag)
    add_ocloc_kernel(residual_hyper_combine_norm_M64_${_tag} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl DEFINES ${CTRL_DEFINES} M=64 ${f})
  endforeach()
  add_ocloc_kernel(residual_hyper_up_mix_M64_I_Q8_B_KR16_A SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                   DEFINES ${CTRL_DEFINES} M=64 UP_DOWN=336 UP_INJECT=1 UP_I8=1 UP_BLK=1 UP_KSL=10 UP_KR=16 UP_ACT=1)
  add_ocloc_kernel(residual_hyper_up_mix_M64_Q8_B_KR16_A SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                   DEFINES ${CTRL_DEFINES} M=64 UP_DOWN=320 UP_INJECT=0 UP_I8=1 UP_BLK=1 UP_KSL=10 UP_KR=16 UP_ACT=1)
  foreach(N 336 320)
    add_ocloc_kernel(residual_hyper_down_i8_M64_N${N}_KS32_A_R8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                     DEFINES ${CTRL_DEFINES} M=64 HC_DOWN_I8=${N} DN_KS=32 DN_MR=8 DN_ACT=1
                     INTERNAL_OPTIONS -cl-intel-no-prera-scheduling)
  endforeach()
endif()

if(B70_Q4EXP AND B70_TP AND B70_MTP AND B70_VERIFY_M8)
  set(_q4te "")
  macro(_q4te_add NAME)
    add_ocloc_kernel(${NAME} ${ARGN})
    list(APPEND _q4te kernel_${NAME})
  endmacro()
  foreach(MM 5 6 7 8)
    _q4te_add(residual_step_gated_head_M${MM}_GK8V24_SIG SOURCE ${PREP_CL}
              DEFINES M=${MM} GDN_GATE_SIGMOID=1 GDN_K_HEADS=8 GDN_V_HEADS=24)
  endforeach()
  set_property(GLOBAL APPEND PROPERTY B70_Q4EXP_TP_EIGHT_KERNELS ${_q4te})
endif()

if(B70_Q4EXP)
  set(_wc CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=32 CTRL_OUT=48 CTRL_DEBUG=18)
endif()

if(B70_MTP AND B70_VERIFY_M8 AND B70_KV8)
  # the MTP head's draft at M = 2..4 rows of different slots (src/model/qwen38/record.cc - every other binary
  # it binds is the verify lists' or the rows' above): the head's o, gate||up and down at M rows (bf16, the {64, 1}
  # tiling of their M = 1 twins) and the post-attention fold over o's S = 1 output.
  foreach(MM 2 3 4)
    add_prep_res_fold(${MM} 5120 1 20)
  endforeach()
endif()

if(B70_TP AND B70_MTP AND B70_VERIFY_M8 AND B70_KV8)
  foreach(MM 16 32)
    b70_variant(residual SET tp NAME residual_step_gated_head_M${MM}_GK8V24 SOURCE ${PREP_CL} DEFINES M=${MM} ${TP_GDN_HEADS})
    if(MM EQUAL 32)   # the 32-row step's gate||up in the 2x8 work-group: one slice
      b70_variant(residual SET tp NAME residual_step_silu_mul_M32_I8704_S1 SOURCE ${PREP_CL} DEFINES M=32 INTERMEDIATE=8704 SILU_S=1)
    else()
      b70_variant(residual SET tp NAME residual_step_silu_mul_M${MM}_I8704 SOURCE ${PREP_CL} DEFINES M=${MM} INTERMEDIATE=8704)
    endif()
  endforeach()
  foreach(MM 5 6 7 8)
    b70_variant(residual SET tp NAME residual_step_fold_M${MM}_K5120_SP1_G20 SOURCE ${PREP_CL}
                DEFINES M=${MM} K=5120 S_PREV=1 FOLD_G=20)
  endforeach()
endif()

if(B70_TP AND B70_MTP AND B70_VERIFY_M8 AND B70_KV8)
  b70_variant(residual SET tp NAME residual_step_silu_mul_M32_I8704 SOURCE ${PREP_CL} DEFINES M=32 INTERMEDIATE=8704)
endif()
set(GEMM_SM_CONSUMERS "")

if(B70_MTP)
  # gate||up's SiLU after the one-slice 2x8 work-group (kernels::residual::gemm_sm_silu_variant): SILU_S 1 at the lists' M
  foreach(MM 2 3 4 5 6 7 8 16)
    add_ocloc_kernel(residual_step_silu_mul_M${MM}_S1 SOURCE ${PREP_CL} DEFINES M=${MM} SILU_S=1)
    list(APPEND GEMM_SM_CONSUMERS kernel_residual_step_silu_mul_M${MM}_S1)
  endforeach()
  list(APPEND GEMM_SM_CONSUMERS kernel_residual_step_silu_mul_M1_S1)   # built with the MTP kernels: a pool plain step after gate||up at M 1
  # The deep lists' 32 and 64 rows. The int4 rows by linear_rows_wide (linear_rows spills there), the shape
  # kernels::linear::SmallMTuning's wide_32 / wide_64 names (GEMM_SM_WIDE_32 / _64: "K N S L arm flags..."); the int8 head by
  # linear_rows_int8 at 256 GRF (its g256_from 32); gate||up's SiLU at S 1.
  if(B70_VERIFY_M8)
    foreach(MM 32 64)
      add_ocloc_kernel(residual_step_silu_mul_M${MM}_S1 SOURCE ${PREP_CL} DEFINES M=${MM} SILU_S=1)
      list(APPEND GEMM_SM_CONSUMERS kernel_residual_step_silu_mul_M${MM}_S1)
    endforeach()
  endif()
endif()
set_property(GLOBAL APPEND PROPERTY B70_GEMM_SM_CONSUMERS ${GEMM_SM_CONSUMERS})

# prep_test's two-stage norm at the MoE hiddens (test-only where no model builds them): K 2048, whose
# 20 fold work-groups run a chunk of 103 (not a multiple of the 256-lane tree), K 2560 a chunk of 128.
foreach(SP 0 4)
  if(NOT TARGET kernel_residual_step_fold_M1_K2048_SP${SP}_G20)
    add_prep_res_fold(1 2048 ${SP} 20)
  endif()
endforeach()
if(NOT TARGET kernel_residual_step_norm_M1_K2048_G20_W20)
  add_prep_norm_finish(1 2048 20 20)
endif()
if(NOT TARGET kernel_residual_step_fold_M1_K2560_SP0_G20)
  add_prep_res_fold(1 2560 0 20)
endif()
add_prep_norm_finish(1 2560 20 20)

function(add_residual_shape_set HIDDEN LOW QH KVH GK GV IDXH IDXD E K INTER PLEH PLED DENSE DN_S SILU MR)
  q4_shape_set_widths()

  # --- the decode rows (M 1..4: decode and the verify lists), the 8-row lists (5..8, their ids in the 8 slots of
  # CTRL_DEFINES) and the 16-row list; the 8-row lists are the 16-row list's form (the ring writes at the commit) --------
  foreach(MM IN LISTS ROWS WIDE)
    if(MM EQUAL 16)
      set(_c ${_wc})
    else()
      set(_c ${CTRL_DEFINES})
    endif()
    # q4_hc: the combine + norm by what it folds, the int8 up-mix (one row: UP_KSL sub-groups; more: three k-groups
    # read ahead) and the down||inject / final mixer's down
    if(NOT _h STREQUAL "")
      q4_set_kernel(residual_hyper_combine_norm_M${MM}_E${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl DEFINES ${_c} M=${MM} ${_hd} HC_SRC=0 HC_NORM=1)
      q4_set_kernel(residual_hyper_combine_norm_M${MM}_S8${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                    DEFINES ${_c} M=${MM} ${_hd} HC_SRC=1 SRC_S=8 HC_NORM=1)
      q4_set_kernel(residual_hyper_combine_norm_M${MM}_X${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl DEFINES ${_c} M=${MM} ${_hd} HC_SRC=3 HC_NORM=1)
      if(MM EQUAL 1 OR (E GREATER 0 AND MM LESS_EQUAL 4))   # the draft's: the head's bf16 o_proj (one slice), at M rows over several requests
        q4_set_kernel(residual_hyper_combine_norm_M${MM}_S1${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                      DEFINES ${_c} M=${MM} ${_hd} HC_SRC=1 SRC_S=1 HC_NORM=1)
      endif()
      if(E GREATER 0)
        q4_set_kernel(residual_hyper_combine_norm_M${MM}_Y${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl DEFINES ${_c} M=${MM} ${_hd} HC_SRC=2 HC_NORM=1)
        q4_set_kernel(residual_hyper_combine_norm_M${MM}_Y_NN${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                      DEFINES ${_c} M=${MM} ${_hd} HC_SRC=2 HC_NORM=0)
      else()   # the dense MLP's down slices, with the norm and without (the two-card hand-off)
        q4_set_kernel(residual_hyper_combine_norm_M${MM}_S${DN_S}${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                      DEFINES ${_c} M=${MM} ${_hd} HC_SRC=1 SRC_S=${DN_S} HC_NORM=1)
        q4_set_kernel(residual_hyper_combine_norm_M${MM}_S${DN_S}_NN${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                      DEFINES ${_c} M=${MM} ${_hd} HC_SRC=1 SRC_S=${DN_S} HC_NORM=0)
        if(MM EQUAL 1)   # the draft's: the head's bf16 MLP (one slice) before the final mixer
          q4_set_bind(residual_hyper_combine_norm_M1_S1${_h})
        endif()
      endif()
      if(MM EQUAL 1 OR MM EQUAL 2 OR MM EQUAL 4 OR MM EQUAL 8 OR MM EQUAL 16)   # the sum's form before (add_hc_norm_t0)
        set(_ty OFF)
        if(E GREATER 0)
          set(_ty ON)
        endif()
        add_hc_norm_t0(${MM} ${_ty} "${_h}" ${_c} ${_hd})
      endif()
      if(MM EQUAL 1)
        set(_upf UP_KSL=${_ksl})
      else()
        set(_upf UP_PF=3)
      endif()
      # at 5..8 and 16 rows (kernels::residual::up_mix_kr) the lists bind the up-mix's _KR8_A (eight rows a work-group,
      # every k-group its own sub-groups, the down's activations) and the down's _A; the forms they replaced are
      # qwen4exp_kernels_test --bench-hc-rows's reference
      set(_ukr 0)
      if(MM GREATER_EQUAL 5 AND MM LESS_EQUAL 8)
        set(_ukr 8)
      elseif(MM EQUAL 16)   # sixteen rows a work-group; the eight-row form it replaced --bench-hc-rows's reference
        set(_ukr 16)
      endif()
      if(_ukr GREATER 0)
        q4_set_kernel(residual_hyper_up_mix_M${MM}_I_Q8_B_KR${_ukr}_A${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                      DEFINES ${_c} M=${MM} ${_hd} UP_DOWN=${_dr} UP_INJECT=1 UP_I8=1 UP_BLK=1 UP_KSL=${_kgs} UP_KR=${_ukr} UP_ACT=1)
        q4_set_kernel(residual_hyper_up_mix_M${MM}_Q8_B_KR${_ukr}_A${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                      DEFINES ${_c} M=${MM} ${_hd} UP_DOWN=${LOW} UP_INJECT=0 UP_I8=1 UP_BLK=1 UP_KSL=${_kgs} UP_KR=${_ukr} UP_ACT=1)
        if(MM EQUAL 16)
          q4_set_test_kernel(residual_hyper_up_mix_M16_I_Q8_B_KR8_A${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                             DEFINES ${_c} M=16 ${_hd} UP_DOWN=${_dr} UP_INJECT=1 UP_I8=1 UP_BLK=1 UP_KSL=${_kgs} UP_KR=8 UP_ACT=1)
          q4_set_test_kernel(residual_hyper_up_mix_M16_Q8_B_KR8_A${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                             DEFINES ${_c} M=16 ${_hd} UP_DOWN=${LOW} UP_INJECT=0 UP_I8=1 UP_BLK=1 UP_KSL=${_kgs} UP_KR=8 UP_ACT=1)
        endif()
        q4_set_test_kernel(residual_hyper_up_mix_M${MM}_I_Q8_B${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                           DEFINES ${_c} M=${MM} ${_hd} UP_DOWN=${_dr} UP_INJECT=1 UP_I8=1 UP_BLK=1 ${_upf})
        q4_set_test_kernel(residual_hyper_up_mix_M${MM}_Q8_B${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                           DEFINES ${_c} M=${MM} ${_hd} UP_DOWN=${LOW} UP_INJECT=0 UP_I8=1 UP_BLK=1 ${_upf})
      else()
        q4_set_kernel(residual_hyper_up_mix_M${MM}_I_Q8_B${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                      DEFINES ${_c} M=${MM} ${_hd} UP_DOWN=${_dr} UP_INJECT=1 UP_I8=1 UP_BLK=1 ${_upf})
        q4_set_kernel(residual_hyper_up_mix_M${MM}_Q8_B${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                      DEFINES ${_c} M=${MM} ${_hd} UP_DOWN=${LOW} UP_INJECT=0 UP_I8=1 UP_BLK=1 ${_upf})
      endif()
      # the rows split over work-groups (DN_MR): the lists bind kernels::residual::hc_down_i8_mr's split (_hmr: two
      # rows a work-group at 4 and 6 rows, four at 8, eight at 16; the one-group build is its reference), the other splits at
      # 4..16 rows are qwen4exp_kernels_test --bench-hc-rows's arms. The split _A builds compile with IGC's
      # pre-RA scheduler off (bitwise, faster); the unsplit _A builds at 5 and 7 rows are faster with it on.
      set(_hmr 0)
      if(MM EQUAL 4 OR MM EQUAL 6)
        set(_hmr 2)
      elseif(MM EQUAL 8)
        set(_hmr 4)
      elseif(MM EQUAL 16)
        set(_hmr 8)
      endif()
      foreach(N ${_dr} ${LOW})
        if(_hmr GREATER 0)
          q4_set_test_kernel(residual_hyper_down_i8_M${MM}_N${N}_KS32${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                             DEFINES ${_c} M=${MM} ${_hd} HC_DOWN_I8=${N} DN_KS=32)
        elseif(_ukr GREATER 0)
          q4_set_kernel(residual_hyper_down_i8_M${MM}_N${N}_KS32_A${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                        DEFINES ${_c} M=${MM} ${_hd} HC_DOWN_I8=${N} DN_KS=32 DN_ACT=1)
          q4_set_test_kernel(residual_hyper_down_i8_M${MM}_N${N}_KS32${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                             DEFINES ${_c} M=${MM} ${_hd} HC_DOWN_I8=${N} DN_KS=32)
        else()
          q4_set_kernel(residual_hyper_down_i8_M${MM}_N${N}_KS32${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                        DEFINES ${_c} M=${MM} ${_hd} HC_DOWN_I8=${N} DN_KS=32)
        endif()
        foreach(MR 1 2 4 8)
          math(EXPR _mrr "${MM} % ${MR}")
          if(MR EQUAL _hmr AND _ukr GREATER 0)
            q4_set_kernel(residual_hyper_down_i8_M${MM}_N${N}_KS32_A_R${MR}${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                          DEFINES ${_c} M=${MM} ${_hd} HC_DOWN_I8=${N} DN_KS=32 DN_MR=${MR} DN_ACT=1
                          INTERNAL_OPTIONS -cl-intel-no-prera-scheduling)
            q4_set_test_kernel(residual_hyper_down_i8_M${MM}_N${N}_KS32_R${MR}${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                               DEFINES ${_c} M=${MM} ${_hd} HC_DOWN_I8=${N} DN_KS=32 DN_MR=${MR})
          elseif(MR EQUAL 2 AND MM EQUAL 16)   # the 16-row lists' previous split: --bench-hc-rows's reference
            q4_set_test_kernel(residual_hyper_down_i8_M16_N${N}_KS32_A_R2${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                               DEFINES ${_c} M=16 ${_hd} HC_DOWN_I8=${N} DN_KS=32 DN_MR=2 DN_ACT=1
                               INTERNAL_OPTIONS -cl-intel-no-prera-scheduling)
            q4_set_test_kernel(residual_hyper_down_i8_M16_N${N}_KS32_R2${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                               DEFINES ${_c} M=16 ${_hd} HC_DOWN_I8=${N} DN_KS=32 DN_MR=2)
          elseif(MR EQUAL _hmr)
            q4_set_kernel(residual_hyper_down_i8_M${MM}_N${N}_KS32_R${MR}${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                          DEFINES ${_c} M=${MM} ${_hd} HC_DOWN_I8=${N} DN_KS=32 DN_MR=${MR})
          elseif(MR LESS MM AND _mrr EQUAL 0 AND MM GREATER_EQUAL 4)
            q4_set_test_kernel(residual_hyper_down_i8_M${MM}_N${N}_KS32_R${MR}${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                               DEFINES ${_c} M=${MM} ${_hd} HC_DOWN_I8=${N} DN_KS=32 DN_MR=${MR})
          endif()
        endforeach()
        if(Q4_SET STREQUAL "q4m" AND MM EQUAL 8)   # the scalar chain (DN_DPAS=0): --bench-hc-dpas's reference
          q4_set_test_kernel(residual_hyper_down_i8_M8_N${N}_KS32_A_R4_SC${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                             DEFINES ${_c} M=8 ${_hd} HC_DOWN_I8=${N} DN_KS=32 DN_MR=4 DN_ACT=1 DN_DPAS=0
                             INTERNAL_OPTIONS -cl-intel-no-prera-scheduling)
        elseif(Q4_SET STREQUAL "q4m" AND MM EQUAL 1)
          q4_set_test_kernel(residual_hyper_down_i8_M1_N${N}_KS32_SC${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                             DEFINES ${_c} M=1 ${_hd} HC_DOWN_I8=${N} DN_KS=32 DN_DPAS=0)
        endif()
      endforeach()
      if(MM EQUAL 1)   # the bf16 up tiles: the kernels test's comparison form
        q4_set_test_kernel(residual_hyper_up_mix_M1_I_B${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                           DEFINES ${_c} M=1 ${_hd} UP_DOWN=${_dr} UP_INJECT=1 UP_BLK=1)
        q4_set_test_kernel(residual_hyper_up_mix_M1_B${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                           DEFINES ${_c} M=1 ${_hd} UP_DOWN=${LOW} UP_INJECT=0 UP_BLK=1)
      endif()
    endif()
    # the int4 dense rows at one row - linear_rows, the small-M block's rows built at M = 1 (the plain step binds the row
    # lists' form), their linear_step_int4 beside them - and the bf16 GEMVs
    if(MM EQUAL 1)
      if(DENSE GREATER 0)   # the dense MLP (Qwen3.8-27B's cells at 5120 x 17408) and the MTP head's bf16 one
        q4_set_bind(residual_step_silu_mul_M1_S1)
      endif()
    else()
      if(DENSE GREATER 0)
        q4_set_bind(residual_step_silu_mul_M${MM}_S1)   # gate||up's one-slice linear_rows row
      endif()
    endif()
    q4_set_kernel(residual_step_gated_head_M${MM}${_gs}${_sig} SOURCE ${PREP_CL} DEFINES M=${MM} ${_sigd} ${_gh})
  endforeach()
  # --- q4m's one-card 32-row list over five to eight requests beside the drafter (the tp card's 32-row list at one
  # card's shapes): every request's 4 rows at slot x 4, the embedding from Control::deep_cur, the per-request launches
  # over up to 8 runs (RUNS 8, src/kernels/runs_table.h; the attention's and the indexer's are the pool block's twins),
  # the MoE the rows form on the 16-row list's 8-row DPAS chunks (PL_ROWS PL_DPAS; its plan's work-group 512 past 255
  # routed pairs). Each is its 16-row list's form at 32 rows, so a row's bits do not depend on the list. The linears
  # are the small-M block's (linear_rows_wide's row chunk, the int8 head's linear_rows_int8 at 256 GRF), the bf16 GEMVs the
  # 16-row list's row groups, the PLE gather and block each request's own 4 rows' ------------------------------------
  if(Q4_SET STREQUAL "q4m" AND B70_MTP AND B70_VERIFY_M8)
    # the combines: the embedding, out_proj / o_proj's 8 slices, the MoE's y with the norm and (the PLE prologue)
    # without, the one over H after the PLE block
    foreach(f "E;HC_SRC=0 HC_NORM=1" "S8;HC_SRC=1 SRC_S=8 HC_NORM=1" "Y;HC_SRC=2 HC_NORM=1" "Y_NN;HC_SRC=2 HC_NORM=0"
              "X;HC_SRC=3 HC_NORM=1")
      list(GET f 0 _t)
      list(GET f 1 _fd)
      separate_arguments(_fd UNIX_COMMAND "${_fd}")
      q4_set_kernel(residual_hyper_combine_norm_M32_${_t}${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl DEFINES ${CTRL_DEFINES} M=32 ${_hd} ${_fd})
    endforeach()
    # the up-mix sixteen rows a work-group and the down eight (kernels::residual::up_mix_kr, hc_down_i8_mr): the 16-row
    # forms twice and four times
    q4_set_kernel(residual_hyper_up_mix_M32_I_Q8_B_KR16_A${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                  DEFINES ${CTRL_DEFINES} M=32 ${_hd} UP_DOWN=${_dr} UP_INJECT=1 UP_I8=1 UP_BLK=1 UP_KSL=${_kgs} UP_KR=16
                          UP_ACT=1)
    q4_set_kernel(residual_hyper_up_mix_M32_Q8_B_KR16_A${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                  DEFINES ${CTRL_DEFINES} M=32 ${_hd} UP_DOWN=${LOW} UP_INJECT=0 UP_I8=1 UP_BLK=1 UP_KSL=${_kgs} UP_KR=16
                          UP_ACT=1)
    foreach(N ${_dr} ${LOW})
      q4_set_kernel(residual_hyper_down_i8_M32_N${N}_KS32_A_R8${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                    DEFINES ${CTRL_DEFINES} M=32 ${_hd} HC_DOWN_I8=${N} DN_KS=32 DN_MR=8 DN_ACT=1
                    INTERNAL_OPTIONS -cl-intel-no-prera-scheduling)
    endforeach()
    q4_set_kernel(residual_step_gated_head_M32${_gs}${_sig} SOURCE ${PREP_CL} DEFINES M=32 ${_sigd} ${_gh})
  endif()

  # --- the prompt pass (one card, `l0` and `l0-int8`) and its head pass at the chunk widths ---------------------------
  foreach(C IN LISTS CHUNKS)
    if(E GREATER 0)
      q4_set_kernel(residual_hyper_combine_norm_M${C}_Y${_h}_MOE SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                    DEFINES ${CTRL_DEFINES} M=${C} ${_hd} HC_SRC=2 HC_NORM=1 HC_MOE_K=${K})
    endif()
    # the combines writing the rows' rstd for the norm folded into the GEMMs' loads (_RS; where the down takes the
    # tail form, kernels::residual::pf_hc_norm_load: a low rank of whole 256-column tiles)
    math(EXPR _lt "${LOW} % 256")
    if(_lt EQUAL 0 AND NOT _h STREQUAL "")
      if(E GREATER 0)
        q4_set_kernel(residual_hyper_combine_norm_M${C}_Y${_h}_MOE_RS SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                      DEFINES ${CTRL_DEFINES} M=${C} ${_hd} HC_SRC=2 HC_NORM=1 HC_MOE_K=${K} HC_RSTD=1)
      endif()
      foreach(f "E;HC_SRC=0" "S1;HC_SRC=1;SRC_S=1" "X;HC_SRC=3" "Y;HC_SRC=2")
        list(POP_FRONT f _tag)
        if(_tag STREQUAL "Y" AND NOT E GREATER 0)
          continue()
        endif()
        q4_set_kernel(residual_hyper_combine_norm_M${C}_${_tag}${_h}_RS SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                      DEFINES ${CTRL_DEFINES} M=${C} ${_hd} ${f} HC_NORM=1 HC_RSTD=1)
      endforeach()
    endif()
    if(NOT _h STREQUAL "")
      q4_set_kernel(residual_hyper_combine_norm_M${C}_E${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                    DEFINES ${CTRL_DEFINES} M=${C} ${_hd} HC_SRC=0 HC_NORM=1)
      q4_set_kernel(residual_hyper_combine_norm_M${C}_S1${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                    DEFINES ${CTRL_DEFINES} M=${C} ${_hd} HC_SRC=1 SRC_S=1 HC_NORM=1)
      q4_set_kernel(residual_hyper_combine_norm_M${C}_X${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                    DEFINES ${CTRL_DEFINES} M=${C} ${_hd} HC_SRC=3 HC_NORM=1)
      if(E GREATER 0)
        q4_set_kernel(residual_hyper_combine_norm_M${C}_Y${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                      DEFINES ${CTRL_DEFINES} M=${C} ${_hd} HC_SRC=2 HC_NORM=1)
        q4_set_kernel(residual_hyper_combine_norm_M${C}_Y_NN${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                      DEFINES ${CTRL_DEFINES} M=${C} ${_hd} HC_SRC=2 HC_NORM=0)
      else()   # the dense MLP's down slab (one slice), without the norm: the head pass's R
        q4_set_kernel(residual_hyper_combine_norm_M${C}_S1_NN${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                      DEFINES ${CTRL_DEFINES} M=${C} ${_hd} HC_SRC=1 SRC_S=1 HC_NORM=0)
      endif()
      if(C EQUAL 4096)   # the kernels test's --bench-hc-norm: the 256-lane twins (HC_SG 0)
        foreach(f "E;HC_SRC=0;HC_NORM=1" "S1;HC_SRC=1;SRC_S=1;HC_NORM=1" "X;HC_SRC=3;HC_NORM=1" "Y;HC_SRC=2;HC_NORM=1"
                  "Y_NN;HC_SRC=2;HC_NORM=0")
          list(POP_FRONT f _tag)
          q4_set_test_kernel(residual_hyper_combine_norm_M${C}_${_tag}${_h}_W256 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                             DEFINES ${CTRL_DEFINES} M=${C} ${_hd} ${f} HC_SG=0)
        endforeach()
      endif()
      # the head pass's up-mix (the _R form) and the chunk walk's on the matrix engine
      q4_set_kernel(residual_hyper_up_mix_M${C}_I_D${_pld}_R4C64_Q8${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                    DEFINES ${CTRL_DEFINES} M=${C} ${_hd} UP_DOWN=${_pld} UP_INJECT=1 UP_ROWS=4 UP_COLS=64 UP_I8=1)
      q4_set_kernel(residual_hyper_up_gemm_M${C}_D${_pld}${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                    DEFINES ${CTRL_DEFINES} M=${C} ${_hd} UP_GEMM=${_pld} UP_ROW_I8=1)
      # residual_hyper_up_fin also storing x's fp32 rows (FIN_F32), and each row's 64-column groups quantised from them
      # (FIN_Q64) - fp32_operands.h
      q4_set_moe_kernel(residual_hyper_up_gemm_M${C}_D${_pld}${_h}_F32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                        DEFINES ${CTRL_DEFINES} M=${C} ${_hd} UP_GEMM=${_pld} UP_ROW_I8=1 FIN_F32=1)
      q4_set_moe_kernel(residual_hyper_up_gemm_M${C}_D${_pld}${_h}_F32_Q64 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                        DEFINES ${CTRL_DEFINES} M=${C} ${_hd} UP_GEMM=${_pld} UP_ROW_I8=1 FIN_F32=1 FIN_Q64=1)
    endif()
  endforeach()
  if(NOT _h STREQUAL "")
    q4_set_kernel(residual_hyper_slab_i8_N${_dr}${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl DEFINES ${CTRL_DEFINES} ${_hd} HC_SLAB_I8=${_dr})
  endif()
endfunction()

function(add_residual_shape_set_tp HIDDEN LOW QH KVH GK GV E K INTER PLEH SILU MR)
  q4_shape_set_tp_widths()

  # --- the decode (M 1) and verify (M 1..4) lists ---------------------------------------------------------------------
  # the linears and the head's half on linear_rows at every M, as the 8- and 16-row lists (GEMM_SM_Q4SETS_TP16's rows and
  # GEMM_SM_Q4_TP_HEAD's: the linear_rows block builds them), o_proj / out_proj with the send into the one-slice landing
  foreach(MM IN LISTS ROWS)
    q4_tp_kernel(residual_step_gated_head_M${MM}${_gs}${_sig} SOURCE ${PREP_CL} DEFINES M=${MM} ${_sigd} ${_gh})
    # cards_step_sum after the send-folded linear_rows (each card's one slice, card 0's first, over the 16-row landing as the
    # wide lists') and the combine of that one slice
    q4_tp_kernel(residual_hyper_combine_norm_M${MM}_S1${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                 DEFINES ${CTRL_DEFINES} M=${MM} ${_hd} HC_SRC=1 SRC_S=1 HC_NORM=1)
  endforeach()

  # --- the 16-row list a card (Flash-Next's tp 16-row block at the set's card) and the drafter's 8-row lists (M 5..8,
  # Flash-Next's tp 8-row block at the set's card): GDN, attention, the MoE's union read with its schedule at the half
  # width and the card's own combine, the [M][2 x hidden] crossing (fold groups 2 hidden / 128), cards_step_sum over the
  # send-folded linear_rows's one slice, the head's half - the crossings over the 16-row list's landings (TP_MROWS 16: a
  # list of fewer rows advances the counters of the rows it skips); the linear_rows rows are GEMM_SM_Q4SETS_TP16's
  # (kernels::linear::kSmallMTuning's kSmWide16 rows). The 16-row list's QSA attention reads its ids from wide_cur (CTRL_CUR 32).
  if(B70_MTP AND B70_VERIFY_M8)
    foreach(MM 5 6 7 8 16)
      q4_tp_kernel(residual_step_gated_head_M${MM}${_gs}${_sig} SOURCE ${PREP_CL} DEFINES M=${MM} ${_sigd} ${_gh})
      # the combine of cards_step_sum's one slice at M rows (one card's 16-row list folds 8 slices: _S8)
      q4_tp_kernel(residual_hyper_combine_norm_M${MM}_S1${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                   DEFINES ${CTRL_DEFINES} M=${MM} ${_hd} HC_SRC=1 SRC_S=1 HC_NORM=1)
    endforeach()
    # q4m's 32-row list over five to eight requests (kernels::tp_wide_variants / tp_rows_variants at kTpRows):
    # every request's 4 rows at slot x 4, the per-request launches over up to 8 runs (RUNS 8, src/kernels/runs_table.h),
    # the linears linear_rows_wide's row chunk (kSmWide16W64; its send on the 32-row landing, TP_MROWS 32), the rows form's
    # MoE above, no HC tails; the replicated rows' one-card forms at 32 rows (the embedding from Control::deep_cur)
    if(Q4_SET STREQUAL "q4m")
      q4_tp_kernel(residual_step_gated_head_M32${_gs}${_sig} SOURCE ${PREP_CL} DEFINES M=32 ${_sigd} ${_gh})
      q4_tp_kernel(residual_hyper_combine_norm_M32_S1${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                   DEFINES ${CTRL_DEFINES} M=32 ${_hd} HC_SRC=1 SRC_S=1 HC_NORM=1)
      foreach(f "E;HC_SRC=0 HC_NORM=1" "Y;HC_SRC=2 HC_NORM=1")
        list(GET f 0 _t)
        list(GET f 1 _fd)
        separate_arguments(_fd UNIX_COMMAND "${_fd}")
        q4_tp_kernel(residual_hyper_combine_norm_M32_${_t}${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl DEFINES ${CTRL_DEFINES} M=32 ${_hd} ${_fd})
      endforeach()
      if(PLEH GREATER 0)   # the PLE prologue's combine without the norm, the next one's over H
        q4_tp_kernel(residual_hyper_combine_norm_M32_Y_NN${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                     DEFINES ${CTRL_DEFINES} M=32 ${_hd} HC_SRC=2 HC_NORM=0)
        q4_tp_kernel(residual_hyper_combine_norm_M32_X${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                     DEFINES ${CTRL_DEFINES} M=32 ${_hd} HC_SRC=3 HC_NORM=1)
      endif()
      math(EXPR _dr "(${LOW} + 4 + 15) / 16 * 16")   # kernels::residual::hc_down_rows
      q4_up_mix_kr_ksl(${LOW} _kgs)
      q4_tp_kernel(residual_hyper_up_mix_M32_I_Q8_B_KR16_A${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                   DEFINES ${CTRL_DEFINES} M=32 ${_hd} UP_DOWN=${_dr} UP_INJECT=1 UP_I8=1 UP_BLK=1 UP_KSL=${_kgs} UP_KR=16
                           UP_ACT=1)
      q4_tp_kernel(residual_hyper_up_mix_M32_Q8_B_KR16_A${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                   DEFINES ${CTRL_DEFINES} M=32 ${_hd} UP_DOWN=${LOW} UP_INJECT=0 UP_I8=1 UP_BLK=1 UP_KSL=${_kgs} UP_KR=16
                           UP_ACT=1)
      foreach(N ${_dr} ${LOW})
        q4_tp_kernel(residual_hyper_down_i8_M32_N${N}_KS32_A_R8${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                     DEFINES ${CTRL_DEFINES} M=32 ${_hd} HC_DOWN_I8=${N} DN_KS=32 DN_MR=8 DN_ACT=1
                     INTERNAL_OPTIONS -cl-intel-no-prera-scheduling)
      endforeach()
      q4_tp_kernel(residual_step_gated_head_M64${_gs}${_sig} SOURCE ${PREP_CL} DEFINES M=64 ${_sigd} ${_gh})
      q4_tp_kernel(residual_hyper_combine_norm_M64_S1${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                   DEFINES ${CTRL_DEFINES} M=64 ${_hd} HC_SRC=1 SRC_S=1 HC_NORM=1)
      foreach(f "E;HC_SRC=0 HC_NORM=1" "Y;HC_SRC=2 HC_NORM=1")
        list(GET f 0 _t)
        list(GET f 1 _fd)
        separate_arguments(_fd UNIX_COMMAND "${_fd}")
        q4_tp_kernel(residual_hyper_combine_norm_M64_${_t}${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl DEFINES ${CTRL_DEFINES} M=64 ${_hd} ${_fd})
      endforeach()
      if(PLEH GREATER 0)   # the PLE prologue's combine without the norm, the next one's over H
        q4_tp_kernel(residual_hyper_combine_norm_M64_Y_NN${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                     DEFINES ${CTRL_DEFINES} M=64 ${_hd} HC_SRC=2 HC_NORM=0)
        q4_tp_kernel(residual_hyper_combine_norm_M64_X${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                     DEFINES ${CTRL_DEFINES} M=64 ${_hd} HC_SRC=3 HC_NORM=1)
      endif()
      q4_tp_kernel(residual_hyper_up_mix_M64_I_Q8_B_KR16_A${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                   DEFINES ${CTRL_DEFINES} M=64 ${_hd} UP_DOWN=${_dr} UP_INJECT=1 UP_I8=1 UP_BLK=1 UP_KSL=${_kgs} UP_KR=16
                           UP_ACT=1)
      q4_tp_kernel(residual_hyper_up_mix_M64_Q8_B_KR16_A${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                   DEFINES ${CTRL_DEFINES} M=64 ${_hd} UP_DOWN=${LOW} UP_INJECT=0 UP_I8=1 UP_BLK=1 UP_KSL=${_kgs} UP_KR=16
                           UP_ACT=1)
      foreach(N ${_dr} ${LOW})
        q4_tp_kernel(residual_hyper_down_i8_M64_N${N}_KS32_A_R8${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                     DEFINES ${CTRL_DEFINES} M=64 ${_hd} HC_DOWN_I8=${N} DN_KS=32 DN_MR=8 DN_ACT=1
                     INTERNAL_OPTIONS -cl-intel-no-prera-scheduling)
      endforeach()
    endif()
  endif()
  # the fold of the two cards' partials (_S2 the mixers' fp32, _B2 the MoE's bf16; _NN without the norm) at each chunk
  # width, and the head's row (_B2 at M 1)
  q4_tp_kernel(residual_hyper_combine_norm_M1_B2${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
               DEFINES ${CTRL_DEFINES} M=1 ${_hd} HC_SRC=4 SRC_S=2 HC_NORM=1)
  # the partial sums crossing as int8 rows (mqb/fiber/ubers_meer_fiber.h): the two cards' halves added, folded by _Y
  if(E GREATER 0)
    q4_tp_bind(residual_hyper_combine_norm_M1_Y${_h})
    math(EXPR _lt "${LOW} % 256")
    foreach(C 2048 4096 8192 16384)
      q4_tp_bind(residual_hyper_combine_norm_M${C}_Y${_h})
      q4_tp_bind(residual_hyper_combine_norm_M${C}_Y_NN${_h})
      if(_lt EQUAL 0)
        q4_tp_bind(residual_hyper_combine_norm_M${C}_Y${_h}_RS)
      endif()
    endforeach()
  endif()
  foreach(C 2048 4096 8192 16384)
    foreach(src "S2 1 1" "B2 4 0")
      separate_arguments(f UNIX_COMMAND "${src}")
      list(GET f 0 tag)
      list(GET f 1 hs)
      list(GET f 2 rne)   # _S2 rounds each card's fp32 partial first: _B2's fold (residual/hyper.cl SRC_RNE)
      q4_tp_kernel(residual_hyper_combine_norm_M${C}_${tag}${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                   DEFINES ${CTRL_DEFINES} M=${C} ${_hd} HC_SRC=${hs} SRC_RNE=${rne} SRC_S=2 HC_NORM=1)
      q4_tp_kernel(residual_hyper_combine_norm_M${C}_${tag}_NN${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                   DEFINES ${CTRL_DEFINES} M=${C} ${_hd} HC_SRC=${hs} SRC_RNE=${rne} SRC_S=2 HC_NORM=0)
      math(EXPR _lt "${LOW} % 256")
      if(_lt EQUAL 0)   # the rows' rstd for the norm folded into the GEMMs' loads (kernels::residual::pf_hc_norm_load)
        q4_tp_kernel(residual_hyper_combine_norm_M${C}_${tag}${_h}_RS SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                     DEFINES ${CTRL_DEFINES} M=${C} ${_hd} HC_SRC=${hs} SRC_RNE=${rne} SRC_S=2 HC_NORM=1 HC_RSTD=1)
      endif()
      if(C EQUAL 4096)   # the kernels test's --bench-hc-norm twin
        q4_set_test_kernel(residual_hyper_combine_norm_M${C}_${tag}${_h}_W256 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/hyper.cl
                           DEFINES ${CTRL_DEFINES} M=${C} ${_hd} HC_SRC=${hs} SRC_RNE=${rne} SRC_S=2 HC_NORM=1 HC_SG=0)
      endif()
    endforeach()
  endforeach()
endfunction()

if(B70_Q4EXP)
  if("q4d" IN_LIST B70_Q4_SHAPES)
    set(Q4_SET q4d)
    add_residual_shape_set(5120 640 24 4 16 48 16 256 0 0 0 0 0 17408 4 1 0)
  endif()
  if("q4m" IN_LIST B70_Q4_SHAPES)
    set(Q4_SET q4m)
    add_residual_shape_set(2048 256 16 2 16 32 4 128 256 8 512 16 128 0 0 0 1)
    if(B70_TP)
      add_residual_shape_set_tp(2048 256 16 2 16 32 256 8 512 16 0 1)
    endif()
  endif()
endif()

# --- The runtime-M small kernels -------------------------
# as in ../CMakeLists.txt, every binary here is at Qwen3.8's shapes and
# keeps its name; another model's embedding_prompt / linear_prompt_rows_bf16 (`_D<hidden>`),
# delta_prompt_head / delta_prompt_* (`_GK<k>V<v>`) and attention_prompt_prep* / attention_prompt_composed /
# attention_prompt (`_Q<q>KV<kv>`) are named by each folder's kernels.h and
# built for those models.
set(PF_PREP_CL ${B70_KERNEL_SRC_DIR}/residual/prompt.cl)
function(add_pf_res_fold K SP G)
  add_ocloc_kernel(residual_prompt_fold_K${K}_SP${SP}_G${G} SOURCE ${PF_PREP_CL}
                   DEFINES K=${K} S_PREV=${SP} FOLD_G=${G})
endfunction()
add_pf_res_fold(5120 0 20)   # layer 0's leading norm: nothing to fold
add_pf_res_fold(5120 1 20)   # every other norm (S = 1)
add_ocloc_kernel(residual_prompt_norm_K5120_G20_W20 SOURCE ${PF_PREP_CL}
                 DEFINES K=5120 NORM_G=20 NORM_WGS=20)
# The residual fold + RMSNorm in one launch (residual/prompt_fused.cl), bitwise the pair above, at
# Qwen3.8's hidden size.
foreach(SP 0 1)
  add_ocloc_kernel(residual_prompt_fold_norm_K5120_SP${SP}_G20 SOURCE ${B70_KERNEL_SRC_DIR}/residual/prompt_fused.cl
                   DEFINES K=5120 S_PREV=${SP} FOLD_G=20)
  # the int8 prompt pass's post-attention norm with gate||up's rotation and quantisation inside, bitwise the norm
  # above then linear_prompt_int8_quant_K5120 (whose FWHT_FMA it shares)
  add_ocloc_kernel(residual_prompt_fold_norm_quant_K5120_SP${SP}_G20 SOURCE ${B70_KERNEL_SRC_DIR}/residual/prompt_fused.cl
                   DEFINES K=5120 S_PREV=${SP} FOLD_G=20 NORM_QUANT=1 FWHT_FMA=1)
endforeach()
# the tp unit's norm before gate||up on the int8 pass: residual_prompt_norm over cards_prompt_fold's sums, then the same
# rotation and quantisation, bitwise residual_prompt_norm_K5120_G20_W20 then linear_prompt_int8_quant_K5120
add_ocloc_kernel(residual_prompt_norm_quant_K5120_G20 SOURCE ${B70_KERNEL_SRC_DIR}/residual/prompt_fused.cl
                 DEFINES K=5120 FOLD_G=20 NORM_QUANT=1 FWHT_FMA=1)
# The int8 prompt pass's operands from fp32 (mqb/prefill/fp32_operands.h): the two norms above rotating and
# quantising the norm's fp32 value (NORM_F32; tests/kernels/rotq_ref.h is the reference), and `_X` also writing the
# bf16 rows (NORM_X) - the input norm before qkv||z, whose GDN a||b reads them. Additive: the lines above keep their
# command lines. `_DUMP` is test-only (RQ_DUMP: the fp32 row the rotation starts from as a last argument).
foreach(SP 0 1)
  add_ocloc_kernel(residual_prompt_fold_norm_quant_K5120_SP${SP}_G20_F32 SOURCE ${B70_KERNEL_SRC_DIR}/residual/prompt_fused.cl
                   DEFINES K=5120 S_PREV=${SP} FOLD_G=20 NORM_QUANT=1 FWHT_FMA=1 NORM_F32=1)
  add_ocloc_kernel(residual_prompt_fold_norm_quant_K5120_SP${SP}_G20_F32_X SOURCE ${B70_KERNEL_SRC_DIR}/residual/prompt_fused.cl
                   DEFINES K=5120 S_PREV=${SP} FOLD_G=20 NORM_QUANT=1 FWHT_FMA=1 NORM_F32=1 NORM_X=1)
  add_ocloc_kernel(residual_prompt_fold_norm_quant_K5120_SP${SP}_G20_F32_X_DUMP SOURCE ${B70_KERNEL_SRC_DIR}/residual/prompt_fused.cl
                   DEFINES K=5120 S_PREV=${SP} FOLD_G=20 NORM_QUANT=1 FWHT_FMA=1 NORM_F32=1 NORM_X=1 RQ_DUMP=1)
endforeach()
add_ocloc_kernel(residual_prompt_norm_quant_K5120_G20_F32 SOURCE ${B70_KERNEL_SRC_DIR}/residual/prompt_fused.cl
                 DEFINES K=5120 FOLD_G=20 NORM_QUANT=1 FWHT_FMA=1 NORM_F32=1)
add_ocloc_kernel(residual_prompt_norm_quant_K5120_G20_F32_X SOURCE ${B70_KERNEL_SRC_DIR}/residual/prompt_fused.cl
                 DEFINES K=5120 FOLD_G=20 NORM_QUANT=1 FWHT_FMA=1 NORM_F32=1 NORM_X=1)
add_ocloc_kernel(residual_prompt_norm_quant_K5120_G20_F32_X_DUMP SOURCE ${B70_KERNEL_SRC_DIR}/residual/prompt_fused.cl
                 DEFINES K=5120 FOLD_G=20 NORM_QUANT=1 FWHT_FMA=1 NORM_F32=1 NORM_X=1 RQ_DUMP=1)
add_ocloc_kernel(residual_prompt_silu_mul SOURCE ${PF_PREP_CL})

# the MTP head's KV fill during prefill. The two pre-fc norms
# write the two halves of one [C][10240] row (X_STRIDE), fc's output starts the head's
# residual stream (ZERO_RESID), and the head's bf16 linears reach linear_prompt_bf16 through an
# untiling slab kernel (linear_unpack_bf16_1024) instead of linear_unpack_int4_1024. All additive: no
# existing binary's command line changes.
if(B70_MTP)
  add_ocloc_kernel(residual_prompt_fold_K5120_SP1_G20_Z SOURCE ${PF_PREP_CL}
                   DEFINES K=5120 S_PREV=1 FOLD_G=20 ZERO_RESID=1)
  add_ocloc_kernel(residual_prompt_norm_K5120_G20_W20_X10240 SOURCE ${PF_PREP_CL}
                   DEFINES K=5120 NORM_G=20 NORM_WGS=20 X_STRIDE=10240)
  # the head's pass in fewer launches, bitwise - the gather and both pre-fc norms in one (MTP_FRONT), the
  # input norm's fold + finish in one (ZERO_RESID), and attention_step_prep over the kv heads only (KV_ONLY).
  add_ocloc_kernel(residual_prompt_fused_front_K5120_G20 SOURCE ${B70_KERNEL_SRC_DIR}/residual/prompt_fused.cl
                   DEFINES K=5120 S_PREV=0 FOLD_G=20 MTP_FRONT=1)
  add_ocloc_kernel(residual_prompt_fold_norm_K5120_SP1_G20_Z SOURCE ${B70_KERNEL_SRC_DIR}/residual/prompt_fused.cl
                   DEFINES K=5120 S_PREV=1 FOLD_G=20 ZERO_RESID=1)
endif()

foreach(_m 1 2 4 8 16)
  foreach(_n residual_step_fp32_M${_m}_W0 residual_step_fp32_M${_m}_W0_TP)
    add_paged_twin(${_n} B70_MUSE_POOL_KERNELS)
  endforeach()
endforeach()
add_paged_twin(residual_step_fp32_M4096_W0 B70_MUSE_POOL_KERNELS)
add_paged_twin(residual_step_fp32_M4096_W0_TP B70_MUSE_POOL_KERNELS)
b70_variant(residual SET inkling ROLE wide_glue NAME residual_conv_mix_H2304_W16 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/conv_mix.cl
            DEFINES H=2304 ${INK_WIDE_CTRL_DEFINES})

b70_variant(residual SET inkling ROLE glue NAME residual_conv_mix_H2304 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/conv_mix.cl
            DEFINES H=2304 ${CTRL_DEFINES})
b70_variant(residual SET inkling ROLE controller_glue NAME residual_conv_mix_H2304_CTRL
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/conv_mix.cl
            DEFINES H=2304 ${CTRL_DEFINES} INK_CONTROLLER_FUSION=1)
b70_variant(residual SET inkling_prompt ROLE prefill_glue NAME residual_conv_mix_H2304_PREFILL_BF16
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/conv_mix.cl
            DEFINES H=2304 ${CTRL_DEFINES} INK_CONTROLLER_FUSION=1 INK_PREFILL=1)
# the prompt glue whose norms also rotate and quantise their rows from the fp32 value (INK_QUANT, `_Q`: one scale a
# row; INK_G64, `_Q64`: one a 64-k group, the NVFP4 experts' rows) - the int8 prompt pass's operands from fp32. Bound
# by no table; `_DUMP` test-only.
foreach(_q "_Q;INK_QUANT=1" "_Q64;INK_QUANT=1;INK_G64=1")
  list(GET _q 0 _qt)
  list(REMOVE_AT _q 0)
  add_ocloc_kernel(residual_conv_mix_H2304_PREFILL_BF16${_qt} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/conv_mix.cl
                   DEFINES H=2304 ${CTRL_DEFINES} INK_CONTROLLER_FUSION=1 INK_PREFILL=1 ${_q})
  add_ocloc_kernel(residual_conv_mix_H2304_PREFILL_BF16${_qt}_DUMP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/conv_mix.cl
                   DEFINES H=2304 ${CTRL_DEFINES} INK_CONTROLLER_FUSION=1 INK_PREFILL=1 ${_q} RQ_DUMP=1)
endforeach()
b70_variant(residual SET inkling ROLE split_glue NAME residual_conv_mix_H2304_CTRL_SPLIT
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/conv_mix.cl
            DEFINES H=2304 ${CTRL_DEFINES} INK_CONTROLLER_FUSION=1 INK_GLUE_SPLIT=1)
b70_variant(residual SET inkling NAME residual_conv_mix_H2304_ROWS SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/conv_mix.cl
            DEFINES H=2304 ${CTRL_DEFINES} ${INK_BROW_DEFINES})
b70_variant(residual SET inkling ROLE tp_glue NAME residual_conv_mix_H2304_TP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/conv_mix.cl
            DEFINES H=2304 ${CTRL_DEFINES} INK_TP=1)
b70_variant(residual SET inkling NAME residual_conv_mix_H2304_TP_ROWS SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/conv_mix.cl
            DEFINES H=2304 ${CTRL_DEFINES} INK_TP=1 ${INK_BROW_DEFINES})
# The tp prompt pass: the glue at the card's k / v width with the all-reduce's sum, the 12 q / 4 kv head prep and
# flash (their PAIR forms, as one card binds), the experts' GEMMs at 576 columns (gate || up N 1,152, down K 576),
# the SwiGLU at 48-wide work-groups and the combine that stops at the card's part of the sum, the int8 pass's K 1,536
# rotation (o_proj's card half).
b70_variant(residual SET inkling_prompt ROLE tp_prefill_glue NAME residual_conv_mix_H2304_PREFILL_BF16_TP
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/conv_mix.cl
            DEFINES H=2304 ${CTRL_DEFINES} INK_CONTROLLER_FUSION=1 INK_PREFILL=1 INK_TP=1)
# the card's glue quantising its norms' rows from the fp32 value (INK_QUANT / INK_G64, as one card's); bound by no
# table, `_DUMP` test-only
foreach(_q "_Q;INK_QUANT=1" "_Q64;INK_QUANT=1;INK_G64=1")
  list(GET _q 0 _qt)
  list(REMOVE_AT _q 0)
  add_ocloc_kernel(residual_conv_mix_H2304_PREFILL_BF16_TP${_qt} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/conv_mix.cl
                   DEFINES H=2304 ${CTRL_DEFINES} INK_CONTROLLER_FUSION=1 INK_PREFILL=1 INK_TP=1 ${_q})
  add_ocloc_kernel(residual_conv_mix_H2304_PREFILL_BF16_TP${_qt}_DUMP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/conv_mix.cl
                   DEFINES H=2304 ${CTRL_DEFINES} INK_CONTROLLER_FUSION=1 INK_PREFILL=1 INK_TP=1 ${_q} RQ_DUMP=1)
endforeach()
set(LFM3_ROWS 65536)
set(LFM3_HEADS Q_HEADS=16 KV_HEADS=4 HD=128)
b70_variant(residual SET lfm3 ROLE fold 0 NAME residual_prompt_fold_K2048_SP0_G16 BUILD_IF B70_LFM3
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/prompt.cl DEFINES K=2048 S_PREV=0 FOLD_G=16)
b70_variant(residual SET lfm3 ROLE fold 1 NAME residual_prompt_fold_K2048_SP1_G16_Z BUILD_IF B70_LFM3
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/prompt.cl DEFINES K=2048 S_PREV=1 FOLD_G=16 ZERO_RESID=1)
b70_variant(residual SET lfm3 ROLE norm NAME residual_step_window_norm_M${LFM3_ROWS}_K2048_G16_W16 BUILD_IF B70_LFM3
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/step_window.cl DEFINES M=${LFM3_ROWS} K=2048 NORM_G=16 NORM_WGS=16 KOL_EPS=1e-5f)
b70_variant(residual SET lfm3 ROLE post_add NAME residual_step_window_post_add_M${LFM3_ROWS}_K2048_G16 BUILD_IF B70_LFM3
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/step_window.cl DEFINES M=${LFM3_ROWS} K=2048 POST_G=16 KOL_EPS=1e-5f)
# attention_step_prep and conv: 0 over the bf16 GEMM's fp32 sums, 1 over the W8A8 GEMM's bf16 store (PART_BF16)
b70_variant(residual SET lfm3 ROLE window_prep 0 NAME residual_step_window_prep_M${LFM3_ROWS}_N3088_LD3328_Q16KV4 BUILD_IF B70_LFM3
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/step_window.cl
            DEFINES ${CTRL_DEFINES} M=${LFM3_ROWS} QKV_N=3088 QKV_LD=3328 QKV_S=1 ${LFM3_HEADS} SLIDING=0 RING=0
                    LFM3=1 KOL_EPS=1e-5f)
b70_variant(residual SET lfm3 ROLE window_prep 1 NAME residual_step_window_prep_M${LFM3_ROWS}_N3088_LD3328_Q16KV4_B16 BUILD_IF B70_LFM3
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/step_window.cl
            DEFINES ${CTRL_DEFINES} M=${LFM3_ROWS} QKV_N=3088 QKV_LD=3328 QKV_S=1 ${LFM3_HEADS} SLIDING=0 RING=0
                    LFM3=1 KOL_EPS=1e-5f PART_BF16=1)
# SEGS (a last role number of 1): several sequences one after another in one pass, each kernel that reads across rows
# stopping at a sequence's bounds (the row table `seg`, its last argument): RoPE from the sequence's first row, the
# convolution's taps zero before it, the flash's keys and key tiles within it. Each sequence's rows are its own pass's
# bytes
b70_variant(residual SET lfm3 ROLE window_prep 0 1 NAME residual_step_window_prep_M${LFM3_ROWS}_N3088_LD3328_Q16KV4_SEGS BUILD_IF B70_LFM3
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/step_window.cl
            DEFINES ${CTRL_DEFINES} M=${LFM3_ROWS} QKV_N=3088 QKV_LD=3328 QKV_S=1 ${LFM3_HEADS} SLIDING=0 RING=0
                    LFM3=1 KOL_EPS=1e-5f SEGS=1)
b70_variant(residual SET lfm3 ROLE window_prep 1 1 NAME residual_step_window_prep_M${LFM3_ROWS}_N3088_LD3328_Q16KV4_B16_SEGS BUILD_IF B70_LFM3
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/step_window.cl
            DEFINES ${CTRL_DEFINES} M=${LFM3_ROWS} QKV_N=3088 QKV_LD=3328 QKV_S=1 ${LFM3_HEADS} SLIDING=0 RING=0
                    LFM3=1 KOL_EPS=1e-5f PART_BF16=1 SEGS=1)
b70_variant(residual SET lfm3 ROLE conv 0 NAME residual_short_conv_D2048 BUILD_IF B70_LFM3
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/short_conv.cl DEFINES HIDDEN=2048 CVT=1)
b70_variant(residual SET lfm3 ROLE conv 1 NAME residual_short_conv_D2048_B16 BUILD_IF B70_LFM3
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/short_conv.cl DEFINES HIDDEN=2048 PART_BF16=1 CVT=1)
b70_variant(residual SET lfm3 ROLE conv 0 1 NAME residual_short_conv_D2048_SEGS BUILD_IF B70_LFM3
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/short_conv.cl DEFINES HIDDEN=2048 CVT=1 SEGS=1)
b70_variant(residual SET lfm3 ROLE conv 1 1 NAME residual_short_conv_D2048_B16_SEGS BUILD_IF B70_LFM3
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/short_conv.cl DEFINES HIDDEN=2048 PART_BF16=1 CVT=1 SEGS=1)
# W8A8: the convolution ending in out_proj's rotation and quantisation (CONV_QUANT, linear_prompt_int8_quant's bytes; y not
# written), at 1 or 4 sub-groups a 1024-block (HAD_SG; the pass binds 4 below 8k rows)
foreach(HS 1 4)
  b70_variant(residual SET lfm3 ROLE conv_quant ${HS} NAME residual_short_conv_quant_D2048_S${HS} BUILD_IF B70_LFM3
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/short_conv.cl
              DEFINES HIDDEN=2048 PART_BF16=1 CONV_QUANT=1 FWHT_FMA=1 HAD_SG=${HS} CVT=1)
  b70_variant(residual SET lfm3 ROLE conv_quant ${HS} 1 NAME residual_short_conv_quant_D2048_S${HS}_SEGS BUILD_IF B70_LFM3
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/short_conv.cl
              DEFINES HIDDEN=2048 PART_BF16=1 CONV_QUANT=1 FWHT_FMA=1 HAD_SG=${HS} CVT=1 SEGS=1)
endforeach()
# W8A8: the norm before a linear ending in the same rotation and quantisation (residual/prompt_fused.cl NORM_QUANT,
# KOL_NORM): layer 0's (0: the embedded residual as it is) and the sandwich + next norm (1, over the GEMM's bf16 store);
# the sandwich + next norm into bf16 x (residual_prompt_sandwich_norm: the bf16 pass over fp32 sums, W8A8's last sandwich over the
# bf16 store, _B16); bitwise the launches they replace. Each at 1 or 4 sub-groups a 1024-block (HAD_SG; the pass binds
# 4 below 1024 rows).
foreach(HS 1 4)
  b70_variant(residual SET lfm3 ROLE norm_quant 0 ${HS} NAME residual_prompt_first_norm_quant_K2048_G16_S${HS} BUILD_IF B70_LFM3
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/prompt_fused.cl
              DEFINES K=2048 S_PREV=0 FOLD_G=16 NORM_QUANT=1 FWHT_FMA=1 KOL_NORM=1 KOL_EPS=1e-5f HAD_SG=${HS})
  b70_variant(residual SET lfm3 ROLE norm_quant 1 ${HS} NAME residual_prompt_sandwich_norm_quant_K2048_G16_S${HS} BUILD_IF B70_LFM3
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/prompt_fused.cl
              DEFINES K=2048 S_PREV=1 FOLD_G=16 NORM_QUANT=1 FWHT_FMA=1 KOL_NORM=1 KOL_EPS=1e-5f SANDWICH=1 HAD_SG=${HS}
                      PART_BF16=1)
  b70_variant(residual SET lfm3 ROLE sandwich ${HS} 0 NAME residual_prompt_sandwich_norm_K2048_G16_S${HS} BUILD_IF B70_LFM3
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/prompt_fused.cl
              DEFINES K=2048 S_PREV=1 FOLD_G=16 KOL_NORM=1 KOL_EPS=1e-5f SANDWICH=1 HAD_SG=${HS})
  b70_variant(residual SET lfm3 ROLE sandwich ${HS} 1 NAME residual_prompt_sandwich_norm_K2048_G16_S${HS}_B16 BUILD_IF B70_LFM3
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/prompt_fused.cl
              DEFINES K=2048 S_PREV=1 FOLD_G=16 KOL_NORM=1 KOL_EPS=1e-5f SANDWICH=1 HAD_SG=${HS} PART_BF16=1)
endforeach()
# d1-Omni-2B's audio encoder (an LFM2: hidden 768, 8 / 4 heads x 96, a causal window of 32, a 3-tap short convolution;
# a clip is at most LFM3_AUDIO_ROWS rows) and its downsampler, the shapes the shared sources did not have:
# media/audio_conv.cl (the 3x3 stride-2 convolutions, 256 channels - conv_in with SiLU, the depthwise ones
# without), residual/short_conv.cl at 768 channels and 3 taps, residual/step_window.cl's attention prep and attention/prompt_window.cl's window walk in
# their LFM2 forms (head 96, no gate, RoPE with torch's three bf16 roundings).
set(LFM3_AUDIO_ROWS 7680)
b70_variant(residual SET lfm3 ROLE audio_short_conv NAME residual_short_conv_D768_T3 BUILD_IF B70_LFM3
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/short_conv.cl DEFINES HIDDEN=768 TAPS=3 CVT=1)
b70_variant(residual SET lfm3 ROLE audio_attn_prep NAME residual_step_window_prep_M${LFM3_AUDIO_ROWS}_N1536_Q8KV4 BUILD_IF B70_LFM3
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/step_window.cl
            DEFINES ${CTRL_DEFINES} M=${LFM3_AUDIO_ROWS} QKV_N=1536 QKV_LD=1536 QKV_S=1 Q_HEADS=8 KV_HEADS=4 HD=96
                    SLIDING=0 RING=0 LFM3=1 LFM2=1 KOL_EPS=1e-5f)
# the encoder's residual add and norm at hidden 768, three 256-column chunks a row: residual_prompt_fold (0: the downsampler's
# output as it is, 1: a linear's fp32 sums folded in) and residual_step_window_norm over a clip's rows; the projector's
# LayerNorm (media_layer_norm at 768, eps 1e-5)
b70_variant(residual SET lfm3 ROLE audio_fold 0 NAME residual_prompt_fold_K768_SP0_G3 BUILD_IF B70_LFM3
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/prompt.cl DEFINES K=768 S_PREV=0 FOLD_G=3)
b70_variant(residual SET lfm3 ROLE audio_fold 1 NAME residual_prompt_fold_K768_SP1_G3 BUILD_IF B70_LFM3
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/prompt.cl DEFINES K=768 S_PREV=1 FOLD_G=3)
b70_variant(residual SET lfm3 ROLE audio_norm NAME residual_step_window_norm_M${LFM3_AUDIO_ROWS}_K768_G3_W3 BUILD_IF B70_LFM3
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/step_window.cl DEFINES M=${LFM3_AUDIO_ROWS} K=768 NORM_G=3 NORM_WGS=3 KOL_EPS=1e-5f)

# Any number of rows in one binary
add_ocloc_kernel(residual_streams_D3072 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/residual/streams.cl DEFINES D=3072
                 DEPENDS ${_any_rows_h} OPTIONS -cl-intel-256-GRF-per-thread)
