# The binaries of linear/: matrix products, at the step's few rows and at the prompt pass's many, and their unpacked weights.
# Included by src/kernels/CMakeLists.txt, whose builders and shared settings it uses.

set(GEMV_CL ${CMAKE_CURRENT_SOURCE_DIR}/linear/step_int4.cl)
# gemv_ko_suffix(M K N S L OUT): _KO<n> where kernels::linear::gemv_ksl_ordered splits the shape's K over n sub-groups in
# order (up to 4 rows), else empty - add_gemv_variant's name and every list that binds the name
function(gemv_ko_suffix M K N S L OUT)
  set(_s "")
  if(L EQUAL 0 AND K EQUAL 2048 AND S EQUAL 1 AND M LESS_EQUAL 4 AND N EQUAL 6144)
    set(_s _KO4)
  elseif(L EQUAL 0 AND K EQUAL 2048 AND S EQUAL 1 AND M LESS_EQUAL 4 AND N EQUAL 12288)
    set(_s _KO2)
  endif()
  set(${OUT} ${_s} PARENT_SCOPE)
endfunction()
function(add_gemv_variant M K N S L)
  set(extra_defs)
  # Every M, not just M = 1: the cells are per shape, and the M loop is independent of the load geometry.
  # The variant names stay shape-only, so capture's module topology does not depend on the tuning.
  if(L EQUAL 0 AND K EQUAL 6144 AND N EQUAL 5120 AND S EQUAL 4)
    list(APPEND extra_defs GEMV_BLOCK2D=8 GEMV_DEQ_SHIFT=1)
  elseif(L EQUAL 0 AND K EQUAL 5120 AND N EQUAL 14336 AND S EQUAL 2)
    list(APPEND extra_defs GEMV_BLOCK2D=8 GEMV_DEQ_SHIFT=1)
  elseif(L EQUAL 0 AND K EQUAL 5120 AND N EQUAL 34816 AND S EQUAL 8)
    list(APPEND extra_defs GEMV_DEQ_SHIFT=1)
  elseif(L EQUAL 0 AND K EQUAL 17408 AND N EQUAL 5120 AND S EQUAL 4)
    list(APPEND extra_defs GEMV_BLOCK2D=8 GEMV_DEQ_SHIFT=1)
  elseif(L EQUAL 1 AND K EQUAL 5120 AND N EQUAL 248320 AND S EQUAL 1)
    list(APPEND extra_defs GEMV_DEQ_SHIFT=1)
  # a TP card's halves take their one-card cell's defines (the probe_tp step's ptp_gemv_* cells).
  elseif(L EQUAL 0 AND N EQUAL 5120 AND (K EQUAL 3072 OR K EQUAL 8704) AND S EQUAL 4 AND M EQUAL 1)
    list(APPEND extra_defs GEMV_BLOCK2D=8 GEMV_DEQ_SHIFT=1)
  elseif(L EQUAL 0 AND K EQUAL 5120 AND N EQUAL 7168 AND S EQUAL 2 AND M EQUAL 1)
    list(APPEND extra_defs GEMV_BLOCK2D=8 GEMV_DEQ_SHIFT=1)
  elseif(L EQUAL 0 AND K EQUAL 5120 AND N EQUAL 17408 AND S EQUAL 8 AND M EQUAL 1)
    list(APPEND extra_defs GEMV_DEQ_SHIFT=1)
  # Qwen3.8-Flash-Next's M = 1 linears, at one card's width and a tp card's halves - few work-groups
  # with long K chains, latency bound: two k-groups in flight (bitwise the one-group build), a tp card's qkv||z five.
  elseif(L EQUAL 0 AND M EQUAL 1 AND K EQUAL 2560 AND N EQUAL 8192 AND S EQUAL 1)
    list(APPEND extra_defs GEMV_BLOCK2D=8 GEMV_DEQ_SHIFT=1 GEMV_AHEAD=5)
  # Qwen3.8 tp's qkv||z (layout 1, the K split over 4 sub-groups): the same five k-groups in flight (byte-identical)
  elseif(L EQUAL 1 AND M EQUAL 1 AND K EQUAL 5120 AND N EQUAL 8192 AND S EQUAL 1)
    list(APPEND extra_defs GEMV_AHEAD=5)
  elseif(L EQUAL 0 AND M EQUAL 1 AND ((K EQUAL 2560 AND (N EQUAL 8192 OR N EQUAL 16384) AND S EQUAL 1) OR
                                      (K EQUAL 2560 AND (N EQUAL 6656 OR N EQUAL 13312) AND S EQUAL 2) OR
                                      (K EQUAL 3072 AND N EQUAL 2560 AND (S EQUAL 2 OR S EQUAL 4)) OR
                                      (K EQUAL 6144 AND N EQUAL 2560 AND (S EQUAL 4 OR S EQUAL 8))))
    list(APPEND extra_defs GEMV_BLOCK2D=8 GEMV_DEQ_SHIFT=1 GEMV_AHEAD=2)
  # Qwen4-35B-A3B's one-card M = 1 linears (bitwise): out_proj / o_proj take the 2D read, q||gate||k||v also two
  # k-groups in flight (qkv||z: the ordered K split below)
  elseif(L EQUAL 0 AND M EQUAL 1 AND K EQUAL 4096 AND N EQUAL 2048 AND S EQUAL 8)
    list(APPEND extra_defs GEMV_BLOCK2D=8 GEMV_DEQ_SHIFT=1)
  # and its tp card's halves (bitwise): the same for q||gate||k||v and out_proj / o_proj (before its send)
  elseif(L EQUAL 0 AND M EQUAL 1 AND K EQUAL 2048 AND ((N EQUAL 9216 AND S EQUAL 2) OR (N EQUAL 4608 AND S EQUAL 2) OR
                                                      (N EQUAL 2048 AND S EQUAL 4)))
    list(APPEND extra_defs GEMV_BLOCK2D=8 GEMV_DEQ_SHIFT=1 GEMV_AHEAD=2)
  endif()
  # every one-row cell takes its activations by sub_group_broadcast (GEMV_XBCAST, bitwise), but Qwen3.8's one-card
  # qkv||z (5120 x 16384 L1), which is faster without it.
  if(M EQUAL 1 AND NOT (L EQUAL 1 AND K EQUAL 5120 AND N EQUAL 16384))
    list(APPEND extra_defs GEMV_XBCAST=1)
  endif()
  set(suffix)
  # a tensor parallel card's qkv||z at every M splits each tile's K over 4 sub-groups of the work-group
  # (GEMV_KSL; kernels::linear::gemv_ksl names it _KS4)
  if(N EQUAL 8192 AND S EQUAL 1 AND ((K EQUAL 5120 AND L EQUAL 1) OR (K EQUAL 2560 AND L EQUAL 0)))
    set(suffix _KS4)
    list(APPEND extra_defs GEMV_KSL=4)
  endif()
  # Qwen4-35B-A3B's qkv||z: the same split in the unsplit chain's order (GEMV_KSL_ORDER, bitwise), with the 2D read
  # and the shift dequant, one k-group in flight (kernels::linear::gemv_ksl_ordered: _KO4 on a tp card, _KO2 on one card)
  gemv_ko_suffix(${M} ${K} ${N} ${S} ${L} _ko)
  if(_ko)
    set(suffix ${_ko})
    string(SUBSTRING ${_ko} 3 -1 _q)
    list(APPEND extra_defs GEMV_KSL=${_q} GEMV_KSL_ORDER=1 GEMV_BLOCK2D=8 GEMV_DEQ_SHIFT=1)
  endif()
  # on Qwen3.8 tp: an optional TF builds it with the crossing's cards_step_send as its tail (TP_FOLD_SEND), _TF.
  if(ARGN STREQUAL "TF")
    set(suffix _TF)
    list(APPEND extra_defs TP_FOLD_SEND=1 TP_FOLD_G=20)
  endif()
  add_ocloc_kernel(linear_step_int4_M${M}_K${K}_N${N}_S${S}_L${L}${suffix} SOURCE ${GEMV_CL}
                   DEFINES M=${M} K=${K} N=${N} S=${S} LAYOUT=${L} ${extra_defs})
endfunction()
# Muse Glimmer 1.5's M = 1 linears (linear/step_int4.cl's GEMV_FQ4: the release's scale and offset made into each bf16 weight in
# registers; model/muse15/tensors.h): q|k|v|g, o_proj, gate|up, down and lm_head, each at every split S of 1, 2, 4, 8
# that divides K / 64, plus the winning tuned variants per shape (GEMV_BLOCK2D=8, GEMV_AHEAD=2/4, GEMV_NCOL=2 on wide
# N: q|k|v|g S2 b2da4 56.6 us / 528 GB/s, o_proj S4 b2da2 26.1 us / 538 GB/s, gate|up S1 nc2a2 242.6 us / 565 GB/s,
# down S4 b2da2 121.9 us / 562 GB/s, lm_head S4 nc2a2 1266.7 us / 547 GB/s; bitwise linear_step_int4_offset in muse_gemv_test).
set(B70_MUSE_GEMV_SHAPES 6656:8704 4096:6656 6656:39936 19968:6656 6656:202048)
set(B70_MUSE_GEMV_KERNELS)
foreach(_shape IN LISTS B70_MUSE_GEMV_SHAPES)
  string(REPLACE ":" ";" _kn ${_shape})
  list(GET _kn 0 _k)
  list(GET _kn 1 _n)
  math(EXPR _g "${_k} / 64")
  foreach(_s 1 2 4 8)
    math(EXPR _r "${_g} % ${_s}")
    if(_r EQUAL 0)
      math(EXPR _gp "${_g} / ${_s}")
      set(_extra GEMV_BLOCK2D=8)
      math(EXPR _a2 "${_gp} % 2")
      if(_k EQUAL 6656 AND _n EQUAL 8704 AND _s EQUAL 2)
        list(APPEND _extra GEMV_AHEAD=4)
      elseif(_a2 EQUAL 0)
        list(APPEND _extra GEMV_AHEAD=2)
      endif()
      add_ocloc_kernel(linear_step_int4_offset_M1_K${_k}_N${_n}_S${_s} SOURCE ${GEMV_CL}
                       DEFINES M=1 K=${_k} N=${_n} S=${_s} LAYOUT=0 GEMV_FQ4=1 FQ4_SIGNED=1 GEMV_XBCAST=1 ${_extra})
      list(APPEND B70_MUSE_GEMV_KERNELS kernel_linear_step_int4_offset_M1_K${_k}_N${_n}_S${_s})
      if((_k EQUAL 6656 AND _n EQUAL 39936 AND _s EQUAL 1) OR (_k EQUAL 6656 AND _n EQUAL 202048 AND _s EQUAL 4))
        add_ocloc_kernel(linear_step_int4_offset_nc2_M1_K${_k}_N${_n}_S${_s} SOURCE ${GEMV_CL}
                         DEFINES M=1 K=${_k} N=${_n} S=${_s} LAYOUT=0 GEMV_FQ4=1 FQ4_SIGNED=1 GEMV_XBCAST=1
                                 GEMV_BLOCK2D=8 GEMV_AHEAD=2 GEMV_NCOL=2)
        list(APPEND B70_MUSE_GEMV_KERNELS kernel_linear_step_int4_offset_nc2_M1_K${_k}_N${_n}_S${_s})
      endif()
    endif()
  endforeach()
endforeach()
set_property(GLOBAL APPEND PROPERTY B70_MUSE_GEMV_KERNELS ${B70_MUSE_GEMV_KERNELS})
# Probe matrix: the five int4 shapes the 27B runs after load-time
# fusion, both layouts, S in {1,2,4,8,16}. All S divide K/64 (96, 80 and 272).
foreach(L 0 1)
  foreach(S 1 2 4 8 16)
    add_gemv_variant(1 6144 5120  ${S} ${L})
    add_gemv_variant(1 5120 14336 ${S} ${L})
    add_gemv_variant(1 5120 16384 ${S} ${L})
    add_gemv_variant(1 5120 34816 ${S} ${L})
    add_gemv_variant(1 17408 5120 ${S} ${L})
  endforeach()
endforeach()
# Test-only arithmetic/load control for tuned out/o_proj cell. It is
# never loaded by capture and therefore does not affect the runtime module
# count; gemv_test compares all 16 signed nibbles against it bit-for-bit.
add_ocloc_kernel(linear_step_int4_control_M1_K6144_N5120_S4_L0 SOURCE ${GEMV_CL}
                 DEFINES M=1 K=6144 N=5120 S=4 LAYOUT=0 GEMV_BLOCK2D=0 GEMV_DEQ_SHIFT=0)
# The sixth int4 shape, and the only one that is not per-layer: `lm_head` at
# 5120x248320, when the checkpoint ships it packed. Exactly one
# variant is built because exactly one is bindable: layout 1 is the fastest at large N, and S must be 1 for
# the capture to write straight into `logits` (model/qwen38/qwen35.h argues both).
add_gemv_variant(1 5120 248320 1 1)  # lm_head int4: 3880 work-groups, device full
# probe_gemv --tiles' cells, never bound by the engine - the production layout-1 cells (qkv||z, the int4
# head) with the tiles k-group-major (GEMV_KMAJOR), alone and with two k-groups in flight. `_KM` / `_KM_A2`.
add_ocloc_kernel(linear_step_int4_M1_K5120_N16384_S1_L1_KM SOURCE ${GEMV_CL}
                 DEFINES M=1 K=5120 N=16384 S=1 LAYOUT=1 GEMV_KMAJOR=1)
add_ocloc_kernel(linear_step_int4_M1_K5120_N16384_S1_L1_KM_A2 SOURCE ${GEMV_CL}
                 DEFINES M=1 K=5120 N=16384 S=1 LAYOUT=1 GEMV_KMAJOR=1 GEMV_AHEAD=2)
add_ocloc_kernel(linear_step_int4_M1_K5120_N248320_S1_L1_KM SOURCE ${GEMV_CL}
                 DEFINES M=1 K=5120 N=248320 S=1 LAYOUT=1 GEMV_DEQ_SHIFT=1 GEMV_KMAJOR=1)
add_ocloc_kernel(linear_step_int4_M1_K5120_N248320_S1_L1_KM_A2 SOURCE ${GEMV_CL}
                 DEFINES M=1 K=5120 N=248320 S=1 LAYOUT=1 GEMV_DEQ_SHIFT=1 GEMV_KMAJOR=1 GEMV_AHEAD=2)

set(GEMV_BF16_CL ${CMAKE_CURRENT_SOURCE_DIR}/linear/step_bf16.cl)
# `C` and `S` are the kernel's COLS_PER_WG (output columns per work-group) and
# KSPLIT (subgroups splitting one tile's K, merged in SLM). Both are suppressed
# from the name AND from the command line at their defaults, exactly as
# `kernels::linear::gemv_bf16_variant` suppresses them from the name -- so the two
# cannot drift. Further arguments are extra defines (BF16_DPAS=1: the dots on
# the DPAS, 8 rows an operand at every M - a verify row's sums the one-row build's; linear/step_bf16.cl).
function(add_gemv_bf16_variant M K N C S)
  set(name linear_step_bf16_M${M}_K${K}_N${N})
  set(defs M=${M} K=${K} N=${N})
  if(NOT C EQUAL 64)
    set(name ${name}_C${C})
    list(APPEND defs COLS_PER_WG=${C})
  endif()
  if(NOT S EQUAL 1)
    set(name ${name}_S${S})
    list(APPEND defs KSPLIT=${S})
  endif()
  add_ocloc_kernel(${name} SOURCE ${GEMV_BF16_CL} DEFINES ${defs} ${ARGN})
endfunction()
# The Qwen4 family's 16-row lists' bf16 GEMV at {K, N} (kernels::linear::gemv_bf16_tiling's {C, S}) as ROWG groups of G rows on
# the scalar chain, every row bitwise the 16-row build's: G so a launch holds about 64 work-groups - 2 rows at <= 8
# column work-groups, 4 at <= 20, else 8 (kernels::linear::bf16_rowg_rows). Its name (`_RGS`: the
# scalar chain's; the `_RG` builds are on the DPAS) into OUT.
function(add_gemv_bf16_rowg K N OUT)
  math(EXPR _wgs "${N} / 64")
  if(_wgs GREATER_EQUAL 32)
    set(_t "")
    set(_d "")
  else()
    math(EXPR _wgs "${N} / 16")
    set(_t _C16_S16)
    set(_d COLS_PER_WG=16 KSPLIT=16)
  endif()
  if(_wgs LESS_EQUAL 8)
    set(G 2)
  elseif(_wgs LESS_EQUAL 20)
    set(G 4)
  else()
    set(G 8)
  endif()
  set(name linear_step_bf16_M${G}_K${K}_N${N}${_t}_RGS)
  if(NOT TARGET kernel_${name})
    add_ocloc_kernel(${name} SOURCE ${GEMV_BF16_CL} DEFINES M=${G} K=${K} N=${N} ${_d} ROWG=1)
  endif()
  set(${OUT} ${name} PARENT_SCOPE)
endfunction()
add_gemv_bf16_variant(1 5120 248320 64 1)  # lm_head: 3880 work-groups, device full
add_gemv_bf16_variant(1 5120 128 64 1)     # a‖b (zero-padded 96 -> 128), 64 columns a work-group
# the int8 lm_head (W8A16, quantised at load; linear/step_int8.cl). linear_step_bf16's
# lm_head tiling, fixed in the source; M is the whole variant space (M = 2..4 below).
set(GEMV_I8W_CL ${CMAKE_CURRENT_SOURCE_DIR}/linear/step_int8.cl)
# the int8 output heads' tiles in k-major order. ONE switch for the loader and every reader:
# mqb::loader::kInt8HeadKMajor and mqb::loader::kInt8HeadWidths (src/mqb/loader/forms/int8_rows.h), read here, so a build reading a
# tensor of a head width gets GEMV_KMAJOR=1 exactly when the loader writes that tensor k-major (linear_step_int8,
# linear_rows_int8, drafter_rerank; every other int8 tiled tensor stays n-major). Global properties: tools/probe calls
# add_gemm_sm_variant from its own directory scope.
file(STRINGS ${CMAKE_CURRENT_SOURCE_DIR}/../mqb/loader/forms/int8_rows.h _i8_km_line
     REGEX "^inline constexpr bool kInt8HeadKMajor = (true|false);")
file(STRINGS ${CMAKE_CURRENT_SOURCE_DIR}/../mqb/loader/forms/int8_rows.h _i8_widths_line
     REGEX "^inline constexpr uint32_t kInt8HeadWidths\\[\\] = {[0-9, ]+};")
file(STRINGS ${CMAKE_CURRENT_SOURCE_DIR}/../mqb/loader/forms/int8_rows.h _i8_block_line
     REGEX "^inline constexpr uint32_t kInt8HeadKBlock = [0-9]+;")
if(NOT _i8_km_line OR NOT _i8_widths_line OR NOT _i8_block_line)
  message(FATAL_ERROR
          "src/mqb/loader/forms/int8_rows.h: kInt8HeadKMajor / kInt8HeadWidths / kInt8HeadKBlock not found")
endif()
string(REGEX REPLACE "^.*= {" "" _i8_widths "${_i8_widths_line}")   # past "uint32_t"
string(REGEX MATCHALL "[0-9]+" _i8_widths "${_i8_widths}")
string(REGEX REPLACE "^.*= ([0-9]+).*$" "\\1" _i8_block "${_i8_block_line}")
if(_i8_km_line MATCHES "true")
  set_property(GLOBAL PROPERTY B70_I8_KMAJOR_WIDTHS ${_i8_widths})
  set_property(GLOBAL PROPERTY B70_I8_KMAJOR_BLOCK ${_i8_block})
endif()
# Extra arguments are further defines of the one variant (Inkling's reads ahead below).
function(add_gemv_i8w_variant M K N)
  i8_order_defs(${N} km)
  add_ocloc_kernel(linear_step_int8_M${M}_K${K}_N${N} SOURCE ${GEMV_I8W_CL} DEFINES M=${M} K=${K} N=${N} ${km} ${ARGN})
endfunction()
add_gemv_i8w_variant(1 5120 248320)
# probe_gemv --tiles' head cells, never bound by the engine: steps k-major (_KM), with four reads in flight
# (_KM_A4), and four in flight in the n-major order (_A4) to tell the two apart. The same three for linear_step_bf16's head.
foreach(v "KM;GEMV_KMAJOR=1" "KM_A4;GEMV_KMAJOR=1;GEMV_AHEAD=4" "A4;GEMV_AHEAD=4")
  list(GET v 0 tag)
  list(SUBLIST v 1 -1 defs)
  add_ocloc_kernel(linear_step_int8_M1_K5120_N248320_${tag} SOURCE ${GEMV_I8W_CL} DEFINES M=1 K=5120 N=248320 ${defs})
  add_ocloc_kernel(linear_step_bf16_M1_K5120_N248320_${tag} SOURCE ${GEMV_BF16_CL} DEFINES M=1 K=5120 N=248320 ${defs})
endforeach()
# a‖b as the runtime binds it (kernels::linear::gemv_bf16_tiling): 8 work-groups of 16 K-slice subgroups = 128 threads, so the
# launch fills enough of the card to read its 1.31 MB in about 5 us. The `{64, 1}` build above is its reference --
# gemv_bf16_test runs both over one set of inputs and holds their outputs to the
# reference tolerance, which is the bar a reordered sum gets. On the DPAS like its verify-row twins (M = 2..8 below).
add_gemv_bf16_variant(1 5120 128 16 16 BF16_DPAS=1)
if(B70_MTP)
  foreach(MM 2 3 4)
    add_gemv_bf16_variant(${MM} 5120 248320 64 1)  # lm_head (bf16)
    add_gemv_bf16_variant(${MM} 5120 128 16 16 BF16_DPAS=1)    # a||b
  endforeach()
  # The MTP head's own linears at M = 1, bf16 (draft-step cost, timed in
  # isolation by probe_verify_m): fc, q||k||v, o, gate||up, down. All N >= 2048,
  # so the default {64, 1} tiling (kernels::linear::gemv_bf16_tiling). fc and q||k||v on the DPAS, as their KV-fill rows.
  add_gemv_bf16_variant(1 10240 5120 64 1 BF16_DPAS=1)
  add_gemv_bf16_variant(1 5120 14336 64 1 BF16_DPAS=1)
  add_gemv_bf16_variant(1 6144 5120 64 1)
  add_gemv_bf16_variant(1 5120 34816 64 1)
  add_gemv_bf16_variant(1 17408 5120 64 1)
endif()

if(B70_MTP)
  foreach(MM 1 2 3 4)
    if(NOT MM EQUAL 1)
      add_gemv_bf16_variant(${MM} 10240 5120 64 1 BF16_DPAS=1)   # fc
      add_gemv_bf16_variant(${MM} 5120 14336 64 1 BF16_DPAS=1)   # q||k||v
    endif()
  endforeach()
endif()
if(B70_VERIFY_M8 AND B70_MTP)
  # M = 16: wide list (its own ids, argmax and attention in its block below) shares the rest.
  foreach(MM 5 6 7 8 16)
    # the DPAS takes up to 8 rows: the 16-row builds keep the scalar chain (the 16-row lists bind ROWG's 8-row groups)
    if(MM LESS 16)
      set(_dpas BF16_DPAS=1)
    else()
      set(_dpas "")
    endif()
    add_gemv_bf16_variant(${MM} 5120 128 16 16 ${_dpas})    # a||b
    # the MTP head's KV fill of M rows
    add_gemv_bf16_variant(${MM} 10240 5120 64 1 ${_dpas})   # fc
    add_gemv_bf16_variant(${MM} 5120 14336 64 1 ${_dpas})   # q||k||v
  endforeach()
  # DFlash2's drafter (z-lab/Qwen3.8-27B-DFlash2's config / safetensors header: 5 layers,
  # hidden 5120, 32 q / 8 kv heads x 128, intermediate 17408, fc 25600 -> 5120, two
  # 5120 -> 1280 conv kernel projections per layer, the selector's 5120 -> 256) at M = 8
  # rows (the block of 8) in bf16; its int8 and int4 rows are linear_rows's below.
  foreach(KN "5120 6144" "4096 5120" "5120 34816" "17408 5120" "5120 1280" "5120 2048"
             "25600 5120" "5120 256")
    separate_arguments(KN)
    list(GET KN 0 _k)
    list(GET KN 1 _n)
    if(_n LESS 2048)   # kernels::linear::gemv_bf16_tiling: N / 64 < 32 work-groups -> {16, 16}
      add_gemv_bf16_variant(8 ${_k} ${_n} 16 16)
    else()
      add_gemv_bf16_variant(8 ${_k} ${_n} 64 1)
    endif()
  endforeach()
endif()
if(DFLASH_BUILT)
  add_gemv_bf16_variant(7 5120 248320 64 1)           # the full bf16 head at 7 rows
endif()

if(B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  # verify-cost-m8 probe: a||b at M = 2..8 with a wider in-work-group K split
  foreach(MM 2 3 4 5 6 7 8)
    foreach(SS 32 64)
      add_gemv_bf16_variant(${MM} 5120 128 16 ${SS})
    endforeach()
  endforeach()
  foreach(MM 5 6 8)
    add_gemv_bf16_variant(${MM} 5120 248320 64 1)
  endforeach()
endif()
if(B70_Q4M)
  add_gemv_variant(1 2048 9216 2 0)     # q||k||v int4  S2 L0
  add_gemv_bf16_variant(1 2048 128 16 16)
  add_gemv_bf16_variant(1 2048 272 16 16)
  add_gemv_bf16_variant(1 2048 248320 64 1)
  add_gemv_i8w_variant(1 2048 248320)
endif()
if(B70_TP)
  add_gemv_variant(1 5120 8192 1 1)     # qkv||z, a card's heads (the decode lists' one row: linear_rows, gemv_test's)
  add_gemv_variant(1 5120 7168 2 0)     # q||k||v
  add_gemv_variant(1 5120 17408 8 0)    # gate||up, the card's half
  add_gemv_variant(1 3072 5120 4 0)     # out_proj, o_proj: the card's K rows
  add_gemv_variant(1 8704 5120 4 0)     # down
  # what the folded lists bind - out_proj / o_proj with the folded cards_step_send as its tail (the plain S4 pair is
  # tp_fold_send_test's control; down binds linear_rows's _tf at one row, kernels::linear::pool_plain_tuning)
  add_gemv_variant(1 3072 5120 4 0 TF)
  add_gemv_i8w_variant(1 5120 124160)   # the int8 head's vocabulary half (the prompt pass's last row)
  foreach(n linear_step_int4_M1_K5120_N8192_S1_L1_KS4 linear_step_int4_M1_K5120_N7168_S2_L0 linear_step_int4_M1_K5120_N17408_S8_L0
          linear_step_int4_M1_K3072_N5120_S4_L0 linear_step_int4_M1_K8704_N5120_S4_L0 linear_step_int4_M1_K3072_N5120_S4_L0_TF
          linear_step_int8_M1_K5120_N124160)
    b70_variant(linear SET tp NAME ${n})
  endforeach()
endif()

if(B70_MTP AND B70_VERIFY_M8)
  add_gemv_bf16_variant(16 5120 128 16 64)       # a||b, the K split of the lists at M >= 5
endif()

if(B70_MTP AND B70_VERIFY_M8)
  foreach(MM ${DEEP_W})
    if(MM EQUAL 32)
      add_gemv_bf16_variant(${MM} 5120 128 16 16)  # a||b (at 64 rows: two 32-row launches)
    endif()
  endforeach()
  # The 16-, 32- and 64-row lists' bf16 GEMVs (a||b, the MTP head's fc and q||k||v) in one launch each, rows
  # in groups of 8 on grid dimension 0 (ROWG), on the DPAS - every row bitwise the one-row builds'.
  add_ocloc_kernel(linear_step_bf16_M8_K5120_N128_C16_S16_RG SOURCE ${GEMV_BF16_CL}
                   DEFINES M=8 K=5120 N=128 COLS_PER_WG=16 KSPLIT=16 ROWG=1 BF16_DPAS=1)
  add_ocloc_kernel(linear_step_bf16_M8_K10240_N5120_RG SOURCE ${GEMV_BF16_CL} DEFINES M=8 K=10240 N=5120 ROWG=1 BF16_DPAS=1)
  add_ocloc_kernel(linear_step_bf16_M8_K5120_N14336_RG SOURCE ${GEMV_BF16_CL} DEFINES M=8 K=5120 N=14336 ROWG=1 BF16_DPAS=1)
endif()
add_ocloc_kernel(linear_prompt_int4_offset_A8_B1_S4 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/prompt_int4_offset.cl
                 DEFINES NA=8 NB=1 SN=4 PFD=2 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(linear_prompt_int8_int4_offset_RG8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/prompt_int8_int4_offset.cl
                 DEFINES RASTER_G=8 OPTIONS -cl-intel-256-GRF-per-thread)
# Muse Glimmer 1.5 small-M XMX DPAS linear kernels and DFlash 2 drafter binaries (meta-models/Muse-Glimmer-1.5-30B-INT4-assistant,
# block 16, 5 sliding layers, hidden 6656, 32 / 8 heads x 128, intermediate 19968, fractional_q4 g256 linears + bf16 conv/selector).
add_ocloc_kernel(linear_rows_int4_offset SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/rows_int4_offset.cl
                 DEFINES FQ_KS=4 MAX_M=16 USE_16R=1 PACK_U16=1)
add_ocloc_kernel(linear_rows_int4_offset_M8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/rows_int4_offset.cl
                 DEFINES FQ_KS=4 MAX_M=8 USE_16R=0 PACK_U16=0 SKIP_BF16=1)
add_ocloc_kernel(linear_rows_int4_offset_KS3_M8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/rows_int4_offset.cl
                 DEFINES FQ_KS=3 MAX_M=8 USE_16R=0 PACK_U16=0 SKIP_BF16=1)
add_ocloc_kernel(linear_rows_int4_offset_KS3_M16 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/rows_int4_offset.cl
                 DEFINES FQ_KS=3 MAX_M=16 USE_16R=1 PACK_U16=1 SKIP_BF16=1)

set_property(GLOBAL APPEND PROPERTY B70_MUSE_DFLASH_KERNELS kernel_linear_rows_int4_offset
                                                            kernel_linear_rows_int4_offset_M8
                                                            kernel_linear_rows_int4_offset_KS3_M8
                                                            kernel_linear_rows_int4_offset_KS3_M16)

# Flash-Next's linears at MM rows; the int4 ones past one row are linear_rows's below
function(add_linear_decode_rows MM)
  if(MM EQUAL 1)
    add_gemv_variant(1 2560 16384 1 0)              # qkv||z int4                     S1 L0 (fixed)
    add_gemv_variant(1 2560 13312 2 0)              # q||gate||k||v int4                          S2 L0
    add_gemv_variant(1 6144 2560 8 0)               # out_proj / o_proj int4          S8 L0
  endif()
  add_gemv_i8w_variant(${MM} 2560 248320)           # lm_head int8 (past one row: a draft step over several requests)
  add_gemv_bf16_variant(${MM} 6144 2560 64 1)       # the MTP head's o_proj bf16 (at M rows: a draft step over several requests)
  add_gemv_bf16_variant(${MM} 2560 128 16 16)       # a||b {16, 16}
  add_gemv_bf16_variant(${MM} 2560 13312 64 1)      # the MTP head's q||gate||k||v bf16
  # the HC down || block_inject (324 rows used) and the final mixer's down in bf16: the kernels test's comparison for
  # the int8 form the lists bind
  add_gemv_bf16_variant(${MM} 10240 336 16 16)
  add_gemv_bf16_variant(${MM} 10240 320 16 16)
  add_gemv_bf16_variant(${MM} 2560 640 16 16)       # the indexer's index_qk_proj
  add_gemv_bf16_variant(${MM} 2560 528 16 16)       # the router (512) + shared_expert_gate (row 512), zero to 528
  add_gemv_bf16_variant(${MM} 2560 12800 64 1)      # the PLE key || value projections
  add_gemv_bf16_variant(${MM} 2560 248320 64 1)     # lm_head bf16
endfunction()

if(B70_Q4EXP)
  add_linear_decode_rows(1)
endif()

if(B70_Q4EXP AND B70_TP)
  add_gemv_variant(1 2560 8192 1 0)
  add_gemv_variant(1 2560 6656 2 0)
  add_gemv_i8w_variant(1 2560 124160)
endif()

if(B70_Q4EXP)
  # MoE-model prefill the router and a||b by linear_prompt_bf16_T0 (linear/prompt_rows_bf16_wide.cl's slabs, the folders' CMakeLists.txt) - the
  # weights re-laid as zero-padded [K][P] slabs each chunk, and the two consumers at the GEMM's row pitch P (decode's
  # experts_step_table_route keeps its).
  add_ocloc_kernel(linear_prompt_rows_bf16_wide_slab_K2560_N528_P768 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/prompt_rows_bf16_wide.cl DEFINES K=2560 N=528 ROUTE_SLAB=768)
  add_ocloc_kernel(linear_prompt_rows_bf16_wide_slab_K2560_N128_P256 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/prompt_rows_bf16_wide.cl DEFINES K=2560 N=128 ROUTE_SLAB=256)
  add_ocloc_kernel(linear_prompt_rows_bf16_D2560 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/prompt_rows_bf16.cl DEFINES K=2560 N=128 COLS_PER_WG=16 KSPLIT=16)
  add_ocloc_kernel(linear_prompt_rows_bf16_K2560_N528 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/prompt_rows_bf16.cl
                   DEFINES K=2560 N=528 COLS_PER_WG=16 KSPLIT=16)
  foreach(row "2560 16384" "2560 13312")
    separate_arguments(f UNIX_COMMAND "${row}")
    list(GET f 0 K)
    list(GET f 1 N)
    add_ocloc_kernel(linear_unpack_int4_1024_K${K}_N${N}_L0 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/unpack_int4_1024.cl DEFINES K=${K} N=${N} LAYOUT=0)
  endforeach()
  add_ocloc_kernel(linear_unpack_int4_K6144_N2560 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/unpack_int4.cl DEFINES K=6144 N=2560)   # out_proj / o_proj int4
  # the bf16 slabs: the MTP head's q||gate||k||v (its prefill pass), the indexer, the HC down||inject (336 rows,
  # a 512-column slab: the prefill kernels test's bf16 mixer form), the PLE key||value
  foreach(row "2560 13312" "2560 640" "10240 336" "2560 12800")
    separate_arguments(f UNIX_COMMAND "${row}")
    list(GET f 0 K)
    list(GET f 1 N)
    add_ocloc_kernel(linear_unpack_bf16_K${K}_N${N} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/unpack_bf16.cl
                     DEFINES K=${K} N=${N})
  endforeach()
  foreach(N 16384 13312)
    add_ocloc_kernel(linear_unpack_int4_1024_K2560_N${N}_L0_BS SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/unpack_int4_1024.cl
                     DEFINES K=2560 N=${N} LAYOUT=0 BLOCK_STORE=1)
  endforeach()
endif()

if(B70_Q4EXP AND B70_TP)
  add_ocloc_kernel(linear_unpack_int4_1024_K2560_N8192_L0 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/unpack_int4_1024.cl DEFINES K=2560 N=8192 LAYOUT=0)
  foreach(row "2560 6656" "3072 2560")
    separate_arguments(f UNIX_COMMAND "${row}")
    list(GET f 0 K)
    list(GET f 1 N)
    add_ocloc_kernel(linear_unpack_int4_K${K}_N${N} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/unpack_int4.cl
                     DEFINES K=${K} N=${N})
  endforeach()
  add_ocloc_kernel(linear_unpack_int4_1024_K2560_N8192_L0_BS SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/unpack_int4_1024.cl
                   DEFINES K=2560 N=8192 LAYOUT=0 BLOCK_STORE=1)
endif()

if(B70_Q4EXP AND B70_MTP)
  foreach(MM 1 2 3 4)
    if(MM EQUAL 4)   # the 4-row list's a||b as row groups of two (kernels::linear::ab_m_variant)
      add_gemv_bf16_rowg(2560 128 _rg)
    endif()
    add_gemv_bf16_variant(${MM} 2560 2560 64 1)   # fc_embedding / fc_hidden
    if(MM GREATER 1)
      add_linear_decode_rows(${MM})
    endif()
  endforeach()
  add_ocloc_kernel(linear_unpack_bf16_K2560_N2560 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/unpack_bf16.cl
                   DEFINES K=2560 N=2560)
endif()

if(B70_Q4EXP AND B70_MTP AND B70_VERIFY_M8)
  add_gemv_bf16_variant(16 2560 128 16 16)        # a||b
  add_gemv_bf16_variant(16 2560 640 16 16)        # the indexer
  add_gemv_bf16_variant(16 2560 528 16 16)        # the router + shared expert gate
  add_gemv_bf16_variant(16 2560 12800 64 1)       # the PLE key || value
  add_gemv_bf16_variant(16 2560 2560 64 1)        # the head's fc_embedding
  add_gemv_bf16_variant(16 2560 13312 64 1)       # the head's q||gate||k||v
  add_gemv_bf16_variant(16 2560 248320 64 1)      # lm_head bf16 (the int8 one: linear_rows_int8)
  # the list binds each as row groups (ROWG); the 16-row builds above are gemv_bf16_test's reference
  foreach(_kn "2560 128" "2560 640" "2560 528" "2560 12800" "2560 2560" "2560 13312" "2560 248320")
    separate_arguments(_kn)
    list(GET _kn 0 _k)
    list(GET _kn 1 _n)
    add_gemv_bf16_rowg(${_k} ${_n} _rg)
  endforeach()
endif()

if(B70_Q4EXP AND B70_MTP AND B70_VERIFY_M8)
  set(_q4e "")
  macro(_q4e_bf16 M K N C S)   # linear_step_bf16 reads no Control: a build another block made is shared
    set(_n linear_step_bf16_M${M}_K${K}_N${N})
    if(NOT ${C} EQUAL 64)
      set(_n ${_n}_C${C})
    endif()
    if(NOT ${S} EQUAL 1)
      set(_n ${_n}_S${S})
    endif()
    if(NOT TARGET kernel_${_n})
      add_gemv_bf16_variant(${M} ${K} ${N} ${C} ${S})
    endif()
    list(APPEND _q4e kernel_${_n})
  endmacro()
  foreach(MM 5 6 7 8)
    _q4e_bf16(${MM} 2560 128 16 16)       # a||b
    if(MM EQUAL 6 OR MM EQUAL 8)   # one card's 4..8-row lists run a||b as row groups of two (kernels::linear::ab_m_variant)
      add_gemv_bf16_rowg(2560 128 _rg)
      list(APPEND _q4e kernel_${_rg})
    endif()
    _q4e_bf16(${MM} 2560 640 16 16)       # the indexer
    _q4e_bf16(${MM} 2560 528 16 16)       # the router + shared expert gate
    _q4e_bf16(${MM} 2560 12800 64 1)      # the PLE key || value
    _q4e_bf16(${MM} 2560 248320 64 1)     # lm_head bf16 (the int8 one: linear_rows_int8)
    _q4e_bf16(${MM} 2560 2560 64 1)       # the head's fc_embedding (the head's pass)
    _q4e_bf16(${MM} 2560 13312 64 1)      # the head's q||gate||k||v (the head's pass)
  endforeach()
  set_property(GLOBAL APPEND PROPERTY B70_Q4EXP_EIGHT_KERNELS ${_q4e})
endif()

if(B70_Q4EXP AND B70_TP AND B70_MTP AND B70_VERIFY_M8)
  set(_q4te "")
  foreach(MM 5 6 7 8)
    list(APPEND _q4te kernel_linear_rows_M${MM}_K2560_N8192_S1_L0_ko_mg_b2d kernel_linear_rows_M${MM}_K2560_N6656_S2_L0_mg_g256
         kernel_linear_rows_M${MM}_K3072_N2560_S1_L0_wg_mg_tp)   # the linear_rows block below builds them
  endforeach()
  set_property(GLOBAL APPEND PROPERTY B70_Q4EXP_TP_EIGHT_KERNELS ${_q4te})
endif()
if(DFLASH_Q4_BUILT)
  # q||k||v, o, gate||up, down, fc (5 taps of 2560), the context's k||v; then the conv kernel projections and the
  # selector's at the tiny tiling (kernels::linear::gemv_bf16_tiling below N 2048)
  foreach(KN "2560 6144" "4096 2560" "2560 15360" "7680 2560" "12800 2560" "2560 2048")
    separate_arguments(KN)
    list(GET KN 0 _k)
    list(GET KN 1 _n)
    if(NOT TARGET kernel_linear_step_bf16_M8_K${_k}_N${_n})
      add_gemv_bf16_variant(8 ${_k} ${_n} 64 1)
    endif()
  endforeach()
  foreach(_n 640 256)
    if(NOT TARGET kernel_linear_step_bf16_M8_K2560_N${_n}_C16_S16)
      add_gemv_bf16_variant(8 2560 ${_n} 16 16)
    endif()
  endforeach()
  # the target's bf16 head at the 7 draft rows
  if(NOT TARGET kernel_linear_step_bf16_M7_K2560_N248320)
    add_gemv_bf16_variant(7 2560 248320 64 1)
  endif()
endif()

if(B70_Q4M AND B70_MTP)
  foreach(MM 2 3 4)
    add_gemv_bf16_variant(${MM} 2048 128 16 16)     # a||b
    add_gemv_bf16_variant(${MM} 2048 272 16 16)     # the router || shared gate
    add_gemv_bf16_variant(${MM} 2048 248320 64 1)   # lm_head (bf16)
  endforeach()
  foreach(MM 1 2 3 4)
    add_gemv_bf16_variant(${MM} 2048 9216 64 1)     # q||k||v
  endforeach()
  add_gemv_bf16_variant(1 4096 2048 64 1)           # fc
endif()

if(B70_MTP AND B70_VERIFY_M8 AND B70_KV8)
  # the MTP head's draft at M = 2..4 rows of different slots (src/model/qwen38/record.cc - every other binary
  # it binds is the verify lists' or the rows' above): the head's o, gate||up and down at M rows (bf16, the {64, 1}
  # tiling of their M = 1 twins) and the post-attention fold over o's S = 1 output.
  foreach(MM 2 3 4)
    add_gemv_bf16_variant(${MM} 6144 5120 64 1)
    add_gemv_bf16_variant(${MM} 5120 34816 64 1)
    add_gemv_bf16_variant(${MM} 17408 5120 64 1)
  endforeach()
endif()

if(B70_TP AND B70_MTP AND B70_VERIFY_M8 AND B70_KV8)
  foreach(MM 5 6 7 8)
    foreach(kn "6144 5120" "5120 34816" "17408 5120")
      separate_arguments(kn)
      list(GET kn 0 _k)
      list(GET kn 1 _n)
      if(NOT TARGET kernel_linear_step_bf16_M${MM}_K${_k}_N${_n})
        add_gemv_bf16_variant(${MM} ${_k} ${_n} 64 1)
      endif()
      b70_variant(linear SET tp NAME linear_step_bf16_M${MM}_K${_k}_N${_n})
    endforeach()
  endforeach()
endif()

if(B70_Q4M AND B70_MTP AND B70_VERIFY_M8 AND B70_KV8)
  foreach(MM 5 6 7 8)
    add_gemv_bf16_variant(${MM} 2048 128 16 16)     # a||b
    add_gemv_bf16_variant(${MM} 2048 272 16 16)     # the router || shared gate
    add_gemv_bf16_variant(${MM} 2048 248320 64 1)   # lm_head (bf16)
    add_gemv_bf16_variant(${MM} 2048 9216 64 1)     # the MTP head's q||k||v
  endforeach()
endif()

# --- the small-M GEMM (linear/rows.cl) ---
# Every list
# a list of M >= 2 rows binds these in place of linear_step_int4 / linear_step_int8 (kernels::linear::int4_linear_variant) for
# the shapes of kernels::linear::kSmallMTuning (src/kernels/kernels.h) - ONE row per shape, whose knobs are spelled into the
# name, so a row and a line here that disagree are a missing file at capture (gemm_sm_names_test holds the two
# together on any host). Rows: M = 2..8 (the MTP / lookup verify lists 2..4, DFlash's tap verify 2..8, rows)
# and 16 (gemm_sm_test, the probe); the q4m shape set's hidden-2048 rows at 2..8, 16, 32 and 64 and Flash-Next's
# at 2..4 and 16; the DFlash drafter's at
# its block's 8 / draft rows' 7.
set(GEMM_SM_TARGETS "")
set(GEMM_SM_NX_TARGETS "")
# add_gemm_sm_variant(M K N S L [WG] [KO] [KO_TO m] [MG] [G256] [G256_FROM m] [B2D] [CSG n] [NT n] [PF] [XA] [NX g] [XO] [SILU]
#                     [GATE 1|2]) -
# L 2 is the int8 form (linear_rows_int8_*), S 1 there; G256_FROM m: 256 GRF from M = m on (kSmallMTuning's g256_from); CSG,
# NT, PF, XA: kSmallMTuning's cols_sg, nt, wpf, xa2d (linear/rows.cl COLS_SG, NT, WPF, XA2D; bitwise, in the name as
# _c<n>, _t<n>, _pf, _xa); L 3 MG past 8 rows ROWSUM (_rs); GATE (head/gate.h) the build with the head choice's extra argument. GEMM_SM_NAME: the
# build's name, set in the caller's scope. The
# source by its full path: tools/probe calls these helpers from its own directory scope.
function(add_gemm_sm_variant M K N S L)
  cmake_parse_arguments(G "WG;KO;MG;G256;B2D;TF;TP;AHEAD;PF;XA;XO;SILU" "GATE;KSL;G256_FROM;KO_TO;CSG;NT;NX" "" ${ARGN})
  if(G_G256_FROM AND M GREATER_EQUAL G_G256_FROM)
    set(G_G256 TRUE)
  endif()
  # KO_TO m: KO and B2D up to M = m alone (kSmallMTuning's ordered_to)
  if(G_KO_TO AND M GREATER G_KO_TO)
    set(G_KO FALSE)
    set(G_B2D FALSE)
  endif()
  set(defs M=${M} K=${K} N=${N} S=${S} LAYOUT=${L})
  set(tag "")
  set(opts "")
  # AHEAD (int8): I8_AHEAD 1, the next k-group's tiles read one iteration ahead - bitwise, so not in the name
  if(G_AHEAD)
    list(APPEND defs I8_AHEAD=1)
  endif()
  if(G_WG)
    list(APPEND defs SPLITK=1)
    string(APPEND tag _wg)
    # KSL n: the in-work-group split's K-slice sub-groups when not 8 (kSmallMTuning's wg_ksl), _wg<n>
    if(G_KSL AND NOT G_KSL EQUAL 8)
      list(APPEND defs WG_KSL=${G_KSL})
      string(APPEND tag ${G_KSL})
    endif()
  endif()
  # KO: the in-work-group split in the grid split's order (SPLITK 2, kSmallMTuning's ordered), _ko[<n>]
  if(G_KO)
    list(APPEND defs SPLITK=2)
    string(APPEND tag _ko)
    if(G_KSL AND NOT G_KSL EQUAL 8)
      list(APPEND defs WG_KSL=${G_KSL})
      string(APPEND tag ${G_KSL})
    endif()
  endif()
  if(G_MG)
    list(APPEND defs DEQ=1)
    string(APPEND tag _mg)
  endif()
  if(G_G256)
    set(opts OPTIONS -cl-intel-256-GRF-per-thread)
    string(APPEND tag _g256)
  endif()
  if(G_B2D)
    list(APPEND defs BLK2D=1)
    string(APPEND tag _b2d)
  endif()
  if(G_CSG)
    list(APPEND defs COLS_SG=${G_CSG})
    string(APPEND tag _c${G_CSG})
  endif()
  if(G_NT AND NOT G_NT EQUAL 1)
    list(APPEND defs NT=${G_NT})
    string(APPEND tag _t${G_NT})
  endif()
  if(G_PF)
    list(APPEND defs WPF=1)
    string(APPEND tag _pf)
  endif()
  if(G_XA)
    list(APPEND defs XA2D=1)
    string(APPEND tag _xa)
  endif()
  # the 2-bit form past 8 rows (magic dequant): the rows' DPAS(a, ones) sums by the binary's linear_rows_rowsum entry, read
  # by every column tile (ROWSUM, _rs; kernels::linear_rows_rowsum)
  if(L EQUAL 3 AND G_MG AND M GREATER 8)
    list(APPEND defs ROWSUM=1)
    string(APPEND tag _rs)
  endif()
  # NX g: the residual norm's finish in the activation load over the fold's g sums of squares a row (NORM_X, _nx<g>);
  # XO: the normed x written too (NORM_X_OUT, _xo); SILU: gate||up's SiLU as the epilogue (SILU_OUT, _silu) -
  # kernels::linear::gemm_sm_norm_x_variant, kept out of GEMM_SM_TARGETS in GEMM_SM_NX_TARGETS
  if(G_NX)
    list(APPEND defs NORM_X=1 NORM_G=${G_NX})
    string(APPEND tag _nx${G_NX})
  endif()
  if(G_XO)
    list(APPEND defs NORM_X_OUT=1)
    string(APPEND tag _xo)
  endif()
  if(G_SILU)
    list(APPEND defs SILU_OUT=1)
    string(APPEND tag _silu)
  endif()
  if(G_GATE)
    list(APPEND defs GATE=${G_GATE})
    string(APPEND tag _gate${G_GATE})
  endif()
  # on Qwen3.8 tp: the folded crossing's cards_step_send as the tail (TP_FOLD_SEND); not a kSmallMTuning row, so kept
  # out of GEMM_SM_TARGETS (gemm_sm_names_test) in GEMM_SM_TF_TARGETS
  if(G_TF)
    list(APPEND defs TP_FOLD_SEND=1 TP_FOLD_G=20)
    string(APPEND tag _tf)
  endif()
  # on Qwen3.8-Flash-Next tp's 16-row list: each work-group's chunk sent to the peer's 16-row landing as linear_step_int4's _TP
  # (GEMV_TP_SEND, TP_MROWS 16), _tp - a kSmallMTuning row's second build, kept out of GEMM_SM_TARGETS (the names test
  # pairs each row with its plain build)
  if(G_TP)
    list(APPEND defs GEMV_TP_SEND=1 TP_MROWS=16)
    string(APPEND tag _tp)
  endif()
  if(L EQUAL 2)
    set(name linear_rows_int8_M${M}_K${K}_N${N}${tag})
    i8_order_defs(${N} km)
    list(APPEND defs ${km})
    # a k-major head's 32 / 64-row builds (256 GRF) read the next k-group's tiles one iteration ahead
    if(km AND G_G256)
      list(APPEND defs I8_AHEAD=1)
    endif()
  else()
    set(name linear_rows_M${M}_K${K}_N${N}_S${S}_L${L}${tag})
  endif()
  set(GEMM_SM_NAME ${name} PARENT_SCOPE)
  if(NOT TARGET kernel_${name})
    add_ocloc_kernel(${name} SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/linear/rows.cl DEFINES ${defs} ${opts})
    if(G_TF)
      set(GEMM_SM_TF_TARGETS ${GEMM_SM_TF_TARGETS} kernel_${name} PARENT_SCOPE)
    elseif(G_NX)
      set(GEMM_SM_NX_TARGETS ${GEMM_SM_NX_TARGETS} kernel_${name} PARENT_SCOPE)
    elseif(NOT G_TP)
      set(GEMM_SM_TARGETS ${GEMM_SM_TARGETS} kernel_${name} PARENT_SCOPE)
    endif()
  endif()
endfunction()
# add_gemm_sm_wide_variant(M K N S L ARM [WG] [MG] [B2D]) - linear/rows_wide.cl past 16 rows; ARM rc32 (row chunks
# of 32, prefetch 1, 256 GRF), sw (one sub-group for every row, prefetch 2, 128 GRF), rc32u (rc32, the K walk unrolled by
# 2, the scale row by a block read) or rc32h (rc32u at 128 GRF, half the A operands at a time):
# kernels::linear::gemm_sm_variant's name.
function(add_gemm_sm_wide_variant M K N S L ARM)
  cmake_parse_arguments(G "WG;MG;B2D;TP" "" "" ${ARGN})
  set(defs M=${M} K=${K} N=${N} S=${S} LAYOUT=${L})
  set(tag "")
  if(G_WG)
    list(APPEND defs SPLITK=1)
    string(APPEND tag _wg)
  endif()
  if(G_MG)
    list(APPEND defs DEQ=1)
    string(APPEND tag _mg)
  endif()
  if(G_B2D)
    list(APPEND defs BLK2D=1)
    string(APPEND tag _b2d)
  endif()
  set(opts "")
  if(ARM STREQUAL "rc32")
    list(APPEND defs RC=32 PF_G=1)
    set(opts OPTIONS -cl-intel-256-GRF-per-thread)
    string(APPEND tag _rc32_pf1_g256)
  elseif(ARM STREQUAL "rc32u")
    list(APPEND defs RC=32 PF_G=1 UNR=2 SCB=1)
    set(opts OPTIONS -cl-intel-256-GRF-per-thread)
    string(APPEND tag _rc32_u2_sb_pf1_g256)
  elseif(ARM STREQUAL "rc32h")
    list(APPEND defs RC=32 PF_G=1 UNR=2 SCB=1 AHALF=1)
    string(APPEND tag _rc32_ah_u2_sb_pf1)
  else()
    list(APPEND defs SWAP=1 PF_G=2)
    string(APPEND tag _sw_pf2)
  endif()
  # TP: the tp card's 32- or 64-row list's out_proj / o_proj with the send to the peer's landing of as many rows
  # (GEMV_TP_SEND, TP_MROWS M), _tp - kept out of GEMM_SM_TARGETS as linear_rows's _tp builds
  if(G_TP)
    list(APPEND defs GEMV_TP_SEND=1 TP_MROWS=${M})
    string(APPEND tag _tp)
  endif()
  set(name linear_rows_wide_M${M}_K${K}_N${N}_S${S}_L${L}${tag})
  if(NOT TARGET kernel_${name})
    add_ocloc_kernel(${name} SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/linear/rows_wide.cl DEFINES ${defs} ${opts})
    if(NOT G_TP)
      set(GEMM_SM_TARGETS ${GEMM_SM_TARGETS} kernel_${name} PARENT_SCOPE)
    endif()
  endif()
endfunction()
# The production rows, kernels::linear::kSmallMTuning's order: "K N S L flags...".
# (S is the OUTPUT's slices: gate||up's 2x8 work-group row compiles at S 1 - kernels::linear::gemm_sm_out_s.)
set(GEMM_SM_QWEN38 "5120 16384 1 1 MG" "6144 5120 4 0 MG B2D" "5120 14336 2 0 MG B2D" "5120 34816 1 0 WG MG B2D"
                   "17408 5120 4 0 MG B2D" "5120 248320 1 2 WG")
macro(gemm_sm_rows ROWS MLIST)
  foreach(row IN LISTS ${ROWS})
    separate_arguments(f UNIX_COMMAND "${row}")
    foreach(MM IN LISTS ${MLIST})
      add_gemm_sm_variant(${MM} ${f})
    endforeach()
  endforeach()
endmacro()
set(GEMM_SM_M 2 3 4 5 6 7 8 16)
# Qwen3.8's rows also at M = 1: a several-request server's plain step (kernels::linear::kSmPool)
set(GEMM_SM_M_POOL 1 ${GEMM_SM_M})
# the row of the linear after a residual norm with its finish in the activation load (kernels::linear::gemm_sm_norm_x):
# q||k||v at one row
set(GEMM_SM_QWEN38_NX "5120 14336 2 0 MG B2D NX 20")
set(_m1 1)
if(B70_MTP)
  gemm_sm_rows(GEMM_SM_QWEN38 GEMM_SM_M_POOL)
  gemm_sm_rows(GEMM_SM_QWEN38_NX _m1)
  # The deep lists' 32 and 64 rows. The int4 rows by linear_rows_wide (linear_rows spills there), the shape
  # kernels::linear::SmallMTuning's wide_32 / wide_64 names (GEMM_SM_WIDE_32 / _64: "K N S L arm flags..."); the int8 head by
  # linear_rows_int8 at 256 GRF (its g256_from 32); gate||up's SiLU at S 1.
  if(B70_VERIFY_M8)
    set(GEMM_SM_WIDE_32 "5120 16384 1 1 rc32 MG" "6144 5120 4 0 sw MG B2D" "5120 14336 2 0 rc32 MG B2D"
                      "5120 34816 1 0 rc32 WG MG B2D" "17408 5120 4 0 rc32 MG B2D")
    set(GEMM_SM_WIDE_64 "5120 16384 1 1 rc32h MG" "6144 5120 4 0 rc32u MG B2D" "5120 14336 2 0 rc32h MG B2D"
                      "5120 34816 1 0 rc32h WG MG B2D" "17408 5120 4 0 rc32u MG B2D")
    foreach(MM 32 64)
      foreach(row IN LISTS GEMM_SM_WIDE_${MM})
        separate_arguments(f UNIX_COMMAND "${row}")
        add_gemm_sm_wide_variant(${MM} ${f})
      endforeach()
      add_gemm_sm_variant(${MM} 5120 248320 1 2 WG G256)
    endforeach()
  endif()
endif()
# Qwen3.8's one-card verify lists at M = 2..8 choose their head a step (head/gate.h): the full int8 head
# (GATE 1) or the 2-bit candidate pass (linear_rows LAYOUT 3), drafter_candidate's top 64 a row, head/candidates.cl's gather of those
# columns, the exact rescore (linear_rows_int8 at N 512 with the full head's knobs) and its argmax (GATE 2).
if(B70_MTP AND B70_VERIFY_M8 AND B70_DFLASH)
  foreach(MM 2 3 4 5 6 7 8)
    add_gemm_sm_variant(${MM} 5120 248320 1 2 WG GATE 1)
    add_gemm_sm_variant(${MM} 5120 248320 1 3 MG XA GATE 2)
    add_gemm_sm_variant(${MM} 5120 512 1 2 WG GATE 2)
    add_gemm_sm_variant(${MM} 5120 512 1 2 WG)   # the table row's own build, which gemm_sm_test runs (no gate argument)
  endforeach()
endif()
# at hidden 2048 (Qwen4-35B-A3B, the q4m shape set): the same head choice - its int8 head's own knobs (no wg), the 2-bit
# pass, the rescore at N 512 with the full head's knobs (its drafter's 8-row int8 row too); drafter_candidate's gate-2 build
# above is shared (the same vocabulary).
if(B70_Q4M AND B70_MTP AND B70_VERIFY_M8 AND B70_DFLASH)
  foreach(MM 2 3 4 5 6 7 8)
    add_gemm_sm_variant(${MM} 2048 248320 1 2 GATE 1)
    add_gemm_sm_variant(${MM} 2048 248320 1 3 MG XA GATE 2)
    add_gemm_sm_variant(${MM} 2048 512 1 2 GATE 2)
    add_gemm_sm_variant(${MM} 2048 248320 1 3 MG XA)   # the table rows' own builds, which gemm_sm_test runs
    add_gemm_sm_variant(${MM} 2048 512 1 2)
  endforeach()
endif()
# q4m's q||gate||k||v and int8 head at hidden 2048 (kernels::linear::kSmallMTuning's kSmPool rows): 1..4 (1: the one-card
# plain step), with B70_VERIFY_M8 5..8 and 16; and at 32 / 64 rows q||gate||k||v by linear_rows_wide (the arms of
# Qwen3.8's row of the same form), the head by linear_rows_int8 at 256 GRF (g256_from 32)
set(GEMM_SM_Q4M "2048 9216 2 0 MG" "2048 248320 1 2")
if(B70_Q4M AND B70_MTP)
  set(_m_q4m 1 2 3 4)
  if(B70_VERIFY_M8)
    list(APPEND _m_q4m 5 6 7 8 16)
  endif()
  gemm_sm_rows(GEMM_SM_Q4M _m_q4m)
  if(B70_VERIFY_M8)
    set(GEMM_SM_Q4M_WIDE_32 "2048 9216 2 0 rc32 MG")
    set(GEMM_SM_Q4M_WIDE_64 "2048 9216 2 0 rc32h MG")
    foreach(MM 32 64)
      foreach(row IN LISTS GEMM_SM_Q4M_WIDE_${MM})
        separate_arguments(f UNIX_COMMAND "${row}")
        add_gemm_sm_wide_variant(${MM} ${f})
      endforeach()
      add_gemm_sm_variant(${MM} 2048 248320 1 2 G256)
    endforeach()
  endif()
endif()
# the DFlash drafter's int8 linears at its block's M = 8 (kSmDraft8; the full int8 head is Qwen3.8's
# row, built at 7 above) - lists bind them.
set(GEMM_SM_DFLASH "5120 6144 1 2 WG" "4096 5120 1 2 WG" "5120 34816 1 2 WG" "17408 5120 1 2 WG" "25600 5120 1 2 WG"
                   "5120 2048 1 2 WG" "5120 1280 1 2 WG" "5120 256 1 2 WG")
set(GEMM_SM_DFLASH_INT4 "5120 6144 1 1 MG" "4096 5120 1 1 MG" "5120 34816 1 1 MG" "17408 5120 1 1 MG"
                      "25600 5120 1 1 MG" "5120 2048 1 1 MG" "5120 1280 1 1 MG" "5120 256 1 1 MG"
                      "5120 6144 4 1 MG CSG 2 NT 2 PF XA" "4096 5120 4 1 MG CSG 2 PF XA" "5120 34816 8 1 MG CSG 2 PF XA"
                      "17408 5120 4 1 MG CSG 2 NT 2 PF XA" "25600 5120 8 1 MG CSG 2 NT 2 PF XA" "5120 2048 8 1 MG XA"
                      "5120 1280 16 1 MG XA" "5120 256 16 1 MG XA")
if(B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  set(_m8 8)
  set(_m7 7)
  gemm_sm_rows(GEMM_SM_DFLASH _m8)
  gemm_sm_rows(GEMM_SM_DFLASH_INT4 _m8)
  set(GEMM_SM_DFLASH_CANDIDATE "5120 248320 1 1 MG" "5120 248320 1 3 MG XA")   # 3: 2-bit candidates (magic)
  gemm_sm_rows(GEMM_SM_DFLASH_CANDIDATE _m7)
  # the batched pass at four blocks - the grid split-K int4 rows at 32 by linear_rows_wide's row chunk
  # (kSmDraft8W), the 2-bit candidate head at its 31 rows at 256 GRF (kSmDraft7W, g256_from 31).
  foreach(row "5120 6144 4" "4096 5120 4" "5120 34816 8" "17408 5120 4" "25600 5120 8" "5120 2048 8" "5120 1280 16"
              "5120 256 16")
    separate_arguments(f UNIX_COMMAND "${row}")
    add_gemm_sm_wide_variant(32 ${f} 1 rc32 MG)
  endforeach()
  add_gemm_sm_variant(31 5120 248320 1 3 MG XA G256)
  # DSpine's 16-row block (kQwen38Spine): the grid split-K int4 rows at 16, the 2-bit candidate head at its 15 rows,
  # the code bridge's bf16 linears (read 5120 -> 1024, gate || predecessor_gate || prev 1024 -> 1536, write 512 -> 5120)
  set(_m16 16)
  set(_m15 15)
  set(GEMM_SM_DSPINE_INT4 "5120 6144 4 1 MG CSG 2 NT 2 PF XA" "4096 5120 4 1 MG CSG 2 PF XA"
                          "5120 34816 8 1 MG CSG 2 PF XA" "17408 5120 4 1 MG CSG 2 NT 2 PF XA"
                          "25600 5120 8 1 MG CSG 2 NT 2 PF XA" "5120 2048 8 1 MG XA")
  gemm_sm_rows(GEMM_SM_DSPINE_INT4 _m16)
  # the batched pass's 16 rows (kernels::drafter::kSeqsRowsHalf) also bind the conv and selector projections
  set(GEMM_SM_DFLASH_INT4_16 "5120 1280 16 1 MG XA" "5120 256 16 1 MG XA")
  gemm_sm_rows(GEMM_SM_DFLASH_INT4_16 _m16)
  set(GEMM_SM_DSPINE_CANDIDATE "5120 248320 1 3 MG XA")
  gemm_sm_rows(GEMM_SM_DSPINE_CANDIDATE _m15)
  add_gemv_bf16_variant(16 5120 1024 16 16)
  add_gemv_bf16_variant(16 1024 1536 16 16)
  add_gemv_bf16_variant(16 512 5120 64 1)
  # the lists bind 512 -> 5120 and 5120 -> 1024 as row groups (kernels::drafter::spine_bridge_rows: ROWG, 4 and 8 rows)
  add_ocloc_kernel(linear_step_bf16_M4_K512_N5120_RGS SOURCE ${GEMV_BF16_CL} DEFINES M=4 K=512 N=5120 ROWG=1)
  add_ocloc_kernel(linear_step_bf16_M8_K5120_N1024_C16_S16_RGS SOURCE ${GEMV_BF16_CL}
                   DEFINES M=8 K=5120 N=1024 COLS_PER_WG=16 KSPLIT=16 ROWG=1)
endif()
# Qwen3.8-Flash-Next's dense int4 projections and int8 head at its verify lists' M = 2..4, 5..8 and 16 (block
# builds the lists' one-row linear_step_int4; its own capture binds these at M >= 2).
set(GEMM_SM_Q4EXP "2560 16384 1 0 MG G256" "2560 13312 2 0 MG" "6144 2560 8 0 MG" "2560 248320 1 2 WG")
# the qwen4_exp shape sets' rows no other model's covers (q4d's and q4m's qkv||z and out_proj / o_proj, layout 0)
set(GEMM_SM_Q4SETS "5120 16384 1 0 MG" "6144 5120 8 0 MG" "2048 12288 1 0 MG B2D G256_FROM 16" "4096 2048 8 0 MG G256")
# a tp card's rows (kernels::linear::kSmWide16 / kSmWide16W64): Flash-Next's and q4m's, at every row count of the card's lists -
# the plain step and the verify lists at 1..4 rows, the drafter's 8-row lists, the 16-row list (and q4m's 32 below) -
# and out_proj / o_proj's build with the send (tp_wide_out_variant), so a row's bits do not depend on the list
set(GEMM_SM_Q4EXP_TP16 "2560 8192 1 0 KO KO_TO 8 MG G256_FROM 16 B2D" "2560 6656 2 0 MG G256" "3072 2560 1 0 WG MG")
set(GEMM_SM_Q4SETS_TP16 "2048 6144 1 0 KO MG G256 B2D" "2048 4608 2 0 KO MG B2D G256_FROM 16" "2048 2048 1 0 WG MG B2D")
macro(gemm_sm_tp16_rows MLIST)
  gemm_sm_rows(GEMM_SM_Q4EXP_TP16 ${MLIST})
  gemm_sm_rows(GEMM_SM_Q4SETS_TP16 ${MLIST})
  foreach(MM IN LISTS ${MLIST})   # out_proj / o_proj with the send
    add_gemm_sm_variant(${MM} 3072 2560 1 0 WG MG TP)
    add_gemm_sm_variant(${MM} 2048 2048 1 0 WG MG B2D TP)
  endforeach()
endmacro()
if(B70_Q4EXP AND B70_TP)
  set(_m1 1)   # the plain step
  gemm_sm_tp16_rows(_m1)
endif()
if(B70_Q4EXP AND B70_MTP)
  set(_m234 2 3 4)
  gemm_sm_rows(GEMM_SM_Q4EXP _m234)
  gemm_sm_rows(GEMM_SM_Q4SETS _m234)
  set(_m1 1)   # and at M = 1: the one-card plain step (kernels::linear::kSmVerify16Pool)
  gemm_sm_rows(GEMM_SM_Q4SETS _m1)
  if(B70_TP)   # a tp card's verify lists
    gemm_sm_tp16_rows(_m234)
  endif()
  if(B70_VERIFY_M8)   # the 8-row verify lists and the 16-row one (kernels::linear::kSmVerify16)
    set(_m5to16 5 6 7 8 16)
    gemm_sm_rows(GEMM_SM_Q4EXP _m5to16)
    gemm_sm_rows(GEMM_SM_Q4SETS _m5to16)
    if(B70_Q4M)   # q4m's one-card 32-row list: qkv||z and out_proj / o_proj by linear_rows_wide's row chunk, as its
      # q||gate||k||v (GEMM_SM_Q4M_WIDE_32)
      foreach(row "2048 12288 1 0 rc32 MG B2D" "4096 2048 8 0 rc32 MG")
        separate_arguments(f UNIX_COMMAND "${row}")
        add_gemm_sm_wide_variant(32 ${f})
      endforeach()
    endif()
    if(B70_TP)   # a tp card's 8-row lists and its 16-row list
      gemm_sm_tp16_rows(_m5to16)
      # and Flash-Next's and q4m's 32- and 64-row lists (kernels::linear::kSmWide16W64): linear_rows_wide's row chunk, o_proj /
      # out_proj with the send
      foreach(row "2048 6144 1 0 rc32 MG B2D" "2048 4608 2 0 rc32 MG B2D" "2048 2048 1 0 rc32 WG MG B2D"
                  "2048 2048 1 0 rc32 WG MG B2D TP" "2560 8192 1 0 rc32 MG B2D" "2560 6656 2 0 rc32 MG"
                  "3072 2560 1 0 rc32 WG MG" "3072 2560 1 0 rc32 WG MG TP")
        separate_arguments(f UNIX_COMMAND "${row}")
        add_gemm_sm_wide_variant(32 ${f})
        add_gemm_sm_wide_variant(64 ${f})
      endforeach()
    endif()
  endif()
endif()
# the int8 head's vocabulary half on a qwen4_exp tp card (Flash-Next's, q4m's) at the verify lists' 2..8 and 16 rows
# (kernels::linear::kSmallMTuning's kSmVerify16 rows)
set(GEMM_SM_Q4_TP_HEAD "2560 124160 1 2 WG" "2048 124160 1 2")
if(B70_TP)   # and at one row: the plain step (kernels::linear::kSmVerify16Pool / kSmTpPool)
  set(_m1 1)
  gemm_sm_rows(GEMM_SM_Q4_TP_HEAD _m1)
endif()
if(B70_TP AND B70_MTP)
  gemm_sm_rows(GEMM_SM_Q4_TP_HEAD GEMM_SM_M)
  if(B70_VERIFY_M8)   # q4m's and Flash-Next's at their 32- and 64-row lists (kSmTpPoolW64 / kSmVerify16PoolW64, 256
    foreach(_m 32 64)  # GRF from 32)
      add_gemm_sm_variant(${_m} 2048 124160 1 2 G256)
      add_gemm_sm_variant(${_m} 2560 124160 1 2 WG G256)
    endforeach()
  endif()
endif()
# a tensor-parallel card's shapes (model::tp_card_desc, the folded crossing) at its verify lists' M = 2..4 -
# the one-card rows' knobs for the per-card cell of each shape (linear_step_int4's S / layout, magic dequant, the 2D read where
# the one-card cell has it); gate||up keeps linear_step_int4's grid split-K (no 2x8 work-group: its SiLU is the S 8 build).
set(GEMM_SM_TP17D "5120 8192 1 1 WG MG" "5120 7168 2 0 MG B2D" "5120 17408 8 0 MG" "3072 5120 4 0 MG B2D"
                  "8704 5120 4 0 MG B2D" "5120 124160 1 2 WG")
if(B70_TP AND B70_MTP)
  set(_m2to8 2 3 4 5 6 7 8)   # M = 5..8 for a DFlash drafter's verify rows (kSmVerify8)
  set(_m1to8 1 ${_m2to8})     # M = 1: a several-request server's plain step (kernels::linear::kSmTpPool)
  gemm_sm_rows(GEMM_SM_TP17D _m1to8)
  # the row steps of 16 and 32 rows across requests (kernels::linear::kSmTpRows): linear_rows at 16, the int4 rows by linear_rows_wide
  # at 32 (the arm of the one-card row of the same form), the head's half at 32 at 256 GRF (its g256_from 32)
  if(B70_VERIFY_M8)
    set(_m16 16)
    gemm_sm_rows(GEMM_SM_TP17D _m16)
    foreach(row "5120 8192 1 1 rc32 WG MG" "5120 7168 2 0 rc32 MG B2D" "5120 17408 8 0 rc32 MG"
                "3072 5120 4 0 sw MG B2D" "8704 5120 4 0 rc32 MG B2D" "5120 17408 1 0 rc32 WG MG")
      separate_arguments(f UNIX_COMMAND "${row}")
      add_gemm_sm_wide_variant(32 ${f})
    endforeach()
    add_gemm_sm_variant(32 5120 124160 1 2 WG G256)
  endif()
  # out_proj / o_proj and down with the folded cards_step_send as their tail (capture binds these on a TP card)
  set(GEMM_SM_TP17D_TF "3072 5120 4 0 MG B2D TF" "8704 5120 4 0 MG B2D TF")
  gemm_sm_rows(GEMM_SM_TP17D_TF _m1to8)
  foreach(t ${GEMM_SM_TF_TARGETS})
    string(REGEX REPLACE "^kernel_" "" n "${t}")
    b70_variant(linear SET tp NAME ${n})
  endforeach()
endif()
# the DFlash drafter's half on a TP card at its block's 8 rows, the candidate heads' half at its 7.
set(GEMM_SM_DFLASH_TP "5120 3072 1 2 WG" "2048 5120 1 2 WG" "5120 17408 1 2 WG" "8704 5120 1 2 WG" "5120 1024 1 2 WG"
                      "5120 3072 4 1 MG PF XA" "2048 5120 4 1 MG CSG 2 PF XA" "5120 17408 8 1 MG XA" "8704 5120 4 1 MG PF XA"
                      "5120 1024 8 1 MG CSG 2 PF XA")
set(GEMM_SM_DFLASH_TP_HEAD "5120 124160 1 1 MG" "5120 124160 1 3 MG XA")
if(B70_TP AND B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  set(_m8 8)
  set(_m7 7)
  gemm_sm_rows(GEMM_SM_DFLASH_TP _m8)
  gemm_sm_rows(GEMM_SM_DFLASH_TP_HEAD _m7)
  # the batched pass at four blocks under tp: the int4 half rows at 32 by linear_rows_wide's row chunk (kSmDraft8W), the
  # 2-bit candidate head's half at its 31 rows at 256 GRF (kSmDraft7W, g256_from 31)
  foreach(row "5120 3072 4" "2048 5120 4" "5120 17408 8" "8704 5120 4" "5120 1024 8")
    separate_arguments(f UNIX_COMMAND "${row}")
    add_gemm_sm_wide_variant(32 ${f} 1 rc32 MG)
  endforeach()
  add_gemm_sm_variant(31 5120 124160 1 3 MG XA G256)
  # DSpine's halves (kSmDraft8W16 / kSmDraft7W15): the int4 half rows at its block's 16, the 2-bit candidate head's
  # half at its 15 rows
  set(GEMM_SM_DSPINE_TP_INT4 "5120 3072 4 1 MG PF XA" "2048 5120 4 1 MG CSG 2 PF XA" "5120 17408 8 1 MG XA"
                             "8704 5120 4 1 MG PF XA" "5120 1024 8 1 MG CSG 2 PF XA")
  set(_m16 16)
  gemm_sm_rows(GEMM_SM_DSPINE_TP_INT4 _m16)
  add_gemm_sm_variant(15 5120 124160 1 3 MG XA)
endif()
# Qwen3.8-Flash-Next's and Qwen4-35B-A3B's drafter under `--parallel tp`: the 2-bit candidate pass over a card's
# vocabulary half at the 7 draft rows (hidden 2560 / 2048; the whole head's knobs)
if(B70_TP AND B70_Q4EXP AND B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  add_gemm_sm_variant(7 2560 124160 1 3 MG XA)
  if(B70_Q4M)
    add_gemm_sm_variant(7 2048 124160 1 3 MG XA)
  endif()
endif()
# tests/CMakeLists.txt reads the list (gemm_sm_names_test, gemm_sm_test).
set_property(GLOBAL APPEND PROPERTY B70_GEMM_SM_KERNELS ${GEMM_SM_TARGETS})
set_property(GLOBAL APPEND PROPERTY B70_GEMM_SM_NX_KERNELS ${GEMM_SM_NX_TARGETS})
if(DSPARK_DRAFTER)
  foreach(KN "2560 3584" "2560 2560" "2560 12288" "6144 2560" "12800 2560")   # q||k||v, o, gate||up, down, fc
    separate_arguments(KN)
    list(GET KN 0 _k)
    list(GET KN 1 _n)
    if(NOT TARGET kernel_linear_step_bf16_M8_K${_k}_N${_n})
      add_gemv_bf16_variant(8 ${_k} ${_n} 64 1)
    endif()
  endforeach()
  if(NOT TARGET kernel_linear_step_bf16_M8_K2560_N1024_C16_S16)
    add_gemv_bf16_variant(8 2560 1024 16 16)               # the context's k||v rows of q||k||v
  endif()
  # the head at the 7 draft rows
  if(NOT TARGET kernel_linear_step_bf16_M7_K2560_N128000)
    add_gemv_bf16_variant(7 2560 128000 64 1)
  endif()
  if(NOT TARGET kernel_linear_step_int8_M7_K2560_N128000)
    add_gemv_i8w_variant(7 2560 128000)
  endif()
endif()
# The reused decode GEMVs, each once: a name some block already builds is that block's. kernels::linear::gemv_bf16_tiling's
# rule: {64, 1} at N / 64 >= 32 columns of work-groups, else {16, 16}.
function(q4_set_bf16 MM K N)
  if(MM EQUAL 16)   # the 16-row lists bind the row groups (add_gemv_bf16_rowg); the 16-row build is the test's reference
    add_gemv_bf16_rowg(${K} ${N} _rg)
    q4_set_bind(${_rg})
    set(_bind OFF)
  else()
    set(_bind ON)
  endif()
  math(EXPR _wgs "${N} / 64")
  if(_wgs GREATER_EQUAL 32)
    if(_bind)
      q4_set_bind(linear_step_bf16_M${MM}_K${K}_N${N})
    endif()
    if(NOT TARGET kernel_linear_step_bf16_M${MM}_K${K}_N${N})
      set(_opt)
      if(MM EQUAL 1 AND K EQUAL 2048 AND N EQUAL 10240)   # Qwen4-35B-A3B's: the pre-RA scheduler off, bitwise
        set(_opt INTERNAL_OPTIONS -cl-intel-no-prera-scheduling)
      endif()
      add_gemv_bf16_variant(${MM} ${K} ${N} 64 1 ${_opt})
    endif()
  else()
    if(_bind)
      q4_set_bind(linear_step_bf16_M${MM}_K${K}_N${N}_C16_S16)
    endif()
    if(NOT TARGET kernel_linear_step_bf16_M${MM}_K${K}_N${N}_C16_S16)
      add_gemv_bf16_variant(${MM} ${K} ${N} 16 16)
    endif()
  endif()
endfunction()
# the one-row linear_step_int4 forms: gemv_test's reference beside the linear_rows rows the lists bind
function(q4_set_gemv_one_row K N S)
  gemv_ko_suffix(1 ${K} ${N} ${S} 0 _ko)
  if(NOT TARGET kernel_linear_step_int4_M1_K${K}_N${N}_S${S}_L0${_ko})
    add_gemv_variant(1 ${K} ${N} ${S} 0)
  endif()
endfunction()
function(q4_set_i8w MM K)
  q4_set_bind(linear_step_int8_M${MM}_K${K}_N248320)
  if(NOT TARGET kernel_linear_step_int8_M${MM}_K${K}_N248320)
    add_gemv_i8w_variant(${MM} ${K} 248320)
  endif()
endfunction()

function(add_linear_shape_set HIDDEN LOW QH KVH GK GV IDXH IDXD E K INTER PLEH PLED DENSE DN_S SILU MR)
  q4_shape_set_widths()

  # --- the decode rows (M 1..4: decode and the verify lists), the 8-row lists (5..8, their ids in the 8 slots of
  # CTRL_DEFINES) and the 16-row list; the 8-row lists are the 16-row list's form (the ring writes at the commit) --------
  foreach(MM IN LISTS ROWS WIDE)
    # the int4 dense rows at one row - linear_rows, the small-M block's rows built at M = 1 (the plain step binds the row
    # lists' form), their linear_step_int4 beside them - and the bf16 GEMVs
    if(MM EQUAL 1)
      q4_set_gemv_one_row(${HIDDEN} ${_qkvz} 1)   # qkv||z int4 S1 L0
      q4_set_gemv_one_row(${_zn} ${HIDDEN} 8)     # out_proj / o_proj int4 S8 L0
      q4_set_gemv_one_row(${HIDDEN} ${_qkvg} 2)   # q||gate||k||v int4 S2 L0
      q4_set_i8w(1 ${HIDDEN})               # lm_head int8 (the draft step's)
      q4_set_bf16(1 ${_zn} ${HIDDEN})       # the MTP head's o_proj
      if(DENSE GREATER 0)   # the dense MLP (Qwen3.8-27B's cells at 5120 x 17408) and the MTP head's bf16 one
        math(EXPR _gu "2 * ${DENSE}")
        q4_set_bf16(1 ${HIDDEN} ${_gu})
        q4_set_bf16(1 ${DENSE} ${HIDDEN})
      endif()
    else()
      if(E GREATER 0 AND MM LESS_EQUAL 4)   # a draft step over several requests runs the head's o_proj and the int8 lm_head at M rows
        q4_set_bf16(${MM} ${_zn} ${HIDDEN})
        q4_set_i8w(${MM} ${HIDDEN})
      endif()
    endif()
    if(MM EQUAL 4 OR MM EQUAL 6 OR MM EQUAL 8)   # one card's even 4..8-row lists: as row groups of two (ab_m_variant)
      add_gemv_bf16_rowg(${HIDDEN} 128 _rg)
      q4_set_bind(${_rg})
      if(NOT TARGET kernel_linear_step_bf16_M${MM}_K${HIDDEN}_N128_C16_S16)   # --bench-ab-rows's form before
        add_gemv_bf16_variant(${MM} ${HIDDEN} 128 16 16)
      endif()
    else()
      q4_set_bf16(${MM} ${HIDDEN} 128)        # a||b
    endif()
    if((MM EQUAL 1 OR MM EQUAL 8) AND E GREATER 0)   # the scalar step loop BF16_XREG replaced (--bench-bf16-xreg)
      foreach(_n 128 ${_rn})
        q4_set_test_kernel(linear_step_bf16_M${MM}_K${HIDDEN}_N${_n}_C16_S16_X0 SOURCE ${GEMV_BF16_CL}
                           DEFINES M=${MM} K=${HIDDEN} N=${_n} COLS_PER_WG=16 KSPLIT=16 BF16_XREG=0)
      endforeach()
    endif()
    q4_set_bf16(${MM} ${HIDDEN} ${_idx_n})    # the indexer's index_qk_proj
    q4_set_bf16(${MM} ${HIDDEN} ${_qkvg})     # the MTP head's q||gate||k||v
    q4_set_bf16(${MM} ${HIDDEN} ${HIDDEN})    # the MTP head's fc_embedding
    q4_set_bf16(${MM} ${HIDDEN} 248320)       # lm_head bf16
    if(E GREATER 0)
      q4_set_bf16(${MM} ${HIDDEN} ${_rn})     # the router + shared gate
    endif()
    if(PLEH GREATER 0)
      q4_set_bf16(${MM} ${_plee} ${_plekv})   # the PLE key || value
    endif()
  endforeach()
  q4_set_bf16(4 ${HIDDEN} ${HIDDEN})   # fc_hidden: a row's 4 streams at M = 4

  # --- the prompt pass (one card, `l0` and `l0-int8`) and its head pass at the chunk widths ---------------------------
  foreach(C IN LISTS CHUNKS)
    set(_wide "")
    if(C GREATER 2048)
      set(_wide _R)
    endif()
    # the combines writing the rows' rstd for the norm folded into the GEMMs' loads (_RS; where the down takes the
    # tail form, kernels::residual::pf_hc_norm_load: a low rank of whole 256-column tiles)
    math(EXPR _lt "${LOW} % 256")
    if(NOT _lt EQUAL 0)   # the down's whole slab at 64 rows a work-group (kernels::linear::pf_gemm_m64_variant)
      q4_set_bind(linear_prompt_bf16_T0_R_M64)
    endif()
    if(_lt EQUAL 0 AND NOT _h STREQUAL "")
      # the tail-form down and the two GEMMs over H (the folders' CMakeLists.txt)
      foreach(n linear_prompt_bf16_T0_R_M128_T2 linear_prompt_bf16_T0_R_M64_T2 linear_prompt_bf16_T0_R_M128_T2_NA${HIDDEN} linear_prompt_bf16_T0_HCFIN_R_NA${HIDDEN})
        q4_set_bind(${n})
      endforeach()
      if(E GREATER 0)
        # the fin over H also storing x's fp32 rows and their 64-column groups (fp32_operands.h)
        q4_set_bind(linear_prompt_bf16_T0_HCFIN_R_NA${HIDDEN}_F32)
        q4_set_bind(linear_prompt_bf16_T0_HCFIN_R_NA${HIDDEN}_F32_Q64)
      endif()
    endif()
    # the int4 slabs of the three mixers' linears (whole 1024-column slabs; the wide chunk's block-store form) and the
    # generic chain (bound by name: the folders' CMakeLists.txt and the Flash-Next block)
    foreach(n linear_prompt_bf16_T0${_wide} linear_prompt_bf16_T0_B16${_wide} linear_prompt_bf16_T0 linear_prompt_bf16_T0_B16 linear_prompt_bf16_short_A2_B2_S4
              linear_prompt_bf16_short_A4_B2_S4 linear_prompt_int4_A4_B1_S1_L0 linear_prompt_int4_A8_B1_S2_L0)   # q4: chunks of at most 192 rows
      q4_set_bind(${n})
    endforeach()
  endforeach()
  if(NOT _h STREQUAL "")
    # linear_prompt_bf16 with the up-mix fin in its epilogue at the set's hidden (the folders' CMakeLists.txt's linear_prompt_bf16_T0_HCFIN[_R])
    q4_set_kernel(linear_prompt_bf16_T0_HCFIN${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/prompt_bf16.cl
                  DEFINES TRANSB=0 HC_FIN=${HIDDEN} HC_SIG=1 WG_M=128 OPTIONS -cl-intel-256-GRF-per-thread)
    q4_set_kernel(linear_prompt_bf16_T0_HCFIN_R${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/prompt_bf16.cl
                  DEFINES TRANSB=0 HC_FIN=${HIDDEN} HC_SIG=1 RASTER=1 WG_M=128 OPTIONS -cl-intel-256-GRF-per-thread)
    # the fin also storing x's fp32 rows (`_F32`), and each row's 64-column groups quantised from them (`_F32_Q64`)
    foreach(_q "_F32;FIN_F32=1" "_F32_Q64;FIN_F32=1;FIN_Q64=1")
      list(GET _q 0 _qt)
      list(REMOVE_AT _q 0)
      q4_set_moe_kernel(linear_prompt_bf16_T0_HCFIN${_h}${_qt} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/prompt_bf16.cl
                        DEFINES TRANSB=0 HC_FIN=${HIDDEN} HC_SIG=1 WG_M=128 ${_q} OPTIONS -cl-intel-256-GRF-per-thread)
      q4_set_moe_kernel(linear_prompt_bf16_T0_HCFIN_R${_h}${_qt} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/prompt_bf16.cl
                        DEFINES TRANSB=0 HC_FIN=${HIDDEN} HC_SIG=1 RASTER=1 WG_M=128 ${_q}
                        OPTIONS -cl-intel-256-GRF-per-thread)
    endforeach()
  endif()
  q4_set_bind(linear_prompt_rows_bf16${_hs})
  q4_set_bind(linear_prompt_rows_bf16_wide_slab_K${HIDDEN}_N128_P256)
  q4_set_bind(linear_unpack_int4_1024_K${HIDDEN}_N${_qkvg}_L0)
  q4_set_bind(linear_unpack_int4_1024_K${HIDDEN}_N${_qkvg}_L0_BS)
  q4_set_bind(linear_unpack_int4_1024_K${_zn}_N${HIDDEN}_L0)
  math(EXPR _ztail "${HIDDEN} % 1024")
  if(_ztail EQUAL 0)   # out_proj in whole slabs (Qwen4-35B-A3B's 2048): a chunk past kPfC takes the block-store form
    q4_set_bind(linear_unpack_int4_1024_K${_zn}_N${HIDDEN}_L0_BS)
  endif()
  # the l0-int8 walk (model::qwen4::pf_int8_variants): the rotating quantiser at each K, the requant, linear_prompt_int8
  foreach(n linear_prompt_int8_quant_K${HIDDEN} linear_prompt_int8_quant_K${_zn} linear_prompt_int8_requant_L0 linear_prompt_int8 linear_prompt_int8_B16 linear_prompt_int8_M128
            linear_prompt_int8_M128_B16)
    q4_set_bind(${n})
  endforeach()
  # a MoE set's mixer operand from the fin's fp32 rows and gate operand from its fp32 product (fp32_operands.h)
  if(E GREATER 0)
    q4_set_bind(linear_prompt_int8_quant_K${HIDDEN}_F32)
  endif()
  # and the hyper-connection up's linear_prompt_int8 with the up-mix fin in its store (HC8_FIN) at the set's hidden
  q4_set_kernel(linear_prompt_int8_HCFIN_D${HIDDEN} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/prompt_int8.cl
                DEFINES PF_GEMM_I8=1 I8_WIDE=1 I8_RASTER=1 HC8_FIN=${HIDDEN} OPTIONS -cl-intel-256-GRF-per-thread)
  q4_set_moe_kernel(linear_prompt_int8_HCFIN_D${HIDDEN}_F32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/prompt_int8.cl
                    DEFINES PF_GEMM_I8=1 I8_WIDE=1 I8_RASTER=1 HC8_FIN=${HIDDEN} FIN_F32=1
                    OPTIONS -cl-intel-256-GRF-per-thread)
  q4_set_moe_kernel(linear_prompt_int8_HCFIN_D${HIDDEN}_F32_Q64 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/prompt_int8.cl
                    DEFINES PF_GEMM_I8=1 I8_WIDE=1 I8_RASTER=1 HC8_FIN=${HIDDEN} FIN_F32=1 FIN_Q64=1
                    OPTIONS -cl-intel-256-GRF-per-thread)
  # qkv||z's int4 layout-0 slab (Qwen3.8's is layout 1) and its block-store form
  q4_set_kernel(linear_unpack_int4_1024_K${HIDDEN}_N${_qkvz}_L0 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/unpack_int4_1024.cl
                DEFINES K=${HIDDEN} N=${_qkvz} LAYOUT=0)
  q4_set_kernel(linear_unpack_int4_1024_K${HIDDEN}_N${_qkvz}_L0_BS SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/unpack_int4_1024.cl
                DEFINES K=${HIDDEN} N=${_qkvz} LAYOUT=0 BLOCK_STORE=1)
  # the bf16 slabs: the indexer, the head pass's fc and q||gate||k||v (and the PLE key||value below)
  set(_slabs "${HIDDEN} ${_idx_n}" "${HIDDEN} ${HIDDEN}" "${HIDDEN} ${_qkvg}")
  if(PLEH GREATER 0)
    list(APPEND _slabs "${_plee} ${_plekv}")
  endif()
  foreach(row IN LISTS _slabs)
    separate_arguments(f UNIX_COMMAND "${row}")
    list(GET f 0 _k)
    list(GET f 1 _n)
    q4_set_kernel(linear_unpack_bf16_K${_k}_N${_n} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/unpack_bf16.cl DEFINES K=${_k} N=${_n})
  endforeach()
  if(DENSE GREATER 0)   # the dense MLP: Qwen3.8-27B's slabs under linear_prompt_bf16_T0's SiLU epilogue
    math(EXPR _gu "2 * ${DENSE}")
    foreach(n linear_unpack_int4_1024_K${HIDDEN}_N${_gu}_L0 linear_unpack_int4_1024_K${HIDDEN}_N${_gu}_L0_BS
              linear_unpack_int4_1024_K${DENSE}_N${HIDDEN}_L0 linear_unpack_int4_1024_K${DENSE}_N${HIDDEN}_L0_BS linear_prompt_bf16_T0_SILU
              linear_prompt_bf16_T0_SILU_R)
      q4_set_bind(${n})
    endforeach()
  endif()
  if(E GREATER 0)   # the router and the route at the GEMM's pitch, the sort, the grouped GEMMs (direct: the folders' CMakeLists.txt's)
    math(EXPR _rp "(${_rn} + 255) / 256 * 256")   # kernels::linear::pf_route_slab_pitch
    q4_set_bind(linear_prompt_rows_bf16_wide_slab_K${HIDDEN}_N${_rn}_P${_rp})
    q4_set_bind(linear_prompt_rows_bf16_K${HIDDEN}_N${_rn})
    q4_set_bind(linear_prompt_bf16_T0_SILU)
  endif()
endfunction()

function(add_linear_shape_set_tp HIDDEN LOW QH KVH GK GV E K INTER PLEH SILU MR)
  q4_shape_set_tp_widths()

  # --- the decode (M 1) and verify (M 1..4) lists ---------------------------------------------------------------------
  # the linears and the head's half on linear_rows at every M, as the 8- and 16-row lists (GEMM_SM_Q4SETS_TP16's rows and
  # GEMM_SM_Q4_TP_HEAD's: the linear_rows block builds them), o_proj / out_proj with the send into the one-slice landing
  foreach(MM IN LISTS ROWS)
    q4_tp_bind(linear_rows_M${MM}_K${HIDDEN}_N${_qkvz}_S1_L0_ko_mg_g256_b2d)   # qkv||z: the card's heads
    q4_tp_bind(linear_rows_M${MM}_K${HIDDEN}_N${_qkvg}_S2_L0_ko_mg_b2d)        # q||gate||k||v
    q4_tp_bind(linear_rows_M${MM}_K${_q}_N${HIDDEN}_S1_L0_wg_mg_b2d_tp)        # o_proj / out_proj (the card's K rows)
    q4_tp_bind(linear_rows_int8_M${MM}_K${HIDDEN}_N124160${_tph})
    if(MM EQUAL 1 AND NOT TARGET kernel_linear_step_int8_M1_K${HIDDEN}_N124160)   # the prompt pass's head half (q4_prompt_head)
      add_gemv_i8w_variant(1 ${HIDDEN} 124160)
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
      q4_tp_bind(linear_rows_int8_M${MM}_K${HIDDEN}_N124160${_tph})
      # 256 GRF as GEMM_SM_Q4SETS_TP16's rows: qkv||z at every M, q||gate||k||v from 16 rows
      set(_g16 "")
      if(MM EQUAL 16)
        set(_g16 _g256)
      endif()
      q4_tp_bind(linear_rows_M${MM}_K${HIDDEN}_N${_qkvz}_S1_L0_ko_mg_g256_b2d)
      q4_tp_bind(linear_rows_M${MM}_K${HIDDEN}_N${_qkvg}_S2_L0_ko_mg${_g16}_b2d)
      q4_tp_bind(linear_rows_M${MM}_K${_q}_N${HIDDEN}_S1_L0_wg_mg_b2d_tp)   # o_proj / out_proj with the send
    endforeach()
    # q4m's 32-row list over five to eight requests (kernels::tp_wide_variants / tp_rows_variants at kTpRows):
    # every request's 4 rows at slot x 4, the per-request launches over up to 8 runs (RUNS 8, src/kernels/runs_table.h),
    # the linears linear_rows_wide's row chunk (kSmWide16W64; its send on the 32-row landing, TP_MROWS 32), the rows form's
    # MoE above, no HC tails; the replicated rows' one-card forms at 32 rows (the embedding from Control::deep_cur)
    if(Q4_SET STREQUAL "q4m")
      q4_tp_bind(linear_rows_wide_M32_K${HIDDEN}_N${_qkvz}_S1_L0_mg_b2d_rc32_pf1_g256)
      q4_tp_bind(linear_rows_wide_M32_K${HIDDEN}_N${_qkvg}_S2_L0_mg_b2d_rc32_pf1_g256)
      q4_tp_bind(linear_rows_wide_M32_K${_q}_N${HIDDEN}_S1_L0_wg_mg_b2d_rc32_pf1_g256_tp)
      q4_tp_bind(linear_rows_int8_M32_K${HIDDEN}_N124160${_tph}_g256)
      # its 64-row list over nine to sixteen requests (kTpRows64): the same at 64 rows; the per-request launches over
      # up to 16 runs (RUNS 16) are the pool block's
      q4_tp_bind(linear_rows_wide_M64_K${HIDDEN}_N${_qkvz}_S1_L0_mg_b2d_rc32_pf1_g256)
      q4_tp_bind(linear_rows_wide_M64_K${HIDDEN}_N${_qkvg}_S2_L0_mg_b2d_rc32_pf1_g256)
      q4_tp_bind(linear_rows_wide_M64_K${_q}_N${HIDDEN}_S1_L0_wg_mg_b2d_rc32_pf1_g256_tp)
      q4_tp_bind(linear_rows_int8_M64_K${HIDDEN}_N124160${_tph}_g256)
    endif()
  endif()

  # --- the prompt pass's card walk (model/qwen4/prompt.cc, tp) ------------------------------------------
  # the card's int4 linears: whole 1024-column slabs (and the wide chunk's block-store form) or the tail form
  foreach(row "${HIDDEN} ${_qkvz}" "${HIDDEN} ${_qkvg}" "${_z} ${HIDDEN}" "${_q} ${HIDDEN}")
    separate_arguments(f UNIX_COMMAND "${row}")
    list(GET f 0 _k)
    list(GET f 1 _n)
    math(EXPR _tail "${_n} % 1024")
    if(_tail EQUAL 0)
      q4_tp_kernel(linear_unpack_int4_1024_K${_k}_N${_n}_L0 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/unpack_int4_1024.cl DEFINES K=${_k} N=${_n} LAYOUT=0)
      q4_tp_kernel(linear_unpack_int4_1024_K${_k}_N${_n}_L0_BS SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/unpack_int4_1024.cl
                   DEFINES K=${_k} N=${_n} LAYOUT=0 BLOCK_STORE=1)
    else()
      q4_tp_kernel(linear_unpack_int4_K${_k}_N${_n} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/unpack_int4.cl
                   DEFINES K=${_k} N=${_n})
    endif()
  endforeach()
  foreach(C 2048 4096 8192 16384)
    foreach(src "S2 1 1" "B2 4 0")
      math(EXPR _lt "${LOW} % 256")
      if(_lt EQUAL 0)   # the rows' rstd for the norm folded into the GEMMs' loads (kernels::residual::pf_hc_norm_load)
        foreach(n linear_prompt_bf16_T0_R_M128_T2 linear_prompt_bf16_T0_R_M64_T2 linear_prompt_bf16_T0_R_M128_T2_NA${HIDDEN} linear_prompt_bf16_T0_HCFIN_R_NA${HIDDEN})
          q4_tp_bind(${n})
        endforeach()
      else()   # the down's whole slab at 64 rows a work-group (kernels::linear::pf_gemm_m64_variant)
        q4_tp_bind(linear_prompt_bf16_T0_R_M64)
      endif()
    endforeach()
  endforeach()
  # the l0-int8 walk's quantisers at the card's K (linear_prompt_int8_requant / linear_prompt_int8 are shape-free)
  foreach(_k ${HIDDEN} ${_z} ${_q})
    q4_tp_bind(linear_prompt_int8_quant_K${_k})
  endforeach()

  # --- the W8A16 export (int8 g64 GPTQ everywhere the int4 export is int4; two or four cards only) --------------------
  # kernels::experts::x8_variant's names: the expert binaries of every list and pass above + _X8 (EXP_BITS 8), the
  # dense linears at layout 4 (linear_step_int4 / linear_rows / linear_rows_wide / the slabs _L4, the 16-, 32- and 64-row lists' linear_rows rows
  # kSmallMTuning's layout-4 copies of the card's), the MTP head's experts (one card's width, its bf16 shared expert)
  if(Q4_SET STREQUAL "q4m")
    set(_x8_sm "")   # the card's layout-4 kSmallMTuning builds: gemm_sm_names_test's list
    foreach(MM IN LISTS ROWS)
      # the card's linears at every row count on their linear_rows rows (kSmallMTuning's layout-4 copies, kSmWide16W64), as
      # the int4 card's, so a row's bits do not depend on the list
      add_gemm_sm_variant(${MM} ${HIDDEN} ${_qkvz} 1 4 G256)
      q4_tp_bind(${GEMM_SM_NAME})
      list(APPEND _x8_sm kernel_${GEMM_SM_NAME})
      add_gemm_sm_variant(${MM} ${HIDDEN} ${_qkvg} 2 4 G256)
      q4_tp_bind(${GEMM_SM_NAME})
      list(APPEND _x8_sm kernel_${GEMM_SM_NAME})
      add_gemm_sm_variant(${MM} ${_q} ${HIDDEN} 1 4 WG)      # the row's plain build (gemm_sm_names_test)
      list(APPEND _x8_sm kernel_${GEMM_SM_NAME})
      add_gemm_sm_variant(${MM} ${_q} ${HIDDEN} 1 4 WG TP)   # o_proj / out_proj with the send
      q4_tp_bind(${GEMM_SM_NAME})
      if(MM EQUAL 1)   # qwen4exp_kernels_test's layout-4 linear_step_int4 against the fp64 dequant (no list binds it)
        add_gemv_variant(${MM} ${HIDDEN} ${_qkvz} 1 4)
      endif()
    endforeach()
    if(B70_MTP AND B70_VERIFY_M8)
      foreach(MM 5 6 7 8 16)
        add_gemm_sm_variant(${MM} ${HIDDEN} ${_qkvz} 1 4 G256)
        q4_tp_bind(${GEMM_SM_NAME})
        list(APPEND _x8_sm kernel_${GEMM_SM_NAME})
        add_gemm_sm_variant(${MM} ${HIDDEN} ${_qkvg} 2 4 G256)
        q4_tp_bind(${GEMM_SM_NAME})
        list(APPEND _x8_sm kernel_${GEMM_SM_NAME})
        add_gemm_sm_variant(${MM} ${_q} ${HIDDEN} 1 4 WG)      # the row's plain build (gemm_sm_names_test)
        list(APPEND _x8_sm kernel_${GEMM_SM_NAME})
        add_gemm_sm_variant(${MM} ${_q} ${HIDDEN} 1 4 WG TP)   # o_proj / out_proj with the send
        q4_tp_bind(${GEMM_SM_NAME})
      endforeach()
      foreach(row "${HIDDEN} ${_qkvz} 1 4 rc32" "${HIDDEN} ${_qkvg} 2 4 rc32" "${_q} ${HIDDEN} 1 4 rc32 WG"
                  "${_q} ${HIDDEN} 1 4 rc32 WG TP")
        separate_arguments(f UNIX_COMMAND "${row}")
        add_gemm_sm_wide_variant(32 ${f})
        add_gemm_sm_wide_variant(64 ${f})
      endforeach()
      foreach(MW 32 64)
        foreach(n linear_rows_wide_M${MW}_K${HIDDEN}_N${_qkvz}_S1_L4_rc32_pf1_g256
                  linear_rows_wide_M${MW}_K${HIDDEN}_N${_qkvg}_S2_L4_rc32_pf1_g256
                  linear_rows_wide_M${MW}_K${_q}_N${HIDDEN}_S1_L4_wg_rc32_pf1_g256_tp)
          q4_tp_bind(${n})
        endforeach()
        list(APPEND _x8_sm kernel_linear_rows_wide_M${MW}_K${HIDDEN}_N${_qkvz}_S1_L4_rc32_pf1_g256
                           kernel_linear_rows_wide_M${MW}_K${HIDDEN}_N${_qkvg}_S2_L4_rc32_pf1_g256
                           kernel_linear_rows_wide_M${MW}_K${_q}_N${HIDDEN}_S1_L4_wg_rc32_pf1_g256)
      endforeach()
    endif()
    set_property(GLOBAL APPEND PROPERTY B70_GEMM_SM_KERNELS ${_x8_sm})
    # the prompt pass: the card's slabs at layout 4, the experts' GEMMs (bf16 pass and l0-int8) _X8
    foreach(row "${HIDDEN} ${_qkvz}" "${HIDDEN} ${_qkvg}" "${_z} ${HIDDEN}" "${_q} ${HIDDEN}")
      separate_arguments(f UNIX_COMMAND "${row}")
      list(GET f 0 _k)
      list(GET f 1 _n)
      math(EXPR _tail "${_n} % 1024")
      if(_tail EQUAL 0)
        q4_tp_kernel(linear_unpack_int4_1024_K${_k}_N${_n}_L4 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/unpack_int4_1024.cl DEFINES K=${_k} N=${_n} LAYOUT=4)
        q4_tp_kernel(linear_unpack_int4_1024_K${_k}_N${_n}_L4_BS SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/unpack_int4_1024.cl
                     DEFINES K=${_k} N=${_n} LAYOUT=4 BLOCK_STORE=1)
      else()
        q4_tp_kernel(linear_unpack_int4_K${_k}_N${_n}_L4 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/unpack_int4.cl
                     DEFINES K=${_k} N=${_n} LAYOUT=4)
      endif()
    endforeach()
    q4_tp_kernel(linear_prompt_int8_requant_L4 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/prompt_int8.cl
                 DEFINES PF_REQUANT_ROT=1 LAYOUT=4 FWHT_FMA=1)
  endif()
endfunction()

if(B70_Q4EXP)
  if("q4d" IN_LIST B70_Q4_SHAPES)
    set(Q4_SET q4d)
    add_linear_shape_set(5120 640 24 4 16 48 16 256 0 0 0 0 0 17408 4 1 0)
  endif()
  if("q4m" IN_LIST B70_Q4_SHAPES)
    set(Q4_SET q4m)
    add_linear_shape_set(2048 256 16 2 16 32 4 128 256 8 512 16 128 0 0 0 1)
    if(B70_TP)
      add_linear_shape_set_tp(2048 256 16 2 16 32 256 8 512 16 0 1)
    endif()
  endif()
endif()
# Prefill-only kernels. None is bound by src/model/qwen38/record.cc and
# none changes the decode list's 774 launches or 19 modules.
#
# **No `M` appears in any name or on any command line below**, and that is the
# rule rather than an accident: interfaces.md fixes the row count as a runtime
# kernel argument with grids of `ceil(M / tile)` and device-side masking, so one
# binary serves every chunk width the CLI's `--prefill-chunk` can ask for. `K`,
# `S_PREV` and the norm's group counts stay in the names because they are
# strides and grids the binary bakes -- the arrangement `residual_step_fold`'s `G`
# uses one directory up, for the same reason: a host that disagrees names a file
# that does not exist and throws instead of striding a buffer two ways.
#
# `S_PREV` is 0 or 1 and nothing else (the prefill path runs
# every linear unsplit). The decode variants of these same kernels fold 8 and 4
# slices, which is what made their first M=2048 measurement 5x too expensive.
set(PF_DEQUANT_CL ${B70_KERNEL_SRC_DIR}/linear/unpack_int4_tile.cl)

function(add_pf_dequant K N L T)
  add_ocloc_kernel(linear_unpack_int4_tile_K${K}_N${N}_L${L}_T${T} SOURCE ${PF_DEQUANT_CL}
                   DEFINES K=${K} N=${N} LAYOUT=${L} TRANSPOSED=${T})
endfunction()

# The unit-test shape, both layouts x both output orientations.
foreach(L 0 1)
  foreach(T 0 1)
    add_pf_dequant(256 64 ${L} ${T})
  endforeach()
endforeach()

# Production dimensions: both loader layouts and both store geometries are
# built so the probe measures rather than assumes either contrast.
set(PF_SHAPES "5120 16384" "6144 5120" "5120 34816"
              "17408 5120" "5120 14336" "5120 248320")
foreach(row IN LISTS PF_SHAPES)
  separate_arguments(f UNIX_COMMAND "${row}")
  list(GET f 0 K)
  list(GET f 1 N)
  foreach(L 0 1)
    foreach(T 0 1)
      add_pf_dequant(${K} ${N} ${L} ${T})
    endforeach()
  endforeach()
endforeach()
# a||b, zero-padded 96 -> 128, at the {16, 16} tiling
# (kernels::linear::gemv_bf16_tiling) so that M = 1 is bit-identical to the binary
# record.cc binds.
add_ocloc_kernel(linear_prompt_rows_bf16 SOURCE ${B70_KERNEL_SRC_DIR}/linear/prompt_rows_bf16.cl
                 DEFINES K=5120 N=128 COLS_PER_WG=16 KSPLIT=16)
# Qwen3.8 on one card: a||b by linear_prompt_bf16_T0 - the weight re-laid once as a zero-padded [K][256]
# slab, and delta_prompt_gate reading the GEMM's rows at pitch 256 (Flash-Next binds the same delta_prompt_conv_AB256).
add_ocloc_kernel(linear_prompt_rows_bf16_wide_slab_K5120_N128_P256 SOURCE ${B70_KERNEL_SRC_DIR}/linear/prompt_rows_bf16_wide.cl
                 DEFINES K=5120 N=128 ROUTE_SLAB=256)

# the production DPAS GEMM. 256 GRF is
# mandatory and is carried on the compile line, the
# only place an AOT build honours it. T0: B is [K][N]; T1: B is [N][K] (the KV cache).
set(PF_GEMM_CL ${B70_KERNEL_SRC_DIR}/linear/prompt_bf16.cl)
foreach(T 0 1)
  add_ocloc_kernel(linear_prompt_bf16_T${T} SOURCE ${PF_GEMM_CL} DEFINES TRANSB=${T}
                   OPTIONS -cl-intel-256-GRF-per-thread)
endforeach()
# The gate||up variant whose epilogue runs residual_prompt_silu_mul's
# chain out of the accumulators and stores bf16 x, so the fp32 [M][34816]
# `partials` rectangle is never written. A THIRD binary and not a replacement --
# the two above keep the exact command line and the exact source they had, which
# is what makes "every other linear is untouched" a build fact.
# SILU_SIG: the SiLU read from the table linear_prompt_silu_table (in this binary) writes on the card, bitwise.
add_ocloc_kernel(linear_prompt_bf16_T0_SILU SOURCE ${PF_GEMM_CL} DEFINES TRANSB=0 SILU_EPI=1 SILU_SIG=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
# the slab GEMM of a chunk wider than 2048 rows with the work-groups numbered
# N-fastest (RASTER=1: the same tiles and DPAS chain, so bit-identical).
# Additive: the binaries above keep their command lines.
add_ocloc_kernel(linear_prompt_bf16_T0_R SOURCE ${PF_GEMM_CL} DEFINES TRANSB=0 RASTER=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(linear_prompt_bf16_T0_SILU_R SOURCE ${PF_GEMM_CL} DEFINES TRANSB=0 SILU_EPI=1 SILU_SIG=1 RASTER=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
# The bf16-C form (C_BF16: rne of each fp32 sum) for the qkv||z partials of Qwen3.8 and Qwen3.8-Flash-Next,
# whose readers (delta_prompt_front / delta_prompt_head _PB) round them to those words anyway. Additive.
add_ocloc_kernel(linear_prompt_bf16_T0_B16 SOURCE ${PF_GEMM_CL} DEFINES TRANSB=0 C_BF16=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
# its raster form (a chunk past one wave a slab: Qwen3.8's, Qwen3.8-Flash-Next's 4096-row chunk)
add_ocloc_kernel(linear_prompt_bf16_T0_B16_R SOURCE ${PF_GEMM_CL} DEFINES TRANSB=0 C_BF16=1 RASTER=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
# grouped 2D raster over full-N launches without slabs (bit-identical to linear_prompt_bf16_T0_B16; RG8 beat RG4 and RG0)
add_ocloc_kernel(linear_prompt_bf16_T0_B16_RG8 SOURCE ${PF_GEMM_CL} DEFINES TRANSB=0 C_BF16=1 RASTER=1 RASTER_G=8
                 OPTIONS -cl-intel-256-GRF-per-thread)
# Qwen3.8-Flash-Next's hyper-connection up-mix with residual_hyper_up_fin in the epilogue (HC_FIN = the hidden width), and its
# raster form, at 128 rows a work-group (WG_M 128: two work-groups a core, one's fin beside the other's DPAS), the gate
# from the table (HC_SIG). Additive.
if(B70_Q4EXP)
  add_ocloc_kernel(linear_prompt_bf16_T0_HCFIN SOURCE ${PF_GEMM_CL} DEFINES TRANSB=0 HC_FIN=2560 HC_SIG=1 WG_M=128
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(linear_prompt_bf16_T0_HCFIN_R SOURCE ${PF_GEMM_CL} DEFINES TRANSB=0 HC_FIN=2560 HC_SIG=1 RASTER=1 WG_M=128
                   OPTIONS -cl-intel-256-GRF-per-thread)
  # the fin also storing x's fp32 rows (FIN_F32, `_F32`), and with them each row's 64-column groups quantised from
  # that value (FIN_Q64, `_F32_Q64`: the experts' int8 rows and scales) - fp32_operands.h. Additive.
  foreach(_q "_F32;FIN_F32=1" "_F32_Q64;FIN_F32=1;FIN_Q64=1")
    list(GET _q 0 _qt)
    list(REMOVE_AT _q 0)
    add_ocloc_kernel(linear_prompt_bf16_T0_HCFIN${_qt} SOURCE ${PF_GEMM_CL} DEFINES TRANSB=0 HC_FIN=2560 HC_SIG=1 WG_M=128 ${_q}
                     OPTIONS -cl-intel-256-GRF-per-thread)
    add_ocloc_kernel(linear_prompt_bf16_T0_HCFIN_R${_qt} SOURCE ${PF_GEMM_CL}
                     DEFINES TRANSB=0 HC_FIN=2560 HC_SIG=1 RASTER=1 WG_M=128 ${_q} OPTIONS -cl-intel-256-GRF-per-thread)
  endforeach()
  # Qwen4-35B-A3B's hyper-connection down at 128 rows a work-group (a 4096-row chunk's 256 columns: 32 work-groups, not
  # 16) with the 16 inject columns past N in two more sub-groups (TAIL_ATOM 2, kernels::linear::pf_gemm_tail_variant), and the
  # form without them (the kernels test's --bench-hc only). Additive.
  add_ocloc_kernel(linear_prompt_bf16_T0_R_M128_T2 SOURCE ${PF_GEMM_CL} DEFINES TRANSB=0 RASTER=1 WG_M=128 TAIL_ATOM=2
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(linear_prompt_bf16_T0_R_M128 SOURCE ${PF_GEMM_CL} DEFINES TRANSB=0 RASTER=1 WG_M=128
                   OPTIONS -cl-intel-256-GRF-per-thread)
  # the same down at 64 rows a work-group, for a chunk whose 128-row blocks leave cores idle (kernels::linear::pf_gemm_tail_m)
  add_ocloc_kernel(linear_prompt_bf16_T0_R_M64_T2 SOURCE ${PF_GEMM_CL} DEFINES TRANSB=0 RASTER=1 WG_M=64 TAIL_ATOM=2
                   OPTIONS -cl-intel-256-GRF-per-thread)
  # and its norm on load at q4m's hidden width (the kernels test's --bench-hc only: over xn the faster form there)
  add_ocloc_kernel(linear_prompt_bf16_T0_R_M64_T2_NA2048 SOURCE ${PF_GEMM_CL} DEFINES TRANSB=0 RASTER=1 WG_M=64 TAIL_ATOM=2
                   NORM_A=2048 OPTIONS -cl-intel-256-GRF-per-thread)
  # the raster form at 64 rows a work-group over every column: Qwen3.8-Flash-Next's 512-column down slab below 4096
  # rows (kernels::linear::pf_gemm_m64_variant)
  add_ocloc_kernel(linear_prompt_bf16_T0_R_M64 SOURCE ${PF_GEMM_CL} DEFINES TRANSB=0 RASTER=1 WG_M=64
                   OPTIONS -cl-intel-256-GRF-per-thread)
  # the hyper-connection's norm folded into the loads (NORM_A = the hidden width, _NA<hidden>): the down GEMM over H
  # and the up-mix fin over H, both normalising as they load (the combine's _RS writes the row stats in xn's place)
  foreach(D 2048 2560)
    add_ocloc_kernel(linear_prompt_bf16_T0_R_M128_T2_NA${D} SOURCE ${PF_GEMM_CL} DEFINES TRANSB=0 RASTER=1 WG_M=128 TAIL_ATOM=2
                     NORM_A=${D} OPTIONS -cl-intel-256-GRF-per-thread)
    add_ocloc_kernel(linear_prompt_bf16_T0_R_NA${D} SOURCE ${PF_GEMM_CL} DEFINES TRANSB=0 RASTER=1 NORM_A=${D}
                     OPTIONS -cl-intel-256-GRF-per-thread)
    add_ocloc_kernel(linear_prompt_bf16_T0_HCFIN_R_NA${D} SOURCE ${PF_GEMM_CL} DEFINES TRANSB=0 HC_FIN=${D} HC_SIG=1 RASTER=1
                     WG_M=128 NORM_A=${D} OPTIONS -cl-intel-256-GRF-per-thread)
    add_ocloc_kernel(linear_prompt_bf16_T0_HCFIN_R_NA${D}_F32 SOURCE ${PF_GEMM_CL} DEFINES TRANSB=0 HC_FIN=${D} HC_SIG=1 RASTER=1
                     WG_M=128 NORM_A=${D} FIN_F32=1 OPTIONS -cl-intel-256-GRF-per-thread)
    add_ocloc_kernel(linear_prompt_bf16_T0_HCFIN_R_NA${D}_F32_Q64 SOURCE ${PF_GEMM_CL} DEFINES TRANSB=0 HC_FIN=${D} HC_SIG=1 RASTER=1
                     WG_M=128 NORM_A=${D} FIN_F32=1 FIN_Q64=1 OPTIONS -cl-intel-256-GRF-per-thread)
  endforeach()
endif()
set(_pf_small_tiles "2 2 4" "4 2 4")
if(B70_PF_SMALL_SWEEP)
  set(_pf_small_tiles "")
  foreach(NA 1 2 4)
    foreach(NB 2 4)
      foreach(SN 1 2 4)
        list(APPEND _pf_small_tiles "${NA} ${NB} ${SN}")
      endforeach()
    endforeach()
  endforeach()
endif()
foreach(tile IN LISTS _pf_small_tiles)
  separate_arguments(_t UNIX_COMMAND "${tile}")
  list(GET _t 0 NA)
  list(GET _t 1 NB)
  list(GET _t 2 SN)
  math(EXPR _acc "${NA} * ${NB}")
  set(_grf "")
  if(_acc GREATER_EQUAL 8)
    set(_grf OPTIONS -cl-intel-256-GRF-per-thread)
  endif()
  add_ocloc_kernel(linear_prompt_bf16_short_A${NA}_B${NB}_S${SN} SOURCE ${B70_KERNEL_SRC_DIR}/linear/prompt_bf16_short.cl
                   DEFINES NA=${NA} NB=${NB} SN=${SN} ${_grf})
  add_ocloc_kernel(linear_prompt_bf16_short_A${NA}_B${NB}_S${SN}_SILU SOURCE ${B70_KERNEL_SRC_DIR}/linear/prompt_bf16_short.cl
                   DEFINES NA=${NA} NB=${NB} SN=${SN} SILU_EPI=1 ${_grf})
endforeach()
set(_pf_q4_plain "4 1 1" "8 1 2")
set(_pf_q4_silu "1 2 4" "4 2 1")
if(B70_PF_Q4_SWEEP)
  set(_pf_q4_plain "8 1 1" "8 2 1" "8 1 2" "8 2 2")
  foreach(NA 1 2 4)
    foreach(NB 1 2 4)
      foreach(SN 1 2 4)
        list(APPEND _pf_q4_plain "${NA} ${NB} ${SN}")
      endforeach()
    endforeach()
  endforeach()
  set(_pf_q4_silu "")
  foreach(tile IN LISTS _pf_q4_plain)
    separate_arguments(_t UNIX_COMMAND "${tile}")
    list(GET _t 1 NB)
    math(EXPR _odd "${NB} % 2")
    if(_odd EQUAL 0)
      list(APPEND _pf_q4_silu "${tile}")
    endif()
  endforeach()
endif()
function(add_pf_gemm_q4 tile suffix)   # suffix: _L0, _L1 or _L0_SILU
  separate_arguments(_t UNIX_COMMAND "${tile}")
  list(GET _t 0 NA)
  list(GET _t 1 NB)
  list(GET _t 2 SN)
  math(EXPR _acc "${NA} * ${NB}")
  set(_grf "")
  if(_acc GREATER_EQUAL 4)
    set(_grf OPTIONS -cl-intel-256-GRF-per-thread)
  endif()
  set(_defs LAYOUT=0)
  if(suffix STREQUAL "_L1")
    set(_defs LAYOUT=1)
  elseif(suffix STREQUAL "_L0_SILU")
    set(_defs LAYOUT=0 SILU_EPI=1)
  endif()
  add_ocloc_kernel(linear_prompt_int4_A${NA}_B${NB}_S${SN}${suffix} SOURCE ${B70_KERNEL_SRC_DIR}/linear/prompt_int4.cl
                   DEFINES NA=${NA} NB=${NB} SN=${SN} ${_defs} ${_grf})
endfunction()
foreach(tile IN LISTS _pf_q4_plain)
  add_pf_gemm_q4("${tile}" _L0)
  add_pf_gemm_q4("${tile}" _L1)
endforeach()
foreach(tile IN LISTS _pf_q4_silu)
  add_pf_gemm_q4("${tile}" _L0_SILU)
endforeach()

# Probe controls: the two-pass gate/up form loses on the real engine despite
# its isolated-linear gain. Keep these variants only for reproducing that comparison.
if(B70_PF_Q4_SWEEP)
  foreach(SN 1 2 4)
    foreach(pass GATE UP_SILU)
      if(pass STREQUAL "GATE")
        set(_split 1)
      else()
        set(_split 2)
      endif()
      add_ocloc_kernel(linear_prompt_int4_A8_B1_S${SN}_L0_${pass}
                       SOURCE ${B70_KERNEL_SRC_DIR}/linear/prompt_int4.cl
                       DEFINES NA=8 NB=1 SN=${SN} LAYOUT=0 SILU_SPLIT=${_split}
                       OPTIONS -cl-intel-256-GRF-per-thread)
    endforeach()
  endforeach()
endif()

# Paired NB1 sub-groups exchange gate bf16 through SLM in one launch.
# S4 clears the fixed bitwise and >=5% gates at every row from 193 to 320; S2 remains a probe control.
set(_pf_q4_slm_silu 4)
if(B70_PF_Q4_SWEEP)
  set(_pf_q4_slm_silu 2 4)
endif()
foreach(SN IN LISTS _pf_q4_slm_silu)
  add_ocloc_kernel(linear_prompt_int4_A8_B1_S${SN}_L0_SLM_SILU
                   SOURCE ${B70_KERNEL_SRC_DIR}/linear/prompt_int4.cl
                   DEFINES NA=8 NB=1 SN=${SN} LAYOUT=0 SILU_SLM=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
endforeach()

# the 1024-column slab dequant, one variant per production (K, N, layout)
# -- the layouts the loader actually ships (qkv||z tiled, the rest GPTQ-native).
set(PF_SLAB_CL ${B70_KERNEL_SRC_DIR}/linear/unpack_int4_1024.cl)
set(PF_SLAB_ROWS "5120 16384 1" "6144 5120 0" "5120 34816 0" "17408 5120 0" "5120 14336 0")
foreach(row IN LISTS PF_SLAB_ROWS)
  separate_arguments(f UNIX_COMMAND "${row}")
  list(GET f 0 K)
  list(GET f 1 N)
  list(GET f 2 L)
  add_ocloc_kernel(linear_unpack_int4_1024_K${K}_N${N}_L${L} SOURCE ${PF_SLAB_CL}
                   DEFINES K=${K} N=${N} LAYOUT=${L})
  # the same values stored as 2D block messages (BLOCK_STORE=1), for the chunks
  # wider than 2048 rows that run linear_prompt_bf16_T0_R. Additive: the binary above keeps its command line.
  add_ocloc_kernel(linear_unpack_int4_1024_K${K}_N${N}_L${L}_BS SOURCE ${PF_SLAB_CL}
                   DEFINES K=${K} N=${N} LAYOUT=${L} BLOCK_STORE=1)
endforeach()

# the int8 prefill linears, one source, per-family defines.
# The quantiser and requant run at the default 128 GRF (256 halves
# their occupancy); the GEMM needs 256 for its 64 int32 accumulators.
set(PF_INT8_CL ${B70_KERNEL_SRC_DIR}/linear/prompt_int8.cl)
set(PF_HAD_K 3072 5120 6144 17408)
foreach(K IN LISTS PF_HAD_K)
  math(EXPR NBLK "${K} / 1024")
  add_ocloc_kernel(linear_prompt_int8_quant_K${K} SOURCE ${PF_INT8_CL} DEFINES PF_QUANT_HAD=1 NBLK=${NBLK} FWHT_FMA=1)
endforeach()
add_ocloc_kernel(linear_prompt_int8_quant_K8704 SOURCE ${PF_INT8_CL}
                 DEFINES PF_QUANT_HAD=1 NBLK=9 PAD_K=1 FWHT_FMA=1)
# down's quantiser over the SiLU epilogue's fp32 rows (QUANT_F32, fp32_operands.h): one card's K 17408 and a tp
# card's 8704
add_ocloc_kernel(linear_prompt_int8_quant_K17408_F32 SOURCE ${PF_INT8_CL}
                 DEFINES PF_QUANT_HAD=1 NBLK=17 FWHT_FMA=1 QUANT_F32=1)
add_ocloc_kernel(linear_prompt_int8_quant_K8704_F32 SOURCE ${PF_INT8_CL}
                 DEFINES PF_QUANT_HAD=1 NBLK=9 PAD_K=1 FWHT_FMA=1 QUANT_F32=1)
# Qwen3.8-Flash-Next's K 2560 (hidden) zero-extended to three 1024 blocks
add_ocloc_kernel(linear_prompt_int8_quant_K2560 SOURCE ${PF_INT8_CL}
                 DEFINES PF_QUANT_HAD=1 NBLK=3 PAD_K=1 FWHT_FMA=1)
# and over the hyper-connection fin's fp32 rows (QUANT_F32, fp32_operands.h)
add_ocloc_kernel(linear_prompt_int8_quant_K2560_F32 SOURCE ${PF_INT8_CL}
                 DEFINES PF_QUANT_HAD=1 NBLK=3 PAD_K=1 FWHT_FMA=1 QUANT_F32=1)
foreach(L 0 1)
  add_ocloc_kernel(linear_prompt_int8_requant_L${L}_PAD SOURCE ${PF_INT8_CL}
                   DEFINES PF_REQUANT_ROT=1 LAYOUT=${L} PAD_K=1 FWHT_FMA=1)
  add_ocloc_kernel(linear_prompt_int8_requant_L${L} SOURCE ${PF_INT8_CL} DEFINES PF_REQUANT_ROT=1 LAYOUT=${L} FWHT_FMA=1)
endforeach()
# The GEMM's 256 x 256 tile and raster order (I8_WIDE, I8_RASTER; the int32 sums and so every output
# byte are the 256 x 128 tile's).
add_ocloc_kernel(linear_prompt_int8 SOURCE ${PF_INT8_CL} DEFINES PF_GEMM_I8=1 I8_WIDE=1 I8_RASTER=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
if(B70_Q4EXP)
  foreach(HC_WIDTH 2048 2560)   # a shape set's own (src/kernels/CMakeLists.txt) is built there
    if(NOT TARGET kernel_linear_prompt_int8_HCFIN_D${HC_WIDTH})
      add_ocloc_kernel(linear_prompt_int8_HCFIN_D${HC_WIDTH} SOURCE ${PF_INT8_CL}
                       DEFINES PF_GEMM_I8=1 I8_WIDE=1 I8_RASTER=1 HC8_FIN=${HC_WIDTH}
                       OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
    # the fin also storing x's fp32 rows (FIN_F32), and each row's 64-column groups quantised from them (FIN_Q64)
    if(NOT TARGET kernel_linear_prompt_int8_HCFIN_D${HC_WIDTH}_F32)
      add_ocloc_kernel(linear_prompt_int8_HCFIN_D${HC_WIDTH}_F32 SOURCE ${PF_INT8_CL}
                       DEFINES PF_GEMM_I8=1 I8_WIDE=1 I8_RASTER=1 HC8_FIN=${HC_WIDTH} FIN_F32=1
                       OPTIONS -cl-intel-256-GRF-per-thread)
      add_ocloc_kernel(linear_prompt_int8_HCFIN_D${HC_WIDTH}_F32_Q64 SOURCE ${PF_INT8_CL}
                       DEFINES PF_GEMM_I8=1 I8_WIDE=1 I8_RASTER=1 HC8_FIN=${HC_WIDTH} FIN_F32=1 FIN_Q64=1
                       OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
  endforeach()
endif()
# The bf16 epilogues (_SILU, _RES, _B16 and their 128-row forms) round by the hardware convert (I8_CVT; the same
# words).
add_ocloc_kernel(linear_prompt_int8_SILU SOURCE ${PF_INT8_CL}
                 DEFINES PF_GEMM_I8=1 SILU_EPI=1 SILU_SIG=1 I8_CVT=1 I8_WIDE=1 I8_RASTER=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
# gate||up's SiLU epilogue storing the fp32 product for down's fp32 quantiser (SILU_F32, fp32_operands.h), and its
# 128-row form
add_ocloc_kernel(linear_prompt_int8_SILU_F32 SOURCE ${PF_INT8_CL}
                 DEFINES PF_GEMM_I8=1 SILU_EPI=1 SILU_SIG=1 I8_CVT=1 I8_WIDE=1 I8_RASTER=1 SILU_F32=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(linear_prompt_int8_M128_SILU_F32 SOURCE ${PF_INT8_CL}
                 DEFINES PF_GEMM_I8=1 I8_WIDE=1 I8_RASTER=1 I8_WG_M=128 I8_B_PF_ALL=1 SILU_EPI=1 SILU_SIG=1 I8_CVT=1
                         SILU_F32=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
# out_proj / o_proj / down folding their scaled sums into the bf16 residual in the store (RESID_EPI).
add_ocloc_kernel(linear_prompt_int8_RES SOURCE ${PF_INT8_CL} DEFINES PF_GEMM_I8=1 RESID_EPI=1 I8_CVT=1 I8_WIDE=1 I8_RASTER=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
# the kernels test's per-group form (qwen4exp_pf_kernels_test --bench-hc: the hyper-connection up linear in int8)
add_ocloc_kernel(linear_prompt_int8_G SOURCE ${PF_INT8_CL} DEFINES PF_GEMM_I8=1 I8_GROUP=1 I8_WIDE=1 I8_RASTER=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(linear_prompt_int8_GN SOURCE ${PF_INT8_CL} DEFINES PF_GEMM_I8=1 I8_GROUP=1 I8_RASTER=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
# The qkv||z rows past 1024 as bf16 (B16_EPI, linear_prompt_bf16_T0_B16's contract): Qwen3.8's and Qwen3.8-Flash-Next's.
add_ocloc_kernel(linear_prompt_int8_B16 SOURCE ${PF_INT8_CL} DEFINES PF_GEMM_I8=1 B16_EPI=1 I8_CVT=1 I8_WIDE=1 I8_RASTER=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
# Each of the four in 128-row work-groups with every weight column prefetched (I8_WG_M, I8_B_PF_ALL; the same sums in
# the same order, so the 256-row form's bytes): kernels::linear::pf_gemm_i8_wg_m binds them at the linears and row counts
# where they are faster.
foreach(epi "" _B16 _RES _SILU)
  set(_epi_def "")
  if(epi STREQUAL _B16)
    set(_epi_def B16_EPI=1 I8_CVT=1)
  elseif(epi STREQUAL _RES)
    set(_epi_def RESID_EPI=1 I8_CVT=1)
  elseif(epi STREQUAL _SILU)
    set(_epi_def SILU_EPI=1 SILU_SIG=1 I8_CVT=1)
  endif()
  add_ocloc_kernel(linear_prompt_int8_M128${epi} SOURCE ${PF_INT8_CL}
                   DEFINES PF_GEMM_I8=1 I8_WIDE=1 I8_RASTER=1 I8_WG_M=128 I8_B_PF_ALL=1 ${_epi_def}
                   OPTIONS -cl-intel-256-GRF-per-thread)
endforeach()
# The 128-row form with the raster order over groups of 8 row blocks (I8_RASTER_G; the same sums): d1-Omni-2B's
# launches over more than 8 column blocks (in_proj 6144, q||k||v||gate 3328, gate||up 15360 columns).
# _B16: d1's in_proj and q||k||v||gate stored as bf16 for the conv and the attention prep.
foreach(epi "" _B16 _SILU)
  set(_epi_def "")
  if(epi STREQUAL _B16)
    set(_epi_def B16_EPI=1 I8_CVT=1)
  elseif(epi STREQUAL _SILU)
    set(_epi_def SILU_EPI=1 SILU_SIG=1 I8_CVT=1)
  endif()
  add_ocloc_kernel(linear_prompt_int8_M128_RG8${epi} SOURCE ${PF_INT8_CL}
                   DEFINES PF_GEMM_I8=1 I8_WIDE=1 I8_RASTER=1 I8_RASTER_G=8 I8_WG_M=128 I8_B_PF_ALL=1 ${_epi_def}
                   OPTIONS -cl-intel-256-GRF-per-thread)
endforeach()
# The 128-row form with K split over the grid's z (I8_SPLITK: int32 slices) and the plain epilogue on their sum
# (linear_prompt_int8_skred): the same bytes, for a grid of fewer work-groups than cores.
add_ocloc_kernel(linear_prompt_int8_M128_SK SOURCE ${PF_INT8_CL}
                 DEFINES PF_GEMM_I8=1 I8_WIDE=1 I8_RASTER=1 I8_WG_M=128 I8_B_PF_ALL=1 I8_SPLITK=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(linear_prompt_int8_skred SOURCE ${PF_INT8_CL} DEFINES PF_GEMM_I8_SKRED=1)
add_ocloc_kernel(linear_prompt_int8_skred_B16 SOURCE ${PF_INT8_CL} DEFINES PF_GEMM_I8_SKRED=1 B16_EPI=1)

if(B70_MTP)
  foreach(K 10240 5120)
    add_ocloc_kernel(linear_unpack_bf16_1024_K${K} SOURCE ${B70_KERNEL_SRC_DIR}/linear/unpack_bf16_1024.cl
                     DEFINES K=${K})
  endforeach()
endif()

if(B70_Q4M)
  add_ocloc_kernel(linear_prompt_rows_bf16_D2048 SOURCE ${B70_KERNEL_SRC_DIR}/linear/prompt_rows_bf16.cl
                   DEFINES K=2048 N=128 COLS_PER_WG=16 KSPLIT=16)
  add_ocloc_kernel(linear_unpack_int4_1024_K2048_N9216_L0 SOURCE ${PF_SLAB_CL} DEFINES K=2048 N=9216 LAYOUT=0)
  add_ocloc_kernel(linear_unpack_int4_1024_K2048_N9216_L0_BS SOURCE ${PF_SLAB_CL} DEFINES K=2048 N=9216 LAYOUT=0 BLOCK_STORE=1)
  add_ocloc_kernel(linear_unpack_int4_1024_K4096_N2048_L0 SOURCE ${PF_SLAB_CL} DEFINES K=4096 N=2048 LAYOUT=0)
  add_ocloc_kernel(linear_unpack_int4_1024_K4096_N2048_L0_BS SOURCE ${PF_SLAB_CL} DEFINES K=4096 N=2048 LAYOUT=0 BLOCK_STORE=1)
  foreach(K 2048 4096)
    math(EXPR NBLK "${K} / 1024")
    add_ocloc_kernel(linear_prompt_int8_quant_K${K} SOURCE ${PF_INT8_CL} DEFINES PF_QUANT_HAD=1 NBLK=${NBLK})
  endforeach()
  # the hidden's over the hyper-connection fin's fp32 rows (QUANT_F32, fp32_operands.h)
  add_ocloc_kernel(linear_prompt_int8_quant_K2048_F32 SOURCE ${PF_INT8_CL} DEFINES PF_QUANT_HAD=1 NBLK=2 QUANT_F32=1)
  add_ocloc_kernel(linear_prompt_rows_bf16_wide_slab_K2048_N272_P512 SOURCE ${B70_KERNEL_SRC_DIR}/linear/prompt_rows_bf16_wide.cl
                   DEFINES K=2048 N=272 ROUTE_SLAB=512)
  add_ocloc_kernel(linear_prompt_rows_bf16_wide_slab_K2048_N128_P256 SOURCE ${B70_KERNEL_SRC_DIR}/linear/prompt_rows_bf16_wide.cl
                   DEFINES K=2048 N=128 ROUTE_SLAB=256)
  add_ocloc_kernel(linear_prompt_rows_bf16_K2048_N272 SOURCE ${B70_KERNEL_SRC_DIR}/linear/prompt_rows_bf16.cl
                   DEFINES K=2048 N=272 COLS_PER_WG=16 KSPLIT=16)
endif()

if(B70_TP)
  foreach(n linear_prompt_int8_quant_K3072 linear_prompt_int8_quant_K8704 linear_prompt_int8_requant_L0_PAD)   # the int8 walk's, built above
    b70_variant(linear SET tp NAME ${n})
  endforeach()
  foreach(row "5120 8192 1" "5120 7168 0" "5120 17408 0" "3072 5120 0" "8704 5120 0")
    separate_arguments(f UNIX_COMMAND "${row}")
    list(GET f 0 K)
    list(GET f 1 N)
    list(GET f 2 L)
    b70_variant(linear SET tp NAME linear_unpack_int4_1024_K${K}_N${N}_L${L} SOURCE ${PF_SLAB_CL} DEFINES K=${K} N=${N} LAYOUT=${L})
    # the block-store form a sub-chunk wider than 2048 rows walks with (linear_l0).
    b70_variant(linear SET tp NAME linear_unpack_int4_1024_K${K}_N${N}_L${L}_BS SOURCE ${PF_SLAB_CL}
                DEFINES K=${K} N=${N} LAYOUT=${L} BLOCK_STORE=1)
  endforeach()
endif()
# the int8 prompt pass's linears - the activation quantiser and the load-time weight rotation at the two Ks
# (hidden 2304, q_n 3072); the GEMM is linear/prompt_int8.cl's linear_prompt_int8.
foreach(kk 2304 3072)
  b70_variant(linear SET inkling_prompt NAME linear_prompt_int8_rot256_K${kk}
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/prompt_int8_rot256.cl DEFINES K=${kk})
  # the quantisers reading fp32 rows (QUANT_F32: the int8 prompt pass's operands from fp32); bound by no table
  add_ocloc_kernel(linear_prompt_int8_rot256_K${kk}_F32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/prompt_int8_rot256.cl
                   DEFINES K=${kk} QUANT_F32=1)
endforeach()
b70_variant(linear SET inkling_prompt NAME linear_unpack_tiles_1024
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/unpack_int4_1024.cl DEFINES INK_PREFILL=1)
b70_variant(linear SET inkling_prompt NAME linear_prompt_bf16_T0_CS
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/prompt_bf16.cl DEFINES TRANSB=0 COL_SCALE=1
            OPTIONS -cl-intel-256-GRF-per-thread)
b70_variant(linear SET inkling_prompt NAME linear_prompt_bf16_short_A2_B2_S2 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/prompt_bf16_short.cl
            DEFINES NA=2 NB=2 SN=2 INK_PREFILL=1)
# the shared prompt-pass builds (the folders' CMakeLists.txt)
foreach(name linear_prompt_bf16_T0 linear_prompt_bf16_short_A2_B2_S4 linear_prompt_int8 linear_prompt_int8_M128)
  b70_variant(linear SET inkling_prompt NAME ${name})
endforeach()
# the short chunks' int8 linears with their channel scales in the epilogue (no separate scale pass)
b70_variant(linear SET inkling_prompt NAME linear_prompt_bf16_short_A2_B2_S4_CS SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/prompt_bf16_short.cl
            DEFINES NA=2 NB=2 SN=4 COL_SCALE=1)
b70_variant(linear SET inkling_prompt NAME linear_prompt_bf16_short_A2_B2_S2_CS SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/prompt_bf16_short.cl
            DEFINES NA=2 NB=2 SN=2 INK_PREFILL=1 COL_SCALE=1)

# Inkling decode and verify: the rows of the inkling2 kernel table (cmake/kernel_table.cmake; kernels::inkling2's
# name functions read them). The format-only variants above are also used by the expert byte test. The capped variants
# here implement Inkling's epilogue.
set(INKLING_SMALL_M "")
foreach(M RANGE 1 8)
  # The controllers' down projection (K 4608 -> 64) is one column tile a work-group with 16 K slices
  # (kernels::linear::controller), the up projection (K 64) whole columns; both on the DPAS at every row count.
  foreach(ctrl "4608;64;1;16;16;_C16_S16;1" "64;2304;2;64;1;;0")
    list(GET ctrl 0 k)
    list(GET ctrl 1 n)
    list(GET ctrl 2 phase)
    list(GET ctrl 3 cols)
    list(GET ctrl 4 ksplit)
    list(GET ctrl 5 tag)
    list(GET ctrl 6 down)
    b70_variant(linear SET inkling ROLE controller ${M} ${down} ${cols} ${ksplit} NAME linear_step_bf16_M${M}_K${k}_N${n}${tag}_CTRL
                SOURCE ${GEMV_BF16_CL}
                DEFINES M=${M} K=${k} N=${n} COLS_PER_WG=${cols} KSPLIT=${ksplit} INK_CONTROLLER=${phase}
                        GEMV_AHEAD=4 BF16_DPAS=1)
  endforeach()
  foreach(kn "2304;3072" "2304;1024" "2304;384" "2304;64" "2304;200064" "3072;2304")
    list(GET kn 0 k)
    list(GET kn 1 n)
    if(M EQUAL 1 AND (kn STREQUAL "2304;200064" OR kn STREQUAL "3072;2304"))
      # one row of the head and o_proj: linear_rows, the row lists' form (kSmRows16Pool), so a row's bits do not depend
      # on the list that computes it (o_proj's one row: attn_post below, its epilogue the output convolution)
      set(wg "")
      set(wg_tag "")
      if(k EQUAL 3072)
        set(wg WG)
        set(wg_tag _wg)
      endif()
      add_gemm_sm_variant(1 ${k} ${n} 1 2 ${wg})
      b70_variant(linear SET inkling NAME linear_rows_int8_M1_K${k}_N${n}${wg_tag})
      list(APPEND INKLING_SMALL_M kernel_linear_rows_int8_M1_K${k}_N${n}${wg_tag})
    elseif(M EQUAL 1)
      # One row: the narrow linears (the taps) are too few work-groups to keep memory busy one read at a
      # time, so each sub-group has eight reads in flight (GEMV_AHEAD, bitwise); the wide ones (the fused q / k / v
      # projection) are faster without it.
      set(ahead GEMV_AHEAD=8)
      if(n GREATER 2304)
        set(ahead)
      endif()
      add_gemv_i8w_variant(${M} ${k} ${n} ${ahead})
      b70_variant(linear SET inkling NAME linear_step_int8_M${M}_K${k}_N${n})
    else()
      # o_proj (K 3072, N 2304, 36 column work-groups): the in-work-group K split (kSmallMTuning's wg row).
      set(wg "")
      set(wg_tag "")
      if(k EQUAL 3072)
        set(wg WG)
        set(wg_tag _wg)
      endif()
      add_gemm_sm_variant(${M} ${k} ${n} 1 2 ${wg})
      b70_variant(linear SET inkling NAME linear_rows_int8_M${M}_K${k}_N${n}${wg_tag})
      list(APPEND INKLING_SMALL_M kernel_linear_rows_int8_M${M}_K${k}_N${n}${wg_tag})
    endif()
  endforeach()
  foreach(kn "2304;128" "4608;64" "64;2304" "2304;1024")
    list(GET kn 0 k)
    list(GET kn 1 n)
    add_gemv_bf16_variant(${M} ${k} ${n} 64 1)
    b70_variant(linear SET inkling NAME linear_step_bf16_M${M}_K${k}_N${n})
  endforeach()
  if(M EQUAL 1)   # one row: the verify rows' form below
    b70_variant(linear SET inkling ROLE qkv 1 NAME linear_rows_int8_M1_K2304_N3072_QKV1024_FULL SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/rows.cl
                DEFINES M=1 K=2304 N=3072 S=1 LAYOUT=2 QKV_NKV=1024 INK_ATTN_PROJECTIONS=1)
  else()
    # the verify rows' fused projections from 7 rows read the next k-group's tiles one iteration ahead (I8_AHEAD,
    # bitwise). tp's half-width builds below read ahead at every row count.
    set(ahead "")
    if(M GREATER_EQUAL 7)
      set(ahead I8_AHEAD=1)
    endif()
    set(g256 "")
    if(M EQUAL 8)   # 256 registers at 8 rows: faster, bitwise
      set(g256 OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
    b70_variant(linear SET inkling ROLE qkv ${M} NAME linear_rows_int8_M${M}_K2304_N3072_QKV1024_FULL SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/rows.cl
                DEFINES M=${M} K=2304 N=3072 S=1 LAYOUT=2 QKV_NKV=1024 INK_ATTN_PROJECTIONS=1 ${ahead} ${g256})
  endif()
  if(NOT M EQUAL 1)   # the tap projections' verify rows (kernels::linear::kTapColumns)
    add_gemv_i8w_variant(${M} 2304 64 GEMV_AHEAD=3 GEMV_KSPLIT=16)   # kernels::linear::kTapKSplit
    b70_variant(linear SET inkling NAME linear_step_int8_M${M}_K2304_N64)
  else()   # and the one row's: the same K split
    b70_variant(linear SET inkling NAME linear_step_int8_M1_K2304_N64_KS
                SOURCE ${GEMV_I8W_CL} DEFINES M=1 K=2304 N=64 GEMV_AHEAD=3 GEMV_KSPLIT=16)
  endif()
  # the greedy head - the 2-bit candidate pass and the rescore at 512 columns with the full head's kernel.
  # The candidate pass on magic dequant (MG).
  add_gemm_sm_variant(${M} 2304 200064 1 3 MG XA)
  b70_variant(linear SET inkling NAME linear_rows_M${M}_K2304_N200064_S1_L3_mg_xa)
  if(NOT M EQUAL 1)   # the table's row is kSmVerify8: built at M 2..8, not at the one-row pass
    list(APPEND INKLING_SMALL_M kernel_linear_rows_M${M}_K2304_N200064_S1_L3_mg_xa)
  endif()
  add_gemm_sm_variant(${M} 2304 512 1 2)   # (one row too: kSmVerify8Pool)
  b70_variant(linear SET inkling NAME linear_rows_int8_M${M}_K2304_N512)
  list(APPEND INKLING_SMALL_M kernel_linear_rows_int8_M${M}_K2304_N512)
  if(M EQUAL 1)
    # o_proj with the output convolution and partial sum in its epilogue (INK_ATTN_POST).
    b70_variant(linear SET inkling ROLE attn_post NAME linear_rows_int8_M1_K3072_N2304_wg_CONV
                SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/rows.cl
                DEFINES M=1 K=3072 N=2304 S=1 LAYOUT=2 SPLITK=1 INK_ATTN_POST=1
                OPTIONS -cl-intel-256-GRF-per-thread)   # 256 registers: faster, bitwise
  endif()
endforeach()
foreach(M RANGE 9 16)
  foreach(ctrl "4608;64;1;16;16;_C16_S16;1" "64;2304;2;64;1;;0")
    list(GET ctrl 0 k)
    list(GET ctrl 1 n)
    list(GET ctrl 2 phase)
    list(GET ctrl 3 cols)
    list(GET ctrl 4 ksplit)
    list(GET ctrl 5 tag)
    list(GET ctrl 6 down)
    b70_variant(linear SET inkling ROLE controller ${M} ${down} ${cols} ${ksplit} NAME linear_step_bf16_M${M}_K${k}_N${n}${tag}_CTRL
                SOURCE ${GEMV_BF16_CL}
                DEFINES M=${M} K=${k} N=${n} COLS_PER_WG=${cols} KSPLIT=${ksplit} INK_CONTROLLER=${phase}
                        GEMV_AHEAD=4 BF16_DPAS=1)
  endforeach()
  add_gemm_sm_variant(${M} 3072 2304 1 2 WG)
  add_gemm_sm_variant(${M} 2304 200064 1 2)
  b70_variant(linear SET inkling NAME linear_rows_int8_M${M}_K3072_N2304_wg)
  b70_variant(linear SET inkling NAME linear_rows_int8_M${M}_K2304_N200064)
  list(APPEND INKLING_SMALL_M kernel_linear_rows_int8_M${M}_K3072_N2304_wg kernel_linear_rows_int8_M${M}_K2304_N200064)
  b70_variant(linear SET inkling ROLE qkv ${M} NAME linear_rows_int8_M${M}_K2304_N3072_QKV1024_FULL SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/rows.cl
              DEFINES M=${M} K=2304 N=3072 S=1 LAYOUT=2 QKV_NKV=1024 INK_ATTN_PROJECTIONS=1 I8_AHEAD=1)
  add_gemv_i8w_variant(${M} 2304 64 GEMV_AHEAD=3 GEMV_KSPLIT=16)
  b70_variant(linear SET inkling NAME linear_step_int8_M${M}_K2304_N64)
endforeach()

foreach(M RANGE 2 16)
  b70_variant(linear SET inkling ROLE attn_post_rows ${M} NAME linear_rows_int8_M${M}_K3072_N2304_wg_CONV_ROWS
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/rows.cl
              DEFINES M=${M} K=3072 N=2304 S=1 LAYOUT=2 SPLITK=1 INK_ATTN_POST=1 ${INK_BROW_DEFINES})
endforeach()
# The drafter's bf16 linears (kernels::linear::bf16_tiling): K split in 16 slices up to 3072 columns.
foreach(kn "2304;3072;_C16_S16;16;16" "3072;2304;_C16_S16;16;16" "2304;9216;;64;1" "9216;2304;_C16_S16;16;16")
  list(GET kn 0 k)
  list(GET kn 1 n)
  list(GET kn 2 tag)
  list(GET kn 3 cols)
  list(GET kn 4 ksplit)
  add_gemv_bf16_variant(8 ${k} ${n} ${cols} ${ksplit})
  b70_variant(linear SET inkling NAME linear_step_bf16_M8_K${k}_N${n}${tag})
endforeach()
foreach(M RANGE 1 8)   # the context k / v projections at every committed width
  add_gemv_bf16_variant(${M} 2304 1024 16 16)
  b70_variant(linear SET inkling NAME linear_step_bf16_M${M}_K2304_N1024_C16_S16)
endforeach()
add_gemv_i8w_variant(1 256 200064)
add_gemv_bf16_variant(1 5120 768 16 16)
b70_variant(linear SET inkling NAME linear_step_int8_M1_K256_N200064)
b70_variant(linear SET inkling NAME linear_step_bf16_M1_K5120_N768_C16_S16)

foreach(M RANGE 1 8)
  if(M EQUAL 1)
    # the verify rows' linear_rows_int8 at one row too: a row's chain is the same whatever M, so a row step of several
    # requests (and a lone request's verify rows) keeps each row's one-row bits
    b70_variant(linear SET inkling ROLE tp_qkv 1 NAME linear_rows_int8_M1_K2304_N1536_QKV512_FULL
                SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/rows.cl
                DEFINES M=1 K=2304 N=1536 S=1 LAYOUT=2 QKV_NKV=512 INK_ATTN_PROJECTIONS=1 INK_REL_N=192 I8_AHEAD=1
                OPTIONS -cl-intel-256-GRF-per-thread)
    b70_variant(linear SET inkling ROLE tp_o_proj 1 NAME linear_rows_int8_M1_K1536_N2304_wg
                SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/rows.cl
                DEFINES M=1 K=1536 N=2304 S=1 LAYOUT=2 SPLITK=1
                OPTIONS -cl-intel-256-GRF-per-thread)   # faster, bitwise
  else()
    set(g256 "")
    if(M EQUAL 8)   # 256 registers at 8 rows: faster, bitwise
      set(g256 OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
    b70_variant(linear SET inkling ROLE tp_qkv ${M} NAME linear_rows_int8_M${M}_K2304_N1536_QKV512_FULL
                SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/rows.cl
                DEFINES M=${M} K=2304 N=1536 S=1 LAYOUT=2 QKV_NKV=512 INK_ATTN_PROJECTIONS=1 INK_REL_N=192 I8_AHEAD=1
                ${g256})
    add_gemm_sm_variant(${M} 1536 2304 1 2 WG)
    b70_variant(linear SET inkling ROLE tp_o_proj ${M} NAME linear_rows_int8_M${M}_K1536_N2304_wg)
    list(APPEND INKLING_SMALL_M kernel_linear_rows_int8_M${M}_K1536_N2304_wg)
  endif()
endforeach()

# tp's row steps of 9..16 rows: the card's fused projections, o_proj, the experts' union (stopping at the card's part of
# the sum), and the crossings on their own 16-row landing (TP_MROWS 16 at every row count,
# bf16 wire; Engine::record_all_reduce's wide buffers: the 8-row lists keep theirs).
foreach(M RANGE 9 16)
  set(g256 "")
  if(M EQUAL 16)   # 256 registers at 16 rows: faster, bitwise
    set(g256 OPTIONS -cl-intel-256-GRF-per-thread)
  endif()
  b70_variant(linear SET inkling ROLE tp_qkv ${M} NAME linear_rows_int8_M${M}_K2304_N1536_QKV512_FULL
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/rows.cl
              DEFINES M=${M} K=2304 N=1536 S=1 LAYOUT=2 QKV_NKV=512 INK_ATTN_PROJECTIONS=1 INK_REL_N=192 I8_AHEAD=1
              ${g256})
  add_gemm_sm_variant(${M} 1536 2304 1 2 WG)
  b70_variant(linear SET inkling ROLE tp_o_proj ${M} NAME linear_rows_int8_M${M}_K1536_N2304_wg)
  list(APPEND INKLING_SMALL_M kernel_linear_rows_int8_M${M}_K1536_N2304_wg)
endforeach()
b70_variant(linear SET inkling_prompt NAME linear_prompt_int8_rot256_K1536 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/prompt_int8_rot256.cl DEFINES K=1536)
add_ocloc_kernel(linear_prompt_int8_rot256_K1536_F32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/prompt_int8_rot256.cl
                 DEFINES K=1536 QUANT_F32=1)
# The drafter's layers under tp: a card's 12 q / 4 kv heads and 4,608 of the MLP's columns (q 1,536, k / v 512, o_proj
# K 1,536, gate / up 4,608, down K 4,608; kernels::linear::bf16_tiling), the context k / v at 512 at every committed
# width, the prep and the attention at 12 q / 4 kv heads; the prompt pass's context store at 4 kv heads.
foreach(kn "2304;1536;_C16_S16;16;16" "1536;2304;_C16_S16;16;16" "2304;4608;;64;1" "4608;2304;_C16_S16;16;16")
  list(GET kn 0 k)
  list(GET kn 1 n)
  list(GET kn 2 tag)
  list(GET kn 3 cols)
  list(GET kn 4 ksplit)
  add_gemv_bf16_variant(8 ${k} ${n} ${cols} ${ksplit})
  b70_variant(linear SET inkling NAME linear_step_bf16_M8_K${k}_N${n}${tag})
endforeach()
foreach(M RANGE 1 8)
  add_gemv_bf16_variant(${M} 2304 512 16 16)
  b70_variant(linear SET inkling NAME linear_step_bf16_M${M}_K2304_N512_C16_S16)
endforeach()
# The drafter's head and Markov fold under tp by rows: a card's 100,032 of the 200,064 (the head's k-major tiles read
# at the whole head's stride, I8_N_STRIDE), the 7 draft rows' head on linear_rows's knobs for the whole head, the fold on
# linear_step_int8; each draft's pick over the card's rows, then the all-reduce and the same pick on both (TP_RANK).
i8_order_defs(200064 _ink_half_km)
b70_variant(linear SET inkling ROLE tp_draft_head NAME linear_rows_int8_M7_K2304_N100032_HS200064
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/rows.cl
            DEFINES M=7 K=2304 N=100032 S=1 LAYOUT=2 ${_ink_half_km} I8_N_STRIDE=200064)
b70_variant(linear SET inkling ROLE tp_draft_fold NAME linear_step_int8_M1_K256_N100032_HS200064 SOURCE ${GEMV_I8W_CL}
            DEFINES M=1 K=256 N=100032 ${_ink_half_km} I8_N_STRIDE=200064)
if(DFLASH_BUILT)
  # The packed drafter's layout-1 linears. Match the producers' slices to the prep / selector folds above.
  foreach(kns "2304 6144 4 XA" "4096 2304 4 CSG 2 PF XA" "2304 13824 4" "6912 2304 4 XA" "2304 576 12 XA"
              "2304 256 12 XA")
    separate_arguments(_kn UNIX_COMMAND "${kns}")
    list(POP_FRONT _kn _k _n _s)
    add_gemm_sm_variant(8 ${_k} ${_n} ${_s} 1 MG ${_kn})   # kSmallMTuning's int4 rows: what the block binds
    list(APPEND INKLING_SMALL_M kernel_${GEMM_SM_NAME})
  endforeach()
  foreach(M RANGE 1 8)
    if(M EQUAL 1)
      add_gemv_variant(1 9216 2304 8 1)
      add_gemv_variant(1 2304 2048 4 1)
    else()   # the context projection at 2..8 committed rows on linear_rows, one row on linear_step_int4
      add_gemm_sm_variant(${M} 9216 2304 8 1 MG)
      add_gemm_sm_variant(${M} 2304 2048 4 1 MG)
      list(APPEND INKLING_SMALL_M kernel_linear_rows_M${M}_K9216_N2304_S8_L1_mg kernel_linear_rows_M${M}_K2304_N2048_S4_L1_mg)
    endif()
  endforeach()
  foreach(M RANGE 9 16)   # ... and a row step's of several requests (their rows committed together)
    add_gemm_sm_variant(${M} 9216 2304 8 1 MG)
    add_gemm_sm_variant(${M} 2304 2048 4 1 MG)
    list(APPEND INKLING_SMALL_M kernel_linear_rows_M${M}_K9216_N2304_S8_L1_mg kernel_linear_rows_M${M}_K2304_N2048_S4_L1_mg)
  endforeach()
endif()
if(DFLASH_BUILT)
  foreach(kns "2304;6144;4" "4096;2304;4" "2304;13824;4" "6912;2304;4" "2304;576;12" "2304;256;12")
    list(GET kns 0 _k)
    list(GET kns 1 _n)
    list(GET kns 2 _s)
    add_gemm_sm_wide_variant(32 ${_k} ${_n} ${_s} 1 rc32 MG)
    list(APPEND INKLING_SMALL_M kernel_linear_rows_wide_M32_K${_k}_N${_n}_S${_s}_L1_mg_rc32_pf1_g256)
  endforeach()
  add_gemm_sm_variant(31 2304 200064 1 3 MG XA G256)
  list(APPEND INKLING_SMALL_M kernel_linear_rows_M31_K2304_N200064_S1_L3_mg_g256_xa_rs)
endif()
# tp: one card's form on a card's 100032 of the head's rows (card 1's 100026 live) - the 2-bit pass over the half,
# its 64 candidates a row, their exact rescore on the half's int8 tiles (ids the half's) - the lists merged on both
if(DFLASH_BUILT)
  add_gemm_sm_variant(7 2304 100032 1 3 MG XA)
  list(APPEND INKLING_SMALL_M kernel_linear_rows_M7_K2304_N100032_S1_L3_mg_xa)
  add_gemm_sm_variant(31 2304 100032 1 3 MG XA G256)   # the batched draft's 31 rows (256 GRF from 31, the whole head's)
  list(APPEND INKLING_SMALL_M kernel_linear_rows_M31_K2304_N100032_S1_L3_mg_g256_xa_rs)
endif()
if(DFLASH_BUILT)
  # L1: the drafter's linears int8 (one scale a row) on linear_rows_int8's in-work-group K split (kSmallMTuning's
  # rows, wg_ksl the last field): q||k||v, o, gate||up, down, the conv kernel projections and the selector's at the
  # block's 8 rows; the context projection of a step's committed rows (fc over the four taps, a layer's k||v) at 1..8
  # rows (linear_step_int8 at one). All read the next k-group's tiles ahead (bitwise against the same split).
  foreach(kn "2304;6144;12" "4096;2304;4" "2304;13824;12" "6912;2304;12" "2304;576;12" "2304;256;12")
    list(GET kn 0 _k)
    list(GET kn 1 _n)
    list(GET kn 2 _ksl)
    if(NOT TARGET kernel_linear_rows_int8_M8_K${_k}_N${_n}_wg${_ksl})
      add_gemm_sm_variant(8 ${_k} ${_n} 1 2 WG KSL ${_ksl} AHEAD)
      list(APPEND INKLING_SMALL_M kernel_linear_rows_int8_M8_K${_k}_N${_n}_wg${_ksl})
    endif()
  endforeach()
  foreach(M RANGE 1 8)
    foreach(kn "9216;2304;16" "2304;2048;12")
      list(GET kn 0 _k)
      list(GET kn 1 _n)
      list(GET kn 2 _ksl)
      if(M EQUAL 1)
        if(NOT TARGET kernel_linear_step_int8_M1_K${_k}_N${_n})
          add_gemv_i8w_variant(1 ${_k} ${_n})
        endif()
      elseif(NOT TARGET kernel_linear_rows_int8_M${M}_K${_k}_N${_n}_wg${_ksl})
        add_gemm_sm_variant(${M} ${_k} ${_n} 1 2 WG KSL ${_ksl} AHEAD)
        list(APPEND INKLING_SMALL_M kernel_linear_rows_int8_M${M}_K${_k}_N${_n}_wg${_ksl})
      endif()
    endforeach()
  endforeach()
  foreach(M RANGE 9 16)   # ... and a row step's of several requests
    foreach(kn "9216;2304;16" "2304;2048;12")
      list(GET kn 0 _k)
      list(GET kn 1 _n)
      list(GET kn 2 _ksl)
      add_gemm_sm_variant(${M} ${_k} ${_n} 1 2 WG KSL ${_ksl} AHEAD)
      list(APPEND INKLING_SMALL_M kernel_linear_rows_int8_M${M}_K${_k}_N${_n}_wg${_ksl})
    endforeach()
  endforeach()
endif()
if(DFLASH_Q4M_BUILT)
  set(_q4m_small_m "")
  foreach(kn "2048;2560" "2048;2048" "2048;12288" "6144;2048" "10240;2048" "2048;256")
    list(GET kn 0 _k)
    list(GET kn 1 _n)
    add_gemm_sm_variant(8 ${_k} ${_n} 1 2 WG)
    list(APPEND _q4m_small_m kernel_linear_rows_int8_M8_K${_k}_N${_n}_wg)
  endforeach()
  # its packed int4 g64 export at the same 8 rows (kSmallMTuning's layout-1 rows: one slice, magic dequant, each with
  # its row's knobs)
  foreach(kn "2048 2560" "2048 2048" "2048 12288 XA" "6144 2048" "10240 2048 PF" "2048 256 CSG 1 PF XA"
             "2048 512 CSG 1 PF XA")
    separate_arguments(_kn UNIX_COMMAND "${kn}")
    list(POP_FRONT _kn _k _n)
    add_gemm_sm_variant(8 ${_k} ${_n} 1 1 WG MG ${_kn})
    list(APPEND _q4m_small_m kernel_${GEMM_SM_NAME})
    if(NOT _k EQUAL 10240)   # the draft list's rows also at the 16-row batched pass (kSmDraft8W64; fc is the projection's)
      add_gemm_sm_variant(16 ${_k} ${_n} 1 1 WG MG ${_kn})
      list(APPEND _q4m_small_m kernel_${GEMM_SM_NAME})
    endif()
  endforeach()
  # the batched pass of four requests' blocks (kSmDraft8W): the draft list's int4 rows at 32 by linear_rows_wide's row
  # chunk, the 2-bit candidate head at its 31 rows at 256 GRF (kSmVerify8D31, g256_from 31)
  foreach(kn "2048;2560" "2048;2048" "2048;12288" "6144;2048" "2048;256" "2048;512")
    list(GET kn 0 _k)
    list(GET kn 1 _n)
    add_gemm_sm_wide_variant(32 ${_k} ${_n} 1 1 rc32 WG MG)
    list(APPEND _q4m_small_m kernel_linear_rows_wide_M32_K${_k}_N${_n}_S1_L1_wg_mg_rc32_pf1_g256)
    add_gemm_sm_wide_variant(64 ${_k} ${_n} 1 1 rc32 WG MG)   # eight blocks (kSmDraft8W64)
    list(APPEND _q4m_small_m kernel_linear_rows_wide_M64_K${_k}_N${_n}_S1_L1_wg_mg_rc32_pf1_g256)
  endforeach()
  # the rows projection's fc at 32 rows (kSmDraft8W: several requests' committed rows in one list)
  add_gemm_sm_wide_variant(32 10240 2048 1 1 rc32 WG MG)
  list(APPEND _q4m_small_m kernel_linear_rows_wide_M32_K10240_N2048_S1_L1_wg_mg_rc32_pf1_g256)
  add_gemm_sm_variant(15 2048 248320 1 3 MG XA)   # the 16-row pass's 15 (kSmVerify8D63)
  list(APPEND _q4m_small_m kernel_${GEMM_SM_NAME})
  add_gemm_sm_variant(31 2048 248320 1 3 MG XA G256)
  list(APPEND _q4m_small_m kernel_${GEMM_SM_NAME})
  add_gemm_sm_variant(63 2048 248320 1 3 MG XA G256)   # the 63 rows of eight blocks (kSmVerify8D63)
  list(APPEND _q4m_small_m kernel_${GEMM_SM_NAME})
  set_property(GLOBAL APPEND PROPERTY B70_GEMM_SM_KERNELS ${_q4m_small_m})   # gemm_sm_names_test's list
endif()
# Qwen3.8-Flash-Next's DFlash 2 drafter, its served form (kernels::drafter::flash_next_draft_variants(true)) - here,
# below add_gemm_sm_variant: the packed int4 linears at the block's 8 rows on linear_rows's in-work-group split
# (kSmallMTuning's rows: one slice, so the plain drafter_prep / drafter_select read them) and the target head's 2-bit candidate
# pass at the 7 draft rows; drafter_candidate is Qwen3.8's (the same head rows), drafter_rerank at K 2560 is in its block above.
if(DFLASH_Q4_BUILT)
  set(_fn_small_m kernel_linear_rows_M7_K2560_N248320_S1_L3_mg_xa)
  # (each with its kSmallMTuning row's knobs)
  foreach(kn "2560 6144" "4096 2560 PF XA" "2560 15360 XA" "7680 2560" "2560 640 XA" "2560 256 XA" "12800 2560"
             "2560 2048")
    separate_arguments(_kn UNIX_COMMAND "${kn}")
    list(POP_FRONT _kn _k _n)
    add_gemm_sm_variant(8 ${_k} ${_n} 1 1 WG MG ${_kn})
    list(APPEND _fn_small_m kernel_${GEMM_SM_NAME})
  endforeach()
  # its bf16 release, which loads as int8, at the same rows
  foreach(kn "2560;6144" "4096;2560" "2560;15360" "7680;2560" "2560;640" "2560;256" "12800;2560" "2560;2048")
    list(GET kn 0 _k)
    list(GET kn 1 _n)
    add_gemm_sm_variant(8 ${_k} ${_n} 1 2 WG)
    list(APPEND _fn_small_m kernel_${GEMM_SM_NAME})
  endforeach()
  add_gemm_sm_variant(7 2560 248320 1 3 MG XA)
  # beside several requests (kSmDraft8W64 / kSmDraft8W / kSmDraft7W63): the draft list's rows at the batched passes'
  # 16 rows (their row's knobs) and at 32 and 64 by linear_rows_wide's row chunk, fc at the rows projection's 32, the 2-bit
  # candidate head at 15, and at 31 and 63 at 256 GRF
  foreach(kn "2560 6144" "4096 2560 PF XA" "2560 15360 XA" "7680 2560" "2560 640 XA" "2560 256 XA" "2560 2048")
    separate_arguments(_kn UNIX_COMMAND "${kn}")
    list(POP_FRONT _kn _k _n)
    add_gemm_sm_variant(16 ${_k} ${_n} 1 1 WG MG ${_kn})
    list(APPEND _fn_small_m kernel_${GEMM_SM_NAME})
    foreach(_m 32 64)
      add_gemm_sm_wide_variant(${_m} ${_k} ${_n} 1 1 rc32 WG MG)
      list(APPEND _fn_small_m kernel_linear_rows_wide_M${_m}_K${_k}_N${_n}_S1_L1_wg_mg_rc32_pf1_g256)
    endforeach()
  endforeach()
  add_gemm_sm_wide_variant(32 12800 2560 1 1 rc32 WG MG)
  list(APPEND _fn_small_m kernel_linear_rows_wide_M32_K12800_N2560_S1_L1_wg_mg_rc32_pf1_g256)
  add_gemm_sm_variant(15 2560 248320 1 3 MG XA)
  list(APPEND _fn_small_m kernel_${GEMM_SM_NAME})
  foreach(_m 31 63)
    add_gemm_sm_variant(${_m} 2560 248320 1 3 MG XA G256)
    list(APPEND _fn_small_m kernel_${GEMM_SM_NAME})
  endforeach()
  set_property(GLOBAL APPEND PROPERTY B70_GEMM_SM_KERNELS ${_fn_small_m})   # gemm_sm_names_test's list
endif()
set_property(GLOBAL APPEND PROPERTY B70_GEMM_SM_KERNELS ${INKLING_SMALL_M})
# W8A8: a linear's bf16 input rotated by R_K and quantised a row (linear_prompt_int8_quant; K 7680 zero-extended to 8192)
b70_variant(linear SET lfm3 ROLE quant 2048 NAME linear_prompt_int8_quant_FMA_K2048 BUILD_IF B70_LFM3
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/prompt_int8.cl DEFINES PF_QUANT_HAD=1 NBLK=2 FWHT_FMA=1)
b70_variant(linear SET lfm3 ROLE quant 7680 NAME linear_prompt_int8_quant_FMA_K7680 BUILD_IF B70_LFM3
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/prompt_int8.cl DEFINES PF_QUANT_HAD=1 NBLK=8 PAD_K=1 FWHT_FMA=1)

# Any number of rows in one binary
foreach(form 0 1 2)
  set(_tags bf16 fp8 int8)
  list(GET _tags ${form} tag)
  add_ocloc_kernel(linear_rows_tiles_${tag} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/linear/rows_tiles.cl DEFINES FORM=${form}
                   DEPENDS ${_any_rows_h} OPTIONS -cl-intel-256-GRF-per-thread)
endforeach()
