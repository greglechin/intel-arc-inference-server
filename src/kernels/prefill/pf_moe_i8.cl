// pf_moe_i8 - the int8 prompt pass's (`--prefill-backend l0-int8`) MoE experts on the int8 DPAS: the int4 expert blocks
// (layout 1, the nibble xor 8 is the whole weight conversion: the native s4 operand) against int8 rows, per 64-k group
// an int32 sum of two k32 DPAS rescaled in fp32 by the block's f16 group scale x the row's group scale. Lossy (the
// rows' int8), deterministic: a row's value depends on its own row and the block only.
//
//   pf_moe_i8_gu(items, xq, xs, W, W_sh, h, hq, hs, row_tok, bf16_rows[, sig])  grid (N / WG_N, items)
//     gate||up + SiLU x up + the int8 quantisation of h in one launch. A is the chunk's x as int8 a token and 64-k
//     group (pf_moe_i8_quant's xq [C][K], xs [C][K / 64]), read in place through the sort's row table (row_tok, NONE
//     a zero row): the work-group stages each 64-k group of its item's 64 rows in local memory as the
//     DPAS A register image, one group ahead (pf_moe_q4gemm.cl's A_IDX scheme, three buffers and the split barrier),
//     and spans WGN sub-groups of 16 NB columns. The epilogue is pf_moe_gemm.cl's SiLU chain to bf16 h, then each
//     row's 64-column groups of h to int8 (s = max |h| / 127, one fp32 scale a row and group; the work-group's
//     sub-groups meet in local memory for a group's max): hq [rows][N / 2] int8, hs in 8-row blocks
//     [rows / 8][N / 128][8] (the down reads a block's eight rows' scales of a group in one load). `bf16_rows` 1: the
//     shared expert's rows are written bf16 to h instead ([rows][N / 2], for a tp card's combine down, which reads
//     them bf16); 2: every row (for the bf16 down).
//   pf_moe_i8_quant(x, xq, xs, C)                                              grid (C / 4)
//     x to int8 a token and 64-k group for the gate||up (one sub-group a token).
//   pf_moe_i8_dn(items, hq, hs, W, W_sh, out)                                  grid (N / WG_N, items)
//     the down over pf_moe_i8_gu's int8 rows: 32-row 2D block reads of hq, bf16 out [rows][N] (pf_moe_q4gemm.cl's
//     plain epilogue). A null W_sh skips the shared expert's items (a tp card's combine down runs them).
//
// Both take pf_moe_sort_mw's work items (block, first row, rows <= 64, -): a sub-group is 64 rows x 16 NB columns, and
// a 32-row item (an expert's odd last tile) runs its first 32 rows' DPAS only; stores stop at the item's last row.
// Q4_EXPERT_TABLE 1: W is the layer's table row, block e's address at W[e] (u64; VRAM or pinned host memory).
// INK_S4 1 (pf_moe_i8_gu only: Inkling's two-card `l0-int8` gate||up): W is ink_int8.cl's rotated s4 copy of the NVFP4
// blocks (ink_s4_weight: a column's step every 256 k, repeated in each 64-k tile's scales; each block followed by its
// NVFP4 outer scale, one fp32 word), xq / xs the rows rotated and quantised a token and 64-k group (ink_int8.cl's
// ink_quant_rot_g64). The sort's items are up to 256 rows: an item runs on four work-groups of 64 (grid
// (N / WG_N, 4 items)). The epilogue: each sum times the outer scale rounded once to bf16, then kol_pf_moe.cl's
// ink_prefill_swiglu (the softcapped SwiGLU) with the hardware's exp and divide (native_exp, native_divide) into bf16
// h [rows][N / 2]; no int8 h (the down reads bf16). With the correctly rounded exp and divide the epilogue held this
// form at 0.915x of the gathered one at 2,048 rows and 1.057x at 4,096; native, 0.847x and 0.977x (inkling2_pf_moe_test
// --bench-i8), the h error against the s4 copy's product the same to four places.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable
#pragma OPENCL EXTENSION cl_intel_split_work_group_barrier : enable

#if !defined(K) || !defined(N) || !defined(EXPERTS)
#error "pf_moe_i8: K, N (one expert block) and EXPERTS must be defined"
#endif
#ifndef NB
#define NB 2
#endif
#ifndef WGN
#define WGN 8
#endif
#ifndef Q4_EXPERT_TABLE
#define Q4_EXPERT_TABLE 0
#endif
#ifndef SILU_SIG
#define SILU_SIG 0
#endif
#ifndef PF_W
#define PF_W 2   /* the weight tiles prefetched into L1 this many groups ahead */
#endif
#ifndef INK_S4
#define INK_S4 0
#endif

#define SG 16
#define NONE 0xFFFFFFFFu
#define GROUP 64
#define TILE_U32 136
#define NA 8
#define R 64
#define CN (16 * NB)
#define WG_N (CN * WGN)
#define G (K / GROUP)
#define BLK_U32 ((size_t)(N / 16) * G * TILE_U32 + INK_S4)
#if N % WG_N != 0 || K % GROUP != 0
#error "pf_moe_i8: N whole work-group blocks, K whole 64-k groups"
#endif

#include "bf16.h"

enum LSC_LDCC { LSC_LDCC_DEFAULT, LSC_LDCC_L1UC_L3UC, LSC_LDCC_L1UC_L3C, LSC_LDCC_L1C_L3UC, LSC_LDCC_L1C_L3C };
void __builtin_IB_lsc_prefetch_global_uint(const __global uint* base, int off, enum LSC_LDCC c);

// group gg's 16 NB columns: 8 words a lane (its column's 64 nibbles) and the column's f16 scale
#define LOAD_GROUP(gg)                                                                             \
  _Pragma("unroll") for (int b = 0; b < NB; ++b) {                                                 \
    __global const uint* tl = Wb + ((size_t)((nb + 16u * (uint)b) / 16u) * G + (gg)) * TILE_U32;  \
    const uint8 v = intel_sub_group_block_read8(tl);                                               \
    bw[b][0] = as_int4(v.lo ^ (uint4)(0x88888888u));                                               \
    bw[b][1] = as_int4(v.hi ^ (uint4)(0x88888888u));                                               \
    sc[b] = (float)as_half(intel_sub_group_block_read_us((__global const ushort*)(tl + 128)));     \
  }
// a lane's 64-byte line of a 544-byte tile (lanes 0-8 cover it), into L1
#define PREFETCH_GROUP(gg)                                                                                         \
  _Pragma("unroll") for (int b = 0; b < NB; ++b) __builtin_IB_lsc_prefetch_global_uint(                            \
      Wb + ((size_t)((nb + 16u * (uint)b) / 16u) * G + (gg)) * TILE_U32 + pf_off, 0, LSC_LDCC_L1C_L3C);
// one group's DPAS: rows' 8-row block a (its two k32 halves a0, a1, its rows' scales xr) against every column block
#define GROUP_DPAS(a0, a1, xr, a)                                                                              \
  _Pragma("unroll") for (int b = 0; b < NB; ++b) {                                                             \
    int8 t = intel_sub_group_i8_i4_matrix_mad_k32(a0, bw[b][0], (int8)(0));                                   \
    t = intel_sub_group_i8_i4_matrix_mad_k32(a1, bw[b][1], t);                                                 \
    acc[a][b] = fma(convert_float8(t), (xr) * sc[b], acc[a][b]);                                               \
  }

#ifdef PF_MOE_I8_GU
// ---- gate||up + SiLU + int8 h ---------------------------------------------------------------------------------
#define HN (N / 2)
#define HG (HN / GROUP)                         /* h's 64-column groups: the down's scales a row */
#define SPG (2 * GROUP / CN)                    /* sub-groups a 64-column group of h */
#define A_LPR (WGN >= 32 ? 8 : WGN >= 16 ? 4 : 2) /* staging lanes a row */
#define A_KPL (GROUP / A_LPR)                   /* bytes a staging lane (of a row's 64-k group) */
#if NB % 2 || (WG_N % (2 * GROUP) && !INK_S4) || CN > 2 * GROUP || WGN < 8 || WGN > 32
#error "pf_moe_i8_gu: (gate, up) atom pairs, whole 64-column groups of h a work-group, a sub-group inside one, 8+ sub-groups"
#endif
#if INK_S4 && SILU_SIG
#error "pf_moe_i8_gu: INK_S4's epilogue is the softcapped SwiGLU"
#endif
#if A_KPL == 32
#define AV uint8
#define AV_LOAD vload8
#elif A_KPL == 16
#define AV uint4
#define AV_LOAD vload4
#else
#define AV uint2
#define AV_LOAD vload2
#endif
inline float silu_f32(float x) { return x / (1.0f + exp(-x)); }
#if INK_S4
// kol_pf_moe.cl's: tanh(a) for 0 <= a < 1/16, its series to a^7
inline float ink_tanh_small(float a) {
  const float s = a * a;
  return a + a * s * (-1.f / 3.f + s * (2.f / 15.f + s * (-17.f / 315.f)));
}
#endif

__attribute__((reqd_work_group_size(SG * WGN, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void pf_moe_i8_gu(__global const uint* restrict items, __global const uchar* restrict xq,
                           __global const float* restrict xs, __global const uint* restrict W,
                           __global const uint* restrict W_sh, __global ushort* restrict h,
                           __global uchar* restrict hq, __global float* restrict hs,
                           __global const uint* restrict row_tok, uint bf16_rows
#if SILU_SIG
                           , __global const ushort* restrict sig
#endif
                           ) {
#if INK_S4
  const uint it = get_group_id(1) / 4u, part = R * (get_group_id(1) % 4u);
#else
  const uint it = get_group_id(1), part = 0u;
#endif
  const uint e = items[4 * it];
  if (e == NONE || (e == EXPERTS && W_sh == 0)) return;   // uniform; the barriers below follow
  if (e != EXPERTS && W == 0) return;
  if (INK_S4 && items[4 * it + 2] <= part) return;        // uniform: past the item
  const uint row0 = items[4 * it + 1] + part;
  const uint rows = items[4 * it + 2] - part;
  const uint s = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint nb = get_group_id(0) * WG_N + CN * s;
#if Q4_EXPERT_TABLE
  __global const uint* restrict Wb =
      e == EXPERTS ? W_sh : (__global const uint*)(intptr_t)((__global const ulong*)W)[e];
#else
  __global const uint* restrict Wb = e == EXPERTS ? W_sh : W + (size_t)e * BLK_U32;
#endif
  const bool full = rows >= 64u;
  const uint pf_off = 16u * min(lane, 8u);
  float8 acc[NA][NB];
#pragma unroll
  for (int a = 0; a < NA; ++a)
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[a][b] = (float8)(0.0f);
  int4 bw[NB][2];
  float sc[NB];
  // A image of a group: row 8 blk + r, byte j of the 64 at ((blk 2 + j / 32) 8 + r) 32 + j % 32 - lane l of a k32
  // DPAS operand holds row r's bytes 2 l, 2 l + 1
  __local uint a_slm[3][R * GROUP / 4];
  __local float x_slm[3][R];
  const uint lid = get_local_id(0);
  const bool stager = lid < R * A_LPR;
  const uint a_row = lid / A_LPR, a_k = A_KPL * (lid % A_LPR);
  const uint a_tok = stager && a_row < rows ? row_tok[row0 + a_row] : NONE;
  const __global uchar* restrict a_src = xq + (size_t)(a_tok == NONE ? 0u : a_tok) * K + a_k;
  const uint a_dst = (((a_row / 8u) * 2u + a_k / 32u) * 8u + a_row % 8u) * 32u + a_k % 32u;
  AV a_next;
  float x_next = 0.0f;
#define A_STAGE(gg)                                                                              \
  do {                                                                                           \
    a_next = a_tok == NONE ? (AV)(0u) : AV_LOAD(0, (const __global uint*)(a_src + (gg) * GROUP)); \
    if (a_k == 0) x_next = a_tok == NONE ? 0.0f : xs[(size_t)a_tok * G + (gg)];                  \
  } while (0)
#define A_STORE(bf)                                                                   \
  do {                                                                                \
    if (stager) {                                                                     \
      *(__local AV*)((__local uchar*)a_slm[bf] + a_dst) = a_next;                     \
      if (a_k == 0) x_slm[bf][a_row] = x_next;                                        \
    }                                                                                 \
  } while (0)
  for (uint d = 0; d < PF_W && d < G; ++d) { PREFETCH_GROUP(d) }
  A_STAGE(0u);
  A_STORE(0);
  if (G > 1) A_STAGE(1u);
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint g = 0; g < G; ++g) {
    if (g + PF_W < G) { PREFETCH_GROUP(g + PF_W) }
    LOAD_GROUP(g)
    if (g + 1 < G) {
      A_STORE((g + 1) % 3u);
      if (g + 2 < G) A_STAGE(g + 2);
    }
    intel_work_group_barrier_arrive(CLK_LOCAL_MEM_FENCE);
    __local const ushort* restrict ab = (__local const ushort*)a_slm[g % 3u];
    __local const float* restrict xb = x_slm[g % 3u];
#pragma unroll
    for (int a = 0; a < NA; ++a)
      if (a < 4 || full) {
        const short8 a0 = as_short8(intel_sub_group_block_read_us8(ab + (uint)(2 * a) * 128u));
        const short8 a1 = as_short8(intel_sub_group_block_read_us8(ab + (uint)(2 * a + 1) * 128u));
        const float8 xr = vload8(0, xb + 8 * a);
        GROUP_DPAS(a0, a1, xr, a)
      }
    intel_work_group_barrier_wait(CLK_LOCAL_MEM_FENCE);
  }
#undef A_STAGE
#undef A_STORE

#if INK_S4
  // atom 2p gate, 2p + 1 its up: each sum x the outer scale rounded to bf16, packed g | u << 16 (the accumulators end
  // there: the SwiGLU's exps and divides then have the registers; with them live it spilled), then
  // ink_prefill_swiglu's h into h
  const float outer = as_float(Wb[BLK_U32 - 1]);
  uint gu[NA][NB / 2][8];
#pragma unroll
  for (int a = 0; a < NA; ++a)
#pragma unroll
    for (int p = 0; p < NB / 2; ++p)
#pragma unroll
      for (int r = 0; r < 8; ++r)
        gu[a][p][r] = (uint)rne_bf16(acc[a][2 * p][r] * outer) | (uint)rne_bf16(acc[a][2 * p + 1][r] * outer) << 16;
  const int live = min((int)R, (int)rows);
  __global ushort* restrict X = h + (size_t)row0 * HN;
#pragma unroll
  for (int a = 0; a < NA; ++a)
#pragma unroll
    for (int p = 0; p < NB / 2; ++p) {
      ushort xv[8];
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const float g = as_float(gu[a][p][r] << 16), u = as_float(gu[a][p][r] & 0xFFFF0000u);
        const float ga = fabs(g) * 0.25f, ub = fabs(u) * 0.04f;
        const float q = native_exp(-2.f * ga), pe = native_exp(-2.f * ub), q2 = q * q;
        const float num = (ga < 0.0625f ? ink_tanh_small(ga) : 1.f - q) * (ub < 0.0625f ? ink_tanh_small(ub) : 1.f - pe) *
                          (g < 0.f ? q2 : 1.f);
        const float den = (ga < 0.0625f ? 1.f : 1.f + q) * (ub < 0.0625f ? 1.f : 1.f + pe) * (1.f + q2);
        xv[r] = rne_bf16(as_float(as_uint(100.f * native_divide(num, den)) | ((as_uint(g) ^ as_uint(u)) & 0x80000000u)));
      }
      intel_sub_group_2d_block_write_16b_8r16x1c((__global void*)X, N, live, N,
                                                 (int2)((int)((nb + 32u * (uint)p) >> 1), 8 * a), xv);
    }
#else
  // pf_moe_gemm.cl's SiLU chain: atom 2p gate, 2p + 1 its up; h's bf16 value back into the gate's accumulator
#if SILU_SIG
#define PF_SILU(g) sig[g]
#else
#define PF_SILU(g) rne_bf16(silu_f32(bf16f(g)))
#endif
  const int live = min((int)R, (int)rows);
#pragma unroll
  for (int a = 0; a < NA; ++a)
#pragma unroll
    for (int p = 0; p < NB / 2; ++p) {
      const float8 gv = acc[a][2 * p], uv = acc[a][2 * p + 1];
      float8 hv;
#define PF_SILU_ROW(r) hv.s##r = bf16f(rne_bf16(bf16f(PF_SILU(rne_bf16(gv.s##r))) * bf16f(rne_bf16(uv.s##r))));
      PF_SILU_ROW(0) PF_SILU_ROW(1) PF_SILU_ROW(2) PF_SILU_ROW(3) PF_SILU_ROW(4) PF_SILU_ROW(5) PF_SILU_ROW(6)
      PF_SILU_ROW(7)
#undef PF_SILU_ROW
      acc[a][2 * p] = hv;
    }
#undef PF_SILU
  if (bf16_rows == 2u || (e == EXPERTS && bf16_rows == 1u)) {   // uniform: the rows bf16 into h
    __global ushort* restrict X = h + (size_t)row0 * HN;
#pragma unroll
    for (int a = 0; a < NA; ++a)
#pragma unroll
      for (int p = 0; p < NB / 2; ++p) {
        ushort xv[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) xv[r] = (ushort)(as_uint(acc[a][2 * p][r]) >> 16);
        intel_sub_group_2d_block_write_16b_8r16x1c((__global void*)X, N, live, N,
                                                   (int2)((int)((nb + 32u * (uint)p) >> 1), 8 * a), xv);
      }
    return;
  }
  // each row's max |h| over this sub-group's columns (lanes 0-7 store a block's eight), then lane l takes rows l,
  // l + 16, l + 32, l + 48: the max over the SPG sub-groups of its 64-column group, the factor 127 / max
  __local float red[WGN][R];
#pragma unroll
  for (int a = 0; a < NA; ++a) {
    float8 m = fabs(acc[a][0]);
#pragma unroll
    for (int p = 1; p < NB / 2; ++p) m = fmax(m, fabs(acc[a][2 * p]));
    float mine = 0.0f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const float mr = sub_group_reduce_max(m[r]);
      mine = lane == (uint)r ? mr : mine;
    }
    if (lane < 8u) red[s][8 * a + lane] = mine;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint s0 = s / SPG * SPG;
  const uint hc = nb / 2u;   // this sub-group's first h column
  float inv[R / SG];
#pragma unroll
  for (int i = 0; i < R / SG; ++i) {
    const uint row = lane + SG * (uint)i;
    float gm = red[s0][row];
#pragma unroll
    for (uint j = 1; j < SPG; ++j) gm = fmax(gm, red[s0 + j][row]);
    inv[i] = gm > 0.0f ? 127.0f / gm : 0.0f;
    if (s == s0 && row < (uint)live) {   // the group's scale
      const uint rr = row0 + row;
      hs[((size_t)(rr / 8u) * HG + hc / GROUP) * 8u + rr % 8u] = gm / 127.0f;
    }
  }
#pragma unroll
  for (int a = 0; a < NA; ++a)
#pragma unroll
    for (int p = 0; p < NB / 2; ++p) {
      uchar qv[8];
#pragma unroll
      for (int r = 0; r < 8; ++r)
        qv[r] = (uchar)convert_char_sat_rte(acc[a][2 * p][r] * intel_sub_group_shuffle(inv[(8 * a + r) / SG], (8 * a + r) % SG));
      intel_sub_group_2d_block_write_8b_8r16x1c((__global void*)(hq + (size_t)row0 * HN), HN, live, HN,
                                                (int2)((int)(hc + 16u * (uint)p), 8 * a), qv);
    }
#endif
}

// x [C][K] bf16 -> int8 a token and 64-k group, xq [C][K] and xs [C][K / 64] (s = max |x| / 127, 0 for an all-zero
// group): one sub-group a token, a group a step (lane l: values l, l + 16, l + 32, l + 48 of it)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void pf_moe_i8_quant(__global const ushort* restrict x, __global uchar* restrict xq, __global float* restrict xs,
                              uint C) {
  const uint t = get_group_id(0) * 4u + get_sub_group_id();
  if (t >= C) return;
  const uint lane = get_sub_group_local_id();
#pragma unroll 4
  for (uint g = 0; g < G; ++g) {
    const ushort4 v = intel_sub_group_block_read_us4(x + (size_t)t * K + g * GROUP);
    const float4 f = (float4)(bf16f(v.s0), bf16f(v.s1), bf16f(v.s2), bf16f(v.s3));
    const float m = sub_group_reduce_max(fmax(fmax(fabs(f.s0), fabs(f.s1)), fmax(fabs(f.s2), fabs(f.s3))));
    const float inv = m > 0.0f ? 127.0f / m : 0.0f;
    intel_sub_group_block_write_uc4(xq + (size_t)t * K + g * GROUP, as_uchar4(convert_char4_sat_rte(f * inv)));
    if (lane == 0) xs[(size_t)t * G + g] = m / 127.0f;
  }
}
#endif  // PF_MOE_I8_GU

#ifdef PF_MOE_I8_DN
// ---- down over int8 h -----------------------------------------------------------------------------------------
__attribute__((reqd_work_group_size(SG * WGN, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void pf_moe_i8_dn(__global const uint* restrict items, __global const uchar* restrict A,
                           __global const float* restrict hs, __global const uint* restrict W,
                           __global const uint* restrict W_sh, __global ushort* restrict out) {
  const uint it = get_group_id(1);
  const uint e = items[4 * it];
  if (e == NONE || (e == EXPERTS && W_sh == 0)) return;
  if (e != EXPERTS && W == 0) return;
  const uint mb = items[4 * it + 1];
  const uint rows = items[4 * it + 2];
  const uint s = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint nb = get_group_id(0) * WG_N + CN * s;
#if Q4_EXPERT_TABLE
  __global const uint* restrict Wb =
      e == EXPERTS ? W_sh : (__global const uint*)(intptr_t)((__global const ulong*)W)[e];
#else
  __global const uint* restrict Wb = e == EXPERTS ? W_sh : W + (size_t)e * BLK_U32;
#endif
  __global const uchar* restrict Ab = A + (size_t)mb * K;
  const bool full = rows >= 64u;
  const uint pf_off = 16u * min(lane, 8u);
  float8 acc[NA][NB];
#pragma unroll
  for (int a = 0; a < NA; ++a)
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[a][b] = (float8)(0.0f);
  int4 bw[NB][2];
  float sc[NB];
  for (uint d = 0; d < PF_W && d < G; ++d) { PREFETCH_GROUP(d) }
  for (uint g = 0; g < G; ++g) {
    if (g + PF_W < G) { PREFETCH_GROUP(g + PF_W) }
    LOAD_GROUP(g)
    const uint k0 = g * GROUP;
    // 32 rows x 64 int8 k a message: afrag[r][c 32 + i] = the k32 half c of row i
    ushort afrag[2][64];
#pragma unroll
    for (int r = 0; r < 2; ++r)
      if (r == 0 || full)
        intel_sub_group_2d_block_read_16b_32r16x2c((__global void*)(Ab + (size_t)(32 * r) * K + k0), K - (int)k0, 32, K,
                                                   (int2)(0, 0), afrag[r]);
#pragma unroll
    for (int a = 0; a < NA; ++a)
      if (a < 4 || full) {
        const short8 a0 = as_short8(vload8(0, afrag[a / 4] + (uint)(8 * (a % 4))));
        const short8 a1 = as_short8(vload8(0, afrag[a / 4] + (uint)(32 + 8 * (a % 4))));
        const float8 xr = vload8(0, hs + ((size_t)(mb / 8u + (uint)a) * G + g) * 8u);
        GROUP_DPAS(a0, a1, xr, a)
      }
  }
  const int live = min((int)R, (int)rows);
  __global ushort* restrict Y = out + (size_t)mb * N;
#pragma unroll
  for (int a = 0; a < NA; ++a)
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      const float8 v = acc[a][b];
      ushort yv[8];
      yv[0] = rne_bf16(v.s0); yv[1] = rne_bf16(v.s1); yv[2] = rne_bf16(v.s2); yv[3] = rne_bf16(v.s3);
      yv[4] = rne_bf16(v.s4); yv[5] = rne_bf16(v.s5); yv[6] = rne_bf16(v.s6); yv[7] = rne_bf16(v.s7);
      intel_sub_group_2d_block_write_16b_8r16x1c((__global void*)Y, N * 2, live, N * 2,
                                                 (int2)((int)(nb + 16u * (uint)b), 8 * a), yv);
    }
}
#endif  // PF_MOE_I8_DN
