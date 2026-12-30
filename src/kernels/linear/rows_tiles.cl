// linear/rows_tiles.cl - a linear over any number of rows in one binary: out[m][n] = sum_k x[m][k] w[n][k], fp32, from bf16
// rows and a weight in tiles of 16 outputs, whose values are exact in bf16 in every form:
//   FORM 0   bf16 tiles [N / 16][K / 8][8 k][16 n]
//   FORM 1   MXFP8 tiles [N / 16][K / 64] (experts/fp4.h, WFMT 2)
//   FORM 2   int8 tiles [N / 16][K / 16][16 k][16 n] and a scale an output, which the sum is multiplied by (`scales`)
//
//   linear_rows_tiles(w, x, out, rows, K, N, scales, pitch)   grid (N / 16, ceil(rows / 8)), a work-group of 8 sub-groups
//     a row of x is `pitch` values behind the one before, K or more
//   linear_rows_unpack(w, to, n0, n, K)               grid (n / 16, K / 16): outputs [n0, n0 + n) as bf16 [K][n]   (FORM 0, 1)
//
// A work-group reads one tile once for its eight rows: each sub-group an eighth of the inputs, on the matrix engine, and
// the eight sums are added pairwise. A row's bits do not depend on its place or on the rows beside it. K: a multiple of 64.
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable
#pragma OPENCL FP_CONTRACT OFF   // a sum of products is written as fma where it is one
#include "bf16.h"
#if FORM == 1
#define WFMT 2
#include "experts/fp4.h"
#endif

#define SG 16
#define KS 8
#define MT 8

// Inputs [16 b, 16 b + 16) of a tile, this lane's output, as the matrix engine takes them: word j holds inputs 2 j, 2 j + 1.
#if FORM == 1
inline int8 weights(const __global uint* restrict tile, uint b, uint lane) {
  const __global uint* t = tile + (b / 4) * TILE_U32;
  const uint in = b % 4;
  const float s = fp_tile_scale(t, lane, in * 16) * 0x1p8f;
  const uint4 v = intel_sub_group_block_read4(t + in * 64);
  uint w[8];
#pragma unroll
  for (uint j = 0; j < 4; ++j) {
    const uint c = v[j];
    // codes 0 and 2, then 1 and 3, 16 bits apart
    const float2 even = convert_float2(as_half2(((c & 0x00800080u) << 8) | ((c & 0x007F007Fu) << 7))) * s;
    const uint o = c >> 8;
    const float2 odd = convert_float2(as_half2(((o & 0x00800080u) << 8) | ((o & 0x007F007Fu) << 7))) * s;
    w[2 * j] = (as_uint(even.x) >> 16) | (as_uint(odd.x) & 0xFFFF0000u);
    w[2 * j + 1] = (as_uint(even.y) >> 16) | (as_uint(odd.y) & 0xFFFF0000u);
  }
  return (int8)(as_int(w[0]), as_int(w[1]), as_int(w[2]), as_int(w[3]), as_int(w[4]), as_int(w[5]), as_int(w[6]), as_int(w[7]));
}
#define TILE_T uint
#define TILE_WORDS(K) ((size_t)((K) / 64) * TILE_U32)
#elif FORM == 2
inline int8 weights(const __global uchar* restrict tile, uint b, uint lane) {
  const char16 c = as_char16(intel_sub_group_block_read_uc16(tile + b * 256));
  const float8 even = convert_float8(c.even), odd = convert_float8(c.odd);
  return as_int8((as_uint8(even) >> 16) | (as_uint8(odd) & 0xFFFF0000u));
}
#define TILE_T uchar
#define TILE_WORDS(K) ((size_t)(K) * 16)
#else
inline int8 weights(const __global ushort* restrict tile, uint b, uint lane) {
  const ushort8 lo = intel_sub_group_block_read_us8(tile + b * 256), hi = intel_sub_group_block_read_us8(tile + b * 256 + 128);
  return (int8)(as_int((ushort2)(lo.s0, lo.s1)), as_int((ushort2)(lo.s2, lo.s3)), as_int((ushort2)(lo.s4, lo.s5)),
                as_int((ushort2)(lo.s6, lo.s7)), as_int((ushort2)(hi.s0, hi.s1)), as_int((ushort2)(hi.s2, hi.s3)),
                as_int((ushort2)(hi.s4, hi.s5)), as_int((ushort2)(hi.s6, hi.s7)));
}
#define TILE_T ushort
#define TILE_WORDS(K) ((size_t)(K) * 16)
#endif

__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(SG * KS, 1, 1)))
__kernel void linear_rows_tiles(__global const TILE_T* restrict w, __global const ushort* restrict x, __global float* restrict out,
                         uint rows, uint K, uint N, __global const float* restrict scales, uint pitch) {
  __local float part[KS][MT][SG];
  const uint lane = get_sub_group_local_id(), q = get_sub_group_id(), tile = get_group_id(0);
  const uint m0 = get_group_id(1) * MT, live = min((uint)MT, rows - m0);
  const __global TILE_T* restrict t = w + tile * TILE_WORDS(K);
  const uint blocks = K / 16;
  float8 acc = 0.f;
  for (uint b = blocks * q / KS; b < blocks * (q + 1) / KS; ++b) {
    ushort8 a;
#pragma unroll
    for (uint i = 0; i < MT; ++i)   // a row that is not there: the last one again, never stored
      a[i] = intel_sub_group_block_read_us(x + (size_t)(m0 + min(i, live - 1)) * pitch + b * 16);
    acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(a), weights(t, b, lane), acc);
  }
#pragma unroll
  for (uint i = 0; i < MT; ++i) part[q][i][lane] = acc[i];
  barrier(CLK_LOCAL_MEM_FENCE);
  if (q < live) {   // a sub-group a row
    const float sum = ((part[0][q][lane] + part[1][q][lane]) + (part[2][q][lane] + part[3][q][lane])) +
                      ((part[4][q][lane] + part[5][q][lane]) + (part[6][q][lane] + part[7][q][lane]));
#if FORM == 2
    out[(size_t)(m0 + q) * N + tile * SG + lane] = sum * scales[tile * SG + lane];
#else
    out[(size_t)(m0 + q) * N + tile * SG + lane] = sum;
#endif
  }
}

#if FORM != 2
__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(SG, 1, 1)))
__kernel void linear_rows_unpack(__global const TILE_T* restrict w, __global ushort* restrict to, uint n0, uint n, uint K) {
  const uint lane = get_sub_group_local_id(), tile = get_group_id(0), b = get_group_id(1);
  const int8 v = weights(w + (n0 / 16 + tile) * TILE_WORDS(K), b, lane);
#pragma unroll
  for (uint j = 0; j < 8; ++j) {
    const ushort2 two = as_ushort2(v[j]);
    intel_sub_group_block_write_us(to + (size_t)(b * 16 + 2 * j) * n + tile * SG, two.x);
    intel_sub_group_block_write_us(to + (size_t)(b * 16 + 2 * j + 1) * n + tile * SG, two.y);
  }
}
#endif
