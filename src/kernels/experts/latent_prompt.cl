// experts/latent_prompt.cl - experts/latent.cl's experts over a prompt's chunk, its rows sorted by the expert they go to
// (experts/prompt_sort.cl, whose work items and tables these read).
//
//   experts_latent_prompt_up      grid (INTER / 128, items)    y = E4M3(relu(16 tanh(W1 x / 16))^2), bf16 [sorted rows][INTER]
//   experts_latent_prompt_down    grid (LATENT / 128, items)   W2 y, fp32 [sorted rows][LATENT]
//   experts_latent_prompt_sum     grid (1, rows)               a row's TOP by weight: this card's part, bf16
//   experts_latent_prompt_norm    grid (1, rows)               both cards' parts, RMSNorm
//
// A work item is up to 64 sorted rows of one expert, a sub-group 32 of them by 32 outputs on the matrix engine. The first
// product reads its rows in place through the sort's table of rows. Items of the block behind the last expert are nobody's.
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL FP_CONTRACT OFF   // a sum of products is written as fma where it is one
#include "bf16.h"
#include "fp8_round.h"
#include "experts/clamped_relu.h"
#define WFMT 3
#include "experts/fp4.h"
#define SG 16
#define NONE 0xFFFFFFFFu
#define ROUTE_WORDS 32
#define ROWS 32

// Inputs [16 b, 16 b + 16) of a tile of 64, as the matrix engine takes them.
inline int8 weights16(const __global uint* restrict tile, uint b, uint lane) {
  const float s = fp_tile_scale(tile, lane, b * 16) * 0x1p14f;
  const uint2 c = intel_sub_group_block_read2(tile + b * 32);
  uint w[8];
#pragma unroll
  for (uint j = 0; j < 2; ++j) {
    const uint v = c[j];
    float2 f[4];   // codes i and i + 4
#pragma unroll
    for (uint i = 0; i < 4; ++i) {
      const uint t = v >> (4 * i);
      f[i] = convert_float2(as_half2(((t & 0x00080008u) << 12) | ((t & 0x00070007u) << 9))) * s;
    }
    w[4 * j] = (as_uint(f[0].x) >> 16) | (as_uint(f[1].x) & 0xFFFF0000u);
    w[4 * j + 1] = (as_uint(f[2].x) >> 16) | (as_uint(f[3].x) & 0xFFFF0000u);
    w[4 * j + 2] = (as_uint(f[0].y) >> 16) | (as_uint(f[1].y) & 0xFFFF0000u);
    w[4 * j + 3] = (as_uint(f[2].y) >> 16) | (as_uint(f[3].y) & 0xFFFF0000u);
  }
  return as_int8((uint8)(w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]));
}

// The sums of ROWS rows, two tiles of outputs. `row`: a lane's two of the rows' places in `x`, rows r and r + 16.
inline void product(const __global uint* restrict w, const __global ushort* restrict x, uint2 row, uint K, uint lane,
                    float8 acc[2][ROWS / 8]) {
#pragma unroll
  for (uint t = 0; t < 2; ++t)
#pragma unroll
    for (uint i = 0; i < ROWS / 8; ++i) acc[t][i] = 0.f;
  const size_t tile = (size_t)(K / 64) * TILE_U32;
  for (uint g = 0; g < K / 64; ++g) {
    ushort8 a[4][ROWS / 8];
#pragma unroll
    for (uint r = 0; r < ROWS; ++r) {
      const uint at = r < 16 ? sub_group_broadcast(row.x, r % 16) : sub_group_broadcast(row.y, r % 16);
      const ushort4 v = intel_sub_group_block_read_us4(x + (size_t)at * K + g * 64);
#pragma unroll
      for (uint b = 0; b < 4; ++b) a[b][r / 8][r % 8] = v[b];
    }
#pragma unroll
    for (uint t = 0; t < 2; ++t)
#pragma unroll
      for (uint b = 0; b < 4; ++b) {
        const int8 v = weights16(w + t * tile + (size_t)g * TILE_U32, b, lane);
#pragma unroll
        for (uint i = 0; i < ROWS / 8; ++i)
          acc[t][i] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(a[b][i]), v, acc[t][i]);
      }
  }
}

__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void experts_latent_prompt_up(__global const uint* restrict items, __global const uint* restrict row_of,
                              __global const ushort* restrict x, __global const ulong* restrict table,
                              __global ushort* restrict y) {
  const uint4 it = vload4(get_group_id(1), items);
  if (it.s0 >= EXPERTS) return;
  const uint under = get_sub_group_id() / 4, c = get_group_id(0) * 128 + get_sub_group_id() % 4 * 32;
  if (under * ROWS >= it.s2) return;
  const uint first = it.s1 + under * ROWS, n = min((uint)ROWS, it.s2 - under * ROWS);
  const uint lane = get_sub_group_local_id();
  uint2 row = (uint2)(lane < n ? row_of[first + lane] : NONE, lane + 16 < n ? row_of[first + lane + 16] : NONE);
  const uint own = row_of[it.s1];   // for a padding row, which nobody reads
  row = (uint2)(row.x == NONE ? own : row.x, row.y == NONE ? own : row.y);
  float8 acc[2][ROWS / 8];
  product((__global const uint*)table[it.s0] + (size_t)(c / 16) * (LATENT / 64) * TILE_U32, x, row, LATENT, lane, acc);
#pragma unroll
  for (uint r = 0; r < ROWS; ++r) {
    if (r >= n) continue;   // the same for the whole sub-group
    const float p = bf16f(rne_bf16(clamped_tanh(acc[0][r / 8][r % 8]))), q = bf16f(rne_bf16(clamped_tanh(acc[1][r / 8][r % 8])));
    const float a = bf16f(rne_bf16(p * p)), b = bf16f(rne_bf16(q * q));
    const float scale = fp8_act_scale(sub_group_reduce_max(fmax(a, b)));
    __global ushort* const to = y + (size_t)(first + r) * INTER + c;
    intel_sub_group_block_write_us(to, rne_bf16(fp8_over(a, scale) * scale));
    intel_sub_group_block_write_us(to + SG, rne_bf16(fp8_over(b, scale) * scale));
  }
}

__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void experts_latent_prompt_down(__global const uint* restrict items, __global const ushort* restrict y,
                                __global const ulong* restrict table, __global float* restrict out) {
  const uint4 it = vload4(get_group_id(1), items);
  if (it.s0 >= EXPERTS) return;
  const uint under = get_sub_group_id() / 4, c = get_group_id(0) * 128 + get_sub_group_id() % 4 * 32;
  if (under * ROWS >= it.s2) return;
  const uint first = it.s1 + under * ROWS, n = min((uint)ROWS, it.s2 - under * ROWS);
  const uint lane = get_sub_group_local_id();
  float8 acc[2][ROWS / 8];
  product((__global const uint*)table[EXPERTS + it.s0] + (size_t)(c / 16) * (INTER / 64) * TILE_U32, y,
          (uint2)(first + min(lane, n - 1), first + min(lane + 16, n - 1)), INTER, lane, acc);
#pragma unroll
  for (uint r = 0; r < ROWS; ++r) {
    if (r >= n) continue;
    __global uint* const to = (__global uint*)(out + (size_t)(first + r) * LATENT + c);
    intel_sub_group_block_write(to, as_uint(acc[0][r / 8][r % 8]));
    intel_sub_group_block_write(to + SG, as_uint(acc[1][r / 8][r % 8]));
  }
}

__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void experts_latent_prompt_sum(__global const uint* restrict route, __global const uint* restrict pairs,
                               __global const float* restrict y, __global ushort* restrict part) {
  const uint m = get_group_id(1);
#pragma unroll
  for (uint i = 0; i < LATENT / 256; ++i) {
    const uint c = i * 256 + get_local_id(0);
    float t = 0.f;
#pragma unroll
    for (uint s = 0; s < TOP; ++s)
      t = fma(as_float(route[(size_t)m * ROUTE_WORDS + TOP + s]), y[(size_t)pairs[(size_t)m * TOP + s] * LATENT + c], t);
    part[(size_t)m * LATENT + c] = rne_bf16(t);
  }
}

// `peer` null: the part is the whole sum.
__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void experts_latent_prompt_norm(__global const ushort* restrict part, __global const ushort* restrict peer,
                                __global const float* restrict norm, __global ushort* restrict x) {
  __local float red[16];
  const uint m = get_group_id(1), lid = get_local_id(0);
  float v[LATENT / 256], ss = 0.f;
#pragma unroll
  for (uint i = 0; i < LATENT / 256; ++i) {
    const size_t c = (size_t)m * LATENT + i * 256 + lid;
    v[i] = bf16f(part[c]);
    if (peer != 0) v[i] = bf16f(rne_bf16(v[i] + bf16f(peer[c])));
    ss += v[i] * v[i];
  }
  red[get_sub_group_id()] = sub_group_reduce_add(ss);
  barrier(CLK_LOCAL_MEM_FENCE);
  float all = 0.f;
#pragma unroll
  for (uint i = 0; i < 16; ++i) all += red[i];
  const float inv = 1.0f / sqrt(all / (float)LATENT + 1e-5f);
#pragma unroll
  for (uint i = 0; i < LATENT / 256; ++i)
    x[(size_t)m * LATENT + i * 256 + lid] = rne_bf16(bf16f(rne_bf16(v[i] * inv)) * norm[i * 256 + lid]);
}
