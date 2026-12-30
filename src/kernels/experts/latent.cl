// experts/latent.cl - routed experts of two matrices around a squared ReLU, in a narrower row than the model's (LATENT), in
// MXFP4 on rows rounded to E4M3: a decode list of any number of rows. EXPERTS of them, TOP a row by a sigmoid router.
//
//   experts_latent_in      grid (1, rows)           the products' row -> the experts' input, rounded for 32 columns
//   experts_latent_route   grid (1, rows)           score = sigmoid(logit) + bias; the TOP best, ties to the lower id, each with
//                                           sigmoid / (their sum) x ROUTE_SCALE; CPU: the row and its route to host memory
//   experts_latent_plan    grid (1, rows)           the distinct experts in the order they first come up, with their rows
//   experts_latent_up      grid (INTER / 64, 10 x rows)    y = E4M3(relu(16 tanh(W1 x / 16))^2), bf16
//   experts_latent_down    grid (LATENT / 32, 10 x rows)   W2 y, fp32, a row a (row, slot)
//   experts_latent_finish  grid (1, rows)           sum of a row's TOP by weight, both cards', to bf16; RMSNorm
//
// A route row: 32 words, the ids [0, TOP), the weights' fp32 bits [TOP, 2 TOP). The plan: how many sets, then from PLAN_SETS
// on a set's expert, its first place among the pairs, how many, and whether the CPU has it; the pairs, row x TOP + slot,
// from PLAN_PAIRS on. An expert's matrix is read at the address the table names, on the card or in host memory; each work
// group reads its part of one matrix once for up to eight rows. The products are summed in fp32 in the inputs' order in
// slices, which are added pairwise: a row's bits are the same in every list, and the CPU's (cpu_expert) are the card's.
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL FP_CONTRACT OFF   // a sum of products is written as fma where it is one
#include "bf16.h"
#include "cards/crossing.h"
#include "fp8_round.h"
#include "experts/clamped_relu.h"
#define WFMT 3
#include "experts/fp4.h"
#define SG 16
#define IN_N (EXPERTS + LATENT)   // the products' row: the logits, then the latent
#define ROUTE_WORDS 32
#define PLAN_SETS 16
#define PLAN_PAIRS (PLAN_SETS + 4 * 640)
#if TOP != 10 || EXPERTS != 512 || LATENT % 256 != 0 || INTER % 64 != 0
#error "experts/latent.cl: 512 experts, 10 a row"
#endif
#ifndef CPU
#define CPU 0
#endif

__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void experts_latent_in(__global const float* restrict y, __global ushort* restrict x) {
  const uint m = get_group_id(1);
  for (uint c = get_sub_group_id() * 32; c < LATENT; c += 256) {   // 32 columns a sub-group at a time
    __global const uint* const from = (__global const uint*)(y + (size_t)m * IN_N + EXPERTS + c);
    const float a = bf16f(rne_bf16(as_float(intel_sub_group_block_read(from))));
    const float b = bf16f(rne_bf16(as_float(intel_sub_group_block_read(from + SG))));
    const float scale = fp8_act_scale(sub_group_reduce_max(fmax(fabs(a), fabs(b))));
    intel_sub_group_block_write_us(x + (size_t)m * LATENT + c, rne_bf16(fp8_over(a, scale) * scale));
    intel_sub_group_block_write_us(x + (size_t)m * LATENT + c + SG, rne_bf16(fp8_over(b, scale) * scale));
  }
}

__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void experts_latent_route(__global const float* restrict y, __global const float* restrict bias,
                           __global uint* restrict route
#if CPU
                           , __global const ushort* restrict x, __global ushort* restrict host_x,
                           __global uint* restrict host_route
#endif
) {
  __local float key[EXPERTS];
  __local uint id[TOP];
  __local float score[TOP];
  const uint m = get_group_id(1), lid = get_local_id(0);
  y += (size_t)m * IN_N;
  float mine[2], own[2];
#pragma unroll
  for (uint i = 0; i < 2; ++i) {
    const uint e = lid + 256 * i;
    own[i] = 1.0f / (1.0f + exp(-y[e]));
    const float k = own[i] + bias[e];
    mine[i] = isnan(k) ? INFINITY : k;
    key[e] = mine[i];
    if (e < TOP) {   // a defined row whatever the keys are
      id[e] = e;
      score[e] = 0.f;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
  for (uint i = 0; i < 2; ++i) {
    const uint e = lid + 256 * i;
    uint rank = 0;
    for (uint o = 0; o < EXPERTS; ++o) rank += (key[o] > mine[i] || (key[o] == mine[i] && o < e)) ? 1u : 0u;
    if (rank < TOP) {
      id[rank] = e;
      score[rank] = own[i];
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  float sum = 0.f;
#pragma unroll
  for (uint i = 0; i < TOP; ++i) sum += score[i];
  if (lid < ROUTE_WORDS) {
    const uint v = lid < TOP ? id[lid] : lid < 2 * TOP ? as_uint(score[lid - TOP] / sum * ROUTE_SCALE) : 0u;
    route[(size_t)m * ROUTE_WORDS + lid] = v;
#if CPU
    host_route[(size_t)m * ROUTE_WORDS + lid] = v;
#endif
  }
#if CPU
  for (uint c = lid; c < LATENT; c += 256) host_x[(size_t)m * LATENT + c] = x[(size_t)m * LATENT + c];
#endif
}

__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void experts_latent_plan(__global const uint* restrict route, __global uint* restrict plan
#if CPU
                          , __global const ulong* restrict table, ulong host_at, ulong host_bytes,
                          __global const uint* restrict share
#endif
) {
  if (get_group_id(1) != 0) return;   // the grid says how many rows there are
  __local uint id[768], rank[768];
  __local uint first[641], count[641];
  const uint rows = get_num_groups(1), pairs = rows * TOP, lid = get_local_id(0);
  for (uint p = lid; p < 768; p += 256) {
    uint e = 0xFFFFFFFFu;
    if (p < pairs) e = min(route[(size_t)(p / TOP) * ROUTE_WORDS + p % TOP], (uint)(EXPERTS - 1));
    id[p] = e;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  // the first pair of each expert, how many follow, and how many experts came up before it
  uint is[3] = {0, 0, 0}, n[3] = {0, 0, 0}, place[3] = {0, 0, 0}, mine = 0;
#pragma unroll
  for (uint i = 0; i < 3; ++i) {
    const uint p = lid + 256 * i;
    if (p >= pairs || id[p] == 0xFFFFFFFFu) continue;
    uint ahead = 0, all = 0;
    for (uint o = 0; o < pairs; ++o) {
      const uint same = id[o] == id[p] ? 1u : 0u;
      all += same;
      ahead += o < p ? same : 0u;
    }
    is[i] = ahead == 0 ? 1u : 0u;
    n[i] = all;
    place[i] = ahead;
  }
  uint base = 0;
#pragma unroll
  for (uint i = 0; i < 3; ++i) {   // the pairs' order: 256 at a time
    const uint r = base + work_group_scan_exclusive_add(is[i]);
    base += work_group_reduce_add(is[i]);
    const uint p = lid + 256 * i;
    rank[p] = r;
    if (is[i]) count[r] = n[i];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint sets = base;
  uint from = 0;
  for (uint j = 0; j < 3; ++j) {
    const uint s = lid + 256 * j, c = s < sets ? count[s] : 0u;
    const uint f = from + work_group_scan_exclusive_add(c);
    from += work_group_reduce_add(c);
    if (s < sets) first[s] = f;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
#if CPU
  uint on_host[3], before = 0;
#pragma unroll
  for (uint i = 0; i < 3; ++i) {
    const uint p = lid + 256 * i;
    const uint h = is[i] && table[id[p]] - host_at < host_bytes ? 1u : 0u;
    const uint r = before + work_group_scan_exclusive_add(h);
    before += work_group_reduce_add(h);
    on_host[i] = h ? r : 0xFFFFFFFFu;
  }
  const uint takes = share[before];
#endif
#pragma unroll
  for (uint i = 0; i < 3; ++i) {
    const uint p = lid + 256 * i;
    if (is[i]) {
      uint cpu = 0;
#if CPU
      cpu = on_host[i] < takes ? 1u : 0u;
#endif
      vstore4((uint4)(id[p], first[rank[p]], n[i], cpu), rank[p], plan + PLAN_SETS);
    }
    if (p < pairs && id[p] != 0xFFFFFFFFu) {
      uint f = p;   // the expert's first pair
      if (!is[i])
        for (f = 0; id[f] != id[p]; ++f) {
        }
      plan[PLAN_PAIRS + first[rank[f]] + place[i]] = p;
    }
  }
  if (lid == 0) plan[0] = sets;
}

// ---- the products ----------------------------------------------------------------------------------------------------
#define ROWS 8
inline void fp4_words(uint word, float s, float* w) {   // eight codes; s: the scale times 2^14
#pragma unroll
  for (uint i = 0; i < 4; ++i) {
    const uint t = word >> (4 * i);
    const float2 v = convert_float2(as_half2(((t & 0x00080008u) << 12) | ((t & 0x00070007u) << 9))) * s;
    w[i] = v.x;
    w[i + 4] = v.y;
  }
}
// Inputs [64 g0, 64 g1) of a tile's sixteen outputs with n rows of `x` at `at`: one chain of fp32 adds a row. Every
// product is exact, so a multiply-add is the same as both.
inline void tile_rows(const __global uint* restrict tile, const __global ushort* restrict x, const size_t* at, const uint nr,
                      uint g0, uint g1, uint lane, float* acc) {
#pragma unroll
  for (uint r = 0; r < nr; ++r) acc[r] = 0.f;
  for (uint g = g0; g < g1; ++g) {
    const __global uint* const t = tile + (size_t)g * TILE_U32;
#pragma unroll
    for (uint b = 0; b < 2; ++b) {
      const float s = fp_tile_scale(t, lane, b * 32) * 0x1p14f;
      const uint4 c = intel_sub_group_block_read4(t + b * 64);
#pragma unroll
      for (uint j = 0; j < 4; ++j) {
        float w[8];
        fp4_words(c[j], s, w);
#pragma unroll
        for (uint r = 0; r < nr; ++r) {
          const uint4 v = as_uint4(vload8(0, x + at[r] + (size_t)g * 64 + b * 32 + j * 8));
#pragma unroll
          for (uint i = 0; i < 4; ++i) {
            acc[r] = mad(w[2 * i], as_float(v[i] << 16), acc[r]);
            acc[r] = mad(w[2 * i + 1], as_float(v[i] & 0xFFFF0000u), acc[r]);
          }
        }
      }
    }
  }
}
inline void tile_n(const __global uint* restrict tile, const __global ushort* restrict x, const size_t* at, uint n, uint g0,
                   uint g1, uint lane, float* acc) {   // the row count a constant at each call: no row computed for nobody
  if (n == 1) tile_rows(tile, x, at, 1, g0, g1, lane, acc);
  else if (n == 2) tile_rows(tile, x, at, 2, g0, g1, lane, acc);
  else if (n <= 4) tile_rows(tile, x, at, 4, g0, g1, lane, acc);
  else tile_rows(tile, x, at, 8, g0, g1, lane, acc);
}

// Four tiles of outputs a work-group, UP_SLICES sub-groups a tile.
#define UP_SLICES 4
__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(64 * UP_SLICES, 1, 1)))
__kernel void experts_latent_up(__global const uint* restrict plan, __global const ushort* restrict x,
                        __global const ulong* restrict table, __global ushort* restrict y) {
  const uint set = get_group_id(1);
  if (set >= plan[0]) return;
  const uint4 e = vload4(set, plan + PLAN_SETS);
  if (e.s3) return;   // the CPU's
  __local float part[4 * UP_SLICES][ROWS][SG];
  __local float top[4][ROWS];
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id(), tile = sg / UP_SLICES, q = sg % UP_SLICES;
  const uint n0 = get_group_id(0) * 4 + tile;
  __global const uint* const w = (__global const uint*)table[e.s0] + (size_t)n0 * (LATENT / 64) * TILE_U32;
  for (uint p0 = 0; p0 < e.s2; p0 += ROWS) {
    const uint n = min((uint)ROWS, e.s2 - p0);
    size_t at[ROWS], to[ROWS];
#pragma unroll
    for (uint r = 0; r < ROWS; ++r) {
      const uint pair = plan[PLAN_PAIRS + e.s1 + p0 + min(r, n - 1)];
      at[r] = (size_t)(pair / TOP) * LATENT;
      to[r] = (size_t)pair * INTER + n0 * SG;
    }
    float acc[ROWS];
    tile_n(w, x, at, n, LATENT / 64 * q / UP_SLICES, LATENT / 64 * (q + 1) / UP_SLICES, lane, acc);
    for (uint r = 0; r < n; ++r) part[sg][r][lane] = acc[r];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (q == 0) {
      float v[ROWS];
      for (uint r = 0; r < n; ++r) {
        const float s = (part[sg][r][lane] + part[sg + 1][r][lane]) + (part[sg + 2][r][lane] + part[sg + 3][r][lane]);
        const float c = bf16f(rne_bf16(clamped_tanh(s)));
        v[r] = bf16f(rne_bf16(c * c));
        const float t = sub_group_reduce_max(v[r]);
        if (lane == 0) top[tile][r] = t;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      for (uint r = 0; r < n; ++r) {
        const float scale = fp8_act_scale(fmax(top[tile][r], top[tile ^ 1][r]));
        intel_sub_group_block_write_us(y + to[r], rne_bf16(fp8_over(v[r], scale) * scale));
      }
    } else {
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}

// Two tiles a work-group, DOWN_SLICES sub-groups a tile.
#define DOWN_SLICES 8
__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(32 * DOWN_SLICES, 1, 1)))
__kernel void experts_latent_down(__global const uint* restrict plan, __global const ushort* restrict y,
                          __global const ulong* restrict table, __global float* restrict parts
#if CPU
                          , __global const float* restrict host_y
#endif
) {
  const uint set = get_group_id(1);
  if (set >= plan[0]) return;
  const uint4 e = vload4(set, plan + PLAN_SETS);
  __local float part[2 * DOWN_SLICES][ROWS][SG];
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id(), tile = sg / DOWN_SLICES, q = sg % DOWN_SLICES;
  const uint n0 = get_group_id(0) * 2 + tile;
#if CPU
  if (e.s3) {
    if (q == 0)
      for (uint i = 0; i < e.s2; ++i) {
        const size_t c = (size_t)plan[PLAN_PAIRS + e.s1 + i] * LATENT + n0 * SG + lane;
        parts[c] = host_y[c];
      }
    return;
  }
#endif
  __global const uint* const w = (__global const uint*)table[e.s0] + (size_t)n0 * (INTER / 64) * TILE_U32;
  for (uint p0 = 0; p0 < e.s2; p0 += ROWS) {
    const uint n = min((uint)ROWS, e.s2 - p0);
    size_t at[ROWS];
#pragma unroll
    for (uint r = 0; r < ROWS; ++r) at[r] = (size_t)plan[PLAN_PAIRS + e.s1 + p0 + min(r, n - 1)] * INTER;
    float acc[ROWS];
    tile_n(w, y, at, n, INTER / 64 * q / DOWN_SLICES, INTER / 64 * (q + 1) / DOWN_SLICES, lane, acc);
    for (uint r = 0; r < n; ++r) part[sg][r][lane] = acc[r];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (q < n) {   // a sub-group a row
      const uint s = tile * DOWN_SLICES;
      const float sum = ((part[s][q][lane] + part[s + 1][q][lane]) + (part[s + 2][q][lane] + part[s + 3][q][lane])) +
                        ((part[s + 4][q][lane] + part[s + 5][q][lane]) + (part[s + 6][q][lane] + part[s + 7][q][lane]));
      intel_sub_group_block_write((__global uint*)(parts + at[q] / INTER * LATENT + n0 * SG), as_uint(sum));
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}

// `box_out` null: the parts are the whole sums. x = bf16(bf16(sum / sqrt(mean(sum^2) + 1e-5)) x norm).
__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void experts_latent_finish(__global const uint* restrict route, __global const float* restrict parts,
                            __global uint* box_out, __global uint* box_in, __global uint* state, uint spins, uint rank,
                            __global const float* restrict norm, __global ushort* restrict x) {
  __local float red[16];
  const uint m = get_group_id(1), lid = get_local_id(0);
  float v[LATENT / 256];
#pragma unroll
  for (uint i = 0; i < LATENT / 256; ++i) {
    const uint c = i * 256 + lid;
    float t = 0.f;
#pragma unroll
    for (uint s = 0; s < TOP; ++s)
      t = fma(as_float(route[(size_t)m * ROUTE_WORDS + TOP + s]), parts[((size_t)m * TOP + s) * LATENT + c], t);
    v[i] = t;
    if (box_out != 0) mail_put(box_out + (size_t)m * LATENT + c, t);
  }
  float ss = 0.f;
  for (uint i = 0; i < LATENT / 256; ++i) {
    if (box_out != 0) v[i] += mail_take(box_in, (size_t)m * LATENT + i * 256 + lid, state, spins, m);
    v[i] = bf16f(rne_bf16(v[i]));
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
