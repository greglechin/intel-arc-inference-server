#ifdef DF_MERGE
// `--parallel tp`'s split head over the vocabulary halves: per draft row (R of them) the two cards' df_rerank outputs
// (ID_BASE builds: ids global, best first, values scaled; NO_IDX at the end of a short list) merged into the best 16
// by value, the lower id on a tie - the whole head's order over the union of both halves' candidates.
#define NO_IDX 0x7FFFFFFFu
__kernel void df_rerank_merge(__global const uint* restrict c0, __global const float* restrict u0,
                              __global const uint* restrict c1, __global const float* restrict u1,
                              __global uint* restrict cand, __global float* restrict unary) {
  const uint r = get_global_id(0);
  if (r >= R) return;
  const size_t o = (size_t)r * 16;
  uint a = 0, b = 0;
  for (uint j = 0; j < 16; ++j) {   // a + b = j < 16: neither list runs out
    const uint ia = c0[o + a], ib = c1[o + b];
    const float va = u0[o + a], vb = u1[o + b];
    const int take_a = ib == NO_IDX || (ia != NO_IDX && (va > vb || (va == vb && ia < ib)));
    cand[o + j] = take_a ? ia : ib;
    unary[o + j] = take_a ? va : vb;
    if (take_a) ++a;
    else ++b;
  }
}
#else
// gather the C (64, or 80 for 2-bit head) original int8 head rows and rerank their exact
// dots to the selector's top16.
// A 16-lane sub-group a candidate (RR_WG / 16 of them a work-group, one work-group a draft row): lane l sums
// k = l, l + 16, ... ascending (one byte of each [16 k][16 n] tile, the sub-group's 16 bytes one tile's), then
// the 16 lane sums in lane order. The row's x is staged in SLM once for all candidates. The top 16 by rank: each
// candidate counts the ones better than it (larger value, then the lower id, then the earlier place). The original
// head stays shared with verify. One work-group of four K slices a candidate (64 x 4 work-items, 7 work-groups a
// draft) read 14.7 MB at ~160 GB/s. Bench (7 rows x 64 candidates, K 2048, a list of 40 launches): 92 -> 48 us.
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL FP_CONTRACT OFF
#ifndef C
#define C 64   /* the candidates a row (80 for the 2-bit head) */
#endif
// GEMV_KMAJOR 1 reads the head's tiles k-major in blocks of GEMV_KMAJOR_B 16-k steps
// ([K/16/B][N/16][B][16 k][16 n], loader::int8_tiled_index at a head width; N the head's rows) - the same bytes in
// the same order.
#ifndef GEMV_KMAJOR
#define GEMV_KMAJOR 0
#endif
#ifndef GEMV_KMAJOR_B
#define GEMV_KMAJOR_B 1
#endif
#define RR_WG (C * 16 <= 1024 ? C * 16 : 512)   /* kernels::dflash::rerank_wg */
#define NSG (RR_WG / 16)
#define NO_IDX 0x7FFFFFFFu
inline float bf16f(ushort h) { return as_float(((uint)h) << 16); }
// candidate a before b: the larger score, then the lower id, then the earlier place (NaN never: not live)
inline int ahead(float sa, uint ta, uint ia, float sb, uint tb, uint ib) {
  return sa > sb || (sa == sb && (ta < tb || (ta == tb && ia < ib)));
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(RR_WG, 1, 1)))
__kernel void df_rerank(__global const char* restrict w, __global const float* restrict scales,
                         __global const ushort* restrict x, __global const uint* restrict ids,
                         const float mult, const float cap, __global uint* restrict cand,
                         __global float* restrict unary) {
  const uint lid = get_local_id(0), r = get_group_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
  __local float xs[K], partial[C * 16], scores[C];
  __local uint tokens[C];
  for (uint k = lid; k < K; k += RR_WG) xs[k] = bf16f(x[(size_t)r * K + k]);
  barrier(CLK_LOCAL_MEM_FENCE);
#if GEMV_KMAJOR
#define I8_OFF(k16) (((size_t)(k16) / GEMV_KMAJOR_B * (N / 16) * GEMV_KMAJOR_B + (k16) % GEMV_KMAJOR_B) * 256)
#else
#define I8_OFF(k16) ((size_t)(k16) * 256)
#endif
  for (uint c = sg; c < C; c += NSG) {
    const uint id = ids[(size_t)r * C + c];
    float a = 0;
    if (id < USED) {
#if GEMV_KMAJOR
      __global const char* col = w + (size_t)(id / 16) * GEMV_KMAJOR_B * 256 + id % 16 + lane * 16;
#else
      __global const char* col = w + (size_t)(id / 16) * (K / 16) * 256 + id % 16 + lane * 16;
#endif
      __attribute__((opencl_unroll_hint(8)))
      for (uint t = 0; t < K / 16; ++t) a = a + (float)col[I8_OFF(t)] * xs[t * 16 + lane];
    }
    partial[c * 16 + lane] = a;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lid < C) {
    const uint token = ids[(size_t)r * C + lid];
    float sum = 0;
    for (uint s = 0; s < 16; ++s) sum = sum + partial[lid * 16 + s];
    const float v = token < USED ? sum * scales[token] : -INFINITY;
    tokens[lid] = token < USED && v == v ? token : NO_IDX;
    scores[lid] = v;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lid < C) {
    const uint t = tokens[lid];
    const float v = scores[lid];
    uint rank = 0, live = 0;
    for (uint c = 0; c < C; ++c) {
      const uint tc = tokens[c];
      live += tc != NO_IDX;
      rank += tc != NO_IDX && ahead(scores[c], tc, c, v, t, lid);
    }
    if (t != NO_IDX && rank < 16) {
#ifdef ID_BASE   /* a TP card's vocabulary half - its first id */
      cand[(size_t)r * 16 + rank] = t + ID_BASE;
#else
      cand[(size_t)r * 16 + rank] = t;
#endif
      float u = v * mult;
      if (cap > 0) u = tanh(u / cap) * cap;
      unary[(size_t)r * 16 + rank] = u;
    }
    if (lid < 16 && lid >= live) {   // fewer than 16 live candidates: the rest of the list empty
      cand[(size_t)r * 16 + lid] = NO_IDX;
      float u = -INFINITY * mult;
      if (cap > 0) u = tanh(u / cap) * cap;
      unary[(size_t)r * 16 + lid] = u;
    }
  }
}
#endif
