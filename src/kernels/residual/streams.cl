// residual/streams.cl - a residual of three parallel streams of D values (bf16): what a sublayer writes and what the next
// ones read, in one launch a row, for any number of rows.
//
//   residual_streams_step(...)      grid (1, rows)
//   residual_streams_relu2(...)        grid (n / 256, rows): the squared ReLU between two products, and its rounding for the second
//   residual_streams_plain(...)        grid (1, rows): the same reads behind a sum, for a layer on one plain residual
//   residual_streams_sum(...)          grid (1, rows): bf16(a + b), a card's part of an update as it crosses
//   residual_streams_copy(...)         grid (1, n): row table[2 i] of `from` to row table[2 i + 1] of `to`
//   residual_streams_index_norm(...)        grid (1, rows): the LayerNorm in front of a selection's query product, rounded for it
//
// residual_streams_step first writes, one of:
//   embed        a row of `embed`, ids[m] or m, into every stream
//   gain         u = bf16(part + part2 + the other card's sum); stream_s = bf16(fma(u, gain_s, stream_s x keep_s))
//   neither      nothing
// then reads the streams up to twice (a: always, b: where norm_b is given): mix = bf16(sum_s mix_s stream_s) by fma in the
// streams' order from 0, x = bf16(mix / sqrt(mean(mix^2) + EPS) x norm). `raw`: x; `fp8`: x rounded to E4M3 with a scale for
// 32 columns, as the bf16 values it stands for (fp8_round.h). A null output is not written.
//
// The other card's sum: `box_out` / `box_in`, mailboxes of one word a value (cards/mail.h), this card's sum put into the
// other's and taken from its own. Or both cards' parts as bf16 rows, `own` and `peer`, where the other's have landed before
// the launch: both cards add the same two operands. `part` null: this card has none.
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL FP_CONTRACT OFF   // a sum of products is written as fma where it is one
#include "bf16.h"
#include "cards/crossing.h"
#include "experts/clamped_relu.h"
#include "fp8_round.h"
#ifndef EPS
#define EPS 1e-5f
#endif
#define SG 16
#define WG 256
#define SGS (WG / SG)
#define EACH (D / WG)           // the values of a lane: columns SG_FIRST + 16 i + lane, so 32 columns are one sub-group's
#define SPAN (EACH * SG)        // of a sub-group
#if D % 512 != 0
#error "streams: D is a multiple of 512"
#endif

// The sum of a value a lane over the work-group, the same tree in every launch.
inline float wg_sum(float v, __local float* s) {
  s[get_sub_group_id()] = sub_group_reduce_add(v);
  barrier(CLK_LOCAL_MEM_FENCE);
  float t = 0.f;
#pragma unroll
  for (uint i = 0; i < SGS; ++i) t += s[i];
  barrier(CLK_LOCAL_MEM_FENCE);
  return t;
}

// `v`: a lane's EACH values, bf16 in fp32; stored as `raw` and rounded.
inline void store_rows(const float* v, __global ushort* raw, __global ushort* fp8) {
  if (raw != 0)
#pragma unroll
    for (uint i = 0; i < EACH; ++i) intel_sub_group_block_write_us(raw + i * SG, rne_bf16(v[i]));
  if (fp8 != 0)
#pragma unroll
    for (uint i = 0; i < EACH; i += 2) {
      const float scale = fp8_act_scale(sub_group_reduce_max(fmax(fabs(v[i]), fabs(v[i + 1]))));
      intel_sub_group_block_write_us(fp8 + i * SG, rne_bf16(fp8_over(v[i], scale) * scale));
      intel_sub_group_block_write_us(fp8 + (i + 1) * SG, rne_bf16(fp8_over(v[i + 1], scale) * scale));
    }
}

inline void read_streams(float s[3][EACH], __global const float* mix, __global const float* norm, __global ushort* raw,
                         __global ushort* fp8, uint c0, __local float* red) {
  const float m0 = mix[0], m1 = mix[1], m2 = mix[2];
  float v[EACH], ss = 0.f;
#pragma unroll
  for (uint i = 0; i < EACH; ++i) {
    v[i] = bf16f(rne_bf16(fma(m2, s[2][i], fma(m1, s[1][i], m0 * s[0][i]))));
    ss += v[i] * v[i];
  }
  const float inv = 1.0f / sqrt(wg_sum(ss, red) / (float)D + EPS);
#pragma unroll
  for (uint i = 0; i < EACH; ++i)
    v[i] = bf16f(rne_bf16(v[i] * inv * as_float(intel_sub_group_block_read((__global const uint*)(norm + c0 + i * SG)))));
  store_rows(v, raw ? raw + c0 : raw, fp8 ? fp8 + c0 : fp8);
}

__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void residual_streams_step(__global ushort* restrict streams, __global const ushort* restrict embed,
                           __global const uint* restrict ids, __global const float* restrict part, __global const float* restrict part2,
                           __global uint* box_out, __global uint* box_in, __global uint* state, uint spins,
                           __global const ushort* restrict own, __global const ushort* restrict peer,
                           __global const float* restrict gain,
                           __global const float* restrict keep, __global const float* restrict mix_a,
                           __global const float* restrict norm_a, __global ushort* restrict raw_a,
                           __global ushort* restrict fp8_a, __global const float* restrict mix_b,
                           __global const float* restrict norm_b, __global ushort* restrict raw_b,
                           __global ushort* restrict fp8_b) {
  __local float red[SGS];
  const uint m = get_group_id(1), c0 = get_sub_group_id() * SPAN, lane = get_sub_group_local_id();
  __global ushort* const row = streams + (size_t)m * 3 * D + c0;
  const size_t at = (size_t)m * D + c0;
  float s[3][EACH];
  if (embed != 0) {
    embed += (size_t)(ids != 0 ? ids[m] : m) * D + c0;
#pragma unroll
    for (uint i = 0; i < EACH; ++i) {
      const ushort e = intel_sub_group_block_read_us(embed + i * SG);
      s[0][i] = s[1][i] = s[2][i] = bf16f(e);
#pragma unroll
      for (uint k = 0; k < 3; ++k) intel_sub_group_block_write_us(row + k * D + i * SG, e);
    }
  } else {
#pragma unroll
    for (uint k = 0; k < 3; ++k)
#pragma unroll
      for (uint i = 0; i < EACH; ++i) s[k][i] = bf16f(intel_sub_group_block_read_us(row + k * D + i * SG));
    if (gain != 0) {
      float u[EACH];
#pragma unroll
      for (uint i = 0; i < EACH; ++i) {
        const size_t c = at + i * SG + lane;
        u[i] = part != 0 ? part[c] : 0.f;
        if (part2 != 0) u[i] += part2[c];
        if (own != 0) u[i] = bf16f(own[c]);
        if (peer != 0) u[i] += bf16f(peer[c]);
        if (box_out != 0) mail_put(box_out + c, u[i]);
      }
      if (box_in != 0)
        for (uint i = 0; i < EACH; ++i) {
          const size_t c = at + i * SG + lane;
          const float v = mail_take(box_in, c, state, spins, m);
          u[i] += v;
        }
#pragma unroll
      for (uint i = 0; i < EACH; ++i) {
        const float y = bf16f(rne_bf16(u[i]));
#pragma unroll
        for (uint k = 0; k < 3; ++k) {
          const ushort n = rne_bf16(fma(y, gain[k], s[k][i] * keep[k]));
          intel_sub_group_block_write_us(row + k * D + i * SG, n);
          s[k][i] = bf16f(n);
        }
      }
    }
  }
  const size_t r = (size_t)m * D;
  if (norm_a != 0) read_streams(s, mix_a, norm_a, raw_a ? raw_a + r : raw_a, fp8_a ? fp8_a + r : fp8_a, c0, red);
  if (norm_b != 0) read_streams(s, mix_b, norm_b, raw_b ? raw_b + r : raw_b, fp8_b ? fp8_b + r : fp8_b, c0, red);
}

// y = bf16((x - mean) / sqrt(mean((x - mean)^2) + 1e-6) x weight + bias), rounded to E4M3 for 32 columns.
__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void residual_streams_index_norm(__global const ushort* restrict x, __global const float* restrict weight,
                         __global const float* restrict bias, __global ushort* restrict out) {
  __local float red[SGS];
  const uint m = get_group_id(1), c0 = get_sub_group_id() * SPAN;
  float v[EACH], t = 0.f;
#pragma unroll
  for (uint i = 0; i < EACH; ++i) {
    v[i] = bf16f(intel_sub_group_block_read_us(x + (size_t)m * D + c0 + i * SG));
    t += v[i];
  }
  const float mean = wg_sum(t, red) / (float)D;
  t = 0.f;
#pragma unroll
  for (uint i = 0; i < EACH; ++i) {
    v[i] -= mean;
    t += v[i] * v[i];
  }
  const float inv = 1.0f / sqrt(wg_sum(t, red) / (float)D + 1e-6f);
#pragma unroll
  for (uint i = 0; i < EACH; ++i) {
    const float w = as_float(intel_sub_group_block_read((__global const uint*)(weight + c0 + i * SG)));
    const float b = as_float(intel_sub_group_block_read((__global const uint*)(bias + c0 + i * SG)));
    v[i] = bf16f(rne_bf16(fma(v[i] * inv, w, b)));
  }
  store_rows(v, 0, out + (size_t)m * D + c0);
}

// y[m][0, n) = bf16(relu(16 tanh(x / 16))^2) of fp32 sums, rounded to E4M3 for 32 columns.
__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void residual_streams_relu2(__global const float* restrict x, __global ushort* restrict y, uint n) {
  const size_t at = (size_t)get_group_id(1) * n + get_group_id(0) * 256 + get_sub_group_id() * 32;
  float v[2];
#pragma unroll
  for (uint i = 0; i < 2; ++i) {
    const float c = clamped_tanh(as_float(intel_sub_group_block_read((__global const uint*)(x + at + i * SG))));
    v[i] = bf16f(rne_bf16(c * c));
  }
  const float scale = fp8_act_scale(sub_group_reduce_max(fmax(v[0], v[1])));
#pragma unroll
  for (uint i = 0; i < 2; ++i) intel_sub_group_block_write_us(y + at + i * SG, rne_bf16(fp8_over(v[i], scale) * scale));
}

// v = base row (ids[m], or m) + bf16(part + part2), each where given; `sum`: bf16(v). Then up to two reads of v before it is
// rounded: y = bf16(bf16(v / sqrt(mean(v^2) + EPS)) x norm). The outputs stand `pitch` values apart, raw_a's rows at
// places[m] where that is given.
inline void read_plain(const float* v, __global const float* norm, __global ushort* raw, __global ushort* fp8, uint c0,
                       __local float* red) {
  float ss = 0.f, y[EACH];
#pragma unroll
  for (uint i = 0; i < EACH; ++i) ss += v[i] * v[i];
  const float inv = 1.0f / sqrt(wg_sum(ss, red) / (float)D + EPS);
#pragma unroll
  for (uint i = 0; i < EACH; ++i)
    y[i] = bf16f(rne_bf16(bf16f(rne_bf16(v[i] * inv)) *
                          as_float(intel_sub_group_block_read((__global const uint*)(norm + c0 + i * SG)))));
  store_rows(y, raw ? raw + c0 : raw, fp8 ? fp8 + c0 : fp8);
}
__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void residual_streams_plain(__global const ushort* restrict base, __global const uint* restrict ids,
                         __global const float* restrict part, __global const float* restrict part2,
                         __global ushort* restrict sum, uint pitch, __global const float* restrict norm_a,
                         __global ushort* restrict raw_a, __global const uint* restrict places,
                         __global ushort* restrict fp8_a, __global const float* restrict norm_b,
                         __global ushort* restrict raw_b) {
  __local float red[SGS];
  const uint m = get_group_id(1), c0 = get_sub_group_id() * SPAN, lane = get_sub_group_local_id();
  const size_t at = (size_t)m * D + c0;
  float v[EACH];
#pragma unroll
  for (uint i = 0; i < EACH; ++i) v[i] = 0.f;
  if (part != 0)
#pragma unroll
    for (uint i = 0; i < EACH; ++i) {
      const size_t c = at + i * SG + lane;
      v[i] = bf16f(rne_bf16(part2 != 0 ? part[c] + part2[c] : part[c]));
    }
  if (base != 0) {
    base += (size_t)(ids != 0 ? ids[m] : m) * D + c0;
#pragma unroll
    for (uint i = 0; i < EACH; ++i) v[i] += bf16f(intel_sub_group_block_read_us(base + i * SG));
  }
  if (sum != 0)
#pragma unroll
    for (uint i = 0; i < EACH; ++i) intel_sub_group_block_write_us(sum + at + i * SG, rne_bf16(v[i]));
  const size_t r = (size_t)m * pitch;
  if (norm_a != 0)
    read_plain(v, norm_a, raw_a ? raw_a + (places ? (size_t)places[m] * pitch : r) : raw_a, fp8_a ? fp8_a + r : fp8_a, c0, red);
  if (norm_b != 0) read_plain(v, norm_b, raw_b + r, 0, c0, red);
}

__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void residual_streams_sum(__global const float* restrict a, __global const float* restrict b, __global ushort* restrict to) {
  const size_t at = (size_t)get_group_id(1) * D + get_sub_group_id() * SPAN;
#pragma unroll
  for (uint i = 0; i < EACH; ++i) {
    const float x = as_float(intel_sub_group_block_read((__global const uint*)(a + at + i * SG)));
    const float y = as_float(intel_sub_group_block_read((__global const uint*)(b + at + i * SG)));
    intel_sub_group_block_write_us(to + at + i * SG, rne_bf16(x + y));
  }
}

__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void residual_streams_copy(__global const ushort* restrict from, __global ushort* restrict to,
                        __global const uint* restrict table) {
  const uint i = get_group_id(1), a = table[2 * i], b = table[2 * i + 1], c0 = get_sub_group_id() * SPAN;
  if (a == 0xFFFFFFFFu) return;   // nobody's
#pragma unroll
  for (uint k = 0; k < EACH; ++k)
    intel_sub_group_block_write_us(to + (size_t)b * D + c0 + k * SG,
                                   intel_sub_group_block_read_us(from + (size_t)a * D + c0 + k * SG));
}
