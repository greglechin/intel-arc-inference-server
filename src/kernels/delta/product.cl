// delta/product.cl - a gated delta net whose token is UPS key-value updates: S x decay, then for each update
// S += beta (v - S k) k', then the query reads S. H heads of a [VD][KD] state each, fp32. One arithmetic for a step's rows,
// several requests' rows, a draft tree's and a prompt's chunk: the rows are walked one after the other.
//
//   delta_product_rows(...)   grid (H, rows): the causal convolution of four rows, SiLU, q and k to length 1, the gates
//   delta_product_scan(...)   grid (H, runs): the rows of each run through the state
//   delta_product_tail(...)   grid (CH / 256, runs): the three rows a request's next one reads
//   delta_product_out(...)    grid (H, rows): the output times silu(gate), RMS-normed over each head's VD values, times the weights
//
// The products' fp32 rows [rows][YN]: q [H][KD] | k [H][UPS][KD] | v [H][UPS][VD] | gate [H][VD]; the gates' [rows][GN]:
// decay [H] | beta [H][UPS]. `small`: the convolution fp32 [CH][4], -exp(A_log) [H], dt_bias [H], the norm's [H x VD].
// `kept`: bf16 [requests][3][CH], the last row last. `raw`: the convolution's input as bf16, [rows][CH].
// `mixed`: bf16 [rows][H][ROW_N]: q | k | v; `g`: fp32 [rows][H][4]: decay, beta.
//
// Runs: u32 [runs][4]: the first row, how many, the request, whether to write the state. `path`: null, or the rows taken,
// u8 [runs][64], counted from the first: what a request keeps of a step.
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL FP_CONTRACT OFF   // a sum of products is written as fma where it is one
#include "bf16.h"
#include "row_words.h"
#define SG 16
#define CH (H * (KD + UPS * (KD + VD)))
#define YN (CH + H * VD)
#define GN (H * (1 + UPS))
#define ROW_N (KD + UPS * (KD + VD))
#if KD != 128 || VD != 64 || UPS != 3
#error "delta/product.cl: keys of 128, values of 64, three updates"
#endif
#define PATH 64

inline float silu(float x) { return x / (1.0f + exp(-x)); }
inline float wg8_sum(float v, __local float* s) {   // over 8 sub-groups
  s[get_sub_group_id()] = sub_group_reduce_add(v);
  barrier(CLK_LOCAL_MEM_FENCE);
  float t = 0.f;
#pragma unroll
  for (uint i = 0; i < 8; ++i) t += s[i];
  barrier(CLK_LOCAL_MEM_FENCE);
  return t;
}

// The convolution at channel c of row m, with its SiLU; the row's own input into `raw`.
inline float mixed_at(uint m, uint c, const uint* back, __global const float* y, __global const float* conv,
                      __global const ushort* kept, __global ushort* raw) {
  const float4 w = vload4(0, conv + (size_t)c * 4);
  float in[4];
#pragma unroll
  for (uint j = 0; j < 3; ++j) {
    const uint b = back[2 - j];
    in[j] = bf16f((b & KEPT_ROW) ? kept[(size_t)(b & 3u) * CH + c] : rne_bf16(y[(size_t)b * YN + c]));
  }
  const ushort own = rne_bf16(y[(size_t)m * YN + c]);
  raw[(size_t)m * CH + c] = own;
  in[3] = bf16f(own);
  float acc = in[0] * w.s0;
  acc += in[1] * w.s1;
  acc += in[2] * w.s2;
  acc += in[3] * w.s3;
  return bf16f(rne_bf16(silu(acc)));
}

__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(KD, 1, 1)))
__kernel void delta_product_rows(__global const uint* restrict words, __global const float* restrict y,
                         __global const float* restrict gates, __global const uchar* restrict small,
                         __global const ushort* restrict kept, __global ushort* restrict raw,
                         __global ushort* restrict mixed, __global float* restrict g) {
  __local float red[8];
  const uint h = get_group_id(0), m = get_group_id(1), i = get_local_id(0);
  __global const uint* const w = words + (size_t)m * ROW_WORDS;
  __global const float* const conv = (__global const float*)small;
  __global const ushort* const tail = kept + (size_t)w[RW_REQUEST] * 3 * CH;
  const uint back[3] = {w[RW_BACK], w[RW_BACK + 1], w[RW_BACK + 2]};
  __global ushort* const out = mixed + ((size_t)m * H + h) * ROW_N;
  for (uint u = 0; u <= UPS; ++u) {   // q, then the keys
    const uint c = (u == 0 ? h * KD : H * KD + (h * UPS + u - 1) * KD) + i;
    const float v = mixed_at(m, c, back, y, conv, tail, raw);
    const float len = wg8_sum(v * v, red);
    out[u * KD + i] = rne_bf16(v * (1.0f / sqrt(len + 1e-6f)));
  }
  for (uint j = i; j < UPS * VD; j += KD)
    out[(1 + UPS) * KD + j] = rne_bf16(mixed_at(m, H * (1 + UPS) * KD + h * UPS * VD + j, back, y, conv, tail, raw));
  if (i <= UPS) {
    __global const float* const neg_a = conv + (size_t)CH * 4;
    const float x = gates[(size_t)m * GN + (i == 0 ? h : H + h * UPS + i - 1)];
    float v;
    if (i == 0) {
      const float t = x + neg_a[H + h];
      v = exp(neg_a[h] * (t > 20.0f ? t : log1p(exp(t))));
    } else {
      v = 1.0f / (1.0f + exp(-x));
    }
    g[((size_t)m * H + h) * 4 + i] = v;
  }
}

// ---- the state -----------------------------------------------------------------------------------------------------
// A work-group is a head, a sub-group four of its rows (each row of S is a recurrence of its own), a lane eight columns.
#define A_ROWS 4
#define COLS (KD / SG)

inline void load_state(float s[A_ROWS][COLS], __global const float* from) {
#pragma unroll
  for (uint a = 0; a < A_ROWS; ++a)
#pragma unroll
    for (uint i = 0; i < COLS; i += 8) {
      const float8 v = as_float8(intel_sub_group_block_read8((__global const uint*)(from + a * KD + i * SG)));
      vstore8(v, 0, s[a] + i);
    }
}
inline float state_dot(const float* s, const float* k) {
  float d = 0.f;
#pragma unroll
  for (uint i = 0; i < COLS; ++i) d = fma(s[i], k[i], d);
  return sub_group_reduce_add(d);
}
inline void load_key(float* k, __global const ushort* from) {
  const ushort8 v = intel_sub_group_block_read_us8(from);
#pragma unroll
  for (uint i = 0; i < COLS; ++i) k[i] = bf16f(v[i]);
}
// One token's decay and updates; `row`, `gate`: the head's of the token; `a0`: the sub-group's first row of S.
inline void token(float s[A_ROWS][COLS], __global const ushort* row, __global const float* gate, uint a0) {
  const float decay = gate[0];
#pragma unroll
  for (uint a = 0; a < A_ROWS; ++a)
#pragma unroll
    for (uint i = 0; i < COLS; ++i) s[a][i] *= decay;
#pragma unroll
  for (uint u = 0; u < UPS; ++u) {
    float k[COLS];
    load_key(k, row + (1 + u) * KD);
    const ushort4 v = vload4(0, row + (1 + UPS) * KD + u * VD + a0);
    const float beta = gate[1 + u];
#pragma unroll
    for (uint a = 0; a < A_ROWS; ++a) {
      const float e = (bf16f(v[a]) - state_dot(s[a], k)) * beta;
#pragma unroll
      for (uint i = 0; i < COLS; ++i) s[a][i] = fma(e, k[i], s[a][i]);
    }
  }
}

// `state`: fp32 [requests][H][VD][KD] of the layer. `out`: bf16 [rows][H][VD]; null: nobody reads the rows.
__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(SG * VD / A_ROWS, 1, 1)))
__kernel void delta_product_scan(__global const uint* restrict words, __global const uint* restrict runs,
                         __global const uchar* restrict path, __global const ushort* restrict mixed,
                         __global const float* restrict g, __global float* restrict state, __global ushort* restrict out) {
  const uint h = get_group_id(0), run = get_group_id(1), a0 = get_sub_group_id() * A_ROWS;
  const uint row0 = runs[run * 4], n = runs[run * 4 + 1];
  if (n == 0) return;
  __global float* const from = state + ((size_t)runs[run * 4 + 2] * H + h) * VD * KD + a0 * KD;
  float s[A_ROWS][COLS];
  load_state(s, from);
  const float to_q = 0.08838834764831845f;   // 128^-0.5
  uint before = NO_ROW;   // the row this one was walked behind
  for (uint j = 0; j < n; ++j) {
    const uint m = row0 + (path != 0 ? path[run * PATH + j] : j);
    if (path == 0) {
      const uint parent = words[(size_t)m * ROW_WORDS + RW_PARENT];
      if (j != 0 && parent != before) {   // a branch: the state in front of the run, then the row's ancestors
        load_state(s, from);
        uint line[PATH], depth = 0;
        for (uint p = parent; p != NO_ROW; p = words[(size_t)p * ROW_WORDS + RW_PARENT]) line[depth++] = p;
        while (depth != 0) {
          const size_t at = (size_t)line[--depth] * H + h;
          token(s, mixed + at * ROW_N, g + at * 4, a0);
        }
      }
      before = m;
    }
    const size_t at = (size_t)m * H + h;
    token(s, mixed + at * ROW_N, g + at * 4, a0);
    if (out != 0) {
      float q[COLS];
      load_key(q, mixed + at * ROW_N);
#pragma unroll
      for (uint i = 0; i < COLS; ++i) q[i] *= to_q;
#pragma unroll
      for (uint a = 0; a < A_ROWS; ++a) {
        const float o = state_dot(s[a], q);
        if (get_sub_group_local_id() == 0) out[at * VD + a0 + a] = rne_bf16(o);
      }
    }
  }
  if (runs[run * 4 + 3] != 0)
#pragma unroll
    for (uint a = 0; a < A_ROWS; ++a)
#pragma unroll
      for (uint i = 0; i < COLS; i += 8)
        intel_sub_group_block_write8((__global uint*)(from + a * KD + i * SG), as_uint8(vload8(0, s[a] + i)));
}

__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void delta_product_tail(__global const uint* restrict words, __global const uint* restrict runs,
                         __global const uchar* restrict path, __global const ushort* restrict raw,
                         __global ushort* restrict kept) {
  const uint run = get_group_id(1), c = get_global_id(0), n = runs[run * 4 + 1];
  if (n == 0 || c >= CH) return;
  const uint last = runs[run * 4] + (path != 0 ? path[run * PATH + n - 1] : n - 1);
  __global const uint* const back = words + (size_t)last * ROW_WORDS + RW_BACK;
  __global ushort* const tail = kept + (size_t)runs[run * 4 + 2] * 3 * CH;
  ushort v[3];
#pragma unroll
  for (uint j = 0; j < 2; ++j) {
    const uint b = back[1 - j];
    v[j] = (b & KEPT_ROW) ? tail[(size_t)(b & 3u) * CH + c] : raw[(size_t)b * CH + c];
  }
  v[2] = raw[(size_t)last * CH + c];
#pragma unroll
  for (uint j = 0; j < 3; ++j) tail[(size_t)j * CH + c] = v[j];
}

__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(VD, 1, 1)))
__kernel void delta_product_out(__global const ushort* restrict o, __global const float* restrict y,
                        __global const uchar* restrict small, __global ushort* restrict to) {
  __local float red[VD / SG];
  const uint h = get_group_id(0), m = get_group_id(1), i = get_local_id(0);
  __global const float* const norm = (__global const float*)small + (size_t)CH * 4 + 2 * H;
  const float v = bf16f(o[((size_t)m * H + h) * VD + i]) * silu(y[(size_t)m * YN + CH + h * VD + i]);
  red[get_sub_group_id()] = sub_group_reduce_add(v * v);
  barrier(CLK_LOCAL_MEM_FENCE);
  const float ss = (red[0] + red[1]) + (red[2] + red[3]);
  to[((size_t)m * H + h) * VD + i] = rne_bf16(v * (1.0f / sqrt(ss / (float)VD + 1e-5f)) * norm[h * VD + i]);
}
