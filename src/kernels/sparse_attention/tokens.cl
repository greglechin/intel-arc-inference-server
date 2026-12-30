// sparse_attention/tokens.cl - attention over the TOP positions each row's own index scores best, a key a position: QH
// query heads of HD on one key-value head, no rotation. Any rows of any requests; the cache lies on the pool's pages.
//
//   sparse_attention_tokens_store   grid (1, rows)               the rows' K, V and keys into the pool; their queries, bf16; the index's
//   sparse_attention_tokens_score   grid (stride / 256, groups)  score = sum over IH heads of max(0, q_h . key) x w_h, fp32
//   sparse_attention_tokens_hist    grid (stride / 4096, rows)   three times: the histograms the TOP-th score is found by
//   sparse_attention_tokens_count   grid (stride / 4096, rows)   the scores above it and equal to it, a slice of the positions each
//   sparse_attention_tokens_list    grid (stride / 4096, rows)   the chosen positions, rising
//   sparse_attention_tokens_keep    grid (1, runs)               the kept path of a run of draft rows, moved to positions that follow each other
//   sparse_attention_tokens_read    grid (1, rows)               softmax over them, their values, [QH][HD] rounded to E4M3 for 32 columns
//
// Among equal scores the lower position is taken. A row that sees no more than TOP positions reads them all, and the four
// launches in between return at once.
//
// The pool, per place (row_words.h): K | V codes u8 [2 HD] with the exponent byte of a scale for each 128 of them, [4]
// (BF16_KV: bf16 [2 HD], no scales); keys in tiles of 16 places, words of four codes [ID / 4][16], an exponent byte each.
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL FP_CONTRACT OFF   // a sum of products is written as fma where it is one
#include "bf16.h"
#include "fp8_round.h"
#include "row_words.h"
#define SG 16
#if QH != 16 || HD != 256 || IH != 4 || ID != 128 || TOP != 2048
#error "sparse_attention/tokens.cl: 16 heads of 256, an index of 4 heads of 128, 2,048 positions"
#endif
#define YN (QH * HD + 2 * HD)     // the products' row: q | k | v
#define KW 144                    // key [ID] | head weights [IH] | unread
#define LIST_ROW (TOP + 16)       // a row of the lists: the positions, then how many
#define SLICE 4096                // the positions a work-group of the choice takes
#define BINS 2048
#define HIST_ROW (3 * BINS)

// The positions a row's scores reach: up to its own.
inline uint extent(__global const uint* w) { return w[RW_POS] + 1; }

// 128 values, eight a lane, to codes and their exponent byte. `v` bf16 in fp32.
inline uint cache_codes(const float* v, uint* code) {
  float top = 0.f;
#pragma unroll
  for (uint i = 0; i < 8; ++i) top = fmax(top, fabs(v[i]));
  const float scale = fp8_row_scale(sub_group_reduce_max(top));
#pragma unroll
  for (uint i = 0; i < 8; ++i) code[i] = fp8_code(fp8_over(v[i], scale));
  return as_uint(scale) >> 23;
}
inline float rounded(__global const float* y) { return bf16f(rne_bf16(as_float(intel_sub_group_block_read((__global const uint*)y)))); }

__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void sparse_attention_tokens_store(__global const uint* restrict words, __global const uint* restrict pages,
                          __global const float* restrict y, __global const float* restrict kw,
                          __global const float* restrict iq, __global const float* restrict key_norm,
                          __global uchar* restrict kv, __global uchar* restrict kv_scales, __global uint* restrict keys,
                          __global uchar* restrict key_scales, __global ushort* restrict q,
                          __global ushort* restrict index_q, __global float* restrict index_w) {
  const uint m = get_group_id(1), sg = get_sub_group_id(), lane = get_sub_group_local_id();
  __global const uint* const w = words + (size_t)m * ROW_WORDS;
  if (w[RW_POS] == NO_ROW) return;   // no position in front of a request's first
  const size_t at = pool_row(w, pages, w[RW_POS]);
  y += (size_t)m * YN;
  // a head a sub-group
  if (q != 0)
#pragma unroll
  for (uint i = 0; i < HD; i += SG)
    intel_sub_group_block_write_us(q + ((size_t)m * QH + sg) * HD + i,
                                   rne_bf16(as_float(intel_sub_group_block_read((__global const uint*)(y + sg * HD + i)))));
  if (sg < 4) {   // K and V, 128 values each
    float v[8];
#pragma unroll
    for (uint i = 0; i < 8; ++i) v[i] = rounded(y + QH * HD + sg * 128 + i * SG);
#if BF16_KV
#pragma unroll
    for (uint i = 0; i < 8; ++i)
      intel_sub_group_block_write_us((__global ushort*)kv + at * 2 * HD + sg * 128 + i * SG, rne_bf16(v[i]));
#else
    uint code[8];
    const uint e = cache_codes(v, code);
#pragma unroll
    for (uint i = 0; i < 8; ++i) kv[at * 2 * HD + sg * 128 + i * SG + lane] = (uchar)code[i];
    if (lane == 0) kv_scales[at * 4 + sg] = (uchar)e;
#endif
  } else if (sg < 8) {   // the index's queries, as the values their codes stand for
    const uint h = sg - 4;
    if (iq == 0) return;   // a row that asks nothing
    float v[8];
    uint code[8];
#pragma unroll
    for (uint i = 0; i < 8; ++i) v[i] = rounded(iq + ((size_t)m * IH + h) * ID + i * SG);
    const float scale = fp8_exponent(cache_codes(v, code));
#pragma unroll
    for (uint i = 0; i < 8; ++i)
      intel_sub_group_block_write_us(index_q + ((size_t)m * IH + h) * ID + i * SG, rne_bf16(fp8_value(code[i]) * scale));
  } else if (sg == 8) {   // the key: a LayerNorm, then as a row of the cache
    float v[8], t = 0.f;
#pragma unroll
    for (uint i = 0; i < 8; ++i) {
      v[i] = rounded(kw + (size_t)m * KW + i * SG);
      t += v[i];
    }
    const float mean = sub_group_reduce_add(t) / (float)ID;
    t = 0.f;
#pragma unroll
    for (uint i = 0; i < 8; ++i) {
      v[i] -= mean;
      t += v[i] * v[i];
    }
    const float inv = 1.0f / sqrt(sub_group_reduce_add(t) / (float)ID + 1e-6f);
#pragma unroll
    for (uint i = 0; i < 8; ++i)
      v[i] = bf16f(rne_bf16(fma(v[i] * inv, key_norm[i * SG + lane], key_norm[ID + i * SG + lane])));
    uint code[8];
    const uint e = cache_codes(v, code);
    __global uchar* const to = (__global uchar*)(keys + (at / 16) * (ID / 4) * 16);
#pragma unroll
    for (uint i = 0; i < 8; ++i) {
      const uint k = i * SG + lane;
      to[((size_t)(k / 4) * 16 + at % 16) * 4 + k % 4] = (uchar)code[i];
    }
    if (lane == 0) key_scales[at] = (uchar)e;
  } else if (sg == 9) {   // 128^-0.5 4^-0.5
    if (lane < IH && index_w != 0) index_w[(size_t)m * IH + lane] = bf16f(rne_bf16(kw[(size_t)m * KW + ID + lane])) * 0.044194173824159216f;
  }
}

// A score as a number that rises with it.
inline uint rising(float s) {
  const uint b = as_uint(s);
  return b ^ ((b >> 31) ? 0xFFFFFFFFu : 0x80000000u);
}

// `groups`: u32 [groups][2]: up to 16 rows of one request that follow each other, the first and how many.
#define GROUP_ROWS 16
__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void sparse_attention_tokens_score(__global const uint* restrict words, __global const uint* restrict pages,
                          __global const uint* restrict groups, __global const ushort* restrict index_q,
                          __global const float* restrict index_w, __global const uint* restrict keys,
                          __global const uchar* restrict key_scales, __global float* restrict scores, uint stride,
                          __global uint* restrict hist) {
  const uint first = groups[get_group_id(1) * 2], n = groups[get_group_id(1) * 2 + 1], sg = get_sub_group_id();
  if (n == 0) return;
  uint most = 0;
#pragma unroll
  for (uint i = 0; i < GROUP_ROWS; ++i) most = max(most, i < n ? extent(words + (size_t)(first + i) * ROW_WORDS) : 0u);
  if (most <= TOP) return;
  const uint lane = get_sub_group_local_id();
  if (get_group_id(0) == 0 && sg < n)   // the histograms these rows' next launches add to
    for (uint b = 0; b < HIST_ROW; b += 128)
      intel_sub_group_block_write8(hist + (size_t)(first + sg) * HIST_ROW + b, (uint8)(0u));
  const uint p = get_group_id(0) * 256 + sg * SG;
  if (p >= most) return;
  __global const uint* const w0 = words + (size_t)first * ROW_WORDS;
  const size_t at = pool_row(w0, pages, p);
  const float s = fp8_exponent(key_scales[at + lane]) * 0x1p8f;
  __global const uint* const tile = keys + (at / 16) * (ID / 4) * 16;
  float8 acc[GROUP_ROWS / 2];   // two rows of four heads each
#pragma unroll
  for (uint g = 0; g < GROUP_ROWS / 2; ++g) acc[g] = 0.f;
#pragma unroll
  for (uint b = 0; b < ID / 16; ++b) {
    const uint4 c = intel_sub_group_block_read4(tile + b * 64);
    uint k[8];
#pragma unroll
    for (uint j = 0; j < 4; ++j) {
      const uint e = c[j], o = c[j] >> 8;
      const float2 even = convert_float2(as_half2(((e & 0x00800080u) << 8) | ((e & 0x007F007Fu) << 7))) * s;
      const float2 odd = convert_float2(as_half2(((o & 0x00800080u) << 8) | ((o & 0x007F007Fu) << 7))) * s;
      k[2 * j] = (as_uint(even.x) >> 16) | (as_uint(odd.x) & 0xFFFF0000u);
      k[2 * j + 1] = (as_uint(even.y) >> 16) | (as_uint(odd.y) & 0xFFFF0000u);
    }
    const int8 kv = as_int8((uint8)(k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7]));
#pragma unroll
    for (uint g = 0; g < GROUP_ROWS / 2; ++g) {
      if (2 * g >= n) continue;   // the same for the whole sub-group
      ushort8 a;
#pragma unroll
      for (uint i = 0; i < 8; ++i)
        a[i] = intel_sub_group_block_read_us(index_q + ((size_t)(first + min(2 * g + i / 4, n - 1)) * IH + i % 4) * ID + b * 16);
      acc[g] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(a), kv, acc[g]);
    }
  }
  for (uint i = 0; i < n; ++i) {
    __global const uint* const w = w0 + (size_t)i * ROW_WORDS;
    const float4 d = (i % 2) ? acc[i / 2].hi : acc[i / 2].lo;
    const float4 hw = vload4(0, index_w + (size_t)(first + i) * IH);
    float t = fmax(d.s0, 0.f) * hw.s0;
    t += fmax(d.s1, 0.f) * hw.s1;
    t += fmax(d.s2, 0.f) * hw.s2;
    t += fmax(d.s3, 0.f) * hw.s3;
    if (!row_sees(w, p + lane)) t = -INFINITY;
    intel_sub_group_block_write((__global uint*)(scores + (size_t)(first + i) * stride + p), as_uint(t));
  }
}

// Walks a histogram from its highest bin until `need` scores are taken: the bin of the last one, and how many of them
// lie in it.
inline uint cut_bin(__global const uint* restrict h, uint* need) {
  uint left = *need;
  for (int b = BINS - 16; b > 0; b -= 16) {
    const uint v = intel_sub_group_block_read(h + b), all = sub_group_reduce_add(v);
    if (all < left) {
      left -= all;
      continue;
    }
    // inside these sixteen: the bin whose own and higher ones reach `left`
    const uint above = all - sub_group_scan_inclusive_add(v);
    const uint here = (above < left && above + v >= left) ? b + get_sub_group_local_id() + 1 : 0u;
    const uint bin = sub_group_reduce_max(here) - 1;
    *need = left - sub_group_reduce_max(here != 0u ? above : 0u);
    return bin;
  }
  const uint v = intel_sub_group_block_read(h), all = sub_group_reduce_add(v), above = all - sub_group_scan_inclusive_add(v);
  const uint here = (above < left && above + v >= left) ? get_sub_group_local_id() + 1 : 0u;
  const uint bin = sub_group_reduce_max(here) - 1;
  *need = left - sub_group_reduce_max(here != 0u ? above : 0u);
  return bin;
}
// The TOP-th highest score as rising() has it, found to `passes` of its three digits (11, 11 and 10 bits); `need`: how many
// of those equal to it in these digits are taken.
inline uint threshold(__global const uint* restrict h, uint passes, uint* need) {
  uint t = 0;
  *need = TOP;
  if (passes > 0) t = cut_bin(h, need) << 21;
  if (passes > 1) t |= cut_bin(h + BINS, need) << 10;
  if (passes > 2) t |= cut_bin(h + 2 * BINS, need);
  return t;
}

__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void sparse_attention_tokens_hist(__global const uint* restrict words, __global const float* restrict scores, uint stride,
                         __global uint* restrict hist, uint pass) {
  __local uint bins[BINS];
  const uint m = get_group_id(1), end = extent(words + (size_t)m * ROW_WORDS), p0 = get_group_id(0) * SLICE;
  if (end <= TOP || p0 >= end) return;
  const uint lid = get_local_id(0);
  __global uint* const h = hist + (size_t)m * HIST_ROW;
  uint need;
  const uint t = threshold(h, pass, &need);
  for (uint b = lid; b < BINS; b += 256) bins[b] = 0;
  barrier(CLK_LOCAL_MEM_FENCE);
  scores += (size_t)m * stride;
  for (uint p = p0 + get_sub_group_id() * SG; p < p0 + SLICE; p += 256) {
    if (p >= end) break;   // the same for the whole sub-group
    const uint u = rising(as_float(intel_sub_group_block_read((__global const uint*)(scores + p))));
    if (p + get_sub_group_local_id() >= end) continue;
    if (pass == 0) atomic_inc(&bins[u >> 21]);
    else if (pass == 1 && (u >> 21) == (t >> 21)) atomic_inc(&bins[(u >> 10) & 2047u]);
    else if (pass == 2 && (u >> 10) == (t >> 10)) atomic_inc(&bins[u & 1023u]);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint b = lid; b < BINS; b += 256)
    if (bins[b] != 0) atomic_add((volatile __global uint*)(h + pass * BINS + b), bins[b]);
}

// `counts`: u32 [rows][stride / SLICE][2].
__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void sparse_attention_tokens_count(__global const uint* restrict words, __global const float* restrict scores, uint stride,
                          __global const uint* restrict hist, __global uint* restrict counts) {
  const uint m = get_group_id(1), end = extent(words + (size_t)m * ROW_WORDS), slice = get_group_id(0), p0 = slice * SLICE;
  if (end <= TOP || p0 >= end) return;
  uint need, above = 0, equal = 0;
  const uint t = threshold(hist + (size_t)m * HIST_ROW, 3, &need);
  scores += (size_t)m * stride;
  for (uint p = p0 + get_sub_group_id() * SG; p < p0 + SLICE; p += 256) {
    if (p >= end) break;
    const uint u = rising(as_float(intel_sub_group_block_read((__global const uint*)(scores + p))));
    const bool in = p + get_sub_group_local_id() < end;
    above += in && u > t ? 1u : 0u;
    equal += in && u == t ? 1u : 0u;
  }
  above = work_group_reduce_add(above);
  equal = work_group_reduce_add(equal);
  if (get_local_id(0) == 0) vstore2((uint2)(above, equal), 0, counts + ((size_t)m * (stride / SLICE) + slice) * 2);
}

__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void sparse_attention_tokens_list(__global const uint* restrict words, __global const float* restrict scores, uint stride,
                         __global const uint* restrict hist, __global const uint* restrict counts,
                         __global uint* restrict list) {
  const uint m = get_group_id(1), slice = get_group_id(0), lid = get_local_id(0), p0 = slice * SLICE;
  __global const uint* const w = words + (size_t)m * ROW_WORDS;
  const uint end = extent(w);
  list += (size_t)m * LIST_ROW;
  if (p0 >= end) return;
  const bool all = end <= TOP;   // every position the row sees
  uint need = 0, t = 0, before = 0, taken = 0;   // the equal ones to take, and those the slices in front have
  if (!all) {
    t = threshold(hist + (size_t)m * HIST_ROW, 3, &need);
    __global const uint2* const c = (__global const uint2*)counts + (size_t)m * (stride / SLICE);
    for (uint s = 0; s < slice; ++s) {   // the same for the whole work-group
      const uint2 v = c[s];
      const uint e = min(v.y, need - taken);
      before += v.x + e;
      taken += e;
    }
  }
  scores += (size_t)m * stride;
  // a lane takes sixteen positions that follow each other
  const uint q0 = p0 + lid * (SLICE / 256);
  uint high = 0, same = 0;   // bit i: position q0 + i
  for (uint i = 0; i < SLICE / 256; ++i) {
    const uint p = q0 + i;
    if (p >= end) break;
    if (all) {
      high |= row_sees(w, p) ? 1u << i : 0u;
    } else {
      const uint u = rising(scores[p]);
      high |= u > t ? 1u << i : 0u;
      same |= u == t ? 1u << i : 0u;
    }
  }
  if (!all) {   // of the equal ones the first need - taken of the slice
    const uint mine = popcount(same), ahead = work_group_scan_exclusive_add(mine), room = need - taken;
    uint left = ahead < room ? room - ahead : 0u;
    for (uint s = same; s != 0u; s &= s - 1u) {
      if (left == 0u) break;
      high |= s & -s;
      --left;
    }
  }
  const uint mine = popcount(high), ahead = work_group_scan_exclusive_add(mine);
  uint to = before + ahead;
  for (uint s = high; s != 0u; s &= s - 1u) list[to++] = q0 + ctz(s);
  if (all) {
    const uint n = work_group_reduce_add(mine);
    if (lid == 0) list[TOP] = n;
  } else if (slice == 0 && lid == 0) {
    list[TOP] = TOP;
  }
}

#define TILES (TOP / 16)
// Codes of 16 inputs of eight positions as the matrix engine's rows; a lane an input.
inline ushort code_bf16(uchar c, float s) { return (ushort)(as_uint(fp8_value(c) * s) >> 16); }

__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void sparse_attention_tokens_read(__global const uint* restrict words, __global const uint* restrict pages,
                         __global const ushort* restrict q, __global const uint* restrict list,
                         __global const uchar* restrict kv, __global const uchar* restrict kv_scales,
                         __global ushort* restrict out) {
  __local uint turned[HD / 2][QH];            // q as weights: two inputs a word, a column a head
  __local ushort odds[TILES][QH][16];         // each position's weight, over its tile's best
  __local float best[TILES][QH], sum[TILES][QH], top[16][QH];
  const uint m = get_group_id(1), lid = get_local_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
  __global const uint* const w = words + (size_t)m * ROW_WORDS;
  q += (size_t)m * QH * HD;
  list += (size_t)m * LIST_ROW;
  const uint n = list[TOP], tiles = (n + 15) / 16;
  for (uint i = lid; i < HD / 2 * QH; i += 256) {
    const uint h = i % QH, k = i / QH * 2;
    turned[k / 2][h] = as_uint(vload2(0, q + h * HD + k));
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const float to_log2 = 0.0625f * 1.4426950408889634f;   // 256^-0.5 / ln 2
  for (uint t = sg; t < tiles; t += 16) {
    float s[16];
#pragma unroll
    for (uint eight = 0; eight < 2; ++eight) {
      float8 acc = 0.f;
      ushort8 a[HD / 16];
#pragma unroll
      for (uint i = 0; i < 8; ++i) {
        const uint j = t * 16 + eight * 8 + i;
        const size_t at = pool_row(w, pages, list[min(j, n - 1)]);
#if BF16_KV
        const ushort8 lo = intel_sub_group_block_read_us8((__global const ushort*)kv + at * 2 * HD);
        const ushort8 hi = intel_sub_group_block_read_us8((__global const ushort*)kv + at * 2 * HD + 128);
#pragma unroll
        for (uint b = 0; b < 8; ++b) {
          a[b][i] = lo[b];
          a[b + 8][i] = hi[b];
        }
#else
        const uchar16 c = intel_sub_group_block_read_uc16(kv + at * 2 * HD);
        const float s0 = fp8_exponent(kv_scales[at * 4]), s1 = fp8_exponent(kv_scales[at * 4 + 1]);
#pragma unroll
        for (uint b = 0; b < 16; ++b) a[b][i] = code_bf16(c[b], b < 8 ? s0 : s1);
#endif
      }
#pragma unroll
      for (uint b = 0; b < HD / 16; ++b) {
        int8 v;
#pragma unroll
        for (uint j = 0; j < 8; ++j) v[j] = as_int(turned[b * 8 + j][lane]);
        acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(a[b]), v, acc);
      }
#pragma unroll
      for (uint i = 0; i < 8; ++i) s[eight * 8 + i] = t * 16 + eight * 8 + i < n ? acc[i] * to_log2 : -INFINITY;
    }
    float mx = -INFINITY, all = 0.f;
#pragma unroll
    for (uint i = 0; i < 16; ++i) mx = fmax(mx, s[i]);
#pragma unroll
    for (uint i = 0; i < 16; ++i) {
      const float p = exp2(s[i] - mx);
      all += p;
      odds[t][lane][i] = rne_bf16(p);
    }
    best[t][lane] = mx;
    sum[t][lane] = all;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  // the values: a sub-group sixteen of the columns, the heads the matrix engine's rows
  float peak[QH], total[QH], acc[QH];
#pragma unroll
  for (uint h = 0; h < QH; ++h) {
    peak[h] = -INFINITY;
    total[h] = acc[h] = 0.f;
  }
  for (uint t = 0; t < tiles; ++t)
#pragma unroll
    for (uint h = 0; h < QH; ++h) peak[h] = fmax(peak[h], best[t][h]);
  for (uint t = 0; t < tiles; ++t) {
    ushort e[16];
#pragma unroll
    for (uint i = 0; i < 16; ++i) {
      const size_t at = pool_row(w, pages, list[min(t * 16 + i, n - 1)]);
#if BF16_KV
      e[i] = intel_sub_group_block_read_us((__global const ushort*)kv + at * 2 * HD + HD + sg * 16);
#else
      e[i] = code_bf16(intel_sub_group_block_read_uc(kv + at * 2 * HD + HD + sg * 16),
                       fp8_exponent(kv_scales[at * 4 + 2 + sg / 8]));
#endif
    }
    int8 v;
#pragma unroll
    for (uint j = 0; j < 8; ++j) v[j] = as_int((ushort2)(e[2 * j], e[2 * j + 1]));
#pragma unroll
    for (uint eight = 0; eight < 2; ++eight) {
      ushort8 a;
#pragma unroll
      for (uint i = 0; i < 8; ++i) a[i] = odds[t][eight * 8 + i][lane];
      const float8 d = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(a), v, (float8)(0.f));
#pragma unroll
      for (uint i = 0; i < 8; ++i) {
        const uint h = eight * 8 + i;
        const float f = exp2(best[t][h] - peak[h]);
        acc[h] = fma(d[i], f, acc[h]);
        total[h] = fma(sum[t][h], f, total[h]);
      }
    }
  }
#pragma unroll
  for (uint h = 0; h < QH; ++h) {
    acc[h] = bf16f(rne_bf16(acc[h] / total[h]));
    const float t = sub_group_reduce_max(fabs(acc[h]));
    if (lane == 0) top[sg][h] = t;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
  for (uint h = 0; h < QH; ++h) {   // 32 columns are two sub-groups'
    const float scale = fp8_act_scale(fmax(top[sg][h], top[sg ^ 1][h]));
    intel_sub_group_block_write_us(out + ((size_t)m * QH + h) * HD + sg * 16, rne_bf16(fp8_over(acc[h], scale) * scale));
  }
}

// Runs: u32 [runs][4]: the row of `words` a run's first one is, how many rows are kept. `path`: u8 [runs][64], which rows of
// the run, rising. A row's place is at or behind the one it goes to, so a row is read before it is written over.
#define PATH 64
__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void sparse_attention_tokens_keep(__global const uint* restrict words, __global const uint* restrict pages,
                         __global const uint* restrict runs, __global const uchar* restrict path,
                         __global uchar* restrict kv, __global uchar* restrict kv_scales, __global uint* restrict keys,
                         __global uchar* restrict key_scales) {
  const uint run = get_group_id(1), n = runs[run * 4 + 1], lid = get_local_id(0);
  path += run * PATH;
  if (n == 0) return;
  __global const uint* const w = words + (size_t)runs[run * 4] * ROW_WORDS;
  for (uint j = 0; j < n; ++j) {   // each lane moves bytes of its own
    if (path[j] == j) continue;
    const size_t to = pool_row(w, pages, w[RW_POS] + j), from = pool_row(w, pages, w[RW_POS] + path[j]);
#if BF16_KV
    vstore2(vload2(from * HD + lid, (__global const ushort*)kv), to * HD + lid, (__global ushort*)kv);
#else
    vstore2(vload2(from * HD + lid, kv), to * HD + lid, kv);
    if (lid < 4) kv_scales[to * 4 + lid] = kv_scales[from * 4 + lid];
#endif
    if (lid < ID / 4)
      keys[(to / 16) * (ID / 4) * 16 + lid * 16 + to % 16] = keys[(from / 16) * (ID / 4) * 16 + lid * 16 + from % 16];
    if (lid == 0) key_scales[to] = key_scales[from];
  }
}
