// head/rows_best.cl - the best id of each of any number of rows of VOCAB logits, the lower one of equal ones, and how sure the
// row is of it.
//
//   head_rows_best_parts(logits, parts, odds)   grid (VOCAB / 1024, rows)
//   head_rows_best_rows(parts, out, first)      grid (1, rows)   `first`: added to every id, the number of the card's first column
//
// `out`: u32 [rows] ids, then [rows] the bits of their logits, then [rows][2] those of the largest logit and of
// sum(exp(l - largest)), the softmax's normaliser, where `odds` is not 0. `parts`: scratch, u32 [rows][VOCAB / 1024][4].
#define WG 256
#define PARTS (VOCAB / 1024)
#if VOCAB % 1024 != 0 || PARTS > WG
#error "head/rows_best.cl: whole groups of 1,024 ids, at most 256"
#endif

__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void head_rows_best_parts(__global const float* restrict logits, __global uint* restrict parts, uint odds) {
  const uint g = get_group_id(0), m = get_group_id(1), lid = get_local_id(0);
  __global const float* const l = logits + (size_t)m * VOCAB + g * 1024;
  float best = -INFINITY;
  uint id = 0xFFFFFFFFu;
#pragma unroll
  for (uint i = 0; i < 4; ++i) {
    const float v = l[i * WG + lid];
    if (v > best || (v == best && i * WG + lid < id)) {
      best = v;
      id = i * WG + lid;
    }
  }
  const float top = work_group_reduce_max(best);
  const uint at = work_group_reduce_min(best == top ? id : 0xFFFFFFFFu);
  float s = 0.f;
  if (odds) {
#pragma unroll
    for (uint i = 0; i < 4; ++i) s += exp(l[i * WG + lid] - top);
    s = work_group_reduce_add(s);
  }
  if (lid == 0) vstore4((uint4)(g * 1024 + at, as_uint(top), as_uint(top), as_uint(s)), (size_t)m * PARTS + g, parts);
}

__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void head_rows_best_rows(__global const uint* restrict parts, __global uint* restrict out, uint first) {
  const uint m = get_group_id(1), g = get_local_id(0);
  const uint4 p = g < PARTS ? vload4((size_t)m * PARTS + g, parts) : (uint4)(0xFFFFFFFFu, as_uint(-INFINITY), as_uint(-INFINITY), 0u);
  const float mine = as_float(p.s1), top = work_group_reduce_max(mine);
  const uint id = work_group_reduce_min(mine == top ? p.s0 : 0xFFFFFFFFu);
  const float s = work_group_reduce_add(g < PARTS ? as_float(p.s3) * exp(mine - top) : 0.f);
  if (g != 0) return;
  const uint rows = get_num_groups(1);
  out[m] = first + id;
  out[rows + m] = as_uint(top);
  vstore2((uint2)(as_uint(top), as_uint(s)), rows + m, out);
}
