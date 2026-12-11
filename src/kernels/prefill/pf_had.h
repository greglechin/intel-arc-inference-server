// pf_had.h - the int8 prompt pass's activation rotation and quantisation of one token row (pf_int8.cl's pf_quant_had),
// shared by pf_quant_had and the producers that end in it (pf_gated_head.cl's pf_gated_head_had): the producer's
// row reaches the int8 GEMM as its int8 words and scale, without the bf16 row written and read back.
#ifndef B70_PF_HAD_H
#define B70_PF_HAD_H

// The lane-shuffle butterfly stage: lane l keeps v + o, or o - v where bit h of l is set. FWHT_FMA 1 issues it
// as one fma(v, +-1, o): v x +-1 is exact, so the single rounding is the add's or the subtract's own and every
// value is the select form's bytes (o - v and o + (-v) round alike, 0 included).
#ifndef FWHT_FMA
#define FWHT_FMA 0
#endif
#if FWHT_FMA
#define PF_BFLY(v, o, neg, sh) fma((v), (sh), (o))
#else
#define PF_BFLY(v, o, neg, sh) ((neg) ? ((o) - (v)) : ((v) + (o)))
#endif

#ifdef NBLK
// One sub-group per 1024-block, NBLK sub-groups per token row: sub-group b's lane l holds element 16 j + l of block b
// in v[j], the bf16 value times its sign. FWHT stages h = 1..8 are lane shuffles and 16..512 register butterflies,
// ascending; then x 1/32, the row's scale (max |v| / 127, `red` the NBLK sub-groups' maxima) into *xs and the int8
// words (round to nearest even, saturated) into xq, the row's K bytes.
__attribute__((always_inline)) inline void pf_had_quant(__private float* v, __local float* red,
                                                        __global char* restrict xq, __global float* restrict xs) {
  const uint b = get_sub_group_id();
  const uint l = get_sub_group_local_id();
#pragma unroll
  for (uint h = 1u; h < 16u; h <<= 1) {
#if FWHT_FMA
    const float sh = (l & h) ? -1.0f : 1.0f;
#endif
#pragma unroll
    for (uint j = 0; j < 64u; ++j) {
      const float o = sub_group_shuffle_xor(v[j], h);
      v[j] = PF_BFLY(v[j], o, l & h, sh);
    }
  }
#pragma unroll
  for (uint hj = 1u; hj < 64u; hj <<= 1) {
#pragma unroll
    for (uint j = 0; j < 64u; ++j) {
      if ((j & hj) == 0u) {
        const float a = v[j], c = v[j + hj];
        v[j] = a + c;
        v[j + hj] = a - c;
      }
    }
  }
  float amax = 0.0f;
#pragma unroll
  for (uint j = 0; j < 64u; ++j) {
    v[j] *= (1.0f / 32.0f);
    amax = fmax(amax, fabs(v[j]));
  }
  amax = sub_group_reduce_max(amax);
  if (l == 0u) red[b] = amax;
  barrier(CLK_LOCAL_MEM_FENCE);
  amax = 0.0f;
  for (uint i = 0; i < (uint)NBLK; ++i) amax = fmax(amax, red[i]);
  const float scale = amax / 127.0f;
  const float iv = scale == 0.0f ? 0.0f : 1.0f / scale;
  if (b == 0u && l == 0u) *xs = scale;
  __global uchar* dst = (__global uchar*)(xq + b * 1024u);
#pragma unroll
  for (uint r = 0; r < 8u; ++r) {
    uchar8 o;
    o.s0 = (uchar)convert_char_sat_rte(v[8u * r + 0u] * iv);
    o.s1 = (uchar)convert_char_sat_rte(v[8u * r + 1u] * iv);
    o.s2 = (uchar)convert_char_sat_rte(v[8u * r + 2u] * iv);
    o.s3 = (uchar)convert_char_sat_rte(v[8u * r + 3u] * iv);
    o.s4 = (uchar)convert_char_sat_rte(v[8u * r + 4u] * iv);
    o.s5 = (uchar)convert_char_sat_rte(v[8u * r + 5u] * iv);
    o.s6 = (uchar)convert_char_sat_rte(v[8u * r + 6u] * iv);
    o.s7 = (uchar)convert_char_sat_rte(v[8u * r + 7u] * iv);
    intel_sub_group_block_write_uc8(dst + r * 128u, o);
  }
}
#endif  // NBLK

#endif  // B70_PF_HAD_H
