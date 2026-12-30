// residual/hyper_tail.h - residual_hyper_combine_norm (residual/hyper.cl, the 256-lane form with the norm) as the tail of the launch that makes
// what it folds, so a gated residual after a row's MoE finish or its cards_step_sum costs one launch fewer. The includer's
// kernel runs one work-group of HCT_WG = 4 x 256 lanes a row (grid (1, M)): it forms the row's block output y (bf16,
// in SLM: the MoE's rne(r + sh), or rne(0 + the one slice) of cards_step_sum's sum), then calls hc_tail. Stream s is lanes
// 256 s .. 256 s + 255, each exactly residual_hyper_combine_norm's work-group (s, m): lane i folds k = i + 256 j,
// h = rne(f32(h) + rne(y x inj[m][s])), its fma chain over j ascending, the tree 128 .. 1 in SLM, rstd
// 1 / sqrt(sum / HIDDEN + 1e-6) and xn = rne(h x rstd x w) - bitwise the two launches (_Y, or _S1 after cards_step_sum).
// The includer defines HIDDEN and CTRL_NACT and includes bf16.h; rows at or past n_active fold nothing (the combine's
// early exit), the includer's own part runs for every row.
#pragma OPENCL FP_CONTRACT OFF
#if !defined(HIDDEN) || !defined(CTRL_NACT) || !defined(M)
#error "residual/hyper_tail.h: HIDDEN, CTRL_NACT and M are the includer's"
#endif
#if HIDDEN % 256 != 0
#error "residual/hyper_tail.h: HIDDEN whole 256-lane rows"
#endif
#define HCT_WG 1024
#define HCT_PER (HIDDEN / 256)

inline uint hct_rows(__global const uint* restrict ctrl) {
  const uint n = ctrl[CTRL_NACT];
  return n > M ? M : n;
}

// The combine and norm of row m over y (yrow, SLM, the row's HIDDEN bf16 values); red: SLM float [HCT_WG].
inline void hc_tail(uint m, uint lid, __local const ushort* yrow, __local float* red, __global ushort* restrict H,
                    __global const float* restrict inj, __global const float* restrict norm_w,
                    __global ushort* restrict xn) {
  const uint s = lid / 256u, i = lid % 256u;
  __global ushort* restrict h = H + ((size_t)m * 4 + s) * HIDDEN;
  const float w_inj = inj[m * 4 + s];
  float hv[HCT_PER];
  float acc = 0.0f;
  for (uint j = 0; j < HCT_PER; ++j) {
    const uint k = i + 256u * j;
    const ushort hb = rne_bf16(bf16f(h[k]) + bf16f(rne_bf16(bf16f(yrow[k]) * w_inj)));
    h[k] = hb;
    hv[j] = bf16f(hb);
    acc = fma(hv[j], hv[j], acc);
  }
  red[lid] = acc;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint stride = 128; stride > 0; stride >>= 1) {
    if (i < stride) red[lid] += red[lid + stride];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const float rstd = 1.0f / sqrt(red[256u * s] / (float)HIDDEN + 1e-6f);
  __global const float* restrict w = norm_w + (size_t)s * HIDDEN;
  __global ushort* restrict o = xn + ((size_t)m * 4 + s) * HIDDEN;
  for (uint j = 0; j < HCT_PER; ++j) {
    const uint k = i + 256u * j;
    o[k] = rne_bf16(hv[j] * rstd * w[k]);
  }
}
