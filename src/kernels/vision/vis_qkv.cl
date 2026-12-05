// vis_qkv - the attention input's epilogue: qkv Linear's bias, the axial 2D RoPE on q and k, and the head-major
// store the attention kernel reads. One pass over a chunk of patches.
//
// pf_gemm leaves the fp32 sums of the qkv Linear in C, [patches][ldc], columns (which, head, d) = which * 1152 +
// head * 72 + d for which 0 q, 1 k, 2 v. Per element: u = bf16(C + bias) (the Linear's bf16 output). q and k then take
// transformers' apply_rotary_pos_emb_vision: in fp32, q' = q cos + rotate_half(q) sin with rotate_half(q) = (-q[36:],
// q[:36]), each product rounded to fp32 and the two added, the result rounded to bf16. cos / sin are the 72-wide
// angles the vision RoPE makes: axis h's 18 angles (patch row * inv_freq[j]), then axis w's 18 (patch column *
// inv_freq[j]), the 36 repeated for the second half of the head, inv_freq[j] = 10000^(-2j / 36) in fp32 (the host's
// table, `inv_freq`). A patch's (row, column) is decoded from its index as in vis_embed.cl (the merge-block order,
// the frame repeated t times). v is u.
//
// Output `qkv` is bf16 [3][16][rows_total][72] (which, head, patch, d); row `first + r` of the image for chunk row r.
//
// Grid: (patches in the chunk, 1, 1) work-groups of 144: item = 36 rotation pairs j x 4 head phases, each phase
// taking heads phase, phase + 4, phase + 8, phase + 12, so cos / sin of a pair are computed once a patch.
#pragma OPENCL FP_CONTRACT OFF
#include "bf16.h"

#define HIDDEN 1152
#define HEADS 16
#define HD 72
#define HALF 36
#define WG 144

__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void vis_qkv(__global const float* restrict C, uint ldc, __global const ushort* restrict bias,
                      __global const float* restrict inv_freq, __global ushort* restrict qkv, uint first,
                      uint rows_total, uint grid_h, uint grid_w) {
  const uint lid = get_local_id(0);
  const uint r = get_group_id(0);
  const uint p = first + r;
  const uint j = lid % HALF, phase = lid / HALF;
  const uint within = p % (grid_h * grid_w);
  const uint bw = grid_w / 2;
  const uint prow = (within / (4 * bw)) * 2 + (within / 2) % 2;
  const uint pcol = ((within / 4) % bw) * 2 + within % 2;
  const float angle = (j < HALF / 2 ? (float)prow * inv_freq[j] : (float)pcol * inv_freq[j - HALF / 2]);
  const float cs = cos(angle), sn = sin(angle);
  __global const float* crow = C + (size_t)r * ldc;
  for (uint h = phase; h < HEADS; h += 4) {
    for (uint which = 0; which < 2; ++which) {
      const uint c1 = which * HIDDEN + h * HD + j, c2 = c1 + HALF;
      const float a = bf16f(rne_bf16(crow[c1] + bf16f(bias[c1])));
      const float b = bf16f(rne_bf16(crow[c2] + bf16f(bias[c2])));
      const size_t o = (((size_t)which * HEADS + h) * rows_total + p) * HD + j;
      qkv[o] = rne_bf16(a * cs + (-b) * sn);
      qkv[o + HALF] = rne_bf16(b * cs + a * sn);
    }
  }
  for (uint c = lid; c < HIDDEN; c += WG) {
    const uint h = c / HD, d = c % HD;
    qkv[(((size_t)2 * HEADS + h) * rows_total + p) * HD + d] = rne_bf16(crow[2 * HIDDEN + c] + bf16f(bias[2 * HIDDEN + c]));
  }
}
