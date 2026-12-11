// q4_qsa_attn.cl - Qwen3.8-Flash-Next's QSA decode attention over a SELECTED position list:
// one kernel at every depth - below 2052 visible positions the list is the identity;
// v2's structure (attn_v2.cl / kol_attn.cl: waves of 16 positions, sub-group block reads of K, a fixed-order
// online softmax in fp32, the slices merged ascending) carried to a gathered list. attn_v2.cl and kol_attn.cl are
// untouched.
//
//   q4_qsa_attn(ctrl, attn_q, kv_k, kv_v, list, part)          grid (KV_HEADS, TGT, M), WG 256
//   q4_qsa_reduce(ctrl, part, attn_gate, list, attn_out)       grid (Q_HEADS, M),       WG 256
//     attn_q     fp32 [M][24][256]       attn_prep's q (normed, partial RoPE at p; fp32)
//     attn_gate  fp32 [M][24][256]       attn_prep's gate columns (bf16 values)
//     kv_k/kv_v  bf16 [max_len][2][256]  this layer's cache, rows by position
//     list       u32 [M][LIST_ROW]       q4_qsa_select's row: positions ascending [0, count), count at COUNT_W
//     part       fp32 [24][TGT][M][258]  {mx, sm, acc[256]} per (q head, slice, row)
//     attn_out   bf16 [M][6144]          o_proj's input
//
// **The slices:** row m's list of c positions is cut into contiguous slices of ppw = max(16, roundup16(ceil(c /
// TGT))) list entries (whole 16-position waves), slice blk = entries [blk ppw, min(c, (blk + 1) ppw)); a slice past
// c exits whole. A work-group owns one (kv head j, slice, row): work-item d = dim d (16 sub-groups x 16 lanes), the
// 12 q heads of kv head j (GQA 12) in SLM. A wave: sub-group sg owns list entry w0 + sg - its position read from
// the list, its K row two sub-group block reads (dims lane + 16 t, t = 0..15) - and for each q head the 16-fma dot
// (t ascending) then the 16-lane shuffle tree; the 12 x 16 raw dots go through SLM; then sub-group qh runs q head
// qh's online softmax over the wave once for the work-group: scores x 1/16, nmx = max(mx, wave max), resc = exp(mx -
// nmx), weights exp(s - nmx) (lane s), sm = fma(sm, resc, sum ascending); the weights and resc go through SLM and every
// work-item takes acc = fma(acc, resc, sum_s w_s v_s ascending) - with the V value of dim d read per position (a
// gathered row: one coalesced 512 B row per position across the work-group). Positions are consumed in list order = ascending (the reference's masked-row order).
// **q4_qsa_reduce:** the row's live slices merged ascending (kol_attn_reduce's merge), o = acc / sm, then the
// reference's tail: out = rne(f32(rne(o)) x rne(sigmoid(gate))) (`attn_output * torch.sigmoid(gate)` in bf16,
// M:889-892; the sigmoid through exp_torch, Sleef's expf u10).
//
// Flash keeps the probabilities in fp32 (one rounding at the end). Card only: sub-group shuffles,
// reductions and block reads.
//
// **KV8** (`--kv-cache int8`; the `_KV8` binaries, unset in every other): the rotated int8 cache
// (kv8_scheme.h, src/common/kv8.h's scheme: kv8.cl's attn_prep_kv8 writes it at this family's heads). attn_q is the
// ROTATED q (fp32); kv_k / kv_v are int8 [max_len][KV_HEADS][256] with fp16 scales k_scale / v_scale
// [max_len][KV_HEADS] (two more arguments, last). A position's K row is one 16-byte block read a lane (the same dims a
// lane as the bf16 form's two reads); the 16-fma dot runs on the integer codes (exact in fp32) and the lane-reduced
// dot is multiplied by the key's scale, then by 1/16. V of dim d at a position is code x scale (exact in fp32): a
// wave's 16 positions and V scales one a lane, each position's codes one block read a sub-group. A wave's reads
// (K, V and their scales) are issued while the wave before it computes, none under a branch. The
// reduce un-rotates o = acc / sm per head (kv8_scheme.h's 256-point form: FWHT(s (.) o) / 16, fp32) before the gate.
// q4_qsa_attn_ref.h's twin is kv8.h's arithmetic in the same order.
//
// **KV_PAGED** (the KV page in positions, runtime::kKvPage; undefined on every other command line): kv_k / kv_v (and the
// int8 scales) are the layer's whole cache of the KV page pool and a last argument `pages` maps its pages - list
// position p is cache row pages[p / KV_PAGED] x KV_PAGED + p % KV_PAGED. The lists stay positions; every value read and
// every order is the contiguous kernel's.
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#ifndef M
#define M 1
#endif
#if !defined(CTRL_POS) || !defined(CTRL_NACT)
#error "q4_qsa_attn: CTRL_POS / CTRL_NACT must be defined (src/kernels/CMakeLists.txt)"
#endif
#if !defined(TGT) || !defined(LIST_ROW) || !defined(COUNT_W)
#error "q4_qsa_attn: TGT, LIST_ROW and COUNT_W must be defined (kernels::qwen4exp)"
#endif
#if M < 1 || M > 16
#error "q4_qsa_attn: M is 1..16"
#endif
// a tensor-parallel card's heads (12 q / 1 kv) come in as -DQ4_Q_HEADS / -DQ4_KV_HEADS; unset, one card's.
#ifdef Q4_Q_HEADS
#define Q_HEADS Q4_Q_HEADS
#define KV_HEADS Q4_KV_HEADS
#else
#define Q_HEADS 24
#define KV_HEADS 2
#endif
#ifndef GQA
#define GQA 12
#endif
#ifndef HD
#define HD 256
#endif
#define OUT_N (Q_HEADS * HD)
#define WAVE_P 16
#define SG 16
#define NSG (HD / SG)          /* 16 sub-groups: one position of the wave each */
#define PER_LANE (HD / SG)     /* 16 elements of a 256-dim dot per lane */
#define PART (HD + 2)
#define WG HD
#ifndef SSCALE
#define SSCALE 0.0625f         /* 1 / sqrt(256) */
#endif
// KV8_SSCALE_KS (the int8 cache): the scores' SSCALE folded into each key's scale once a wave, (a x ks) x 1/16 ->
// a x (ks x 1/16): exact for a power-of-two SSCALE away from the denormals, so the scores' bits are unchanged.
#ifndef KV8_SSCALE_KS
#define KV8_SSCALE_KS 1
#endif
// a slice's most list entries (whole waves; a row's count is at most COUNT_W) and waves
#define MAXP (((COUNT_W + TGT - 1) / TGT + WAVE_P - 1) / WAVE_P * WAVE_P)
#define MAXW (MAXP / WAVE_P)
#if GQA > NSG
#error "q4_qsa_attn: one sub-group a q head of the kv head runs the wave's softmax (GQA <= 16)"
#endif
#if GQA * KV_HEADS != Q_HEADS || HD != 256
#error "q4_qsa_attn: GQA = Q_HEADS / KV_HEADS (a shape set passes it with Q4_Q_HEADS / Q4_KV_HEADS), HD 256 (the 16 x 16 lanes)"
#endif

#include "bf16.h"
#ifndef KV8
#define KV8 0
#endif
#if KV8
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable
#define KV8_N HD
#include "kv8_scheme.h"
#define KV_T char
#define KV8_SCALE_ARGS , __global const ushort* restrict k_scale, __global const ushort* restrict v_scale
#else
#define KV_T ushort
#define KV8_SCALE_ARGS
#endif
// QSA_SYNC: the per-wave form (two barriers a wave, the int8 reads one wave ahead) - the int8 cache's several-row
// lists' (qwen4exp_kernels_test --bench-qsa-sync, q4m, 2052 positions a row, us a launch pair: 2 rows 28.1 against the
// three phases' 34.6, 4 rows 45.9 / 56.8, 8 rows 78.1 / 93.7) and the test's reference; else every wave's reads at once,
// then the dots, the softmax and the values (two barriers a slice): bf16 1 / 2 / 4 / 8 / 16 rows 58.6 -> 29.7, 44.9 ->
// 37.9, 70.0 -> 59.5, 112.5 -> 96.1, 183.7 -> 173.7; int8 1 row 26.6 -> 21.5. Bitwise either way: the same dots,
// softmax and sums in the same order.
#ifndef QSA_SYNC
#if KV8 && M > 1
#define QSA_SYNC 1
#else
#define QSA_SYNC 0
#endif
#endif
inline float rf(float f) { return bf16f(rne_bf16(f)); }
#if KV8
#define KV_ELT(x) (x)
#else
#define KV_ELT(x) bf16f(x)
#endif
#ifdef KV_PAGED
inline uint kv_row(__global const uint* restrict pages, uint p) { return pages[p / KV_PAGED] * KV_PAGED + p % KV_PAGED; }
#endif
inline float exp_torch(float d) {
  const int q = convert_int_rte(d * 1.442695040888963407359924681001892137426645954152985934135449406931f);
  const float qf = (float)q;
  float s = fma(qf, -0.693145751953125f, d);
  s = fma(qf, -1.428606765330187045e-06f, s);
  float u = 0.000198527617612853646278381f;
  u = fma(u, s, 0.00139304355252534151077271f);
  u = fma(u, s, 0.00833336077630519866943359f);
  u = fma(u, s, 0.0416664853692054748535156f);
  u = fma(u, s, 0.166666671633720397949219f);
  u = fma(u, s, 0.5f);
  const float ss = s * s;
  u = 1.0f + fma(ss, u, s);
  if (d < -104.0f) return 0.0f;
  if (100.0f < d) return INFINITY;
  u = u * as_float((uint)((q >> 1) + 127) << 23);
  return u * as_float((uint)((q - (q >> 1)) + 127) << 23);
}
inline uint n_rows(__global const uint* restrict ctrl) {
  const uint n = ctrl[CTRL_NACT];
  return n > M ? M : n;
}
// List entries per slice: whole waves, at most TGT slices for any count <= LIST_ROW.
inline uint slice_len(uint c) {
  uint p = (c + TGT - 1) / TGT;
  p = (p + WAVE_P - 1) / WAVE_P * WAVE_P;
  return max((uint)WAVE_P, p);
}

__attribute__((reqd_work_group_size(WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void q4_qsa_attn(__global const uint* restrict ctrl, __global const float* restrict attn_q,
                          __global const KV_T* restrict kv_k, __global const KV_T* restrict kv_v,
                          __global const uint* restrict list, __global float* restrict part KV8_SCALE_ARGS
#ifdef KV_PAGED
                          , __global const uint* restrict pages
#endif
                          ) {
  const uint j = get_group_id(0);
  const uint blk = get_group_id(1);
  const uint m = get_group_id(2);
  const uint lid = get_local_id(0);
  const uint sgid = lid / SG;
  const uint lane = lid % SG;
  if (m >= n_rows(ctrl)) return;   // uniform
  __global const uint* restrict row = list + (size_t)m * LIST_ROW;
  const uint c = row[COUNT_W];
  const uint ppw = slice_len(c);
  const uint start = blk * ppw;
  if (start >= c) return;          // uniform: a slice past the row's list
  const uint end = min(start + ppw, c);
  const uint nwaves = (end - start + WAVE_P - 1) / WAVE_P;

  __local float qpack[GQA * HD];          // the 12 q heads of kv head j
  for (uint i = lid; i < GQA * HD; i += WG) qpack[i] = attn_q[((size_t)m * Q_HEADS + j * GQA) * HD + i];
#if QSA_SYNC
  __local float sc[GQA][WAVE_P];          // the wave's raw dots
  __local float wsh[GQA][WAVE_P];         // the wave's weights a head (sub-group qh's lanes)
  __local float rsh[GQA];                 // the wave's rescale a head
  barrier(CLK_LOCAL_MEM_FENCE);

  // q head sgid's running max and sum (sub-groups below GQA, the same value in every lane); every lane its dim's acc
  float mx = -INFINITY, sm = 0.0f, acc[GQA];
  for (uint q = 0; q < GQA; ++q) acc[q] = 0.0f;

#if KV8
  // A wave's reads are issued one wave ahead of their use (two waves of int8 rows fit in registers): sub-group sgid's
  // entry's K codes (one 16-byte block read a lane) and scale, the V codes of the sub-group's 16 dims at the wave's 16
  // entries (a block read each), lane l's entry's V scale. An entry past the slice reads cache row 0 - no read sits
  // under a branch - and is dropped: its K scale and V value are 0, its score masked.
  uchar16 nk;
  uchar nv[WAVE_P];
  float nks, nvs;
#ifdef KV_PAGED
#define KV8_ROW(e) kv_row(pages, row[e])
#else
#define KV8_ROW(e) row[e]
#endif
#define KV8_LOAD(W0)                                                                                                  \
  do {                                                                                                                \
    const uint ek_ = (W0) + sgid, el_ = (W0) + lane;                                                                  \
    const uint pk_ = ek_ < end ? KV8_ROW(ek_) : 0u, pl_ = el_ < end ? KV8_ROW(el_) : 0u;                              \
    nk = intel_sub_group_block_read_uc16((__global const uchar*)(kv_k + ((size_t)pk_ * KV_HEADS + j) * HD));          \
    nks = ek_ < end ? vload_half((size_t)pk_ * KV_HEADS + j, (__global const half*)k_scale) : 0.0f;                   \
    nvs = el_ < end ? vload_half((size_t)pl_ * KV_HEADS + j, (__global const half*)v_scale) : 0.0f;                   \
    for (uint s_ = 0; s_ < WAVE_P; ++s_)                                                                              \
      nv[s_] = intel_sub_group_block_read_uc(                                                                         \
          (__global const uchar*)(kv_v + ((size_t)sub_group_broadcast(pl_, s_) * KV_HEADS + j) * HD) + SG * sgid);    \
  } while (0)
  KV8_LOAD(start);
#endif
  for (uint w = 0; w < nwaves; ++w) {
    const uint w0 = start + w * WAVE_P;
#if KV8
    const uchar16 a = nk;
#if KV8_SSCALE_KS
    const float ks = nks * SSCALE, vsl = nvs;
#else
    const float ks = nks, vsl = nvs;
#endif
    uchar cv[WAVE_P];
    for (uint s = 0; s < WAVE_P; ++s) cv[s] = nv[s];
    if (w + 1 < nwaves) KV8_LOAD(w0 + WAVE_P);   // uniform
    float kreg[PER_LANE];
    kreg[0] = (float)as_char(a.s0); kreg[1] = (float)as_char(a.s1); kreg[2] = (float)as_char(a.s2);
    kreg[3] = (float)as_char(a.s3); kreg[4] = (float)as_char(a.s4); kreg[5] = (float)as_char(a.s5);
    kreg[6] = (float)as_char(a.s6); kreg[7] = (float)as_char(a.s7); kreg[8] = (float)as_char(a.s8);
    kreg[9] = (float)as_char(a.s9); kreg[10] = (float)as_char(a.sa); kreg[11] = (float)as_char(a.sb);
    kreg[12] = (float)as_char(a.sc); kreg[13] = (float)as_char(a.sd); kreg[14] = (float)as_char(a.se);
    kreg[15] = (float)as_char(a.sf);
#else
    // sub-group sgid: list entry w0 + sgid (uniform within the sub-group)
    const uint e = w0 + sgid;
    const bool ok = e < end;
#ifdef KV_PAGED
    const uint pk = ok ? kv_row(pages, row[e]) : 0u;   // the entry's cache row
#else
    const uint pk = ok ? row[e] : 0u;
#endif
    ushort kreg[PER_LANE];
    if (ok) {
      __global const ushort* kr = kv_k + ((size_t)pk * KV_HEADS + j) * HD;
      const ushort8 a0 = intel_sub_group_block_read_us8(kr);
      const ushort8 a1 = intel_sub_group_block_read_us8(kr + 128);
      kreg[0] = a0.s0; kreg[1] = a0.s1; kreg[2] = a0.s2; kreg[3] = a0.s3;
      kreg[4] = a0.s4; kreg[5] = a0.s5; kreg[6] = a0.s6; kreg[7] = a0.s7;
      kreg[8] = a1.s0; kreg[9] = a1.s1; kreg[10] = a1.s2; kreg[11] = a1.s3;
      kreg[12] = a1.s4; kreg[13] = a1.s5; kreg[14] = a1.s6; kreg[15] = a1.s7;
    } else {
      for (uint t = 0; t < PER_LANE; ++t) kreg[t] = (ushort)0;
    }
#endif
    for (uint qh = 0; qh < GQA; ++qh) {
      const uint8 qa = intel_sub_group_block_read8((__local const uint*)&qpack[qh * HD]);
      const uint8 qb = intel_sub_group_block_read8((__local const uint*)&qpack[qh * HD + 128]);
      float a = 0.0f;
      a = fma(as_float(qa.s0), KV_ELT(kreg[0]), a);  a = fma(as_float(qa.s1), KV_ELT(kreg[1]), a);
      a = fma(as_float(qa.s2), KV_ELT(kreg[2]), a);  a = fma(as_float(qa.s3), KV_ELT(kreg[3]), a);
      a = fma(as_float(qa.s4), KV_ELT(kreg[4]), a);  a = fma(as_float(qa.s5), KV_ELT(kreg[5]), a);
      a = fma(as_float(qa.s6), KV_ELT(kreg[6]), a);  a = fma(as_float(qa.s7), KV_ELT(kreg[7]), a);
      a = fma(as_float(qb.s0), KV_ELT(kreg[8]), a);  a = fma(as_float(qb.s1), KV_ELT(kreg[9]), a);
      a = fma(as_float(qb.s2), KV_ELT(kreg[10]), a); a = fma(as_float(qb.s3), KV_ELT(kreg[11]), a);
      a = fma(as_float(qb.s4), KV_ELT(kreg[12]), a); a = fma(as_float(qb.s5), KV_ELT(kreg[13]), a);
      a = fma(as_float(qb.s6), KV_ELT(kreg[14]), a); a = fma(as_float(qb.s7), KV_ELT(kreg[15]), a);
      for (uint stride = SG / 2; stride > 0; stride >>= 1) a += intel_sub_group_shuffle_down(a, a, stride);
#if KV8
      if (lane == 0) sc[qh][sgid] = a * ks;
#else
      if (lane == 0) sc[qh][sgid] = a;
#endif
    }
    // the wave's V values of dim lid at its 16 positions (zero past the slice)
    float vreg[WAVE_P];
    for (uint s = 0; s < WAVE_P; ++s) {
      const uint es = w0 + s;
#if KV8
      vreg[s] = es < end ? (float)as_char(cv[s]) * sub_group_broadcast(vsl, s) : 0.0f;
#else
#ifdef KV_PAGED
      vreg[s] = es < end ? bf16f(kv_v[((size_t)kv_row(pages, row[es]) * KV_HEADS + j) * HD + lid]) : 0.0f;
#else
      vreg[s] = es < end ? bf16f(kv_v[((size_t)row[es] * KV_HEADS + j) * HD + lid]) : 0.0f;
#endif
#endif
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sgid < GQA) {   // uniform: the wave's softmax once a work-group, q head sgid in sub-group sgid
#if KV8 && KV8_SSCALE_KS
      const float mine = (w0 + lane < end) ? sc[sgid][lane] : -INFINITY;   // SSCALE is in ks
#else
      const float mine = (w0 + lane < end) ? sc[sgid][lane] * SSCALE : -INFINITY;
#endif
      const float nmx = fmax(mx, sub_group_reduce_max(mine));
      float resc, wl;
      if (nmx > -INFINITY) {
        resc = exp(mx - nmx);
        wl = exp(mine - nmx);
      } else {
        resc = 1.0f;
        wl = 0.0f;
      }
      float ssum = 0.0f;
      for (uint s = 0; s < WAVE_P; ++s) ssum += intel_sub_group_shuffle(wl, s);   // ascending s
      if (nmx > -INFINITY) {
        sm = fma(sm, resc, ssum);
        mx = nmx;
      }
      wsh[sgid][lane] = wl;
      if (lane == 0) rsh[sgid] = resc;
    }
    barrier(CLK_LOCAL_MEM_FENCE);   // sc is rewritten by the next wave; wsh / rsh after the next wave's first barrier
    for (uint qh = 0; qh < GQA; ++qh) {
      const float wl = as_float(intel_sub_group_block_read((__local const uint*)&wsh[qh][0]));
      float tsum = 0.0f;
      for (uint s = 0; s < WAVE_P; ++s) tsum = fma(intel_sub_group_shuffle(wl, s), vreg[s], tsum);   // ascending s
      acc[qh] = fma(acc[qh], rsh[qh], tsum);
    }
  }
#else
  __local float sc[GQA][MAXP];            // the slice's raw dots (KV8: x the key's scale)
  __local float wsh[GQA][MAXP];           // the slice's weights a head
  __local float rsh[GQA][MAXW];           // each wave's rescale a head
  __local uint prow[MAXP];                // the slice's cache rows (row 0 past the slice)
#if KV8
  __local float pks[MAXP], pvs[MAXP];     // their K scales (x SSCALE under KV8_SSCALE_KS) and V scales, 0 past the slice
#endif
  for (uint i = lid; i < MAXP; i += WG) {
    const uint e = start + i;
    const bool ok = e < end;
#ifdef KV_PAGED
    const uint pk = ok ? kv_row(pages, row[e]) : 0u;
#else
    const uint pk = ok ? row[e] : 0u;
#endif
    prow[i] = pk;
#if KV8
    const float kss = ok ? vload_half((size_t)pk * KV_HEADS + j, (__global const half*)k_scale) : 0.0f;
#if KV8_SSCALE_KS
    pks[i] = kss * SSCALE;
#else
    pks[i] = kss;
#endif
    pvs[i] = ok ? vload_half((size_t)pk * KV_HEADS + j, (__global const half*)v_scale) : 0.0f;
#endif
  }
  float mx = -INFINITY, sm = 0.0f, acc[GQA];
  for (uint q = 0; q < GQA; ++q) acc[q] = 0.0f;
  barrier(CLK_LOCAL_MEM_FENCE);
  // every wave's K and V reads issued at once: sub-group sgid's K row at entry w P + sgid, the V of its 16 dims at all
  // the wave's entries (entries past the slice read cache row 0 and are dropped below)
#if KV8
  uchar16 kc[MAXW];
  uint vc[MAXW][WAVE_P / 4];   // four positions' codes a word, position s in byte s % 4
#else
  ushort8 kc0[MAXW], kc1[MAXW];
  uint vc[MAXW][WAVE_P / 2];   // two positions' values a word, position s in half s % 2
#endif
  __attribute__((opencl_unroll_hint)) for (uint w = 0; w < MAXW; ++w) {
    if (w < nwaves) {   // uniform
      const uint pk = prow[w * WAVE_P + sgid];
#if KV8
      kc[w] = intel_sub_group_block_read_uc16((__global const uchar*)(kv_k + ((size_t)pk * KV_HEADS + j) * HD));
      for (uint s4 = 0; s4 < WAVE_P / 4; ++s4) {
        uint word = 0;
        for (uint b = 0; b < 4; ++b)
          word |= (uint)intel_sub_group_block_read_uc(
                      (__global const uchar*)(kv_v + ((size_t)prow[w * WAVE_P + 4 * s4 + b] * KV_HEADS + j) * HD) +
                      SG * sgid) << (8 * b);
        vc[w][s4] = word;
      }
#else
      kc0[w] = intel_sub_group_block_read_us8(kv_k + ((size_t)pk * KV_HEADS + j) * HD);
      kc1[w] = intel_sub_group_block_read_us8(kv_k + ((size_t)pk * KV_HEADS + j) * HD + 128);
      for (uint s2 = 0; s2 < WAVE_P / 2; ++s2)
        vc[w][s2] = (uint)intel_sub_group_block_read_us(kv_v + ((size_t)prow[w * WAVE_P + 2 * s2] * KV_HEADS + j) * HD +
                                                        SG * sgid) |
                    (uint)intel_sub_group_block_read_us(kv_v + ((size_t)prow[w * WAVE_P + 2 * s2 + 1] * KV_HEADS + j) * HD +
                                                        SG * sgid) << 16;
#endif
    }
  }
  // 1. every wave's dots, no barrier between waves
  __attribute__((opencl_unroll_hint)) for (uint w = 0; w < MAXW; ++w) {
    if (w < nwaves) {   // uniform
      const bool ok = start + w * WAVE_P + sgid < end;
#if KV8
      const uchar16 a = kc[w];
      float kreg[PER_LANE];
      kreg[0] = (float)as_char(a.s0); kreg[1] = (float)as_char(a.s1); kreg[2] = (float)as_char(a.s2);
      kreg[3] = (float)as_char(a.s3); kreg[4] = (float)as_char(a.s4); kreg[5] = (float)as_char(a.s5);
      kreg[6] = (float)as_char(a.s6); kreg[7] = (float)as_char(a.s7); kreg[8] = (float)as_char(a.s8);
      kreg[9] = (float)as_char(a.s9); kreg[10] = (float)as_char(a.sa); kreg[11] = (float)as_char(a.sb);
      kreg[12] = (float)as_char(a.sc); kreg[13] = (float)as_char(a.sd); kreg[14] = (float)as_char(a.se);
      kreg[15] = (float)as_char(a.sf);
      const float ks = pks[w * WAVE_P + sgid];
#else
      const ushort8 a0 = ok ? kc0[w] : (ushort8)0, a1 = ok ? kc1[w] : (ushort8)0;
      ushort kreg[PER_LANE];
      kreg[0] = a0.s0; kreg[1] = a0.s1; kreg[2] = a0.s2; kreg[3] = a0.s3;
      kreg[4] = a0.s4; kreg[5] = a0.s5; kreg[6] = a0.s6; kreg[7] = a0.s7;
      kreg[8] = a1.s0; kreg[9] = a1.s1; kreg[10] = a1.s2; kreg[11] = a1.s3;
      kreg[12] = a1.s4; kreg[13] = a1.s5; kreg[14] = a1.s6; kreg[15] = a1.s7;
#endif
      for (uint qh = 0; qh < GQA; ++qh) {
        const uint8 qa = intel_sub_group_block_read8((__local const uint*)&qpack[qh * HD]);
        const uint8 qb = intel_sub_group_block_read8((__local const uint*)&qpack[qh * HD + 128]);
        float a = 0.0f;
        a = fma(as_float(qa.s0), KV_ELT(kreg[0]), a);  a = fma(as_float(qa.s1), KV_ELT(kreg[1]), a);
        a = fma(as_float(qa.s2), KV_ELT(kreg[2]), a);  a = fma(as_float(qa.s3), KV_ELT(kreg[3]), a);
        a = fma(as_float(qa.s4), KV_ELT(kreg[4]), a);  a = fma(as_float(qa.s5), KV_ELT(kreg[5]), a);
        a = fma(as_float(qa.s6), KV_ELT(kreg[6]), a);  a = fma(as_float(qa.s7), KV_ELT(kreg[7]), a);
        a = fma(as_float(qb.s0), KV_ELT(kreg[8]), a);  a = fma(as_float(qb.s1), KV_ELT(kreg[9]), a);
        a = fma(as_float(qb.s2), KV_ELT(kreg[10]), a); a = fma(as_float(qb.s3), KV_ELT(kreg[11]), a);
        a = fma(as_float(qb.s4), KV_ELT(kreg[12]), a); a = fma(as_float(qb.s5), KV_ELT(kreg[13]), a);
        a = fma(as_float(qb.s6), KV_ELT(kreg[14]), a); a = fma(as_float(qb.s7), KV_ELT(kreg[15]), a);
        for (uint stride = SG / 2; stride > 0; stride >>= 1) a += intel_sub_group_shuffle_down(a, a, stride);
#if KV8
        if (lane == 0) sc[qh][w * WAVE_P + sgid] = a * ks;
#else
        if (lane == 0) sc[qh][w * WAVE_P + sgid] = a;
#endif
      }
      (void)ok;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  // 2. q head sgid's online softmax over the waves in order
  if (sgid < GQA) {   // uniform
    for (uint w = 0; w < nwaves; ++w) {
      const uint w0 = start + w * WAVE_P;
#if KV8 && KV8_SSCALE_KS
      const float mine = (w0 + lane < end) ? sc[sgid][w * WAVE_P + lane] : -INFINITY;   // SSCALE is in ks
#else
      const float mine = (w0 + lane < end) ? sc[sgid][w * WAVE_P + lane] * SSCALE : -INFINITY;
#endif
      const float nmx = fmax(mx, sub_group_reduce_max(mine));
      float resc, wl;
      if (nmx > -INFINITY) {
        resc = exp(mx - nmx);
        wl = exp(mine - nmx);
      } else {
        resc = 1.0f;
        wl = 0.0f;
      }
      float ssum = 0.0f;
      for (uint s = 0; s < WAVE_P; ++s) ssum += intel_sub_group_shuffle(wl, s);   // ascending s
      if (nmx > -INFINITY) {
        sm = fma(sm, resc, ssum);
        mx = nmx;
      }
      wsh[sgid][w * WAVE_P + lane] = wl;
      if (lane == 0) rsh[sgid][w] = resc;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  // 3. the values: every work-item its dim's acc, the waves in order
  __attribute__((opencl_unroll_hint)) for (uint w = 0; w < MAXW; ++w) {
    if (w < nwaves) {   // uniform
      const uint w0 = start + w * WAVE_P;
      float vreg[WAVE_P];
      for (uint s = 0; s < WAVE_P; ++s)
#if KV8
        vreg[s] = w0 + s < end ? (float)as_char((uchar)(vc[w][s / 4] >> (8 * (s % 4)))) * pvs[w * WAVE_P + s] : 0.0f;
#else
        vreg[s] = w0 + s < end ? bf16f((ushort)(vc[w][s / 2] >> (16 * (s % 2)))) : 0.0f;
#endif
      for (uint qh = 0; qh < GQA; ++qh) {
        const float wl = as_float(intel_sub_group_block_read((__local const uint*)&wsh[qh][w * WAVE_P]));
        float tsum = 0.0f;
        for (uint s = 0; s < WAVE_P; ++s) tsum = fma(intel_sub_group_shuffle(wl, s), vreg[s], tsum);   // ascending s
        acc[qh] = fma(acc[qh], rsh[qh][w], tsum);
      }
    }
  }
#endif
  for (uint qh = 0; qh < GQA; ++qh) {
    __global float* restrict out = part + (((size_t)(j * GQA + qh) * TGT + blk) * M + m) * PART;
    out[2 + lid] = acc[qh];
    if (sgid == qh && lane == 0) { out[0] = mx; out[1] = sm; }
  }
}

// q4_qsa_reduce - grid (Q_HEADS, M), work-group 256, work-item d = dim d: the row's live slices merged ascending,
// o = acc / sm, out = rne(f32(rne(o)) x rne(sigmoid(gate))).
__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void q4_qsa_reduce(__global const uint* restrict ctrl, __global const float* restrict part,
                            __global const float* restrict attn_gate, __global const uint* restrict list,
                            __global ushort* restrict attn_out) {
  const uint h = get_group_id(0);
  const uint m = get_group_id(1);
  const uint d = get_local_id(0);
  if (m >= n_rows(ctrl)) return;   // uniform
  __local float hmx[TGT], hsm[TGT];
  const uint c = list[(size_t)m * LIST_ROW + COUNT_W];
  const uint ppw = slice_len(c);
  uint nb = (c + ppw - 1) / ppw;
  if (nb > TGT) nb = TGT;
  for (uint b = d; b < nb; b += WG) {
    __global const float* restrict p = part + (((size_t)h * TGT + b) * M + m) * PART;
    hmx[b] = p[0];
    hsm[b] = p[1];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  float mx = -INFINITY, sm = 0.0f, acc = 0.0f;
  for (uint b = 0; b < nb; ++b) {
    const float bmx = hmx[b], bsm = hsm[b];
    if (!(bmx > -INFINITY)) continue;
    const float bacc = part[(((size_t)h * TGT + b) * M + m) * PART + 2 + d];
    const float nmx = fmax(mx, bmx);
    const float a = exp(mx - nmx);
    const float bs = exp(bmx - nmx);
    sm = fma(sm, a, bsm * bs);
    acc = fma(acc, a, bacc * bs);
    mx = nmx;
  }
  const float g = attn_gate[((size_t)m * Q_HEADS + h) * HD + d];
  const float sg = rf(1.0f / (1.0f + exp_torch(-g)));
#if KV8
  __local float xch[HD];
  attn_out[(size_t)m * OUT_N + (size_t)h * HD + d] = rne_bf16(rf(kv8n_unrotate(acc / sm, d, xch)) * sg);
#else
  attn_out[(size_t)m * OUT_N + (size_t)h * HD + d] = rne_bf16(rf(acc / sm) * sg);
#endif
}
