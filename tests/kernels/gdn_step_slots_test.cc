// gdn_step's SPEC_SLOTS build - the MTP verify step's
// per-row GDN state.
//
// One synthetic GDN layer. The reference is the shipped M = 1 kernel run M times in a
// row (row m at pos + m, carrying the ring and the state); the candidate is
// gdn_step_slots_M<M> once over the M rows, reading the state from slot `live` and
// writing the state after row m into slot (live + m) % slots. Each written slot must equal
// the reference state after that row bitwise (the two do the same per-row arithmetic),
// gdn_o too, the conv ring must match, the slots not written must be untouched, and a
// second run must be bitwise identical. Cases: M = 1..4 over 4 slots (MTP's builds), live
// 0 and 3, and M = 1..8 over 8 slots (DFlash's gdn_step_slots_M<M>_N8), live 0 and 5 (the
// slot index wraps); pos 14 (the conv ring's position index wraps inside the rows at
// M >= 3). The M >= 2 builds batch the rows' l2norms (gdn_step.cl,
// NORMS_BATCHED) - this is their bitwise gate.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "check.h"
#include "common/bf16.h"
#include "gdn_ref.h"
#include "kernels/kernels.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/fence.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/queue.h"
#include "runtime/batch_rows.h"
#include "runtime/control.h"

namespace {
using gdn_ref::kAbStride;
using gdn_ref::kChunks;
constexpr uint32_t kDeferChunks = 2;   // the DEFERRED builds: GDN_COLS 64, a work-item a state column
using gdn_ref::kConvRows;
using gdn_ref::kDim;
using gdn_ref::kHeads;
using gdn_ref::kQkvzN;
using gdn_ref::kRing;

constexpr size_t kSmallFloats = 164480 / 4;
constexpr size_t kStateElems = size_t(kHeads) * kDim * kDim;       // one layer
constexpr size_t kSlotStride = 48 * kStateElems;                    // SPEC_SLOT_STRIDE
constexpr size_t kRingElems = size_t(kRing) * kConvRows;
constexpr uint32_t kMaxSlots = 8;

std::vector<float> normal(size_t n, uint32_t seed, float sigma) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> d(0.f, sigma);
  std::vector<float> v(n);
  for (auto& e : v) e = d(rng);
  return v;
}

struct Dev {
  l0::Context ctx{0};
  l0::Queue q{ctx};
  l0::Fence fence{q};
  l0::CmdList imm = l0::CmdList::immediate(ctx);
};

void run(Dev& d, l0::Kernel& k, uint32_t gx, uint32_t gy) {
  l0::CmdList list = l0::CmdList::regular(d.ctx);
  list.launch(k, gx, gy);
  list.close();
  d.q.execute(list, &d.fence);
  d.fence.wait();
}

double cosine(const float* a, const float* b, size_t n, double* max_abs) {
  double ab = 0, aa = 0, bb = 0;
  *max_abs = 0;
  for (size_t i = 0; i < n; ++i) {
    ab += double(a[i]) * b[i];
    aa += double(a[i]) * a[i];
    bb += double(b[i]) * b[i];
    *max_abs = std::fmax(*max_abs, std::fabs(double(a[i]) - b[i]));
  }
  return ab / std::sqrt(aa * bb);
}

void run_case(Dev& d, l0::Mem& spec, uint32_t M, uint32_t kSlots, uint32_t live, uint32_t pos, uint32_t seed) {
  std::vector<float> qkvz = normal(size_t(M) * kQkvzN, seed + 1, 1.f);
  std::vector<float> ab = normal(size_t(M) * kAbStride, seed + 2, 1.f);
  std::vector<float> small = normal(kSmallFloats, seed + 3, 0.3f);
  std::mt19937 rng(seed + 4);
  std::uniform_real_distribution<float> alog(-4.0f, 0.5f), dtb(-1.0f, 1.0f);
  for (uint32_t h = 0; h < kHeads; ++h) {
    small[gdn_ref::kNegAOff + h] = -std::exp(alog(rng));
    small[gdn_ref::kDtBiasOff + h] = dtb(rng);
  }
  std::vector<uint16_t> ring0(kRingElems);
  for (size_t i = 0; i < ring0.size(); ++i)
    ring0[i] = common::f32_to_bf16(float(int(i * 7919 % 4001) - 2000) / 1000.f);
  const std::vector<float> state0 = normal(kStateElems, seed + 6, 0.5f);

  l0::Mem ctrl(d.ctx, l0::MemKind::Shared, sizeof(runtime::Control));
  l0::Mem qb(d.ctx, l0::MemKind::Device, qkvz.size() * 4), abb(d.ctx, l0::MemKind::Device, ab.size() * 4);
  l0::Mem sb(d.ctx, l0::MemKind::Device, small.size() * 4);
  l0::Mem rb(d.ctx, l0::MemKind::Device, kRingElems * 2), st(d.ctx, l0::MemKind::Device, kStateElems * 4);
  l0::Mem ob(d.ctx, l0::MemKind::Device, size_t(M) * kHeads * kDim * 4);
  d.imm.copy(sb.ptr(), small.data(), small.size() * 4);
  runtime::Control* c = ctrl.as<runtime::Control>();

  // Reference: the shipped M = 1 kernel, row by row.
  l0::Module m1(d.ctx, kernels::path(kernels::gdn_step_variant(1)));
  l0::Kernel k1(m1, "gdn_step");
  k1.group_size(256);
  d.imm.copy(rb.ptr(), ring0.data(), kRingElems * 2);
  d.imm.copy(st.ptr(), state0.data(), kStateElems * 4);
  std::vector<std::vector<float>> ref_state(M, std::vector<float>(kStateElems));
  std::vector<float> ref_o(size_t(M) * kHeads * kDim);
  for (uint32_t m = 0; m < M; ++m) {
    *c = runtime::Control{};
    c->pos = pos + m;
    c->n_active = 1;
    d.imm.copy(qb.ptr(), qkvz.data() + size_t(m) * kQkvzN, size_t(kQkvzN) * 4);
    d.imm.copy(abb.ptr(), ab.data() + size_t(m) * kAbStride, size_t(kAbStride) * 4);
    k1.arg_ptr(0, ctrl.ptr());
    k1.arg_ptr(1, qb.ptr());
    k1.arg_ptr(2, abb.ptr());
    k1.arg_ptr(3, sb.ptr());
    k1.arg_ptr(4, rb.ptr());
    k1.arg_ptr(5, st.ptr());
    k1.arg_ptr(6, ob.ptr());
    run(d, k1, kHeads, kChunks);
    d.imm.copy(ref_state[m].data(), st.ptr(), kStateElems * 4);
    d.imm.copy(ref_o.data() + size_t(m) * kHeads * kDim, ob.ptr(), size_t(kHeads) * kDim * 4);
  }
  std::vector<uint16_t> ref_ring(kRingElems);
  d.imm.copy(ref_ring.data(), rb.ptr(), kRingElems * 2);

  // Candidate: the slots build over all M rows, state in slot `live`.
  l0::Module ms(d.ctx, kernels::path(kernels::gdn_step_slots_variant(M, 48, kernels::kRefGdnKHeads, kernels::kRefGdnVHeads, kSlots)));
  l0::Kernel ks(ms, "gdn_step");
  ks.group_size(256);
  auto slot = [&](uint32_t s) -> float* {
    return s == 0 ? st.as<float>() : spec.as<float>() + size_t(s - 1) * kSlotStride;
  };
  std::vector<std::vector<float>> got(2, std::vector<float>(size_t(kSlots) * kStateElems));
  std::vector<float> got_o(ref_o.size());
  std::vector<uint16_t> got_ring(kRingElems);
  const std::vector<float> sentinel(kStateElems, 12345.0f);
  for (int rep = 0; rep < 2; ++rep) {
    for (uint32_t s = 0; s < kSlots; ++s)
      d.imm.copy(slot(s), s == live ? state0.data() : sentinel.data(), kStateElems * 4);
    d.imm.copy(rb.ptr(), ring0.data(), kRingElems * 2);
    d.imm.copy(qb.ptr(), qkvz.data(), qkvz.size() * 4);
    d.imm.copy(abb.ptr(), ab.data(), ab.size() * 4);
    *c = runtime::Control{};
    c->pos = pos;
    c->n_active = M;
    c->gdn_live = live;
    ks.arg_ptr(0, ctrl.ptr());
    ks.arg_ptr(1, qb.ptr());
    ks.arg_ptr(2, abb.ptr());
    ks.arg_ptr(3, sb.ptr());
    ks.arg_ptr(4, rb.ptr());
    ks.arg_ptr(5, st.ptr());
    ks.arg_ptr(6, ob.ptr());
    ks.arg_ptr(7, spec.ptr());
    run(d, ks, kHeads, kChunks);
    for (uint32_t s = 0; s < kSlots; ++s)
      d.imm.copy(got[rep].data() + size_t(s) * kStateElems, slot(s), kStateElems * 4);
    if (rep == 0) {
      d.imm.copy(got_o.data(), ob.ptr(), got_o.size() * 4);
      d.imm.copy(got_ring.data(), rb.ptr(), kRingElems * 2);
    }
  }
  CHECK(std::memcmp(got[0].data(), got[1].data(), got[0].size() * 4) == 0);
  CHECK(std::memcmp(got_ring.data(), ref_ring.data(), kRingElems * 2) == 0);
  double oma = 0;
  const double oc = cosine(got_o.data(), ref_o.data(), ref_o.size(), &oma);
  CHECK(std::memcmp(got_o.data(), ref_o.data(), ref_o.size() * 4) == 0);
  for (uint32_t m = 0; m < M; ++m) {
    const float* g = got[0].data() + size_t((live + m) % kSlots) * kStateElems;
    double ma = 0;
    const double cs = cosine(g, ref_state[m].data(), kStateElems, &ma);
    const bool bits = std::memcmp(g, ref_state[m].data(), kStateElems * 4) == 0;
    std::printf("  M=%u live=%u pos=%u row %u -> slot %u: cos %.9f max abs %.3e%s\n", M, live, pos,
                m, (live + m) % kSlots, cs, ma, bits ? " (bitwise)" : "");
    CHECK(bits);
  }
  // Slots the rows did not reach keep the sentinel.
  for (uint32_t s = 0; s < kSlots; ++s) {
    bool written = false;
    for (uint32_t m = 0; m < M; ++m) written |= (live + m) % kSlots == s;
    if (!written)
      CHECK(std::memcmp(got[0].data() + size_t(s) * kStateElems, sentinel.data(),
                        kStateElems * 4) == 0);
  }
  std::printf("gdn_step_slots M=%u slots=%u live=%u: gdn_o cos %.9f max abs %.3e, ring bitwise\n", M, kSlots,
              live, oc, oma);

  // verify-cost-m8: the DEFERRED build over the same M rows (parity 0 in, the rows' inputs to parity 1) - gdn_o and
  // the ring bitwise the reference's, the state untouched; then for every j the flush (gdn_step_defer_M1 at n_active
  // 0, rows 0..j pending in parity 1) from state0 - bitwise the reference state after row j.
  if (kSlots != 8 || live != 0) return;
  l0::Mem pend(d.ctx, l0::MemKind::Device, 2 * kernels::kGdnPendParityBytes);
  l0::Module md(d.ctx, kernels::path(kernels::gdn_step_defer_variant(M)));
  l0::Kernel kd(md, "gdn_step");
  kd.group_size(256);
  l0::Module mf(d.ctx, kernels::path(kernels::gdn_step_defer_variant(1)));
  l0::Kernel kf(mf, "gdn_step");
  kf.group_size(256);
  for (l0::Kernel* k : {&kd, &kf}) {
    k->arg_ptr(0, ctrl.ptr());
    k->arg_ptr(1, qb.ptr());
    k->arg_ptr(2, abb.ptr());
    k->arg_ptr(3, sb.ptr());
    k->arg_ptr(4, rb.ptr());
    k->arg_ptr(5, st.ptr());
    k->arg_ptr(6, ob.ptr());
    k->arg_ptr(7, pend.ptr());
  }
  d.imm.copy(st.ptr(), state0.data(), kStateElems * 4);
  d.imm.copy(rb.ptr(), ring0.data(), kRingElems * 2);
  d.imm.fill(ob.ptr(), 0u, ob.size());
  *c = runtime::Control{};
  c->pos = pos;
  c->n_active = M;
  run(d, kd, kHeads, kDeferChunks);
  std::vector<float> dst(kStateElems);
  d.imm.copy(dst.data(), st.ptr(), kStateElems * 4);
  d.imm.copy(got_o.data(), ob.ptr(), got_o.size() * 4);
  d.imm.copy(got_ring.data(), rb.ptr(), kRingElems * 2);
  CHECK(std::memcmp(dst.data(), state0.data(), kStateElems * 4) == 0);
  CHECK(std::memcmp(got_o.data(), ref_o.data(), ref_o.size() * 4) == 0);
  CHECK(std::memcmp(got_ring.data(), ref_ring.data(), kRingElems * 2) == 0);
  for (uint32_t j = 0; j < M; ++j) {
    d.imm.copy(st.ptr(), state0.data(), kStateElems * 4);
    *c = runtime::Control{};
    c->pos = pos + j + 1;
    c->n_active = 0;
    c->gdn_pend = (j + 1) | (1u << 8);
    run(d, kf, kHeads, kDeferChunks);
    d.imm.copy(dst.data(), st.ptr(), kStateElems * 4);
    const bool bits = std::memcmp(dst.data(), ref_state[j].data(), kStateElems * 4) == 0;
    std::printf("  deferred M=%u: rows 0..%u replayed%s\n", M, j, bits ? " (bitwise)" : " - DIFFERS");
    CHECK(bits);
  }
  d.imm.copy(got_ring.data(), rb.ptr(), kRingElems * 2);
  CHECK(std::memcmp(got_ring.data(), ref_ring.data(), kRingElems * 2) == 0);   // the flush writes no ring
  std::printf("gdn_step_defer M=%u: gdn_o, ring and every replayed state bitwise\n", M);
}
// The row lists' DEFERRED row builds (gdn_step_rows_defer_M8[_W32][_GK8V24], GDN_COLS 64, grid (heads, 2)) against
// their band-tree twins (_BAND, grid (heads, 4)) at one card's 16 / 48 heads and a tp card's 8 / 24. The 8-row table:
// three sequences - slot 0 (state index 0) 3 rows at pos 14 (the ring index wraps) with 4 pending rows, slot 1 2 rows
// at 40 with none, slot 2 3 rows at 200 with 2 from parity 1. The wide build (its gdn_rows_prep launch first, grid z a
// sequence): a 16-row table of four sequences, 4 rows each at 14 / 40 / 200 / 77 with 4 / 0 / 2 / 3 pending rows, two
// chunks of 8. Both arms from the same states, rings and pending rows: gdn_o, the states, rings and both parities'
// pending rows bitwise; `bench`: then lists of 30 layers each arm (the same table, the replay every launch), 3 warm-up
// replays, 3 rounds of 20 A / B interleaved, the median round in us a layer.
void rows_case(Dev& d, const std::string& vc, uint32_t KH, uint32_t VH, size_t slot_stride, size_t ring_stride,
               size_t pend_seq, size_t pend_par, uint32_t nega_off, bool bench) {
  const bool wide = vc.find("_W32") != std::string::npos;
  const uint32_t NSEQ = wide ? 4 : 3;
  const std::vector<std::array<uint32_t, 3>> runs =   // rows, pos, pend
      wide ? std::vector<std::array<uint32_t, 3>>{{4, 14, 4}, {4, 40, 0}, {4, 200, 2 | (1u << 8)}, {4, 77, 3}}
           : std::vector<std::array<uint32_t, 3>>{{3, 14, 4}, {2, 40, 0}, {3, 200, 2 | (1u << 8)}};
  const uint32_t M = wide ? 16 : 8;
  const std::string vb = vc + "_BAND";
  const uint32_t conv = (2 * KH + VH) * kDim, qn = conv + VH * kDim;
  const size_t state_n = size_t(VH) * kDim * kDim, ring_n = size_t(kRing) * conv, o_n = size_t(M) * VH * kDim,
               pend_layer = kernels::gdn_pend_layer_bytes(KH, VH);
  const std::vector<float> qkvz = normal(size_t(M) * qn, 701, 1.f), ab = normal(size_t(M) * kAbStride, 702, 1.f);
  std::vector<float> small = normal(kSmallFloats, 703, 0.3f);
  std::mt19937 rng(704);
  std::uniform_real_distribution<float> alog(-4.0f, 0.5f), dtb(-1.0f, 1.0f), u01(0.3f, 0.95f), uk(-0.2f, 0.2f);
  for (uint32_t h = 0; h < VH; ++h) {
    small[nega_off + h] = -std::exp(alog(rng));
    small[nega_off + VH + h] = dtb(rng);   // DTBIAS_OFF = NEGA_OFF + v-heads on both command lines
  }
  // a parity's layer slice: kf and v bf16, then {decay, beta} fp32
  std::vector<uint8_t> pend0(pend_layer);
  {
    uint16_t* u = reinterpret_cast<uint16_t*>(pend0.data());
    const size_t nu = size_t(64) * (KH + VH) * kDim;
    for (size_t i = 0; i < nu; ++i) u[i] = common::f32_to_bf16(uk(rng));
    float* f = reinterpret_cast<float*>(pend0.data() + nu * 2);
    for (size_t i = 0; i < size_t(64) * VH * 2; ++i) f[i] = u01(rng);
  }
  std::vector<std::vector<float>> states;
  std::vector<std::vector<uint16_t>> rings;
  for (uint32_t s = 0; s < NSEQ; ++s) {
    states.push_back(normal(state_n, 710 + s, 0.5f));
    std::vector<uint16_t> r(ring_n);
    for (size_t i = 0; i < r.size(); ++i) r[i] = common::f32_to_bf16(float(int((i + s) * 7919 % 4001) - 2000) / 1000.f);
    rings.push_back(std::move(r));
  }
  runtime::BatchRowTable table{};
  for (uint32_t s = 0, m = 0; s < NSEQ; ++s)
    for (uint32_t j = 0; j < runs[s][0]; ++j, ++m) {
      runtime::BatchRow& r = table.row[m];
      r.pos = runs[s][1] + j;
      r.src = r.dst = s;
      r.slot = s;
      r.pend = runs[s][2];
    }
  struct Arm {
    l0::Mem ctrl, st0, pool, ring0, rpool, pend, o, rows, prep;
  };
  // gdn_step.cl GDN_PREP's words: qf and kf [32][KHEADS][DIM], {decay, beta} [32][HEADS], v bf16 [32][HEADS][DIM]
  const size_t prep_b = (size_t(32) * (2 * KH * kDim + 2 * VH) + size_t(32) * VH * kDim / 2) * 4;
  const auto put = [&](l0::Mem& m, size_t off, const void* p, size_t n) {
    d.imm.copy(static_cast<uint8_t*>(m.ptr()) + off, p, n);
  };
  l0::Mem qb(d.ctx, l0::MemKind::Device, qkvz.size() * 4), abb(d.ctx, l0::MemKind::Device, ab.size() * 4),
      sb(d.ctx, l0::MemKind::Device, small.size() * 4);
  d.imm.copy(qb.ptr(), qkvz.data(), qkvz.size() * 4);
  d.imm.copy(abb.ptr(), ab.data(), ab.size() * 4);
  d.imm.copy(sb.ptr(), small.data(), small.size() * 4);
  const auto make = [&]() {
    Arm a{l0::Mem(d.ctx, l0::MemKind::Shared, sizeof(runtime::Control)),
          l0::Mem(d.ctx, l0::MemKind::Device, state_n * 4),
          l0::Mem(d.ctx, l0::MemKind::Device, (NSEQ - 1) * slot_stride * 4),
          l0::Mem(d.ctx, l0::MemKind::Device, ring_n * 2),
          l0::Mem(d.ctx, l0::MemKind::Device, (NSEQ - 1) * ring_stride * 2),
          l0::Mem(d.ctx, l0::MemKind::Device, NSEQ * pend_seq),
          l0::Mem(d.ctx, l0::MemKind::Device, o_n * 4),
          l0::Mem(d.ctx, l0::MemKind::Shared, sizeof(table)),
          l0::Mem(d.ctx, l0::MemKind::Device, prep_b)};
    *a.ctrl.as<runtime::Control>() = runtime::Control{};
    a.ctrl.as<runtime::Control>()->n_active = M;
    std::memcpy(a.rows.ptr(), &table, sizeof(table));
    put(a.st0, 0, states[0].data(), state_n * 4);
    put(a.ring0, 0, rings[0].data(), ring_n * 2);
    for (uint32_t s = 1; s < NSEQ; ++s) {
      put(a.pool, (s - 1) * slot_stride * 4, states[s].data(), state_n * 4);
      put(a.rpool, (s - 1) * ring_stride * 2, rings[s].data(), ring_n * 2);
    }
    for (uint32_t s = 0; s < NSEQ; ++s)
      for (uint32_t par = 0; par < 2; ++par) put(a.pend, s * pend_seq + par * pend_par, pend0.data(), pend_layer);
    d.imm.fill(a.o.ptr(), 0u, o_n * 4);
    return a;
  };
  const auto kern = [&](l0::Module& mod, Arm& a) {
    l0::Kernel k(mod, "gdn_step");
    k.group_size(256);
    k.arg_ptr(0, a.ctrl.ptr());
    k.arg_ptr(1, qb.ptr());
    k.arg_ptr(2, abb.ptr());
    k.arg_ptr(3, sb.ptr());
    k.arg_ptr(4, a.ring0.ptr());
    k.arg_ptr(5, a.st0.ptr());
    k.arg_ptr(6, a.o.ptr());
    k.arg_ptr(7, a.pool.ptr());
    k.arg_ptr(8, a.rpool.ptr());
    k.arg_ptr(9, a.rows.ptr());
    k.arg_ptr(10, a.pend.ptr());
    if (wide) k.arg_ptr(11, a.prep.ptr());
    return k;
  };
  const auto prep = [&](l0::Module& mod, Arm& a) {
    l0::Kernel k(mod, "gdn_rows_prep");
    k.group_size(256);
    k.arg_ptr(0, a.ctrl.ptr());
    k.arg_ptr(1, qb.ptr());
    k.arg_ptr(2, abb.ptr());
    k.arg_ptr(3, sb.ptr());
    k.arg_ptr(4, a.ring0.ptr());
    k.arg_ptr(5, a.rpool.ptr());
    k.arg_ptr(6, a.rows.ptr());
    k.arg_ptr(7, a.prep.ptr());
    return k;
  };
  l0::Module mc(d.ctx, kernels::path(vc)), mb(d.ctx, kernels::path(vb)),
      mp(d.ctx, kernels::path(wide ? vc + "_PREP" : vb));   // the column arm's prep binary (kernels::gdn_rows_prep_variant)
  // a layer: the prep launch (wide), then the step over (heads, chunks, sequences)
  const auto layer = [&](l0::CmdList& l, std::vector<l0::Kernel>& keep, l0::Module& mod, Arm& a, uint32_t chunks) {
    if (wide) {
      keep.push_back(prep(&mod == &mc ? mp : mod, a));
      l.launch(keep.back(), KH, 32, 1);
    }
    keep.push_back(kern(mod, a));
    l.launch(keep.back(), VH, chunks, wide ? NSEQ : 1);
  };
  Arm A = make(), B = make();
  for (int arm = 0; arm < 2; ++arm) {
    std::vector<l0::Kernel> keep;
    keep.reserve(2);
    l0::CmdList l = l0::CmdList::regular(d.ctx);
    layer(l, keep, arm ? mb : mc, arm ? B : A, arm ? kChunks : kDeferChunks);
    l.close();
    d.q.execute(l, &d.fence);
    d.fence.wait();
  }
  const auto same = [&](l0::Mem& a, l0::Mem& b, size_t off, size_t n) {
    std::vector<uint8_t> x(n), y(n);
    d.imm.copy(x.data(), static_cast<uint8_t*>(a.ptr()) + off, n);
    d.imm.copy(y.data(), static_cast<uint8_t*>(b.ptr()) + off, n);
    return x == y;
  };
  bool ok = same(A.o, B.o, 0, o_n * 4) && same(A.st0, B.st0, 0, state_n * 4) && same(A.ring0, B.ring0, 0, ring_n * 2);
  for (uint32_t s = 1; s < NSEQ; ++s)
    ok = ok && same(A.pool, B.pool, (s - 1) * slot_stride * 4, state_n * 4) &&
         same(A.rpool, B.rpool, (s - 1) * ring_stride * 2, ring_n * 2);
  for (uint32_t s = 0; s < NSEQ; ++s)
    for (uint32_t par = 0; par < 2; ++par) ok = ok && same(A.pend, B.pend, s * pend_seq + par * pend_par, pend_layer);
  std::vector<float> st1(state_n);
  d.imm.copy(st1.data(), A.st0.ptr(), state_n * 4);
  const bool replayed = st1 != states[0];   // slot 0's 4 pending rows went into its state
  std::printf("%s: %u sequences, %u rows, against %s: gdn_o, states, rings and pending rows %s%s\n", vc.c_str(), NSEQ,
              M, vb.c_str(), ok ? "bitwise" : "DIFFER", replayed ? "" : " (slot 0 not replayed)");
  CHECK(ok);
  CHECK(replayed);
  if (!bench) return;
  constexpr uint32_t L = 30, NR = 20, ROUNDS = 3;
  l0::CmdList la = l0::CmdList::regular(d.ctx), lb = l0::CmdList::regular(d.ctx);
  std::vector<l0::Kernel> ka, kb;
  ka.reserve(2 * L);
  kb.reserve(2 * L);
  for (uint32_t l = 0; l < L; ++l) layer(la, ka, mc, A, kDeferChunks), layer(lb, kb, mb, B, kChunks);
  la.close();
  lb.close();
  const auto replay = [&](l0::CmdList& l) {
    const auto t0 = std::chrono::steady_clock::now();
    d.q.execute(l, &d.fence);
    d.fence.wait();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  };
  for (int i = 0; i < 3; ++i) replay(la), replay(lb);
  std::vector<double> ta, tb;
  for (uint32_t round = 0; round < ROUNDS; ++round) {
    double sa = 0, sb2 = 0;
    for (uint32_t i = 0; i < NR; ++i) sb2 += replay(lb), sa += replay(la);
    ta.push_back(sa / (NR * L) * 1e6);
    tb.push_back(sb2 / (NR * L) * 1e6);
  }
  std::sort(ta.begin(), ta.end());
  std::sort(tb.begin(), tb.end());
  std::printf("bench-rows %u / %u heads, %u sequences, %u rows%s: _BAND %.1f us, %s %.1f us a layer (%.2fx)\n", KH, VH,
              NSEQ, M, wide ? " (prep + step)" : "", tb[1], vc.c_str(), ta[1], tb[1] / ta[1]);
}
}  // namespace

int main(int argc, char** argv) {
  const bool bench = argc > 1 && std::string(argv[1]) == "--bench-rows";
  Dev d;
  // the row lists' builds (one card's 16 / 48 heads, a tp card's 8 / 24): BR_GDN_QWEN / BR_GDN_TP's strides, PEND_SEQ
  // and PEND_PAR (src/kernels/CMakeLists.txt)
  rows_case(d, "gdn_step_rows_defer_M8", 16, 48, 37748736, 15728640, 103022592, 51511296, 40960, bench);
  rows_case(d, "gdn_step_rows_defer_M8_GK8V24", 8, 24, 18874368, 7864320, 51511296, 25755648, 20480, bench);
  rows_case(d, "gdn_step_rows_defer_M8_W32", 16, 48, 37748736, 15728640, 103022592, 51511296, 40960, bench);
  rows_case(d, "gdn_step_rows_defer_M8_W32_GK8V24", 8, 24, 18874368, 7864320, 51511296, 25755648, 20480, bench);
  if (bench) return 0;
  l0::Mem spec(d.ctx, l0::MemKind::Device, size_t(kMaxSlots - 1) * kSlotStride * 4);
  uint32_t seed = 100;
  for (uint32_t M = 1; M <= 4; ++M)
    for (uint32_t live : {0u, 3u}) run_case(d, spec, M, 4, live, 14, seed += 10);
  for (uint32_t M = 1; M <= 8; ++M)
    for (uint32_t live : {0u, 5u}) run_case(d, spec, M, 8, live, 14, seed += 10);
  std::puts("gdn_step_slots_test OK");
  return 0;
}
