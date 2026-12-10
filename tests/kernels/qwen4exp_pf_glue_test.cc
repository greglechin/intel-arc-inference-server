// Qwen3.8-Flash-Next's MoE prompt-pass glue against the forms it replaced, on the
// card with synthetic data (no checkpoint):
//   1. route    the prefill's q4_route (_P768, ROUTE_SG: one sub-group a token) against decode's binary (the 256-lane
//               form) on the same logits - every word of every route row (ids, order, weights, the shared gate, the
//               two diagnostics) at C 2048 and 37; the rows: random, four-level logits (128-way ties), all equal,
//               fifteen equal maxima across lanes and registers (the rank-9 / rank-10 boundary inside a tie), three
//               live experts (the other slots p = 0 ties); the pad columns past the router's 528 are NaN
//   2. gather   q4_pf_gather_routed + the _SHX gate||up (the shared expert's rows from x) against q4_pf_gather + the
//               plain binary, after pf_moe_sort_mw over the routes of 1: every routed row of xg (the shared rows of
//               the new xg stay poisoned) and every row of h up to the shared expert's last token - one card's 2560 x
//               1280 and a tp card's 2560 x 640, direct and _TBL (ids divisible by 5 in pinned host memory)
//   3. combine  q4_pf_moe_combine (16-byte pieces) and q4_pf_moe_combine_tp (a tp card's) against the one-column
//               builds (_C1): every output word
//   4. plan     the direct expert GEMMs (part 2's _SHX gate||up, one card's bf16 down 640 x 2560 and a tp
//               card's down 320 x 2560; the _TBL ones keep the old plan) on the spill-free register plan against
//               their _DB twins (the register double buffer they replaced) on the same inputs: every output word
// The builds' spill sizes are printed (spill 0 required of the new route, gather and combines and of the four direct
// expert GEMMs; the plain gate||up, the _TBL ones and the _DB twins spill). `--time` adds each kernel's
// time old against new at C 2048 (interleaved pairs after a warm-up round). `--q4m` alone: the one-card expert GEMMs
// at 4096 rows, Qwen4-35B-A3B's and Flash-Next's, against their _CVT0 builds (q4m below).
// Needs a B70; exit 77 (SKIP) without a GPU.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "check.h"
#include "common/bf16.h"
#include "kernels/kernels.h"
#include "kernels/prefill/pf_kernels.h"
#include "kernels/qwen4exp_kernels.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/fence.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/queue.h"
#include "pf_moe_ref.h"

namespace {
namespace qk = kernels::qwen4exp;
constexpr uint32_t kD = qk::kHidden, kE = qk::kExperts, kK = qk::kTopK, kRw = qk::route::kWords, kC = qk::kPfC;
constexpr uint32_t kTm = qk::kPfTm, kMi = kernels::pf_moe::kItemM, kLd = qk::kPfRouterPitch, kRn = qk::kRouterN;
constexpr uint32_t kPool = 32, kHostPool = 8;   // distinct VRAM / host blocks behind the 512 ids

struct Dev {
  l0::Context ctx{0};
  l0::Queue q{ctx};
  l0::Fence f{q};
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  template <class T>
  l0::Mem up(const std::vector<T>& v, l0::MemKind kind = l0::MemKind::Device) {
    l0::Mem m(ctx, kind, v.size() * sizeof(T));
    imm.copy(m.ptr(), v.data(), v.size() * sizeof(T));
    return m;
  }
  l0::Mem filled(size_t bytes, uint32_t pattern) {
    l0::Mem m(ctx, l0::MemKind::Device, bytes);
    imm.fill(m.ptr(), pattern, bytes);
    return m;
  }
  template <class T>
  std::vector<T> read(const l0::Mem& m, size_t n) {
    std::vector<T> v(n);
    imm.copy(v.data(), m.ptr(), n * sizeof(T));
    return v;
  }
  // the SiLU table the SILU_SIG binaries read (their last argument), written by pf_gemm.cl's pf_silu_table
  std::unique_ptr<l0::Mem> sig_;
  const void* sig() {
    if (!sig_) {
      sig_ = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, size_t(65536) * 2);
      l0::Module m(ctx, kernels::path(kernels::pf_gemm_silu_variant()));
      l0::Kernel k(m, "pf_silu_table");
      k.group_size(256);
      k.arg_ptr(0, sig_->ptr());
      run([&](l0::CmdList& l) { l.launch(k, 65536 / 256); });
    }
    return sig_->ptr();
  }
  // `add` appends one launch; run it once and wait.
  void run(const std::function<void(l0::CmdList&)>& add) {
    l0::CmdList list = l0::CmdList::regular(ctx);
    add(list);
    list.close();
    q.execute(list, &f);
    f.wait();
  }
  // The median over `reps` executions of a list of 20 back-to-back launches, in us a launch.
  double time(const std::function<void(l0::CmdList&)>& add, int reps = 9) {
    l0::CmdList list = l0::CmdList::regular(ctx);
    for (int i = 0; i < 20; ++i) add(list);
    list.close();
    std::vector<double> t;
    for (int r = 0; r < reps; ++r) {
      const auto t0 = std::chrono::steady_clock::now();
      q.execute(list, &f);
      f.wait();
      t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 20);
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
  }
};

// One kernel of one binary, its group size set.
struct K {
  l0::Module mod;
  l0::Kernel k;
  K(Dev& d, const std::string& variant, const char* entry, uint32_t wg)
      : mod(d.ctx, kernels::path(variant)), k(mod, entry) {
    k.group_size(wg);
  }
  uint32_t spill() const {
    ze_kernel_properties_t pr{};
    pr.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
    zeKernelGetProperties(k.handle(), &pr);
    return pr.spillMemSize;
  }
  uint32_t priv() const {
    ze_kernel_properties_t pr{};
    pr.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
    zeKernelGetProperties(k.handle(), &pr);
    return pr.privateMemSize;
  }
};

// Old against new: interleaved pairs, the first round a warm-up.
void time_pair(Dev& d, const char* what, const std::function<void(l0::CmdList&)>& a,
               const std::function<void(l0::CmdList&)>& b) {
  double ta = 0, tb = 0;
  for (int r = 0; r < 3; ++r) {
    const double x = d.time(a), y = d.time(b);
    if (r > 0) {
      ta += x / 2;
      tb += y / 2;
    }
  }
  std::printf("  time %-44s old %8.1f us, new %8.1f us (x%.3f)\n", what, ta, tb, tb / ta);
}

std::vector<uint32_t> random_blocks(size_t words, uint32_t seed) {
  std::vector<uint32_t> v(words);
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> sd(0.01f, 0.05f);
  for (size_t t = 0; t < words / 136; ++t) {
    uint32_t* tile = v.data() + t * 136;
    for (int i = 0; i < 128; ++i) tile[i] = rng();
    for (int i = 0; i < 8; ++i)
      tile[128 + i] = uint32_t(common::f32_to_f16(sd(rng))) | (uint32_t(common::f32_to_f16(sd(rng))) << 16);
  }
  return v;
}
std::vector<uint16_t> random_bf16(size_t n, float lo, float hi, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> d(lo, hi);
  std::vector<uint16_t> v(n);
  for (uint16_t& e : v) e = common::f32_to_bf16(d(rng));
  return v;
}
uint32_t tmax_of(uint32_t C) { return (C * kK + kE * (kTm - 1)) / kTm + (C + kTm - 1) / kTm; }
uint32_t items_of(uint32_t C) { return (C * kK + kE * (kMi - 1)) / kMi + (C + kMi - 1) / kMi; }

// ---- 1. the route ------------------------------------------------------------------------------------------------
// Logits [kC][kLd] (the router GEMM's pitch: columns 0..511 the experts, 512 the shared gate, 513..527 zero, the rest
// NaN) by row kind m % 8.
std::vector<float> logits_rows() {
  std::mt19937 rng(77);
  std::uniform_real_distribution<float> u(-4.f, 4.f);
  std::vector<float> lg(size_t(kC) * kLd, std::numeric_limits<float>::quiet_NaN());
  for (uint32_t m = 0; m < kC; ++m) {
    float* r = lg.data() + size_t(m) * kLd;
    for (uint32_t e = 0; e < kE; ++e) r[e] = u(rng);
    switch (m % 8) {
      case 4:   // four levels: 128-way ties
        for (uint32_t e = 0; e < kE; ++e) r[e] = 0.5f * float(rng() % 4);
        break;
      case 5:   // all equal: ids 0..9
        for (uint32_t e = 0; e < kE; ++e) r[e] = 1.0f;
        break;
      case 6: {   // fifteen equal maxima over lanes and registers, a rotating set
        const uint32_t s = m % 13;
        for (uint32_t i = 0; i < 15; ++i) r[(s + 37 * i + 16 * (i % 3)) % kE] = 6.0f;
        break;
      }
      case 7:   // three live experts: slots 3..10 are p = 0 ties
        for (uint32_t e = 0; e < kE; ++e) r[e] = -200.0f;
        r[(m * 7) % kE] = 5.0f;
        r[(m * 7 + 100) % kE] = 4.0f;
        r[(m * 7 + 301) % kE] = 5.0f;
        break;
      default:
        break;
    }
    r[kE] = u(rng);
    for (uint32_t n = kE + 1; n < kRn; ++n) r[n] = 0.0f;
  }
  return lg;
}

std::vector<uint32_t> route(Dev& d, bool timing) {
  const std::vector<float> lg = logits_rows();
  std::vector<float> compact(size_t(kC) * kRn);
  for (uint32_t m = 0; m < kC; ++m) std::copy_n(lg.begin() + size_t(m) * kLd, kRn, compact.begin() + size_t(m) * kRn);
  l0::Mem lp = d.up(lg), lc = d.up(compact), ra = d.filled(size_t(kC) * kRw * 4, 0xDEADBEEFu),
          rb = d.filled(size_t(kC) * kRw * 4, 0xDEADBEEFu);
  K nw(d, qk::pf_route_gemm_variant(), "q4_route", 16), old(d, qk::route_variant(1), "q4_route", qk::kRouteLanes);
  nw.k.arg_ptr(0, lp.ptr());
  nw.k.arg_ptr(1, ra.ptr());
  old.k.arg_ptr(0, lc.ptr());
  old.k.arg_ptr(1, rb.ptr());
  for (uint32_t C : {37u, kC}) {
    d.run([&](l0::CmdList& l) { l.launch(nw.k, 1, C); });
    d.run([&](l0::CmdList& l) { l.launch(old.k, 1, C); });
    const std::vector<uint32_t> a = d.read<uint32_t>(ra, size_t(C) * kRw), b = d.read<uint32_t>(rb, size_t(C) * kRw);
    size_t bad = 0, kinds[8] = {};
    for (uint32_t m = 0; m < C; ++m)
      if (std::memcmp(&a[size_t(m) * kRw], &b[size_t(m) * kRw], kRw * 4) != 0) {
        ++bad;
        ++kinds[m % 8];
      }
    std::printf("1. route C %u: %zu of %u rows differ from decode's (by kind 0..7: %zu %zu %zu %zu %zu %zu %zu %zu)\n", C,
                bad, C, kinds[0], kinds[1], kinds[2], kinds[3], kinds[4], kinds[5], kinds[6], kinds[7]);
    CHECK_EQ(bad, size_t(0));
    // not trivially: the all-equal row took ids 0..9, the weights are written
    for (uint32_t k = 0; k < kK; ++k) CHECK_EQ(a[size_t(5) * kRw + qk::route::kIds + k], k);
    CHECK(a[qk::route::kWeights] != 0u);
  }
  std::printf("   q4_route _P768 (one sub-group): spill %u B, private %u B\n", nw.spill(), nw.priv());
  CHECK_EQ(nw.spill(), 0u);
  if (timing)
    time_pair(d, "q4_route C 2048 (256 lanes -> one sub-group)", [&](l0::CmdList& l) { l.launch(old.k, 1, kC); },
              [&](l0::CmdList& l) { l.launch(nw.k, 1, kC); });
  return d.read<uint32_t>(ra, size_t(kC) * kRw);
}

// ---- 2. the gather and the gate||up ------------------------------------------------------------------------------
// One shape's expert weights (K x N): the 512 ids' blocks direct (every id its own copy of a pool block) and as the
// table row (u64 [512]; ids divisible by 5 in pinned host memory), the shared expert's int4 block.
struct Weights {
  size_t blk;   // u32 words of one expert's block
  l0::Mem all, pool, host, table, shared;
  Weights(Dev& d, uint32_t K, uint32_t N, uint32_t seed)
      : blk(size_t(N / 16) * (K / 64) * 136),
        all(d.ctx, l0::MemKind::Device, blk * kE * 4),
        pool(d.up(random_blocks(blk * kPool, seed))),
        host(d.up(random_blocks(blk * kHostPool, seed + 1), l0::MemKind::Host)),
        table(d.ctx, l0::MemKind::Device, kE * 8),
        shared(d.up(random_blocks(blk, seed + 2))) {
    std::vector<uint64_t> row(kE);
    const auto at = [](const l0::Mem& m, size_t words) { return static_cast<const uint8_t*>(m.ptr()) + words * 4; };
    for (uint32_t e = 0; e < kE; ++e) {
      const uint8_t* g = e % 5 == 0 ? at(host, blk * (e / 5 % kHostPool)) : at(pool, blk * (e % kPool));
      row[e] = reinterpret_cast<uint64_t>(g);
      d.imm.copy(const_cast<uint8_t*>(at(all, blk * e)), g, blk * 4);
    }
    d.imm.copy(table.ptr(), row.data(), row.size() * 8);
  }
  const void* w(bool tbl) const { return tbl ? table.ptr() : all.ptr(); }
};

struct Sorted {
  l0::Mem hdr, tiles, row_tok, pair_row, items;
  std::vector<uint32_t> h;   // the header
};
Sorted sort(Dev& d, const l0::Mem& rt, uint32_t C) {
  const uint32_t T = tmax_of(C), ib = items_of(C), nblk = (C + 63) / 64;
  Sorted s{d.filled(qk::pf_hdr::words() * 4, 0u), d.filled(size_t(T) * 8, 0u), d.filled(size_t(T) * kTm * 4, 0u),
           d.filled(size_t(C) * kK * 4, 0u), d.filled(size_t(ib) * 16, 0u), {}};
  l0::Mem cnt = d.filled(size_t(nblk) * kE * 4, 0u);
  const std::string sv = kernels::pf_moe_sort_mw_variant(kE, kK);
  K hist(d, sv, "pf_moe_hist", 256), scan(d, sv, "pf_moe_scan", 256), scat(d, sv, "pf_moe_scatter", 256);
  hist.k.arg_ptr(0, rt.ptr());
  hist.k.arg_ptr(1, cnt.ptr());
  hist.k.arg(2, C);
  const void* sa[5] = {cnt.ptr(), s.hdr.ptr(), s.tiles.ptr(), s.row_tok.ptr(), s.items.ptr()};
  for (uint32_t i = 0; i < 5; ++i) scan.k.arg_ptr(i, sa[i]);
  scan.k.arg(5, C);
  scan.k.arg(6, T);
  scan.k.arg(7, ib);
  const void* ca[4] = {rt.ptr(), cnt.ptr(), s.row_tok.ptr(), s.pair_row.ptr()};
  for (uint32_t i = 0; i < 4; ++i) scat.k.arg_ptr(i, ca[i]);
  scat.k.arg(4, C);
  d.run([&](l0::CmdList& l) {
    l.launch(hist.k, nblk);
    l.launch(scan.k, 1);
    l.launch(scat.k, nblk);
  });
  s.h = d.read<uint32_t>(s.hdr, qk::pf_hdr::words());
  return s;
}

void gather_gate_up(Dev& d, const Sorted& s, const l0::Mem& x, bool timing) {
  const uint32_t C = kC, T = tmax_of(C), R = T * kTm, ib = items_of(C), Rs = s.h[qk::pf_hdr::kSharedRow];
  CHECK_EQ(s.h[qk::pf_hdr::kC], C);
  const std::string pv = qk::pf_moe_variant();
  K g_old(d, pv, "q4_pf_gather", qk::kPfGatherWg), g_new(d, pv, "q4_pf_gather_routed", qk::kPfGatherWg);
  l0::Mem xa = d.filled(size_t(R) * kD * 2, 0u), xb = d.filled(size_t(R) * kD * 2, 0x7FC07FC0u);
  for (K* g : {&g_old, &g_new}) {
    g->k.arg_ptr(0, x.ptr());
    g->k.arg_ptr(1, s.hdr.ptr());
    g->k.arg_ptr(2, s.row_tok.ptr());
  }
  g_old.k.arg_ptr(3, xa.ptr());
  g_new.k.arg_ptr(3, xb.ptr());
  d.run([&](l0::CmdList& l) { l.launch(g_old.k, R); });
  d.run([&](l0::CmdList& l) { l.launch(g_new.k, R); });
  {
    const std::vector<uint16_t> a = d.read<uint16_t>(xa, size_t(R) * kD), b = d.read<uint16_t>(xb, size_t(R) * kD);
    CHECK(std::memcmp(a.data(), b.data(), size_t(Rs) * kD * 2) == 0);
    size_t poisoned = 0;
    for (size_t i = size_t(Rs) * kD; i < size_t(Rs + C) * kD; ++i) poisoned += b[i] == 0x7FC0;
    std::printf("2. gather C %u: the routed rows 0..%u bitwise q4_pf_gather's, the shared rows untouched (%s)\n", C, Rs - 1,
                poisoned == size_t(C) * kD ? "poison kept" : "WRITTEN");
    CHECK_EQ(poisoned, size_t(C) * kD);
  }
  for (bool tp : {false, true}) {
    const uint32_t inter = tp ? qk::kTpInter : qk::kInter, NG = 2 * inter, wgn = tp ? qk::kTpPfGuWgN : kernels::pf_moe::kQ4WgN;
    const Weights W(d, kD, NG, tp ? 300 : 200);
    for (bool tbl : {false, true}) {
      const std::string vo = kernels::pf_moe_q4gemm_variant(kD, NG, true, tbl);
      const std::string vn = tp ? qk::tp_pf_moe_gu_variant(tbl) : qk::pf_moe_gu_variant(tbl);
      // the work-group: 16 x WGN lanes, WGN = the columns a work-group / 32 (NB 2 atoms of 16 columns a sub-group)
      K o(d, vo, "pf_moe_q4gemm", wgn / 2), n(d, vn, "pf_moe_q4gemm", wgn / 2);
      if (tbl) {
        o.k.indirect_host();
        n.k.indirect_host();
      }
      l0::Mem ha = d.filled(size_t(R) * inter * 2, 0u), hb = d.filled(size_t(R) * inter * 2, 0u);
      const void* oa[5] = {s.items.ptr(), xa.ptr(), W.w(tbl), W.shared.ptr(), ha.ptr()};
      const void* na[8] = {s.items.ptr(), xb.ptr(), W.w(tbl), W.shared.ptr(), hb.ptr(), x.ptr(), s.hdr.ptr(), d.sig()};
      for (uint32_t i = 0; i < 5; ++i) o.k.arg_ptr(i, oa[i]);
      for (uint32_t i = 0; i < 8; ++i) n.k.arg_ptr(i, na[i]);
      d.run([&](l0::CmdList& l) { l.launch(o.k, NG / wgn, ib); });
      d.run([&](l0::CmdList& l) { l.launch(n.k, NG / wgn, ib); });
      const std::vector<uint16_t> a = d.read<uint16_t>(ha, size_t(Rs + C) * inter),
                                  b = d.read<uint16_t>(hb, size_t(Rs + C) * inter);
      size_t bad = 0;
      for (size_t r = 0; r < size_t(Rs) + C; ++r) bad += std::memcmp(&a[r * inter], &b[r * inter], inter * 2) != 0;
      const bool written = std::any_of(a.begin() + size_t(Rs) * inter, a.end(), [](uint16_t v) { return v != 0; });
      std::printf("   %s: %zu of %u rows (routed + the shared expert's %u tokens) differ from %s; spill %u B (old %u B)\n",
                  vn.c_str(), bad, Rs + C, C, vo.c_str(), n.spill(), o.spill());
      CHECK_EQ(bad, size_t(0));
      CHECK(written);
      // (the plain binaries spill - 256 GRF, IGC's retry; the _SHX ones are timed against them below)
      const std::string card = std::string(tp ? "tp card" : "one card") + (tbl ? " _TBL" : "");
      if (timing)
        time_pair(d, (card + " gate||up (_SHX)").c_str(), [&](l0::CmdList& l) { l.launch(o.k, NG / wgn, ib); },
                  [&](l0::CmdList& l) { l.launch(n.k, NG / wgn, ib); });
      // 4. the register plan (direct only): the _SHX binary against its _DB twin, the same arguments
      if (!tbl) {
        K db(d, vn + "_DB", "pf_moe_q4gemm", wgn / 2);
        l0::Mem hc = d.filled(size_t(R) * inter * 2, 0u);
        for (uint32_t i = 0; i < 8; ++i) db.k.arg_ptr(i, i == 4 ? hc.ptr() : na[i]);
        d.run([&](l0::CmdList& l) { l.launch(db.k, NG / wgn, ib); });
        const std::vector<uint16_t> c = d.read<uint16_t>(hc, size_t(R) * inter),
                                    bn = d.read<uint16_t>(hb, size_t(R) * inter);
        size_t bad_db = 0;
        for (size_t i = 0; i < c.size(); ++i) bad_db += c[i] != bn[i];
        std::printf("4. %s: %zu of %zu words differ from the _DB twin; spill %u B (_DB %u B)\n", vn.c_str(), bad_db,
                    c.size(), n.spill(), db.spill());
        CHECK_EQ(bad_db, size_t(0));
        CHECK_EQ(n.spill(), 0u);
        if (timing)
          time_pair(d, (card + " gate||up register plan").c_str(),
                    [&](l0::CmdList& l) { l.launch(db.k, NG / wgn, ib); },
                    [&](l0::CmdList& l) { l.launch(n.k, NG / wgn, ib); });
      }
      // the _AIX binary (one card only): every row from x through row_tok, no gather; the whole h bitwise the gathered form
      if (!tp) {
        K ix(d, vo + "_AIX", "pf_moe_q4gemm", 128);
        if (tbl) ix.k.indirect_host();
        l0::Mem hi = d.filled(size_t(R) * inter * 2, 0u);
        const void* ia[7] = {s.items.ptr(), x.ptr(), W.w(tbl), W.shared.ptr(), hi.ptr(), s.row_tok.ptr(), d.sig()};
        for (uint32_t i = 0; i < 7; ++i) ix.k.arg_ptr(i, ia[i]);
        d.run([&](l0::CmdList& l) { l.launch(ix.k, NG / 256, ib); });
        const std::vector<uint16_t> c = d.read<uint16_t>(hi, size_t(Rs + C) * inter);
        size_t bad_ix = 0;
        for (size_t r = 0; r < size_t(Rs) + C; ++r) bad_ix += std::memcmp(&a[r * inter], &c[r * inter], inter * 2) != 0;
        std::printf("   %s_AIX: %zu of %u rows differ from %s; spill %u B\n", vo.c_str(), bad_ix, Rs + C, vo.c_str(), ix.spill());
        CHECK_EQ(bad_ix, size_t(0));
        if (timing) {
          time_pair(d, (card + " gather + _SHX vs _AIX").c_str(),
                    [&](l0::CmdList& l) {
                      if (!tbl) l.launch(g_new.k, R);
                      l.launch(n.k, NG / wgn, ib);
                    },
                    [&](l0::CmdList& l) { l.launch(ix.k, NG / 256, ib); });
        }
      }
      if (timing && !tbl) {
        const std::string what = card + " gather + gate||up";
        time_pair(d, what.c_str(),
                  [&](l0::CmdList& l) {
                    l.launch(g_old.k, R);
                    l.launch(o.k, NG / wgn, ib);
                  },
                  [&](l0::CmdList& l) {
                    l.launch(g_new.k, R);
                    l.launch(n.k, NG / wgn, ib);
                  });
      }
    }
  }
  std::printf("   q4_pf_gather_routed: spill %u B\n", g_new.spill());
  CHECK_EQ(g_new.spill(), 0u);
  if (timing)
    time_pair(d, "gather C 2048 (all rows -> routed rows)", [&](l0::CmdList& l) { l.launch(g_old.k, R); },
              [&](l0::CmdList& l) { l.launch(g_new.k, R); });
}

// The _AIX gate||up at the wide chunk (4096 rows: the routes and x of the 2048 repeated), direct experts: the gathered
// form's h on every row bitwise, and the gather + _SHX against it.
void gate_up_wide(Dev& d, const std::vector<uint32_t>& routes, const std::vector<uint16_t>& xh) {
  constexpr uint32_t C = 2 * kC;
  const uint32_t T = tmax_of(C), R = T * kTm, ib = items_of(C), NG = 2 * qk::kInter, wgn = kernels::pf_moe::kQ4WgN;
  std::vector<uint32_t> r2(routes);
  r2.insert(r2.end(), routes.begin(), routes.end());
  std::vector<uint16_t> x2(xh);
  x2.insert(x2.end(), xh.begin(), xh.end());
  const l0::Mem rt = d.up(r2), x = d.up(x2);
  const Sorted s = sort(d, rt, C);
  const Weights W(d, kD, NG, 200);
  const std::string pv = qk::pf_moe_variant();
  K g(d, pv, "q4_pf_gather_routed", qk::kPfGatherWg), gu(d, qk::pf_moe_gu_variant(false), "pf_moe_q4gemm", wgn / 2),
      ix(d, kernels::pf_moe_q4gemm_variant(kD, NG, true, false) + "_AIX", "pf_moe_q4gemm", 128);
  l0::Mem xg = d.filled(size_t(R) * kD * 2, 0u), ha = d.filled(size_t(R) * qk::kInter * 2, 0u),
          hb = d.filled(size_t(R) * qk::kInter * 2, 0u);
  g.k.arg_ptr(0, x.ptr());
  g.k.arg_ptr(1, s.hdr.ptr());
  g.k.arg_ptr(2, s.row_tok.ptr());
  g.k.arg_ptr(3, xg.ptr());
  const void* na[8] = {s.items.ptr(), xg.ptr(), W.w(false), W.shared.ptr(), ha.ptr(), x.ptr(), s.hdr.ptr(), d.sig()};
  for (uint32_t i = 0; i < 8; ++i) gu.k.arg_ptr(i, na[i]);
  const void* ia[7] = {s.items.ptr(), x.ptr(), W.w(false), W.shared.ptr(), hb.ptr(), s.row_tok.ptr(), d.sig()};
  for (uint32_t i = 0; i < 7; ++i) ix.k.arg_ptr(i, ia[i]);
  d.run([&](l0::CmdList& l) {
    l.launch(g.k, R);
    l.launch(gu.k, NG / wgn, ib);
  });
  d.run([&](l0::CmdList& l) { l.launch(ix.k, NG / 256, ib); });
  const uint32_t Rs = s.h[qk::pf_hdr::kSharedRow], inter = qk::kInter;
  const std::vector<uint16_t> a = d.read<uint16_t>(ha, size_t(Rs + C) * inter), b = d.read<uint16_t>(hb, size_t(Rs + C) * inter);
  size_t bad = 0;
  for (size_t r = 0; r < size_t(Rs) + C; ++r) bad += std::memcmp(&a[r * inter], &b[r * inter], inter * 2) != 0;
  std::printf("   _AIX at C %u: %zu of %u rows differ from the gathered form\n", C, bad, Rs + C);
  CHECK_EQ(bad, size_t(0));
  time_pair(d, "one card C 4096 gather + _SHX vs _AIX",
            [&](l0::CmdList& l) {
              l.launch(g.k, R);
              l.launch(gu.k, NG / wgn, ib);
            },
            [&](l0::CmdList& l) { l.launch(ix.k, NG / 256, ib); });
}

// ---- 3. the combines ---------------------------------------------------------------------------------------------
void combines(Dev& d, const l0::Mem& rt, const Sorted& s, bool timing) {
  const uint32_t C = kC, R = tmax_of(C) * kTm;
  {
    const l0::Mem y = d.up(random_bf16(size_t(R) * kD, -1.f, 1.f, 400));
    l0::Mem oa = d.filled(size_t(C) * kD * 2, 0u), ob = d.filled(size_t(C) * kD * 2, 0u);
    K o(d, qk::pf_moe_variant() + "_C1", "q4_pf_moe_combine", 256), n(d, qk::pf_moe_variant(), "q4_pf_moe_combine", 64);
    for (K* k : {&o, &n}) {
      k->k.arg_ptr(0, rt.ptr());
      k->k.arg_ptr(1, s.hdr.ptr());
      k->k.arg_ptr(2, s.pair_row.ptr());
      k->k.arg_ptr(3, y.ptr());
      k->k.arg(5, C);
    }
    o.k.arg_ptr(4, oa.ptr());
    n.k.arg_ptr(4, ob.ptr());
    d.run([&](l0::CmdList& l) { l.launch(o.k, kD / 256, C); });
    d.run([&](l0::CmdList& l) { l.launch(n.k, kD / qk::kPfCombineCols, C); });
    const std::vector<uint16_t> a = d.read<uint16_t>(oa, size_t(C) * kD), b = d.read<uint16_t>(ob, size_t(C) * kD);
    size_t bad = 0;
    for (size_t i = 0; i < a.size(); ++i) bad += a[i] != b[i];
    std::printf("3. q4_pf_moe_combine C %u: %zu of %zu words differ from the one-column form; spill %u B\n", C, bad,
                a.size(), n.spill());
    CHECK_EQ(bad, size_t(0));
    CHECK(std::any_of(a.begin(), a.end(), [](uint16_t v) { return v != 0; }));
    CHECK_EQ(n.spill(), 0u);
    if (timing)
      time_pair(d, "q4_pf_moe_combine C 2048", [&](l0::CmdList& l) { l.launch(o.k, kD / 256, C); },
                [&](l0::CmdList& l) { l.launch(n.k, kD / qk::kPfCombineCols, C); });
  }
  {
    const l0::Mem y = d.up(random_bf16(size_t(R) * kD, -3.f, 3.f, 500));
    l0::Mem oa = d.filled(size_t(C) * kD * 2, 0u), ob = d.filled(size_t(C) * kD * 2, 0u);
    K o(d, qk::tp_pf_combine_variant() + "_C1", "q4_pf_moe_combine_tp", 256),
        n(d, qk::tp_pf_combine_variant(), "q4_pf_moe_combine_tp", 64);
    for (K* k : {&o, &n}) {
      k->k.arg_ptr(0, rt.ptr());
      k->k.arg_ptr(1, s.hdr.ptr());
      k->k.arg_ptr(2, s.pair_row.ptr());
      k->k.arg_ptr(3, y.ptr());
      k->k.arg(5, C);
    }
    o.k.arg_ptr(4, oa.ptr());
    n.k.arg_ptr(4, ob.ptr());
    d.run([&](l0::CmdList& l) { l.launch(o.k, kD / 256, C); });
    d.run([&](l0::CmdList& l) { l.launch(n.k, kD / qk::kPfCombineCols, C); });
    const std::vector<uint16_t> a = d.read<uint16_t>(oa, size_t(C) * kD), b = d.read<uint16_t>(ob, size_t(C) * kD);
    size_t bad = 0;
    for (size_t i = 0; i < a.size(); ++i) bad += a[i] != b[i];
    std::printf("   q4_pf_moe_combine_tp C %u: %zu of %zu words differ from the one-column form; spill %u B\n", C, bad,
                a.size(), n.spill());
    CHECK_EQ(bad, size_t(0));
    CHECK(std::any_of(a.begin(), a.end(), [](uint16_t v) { return v != 0; }));
    CHECK_EQ(n.spill(), 0u);
    if (timing)
      time_pair(d, "q4_pf_moe_combine_tp C 2048 (tp card)", [&](l0::CmdList& l) { l.launch(o.k, kD / 256, C); },
                [&](l0::CmdList& l) { l.launch(n.k, kD / qk::kPfCombineCols, C); });
  }
}

// ---- 4. the downs on the register plan -----------------------------------------------------------------------------
// One card's bf16 down 640 x 2560 and a tp card's 320 x 2560 (direct) against their _DB twins over the same
// h rows (random bf16; every sorted row of the chunk) - every output word.
void downs(Dev& d, const Sorted& s, bool timing) {
  const uint32_t C = kC, R = tmax_of(C) * kTm, ib = items_of(C), wgn = kernels::pf_moe::kQ4WgN;
  for (bool tp : {false, true}) {
    const uint32_t inter = tp ? qk::kTpInter : qk::kInter, ob = 2;
    const Weights W(d, inter, kD, tp ? 310 : 210);
    const l0::Mem h = d.up(random_bf16(size_t(R) * inter, -1.f, 1.f, tp ? 710 : 700));
    {
      const std::string vn = tp ? qk::tp_pf_moe_dn_variant(false) : kernels::pf_moe_q4gemm_variant(inter, kD, false);
      K o(d, vn + "_DB", "pf_moe_q4gemm", wgn / 2), n(d, vn, "pf_moe_q4gemm", wgn / 2);
      l0::Mem ya = d.filled(size_t(R) * kD * ob, 0u), yb = d.filled(size_t(R) * kD * ob, 0u);
      const void* args[4] = {s.items.ptr(), h.ptr(), W.w(false), W.shared.ptr()};
      for (uint32_t i = 0; i < 4; ++i) {
        o.k.arg_ptr(i, args[i]);
        n.k.arg_ptr(i, args[i]);
      }
      o.k.arg_ptr(4, ya.ptr());
      n.k.arg_ptr(4, yb.ptr());
      d.run([&](l0::CmdList& l) { l.launch(o.k, kD / wgn, ib); });
      d.run([&](l0::CmdList& l) { l.launch(n.k, kD / wgn, ib); });
      const std::vector<uint32_t> a = d.read<uint32_t>(ya, size_t(R) * kD * ob / 4),
                                  b = d.read<uint32_t>(yb, size_t(R) * kD * ob / 4);
      size_t bad = 0;
      for (size_t i = 0; i < a.size(); ++i) bad += a[i] != b[i];
      std::printf("4. %s: %zu of %zu words differ from the _DB twin; spill %u B (_DB %u B)\n", vn.c_str(), bad, a.size(),
                  n.spill(), o.spill());
      CHECK_EQ(bad, size_t(0));
      CHECK(std::any_of(a.begin(), a.end(), [](uint32_t v) { return v != 0; }));
      CHECK_EQ(n.spill(), 0u);
      if (timing) {
        const std::string what = std::string(tp ? "tp card" : "one card") + " down register plan";
        time_pair(d, what.c_str(), [&](l0::CmdList& l) { l.launch(o.k, kD / wgn, ib); },
                  [&](l0::CmdList& l) { l.launch(n.k, kD / wgn, ib); });
      }
    }
  }
}
// ---- --q4m ------------------------------------------------------------------------------------------------------
// The one-card expert GEMMs at a 4096-row chunk, Qwen4-35B-A3B's (hidden 2048, inter 512, 256 experts top 8) and
// Flash-Next's (2560, 640, 512 top 10), each with its shared expert: the bound gate||up (_AIX) and down against their
// _CVT0 builds (pf_moe_q4gemm.cl Q4_CVT 0, the int4 conversion they replaced) on the same random int4 blocks and bf16
// rows - every output word, and the time (A then B, twice), TFLOP/s over the useful rows. Routes: random top-k, then
// even (token t's slot j to expert (k t + j) mod E: Qwen4-35B-A3B's 128 rows an expert, no padded row); the host sort's
// 64-row items.
void q4m(Dev& d, const moe_ref::Shape& sh, uint32_t gu_wg, bool even) {
  constexpr uint32_t C = 4096;
  const uint32_t E = sh.experts, TK = sh.top_k, D = sh.hidden, I = sh.inter, NG = 2 * I;
  std::mt19937 rng(C);
  std::vector<uint32_t> ids(E), routes(size_t(C) * moe_ref::kWords, 0);
  std::iota(ids.begin(), ids.end(), 0u);
  for (uint32_t t = 0; t < C; ++t) {
    if (!even) std::shuffle(ids.begin(), ids.end(), rng);
    for (uint32_t j = 0; j < TK; ++j)
      routes[size_t(t) * moe_ref::kWords + moe_ref::kIds + j] = even ? (TK * t + j) % E : ids[j];
  }
  const pf_moe_ref::Sorted st = pf_moe_ref::sort(routes.data(), C, sh);
  const std::vector<uint32_t> it = pf_moe_ref::items(st, sh, C, kMi);
  uint32_t computed = 0, half = 0;
  for (size_t j = 0; j < it.size(); j += 4) {
    computed += it[j + 2];
    half += it[j + 2] == 32;
  }
  const double useful = double(C) * (TK + 1);
  std::printf("hidden %u, inter %u, %u experts top %u, C %u, %s routes: %.0f useful rows, %u computed, %zu items (%u "
              "of 32 rows)\n", D, I, E, TK, C, even ? "even" : "random", useful, computed, it.size() / 4, half);
  const uint32_t rows = st.rows_used(), n_it = uint32_t(it.size() / 4);
  const l0::Mem items = d.up(it), row_tok = d.up(st.row_tok);
  const l0::Mem x = d.up(random_bf16(size_t(C) * D, -1.0f, 1.0f, 43)), h = d.up(random_bf16(size_t(rows) * I, -1.0f, 1.0f, 44));
  const l0::Mem wgu = d.up(random_blocks(sh.gate_up_words() * (E + 1), 4097)),
                wdn = d.up(random_blocks(sh.down_words() * (E + 1), 4098));
  l0::Mem oa = d.filled(size_t(rows) * D * 2, 0u), ob = d.filled(size_t(rows) * D * 2, 0u);
  for (const bool gu : {true, false}) {
    const std::string v = gu ? kernels::pf_moe_q4gemm_variant(D, NG, true) + "_AIX" : kernels::pf_moe_q4gemm_variant(I, D, false);
    const uint32_t wg = gu ? gu_wg : 128, gx = gu ? NG / (2 * gu_wg) : D / 256, K_ = gu ? D : I, N_ = gu ? NG : D;
    K a(d, v + "_CVT0", "pf_moe_q4gemm", wg), b(d, v, "pf_moe_q4gemm", wg);
    for (K* k : {&a, &b}) {
      const l0::Mem& out = k == &a ? oa : ob;
      if (gu) {
        const void* arg[] = {items.ptr(), x.ptr(), wgu.ptr(), wgu.as<uint32_t>() + E * sh.gate_up_words(), out.ptr(),
                             row_tok.ptr(), d.sig()};
        for (uint32_t i = 0; i < std::size(arg); ++i) k->k.arg_ptr(i, arg[i]);
      } else {
        const void* arg[] = {items.ptr(), h.ptr(), wdn.ptr(), wdn.as<uint32_t>() + E * sh.down_words(), out.ptr()};
        for (uint32_t i = 0; i < std::size(arg); ++i) k->k.arg_ptr(i, arg[i]);
      }
    }
    d.run([&](l0::CmdList& l) { l.launch(a.k, gx, n_it); });
    d.run([&](l0::CmdList& l) { l.launch(b.k, gx, n_it); });
    const size_t n = size_t(rows) * (gu ? I : D);
    const std::vector<uint16_t> va = d.read<uint16_t>(oa, n), vb = d.read<uint16_t>(ob, n);
    size_t bad = 0;
    for (size_t i = 0; i < n; ++i) bad += va[i] != vb[i];
    double ta = 0, tb = 0;
    for (int r = 0; r < 2; ++r) {
      ta += d.time([&](l0::CmdList& l) { l.launch(a.k, gx, n_it); }) / 2;
      tb += d.time([&](l0::CmdList& l) { l.launch(b.k, gx, n_it); }) / 2;
    }
    const auto tf = [&](double us) { return useful * K_ * N_ * 2 / (us * 1e-6) / 1e12; };
    std::printf("  %-40s %7.1f us (%5.1f TFLOP/s) against _CVT0 %7.1f us (%5.1f): x%.3f; %zu of %zu words differ; "
                "spill %u B\n", v.c_str(), tb, tf(tb), ta, tf(ta), tb / ta, bad, n, b.spill());
    CHECK_EQ(bad, size_t(0));
  }
}

// ---- --q4m-w4a8 -------------------------------------------------------------------------------------------------
// The two passes' gate||up through the expert tier's table row (the walk's binaries), random top-k routes, at C rows:
// l0-int8's (pf_quant_g64, pf_moe_gather_i8g, the _SHX binary over the shared expert's items, pf_moe_w4a8 over the
// routed ones) against l0's (from kQ4AixMinRows rows the _AIX binary, below q4_pf_gather_routed + the _SHX binary) -
// the time of each launch sequence (interleaved pairs after a warm-up round).
void w4a8_vs_bf16(Dev& d, moe_ref::Shape sh, const qk::Q4Shapes& qs, uint32_t C, bool tp) {
  if (tp) sh.inter = qk::tp_inter(qs);
  const uint32_t E = sh.experts, TK = sh.top_k, D = sh.hidden, NG = 2 * sh.inter, G = D / 64;
  const uint32_t wgn = tp ? qk::kTpPfGuWgN : kernels::pf_moe::kQ4WgN;
  const std::string gu = tp ? qk::tp_pf_moe_gu_variant(true, qs) : qk::pf_moe_gu_variant(true, qs);
  std::mt19937 rng(C);
  std::vector<uint32_t> ids(E), routes(size_t(C) * moe_ref::kWords, 0);
  std::iota(ids.begin(), ids.end(), 0u);
  for (uint32_t t = 0; t < C; ++t) {
    std::shuffle(ids.begin(), ids.end(), rng);
    for (uint32_t j = 0; j < TK; ++j) routes[size_t(t) * moe_ref::kWords + moe_ref::kIds + j] = ids[j];
  }
  const pf_moe_ref::Sorted st = pf_moe_ref::sort(routes.data(), C, sh);
  const std::vector<uint32_t> it = pf_moe_ref::items(st, sh, C, kMi);
  const uint32_t n_it = uint32_t(it.size() / 4), T = pf_moe_ref::tmax(sh, C);
  const l0::Mem items = d.up(it), row_tok = d.up(st.row_tok), hdr = d.up(st.hdr);
  const l0::Mem x = d.up(random_bf16(size_t(C) * D, -1.0f, 1.0f, 43));
  const l0::Mem wgu = d.up(random_blocks(sh.gate_up_words() * (E + 1), 4097));
  std::vector<uint64_t> row(E);
  for (uint32_t e = 0; e < E; ++e)
    row[e] = reinterpret_cast<uint64_t>(wgu.as<uint32_t>() + size_t(e) * sh.gate_up_words());
  const l0::Mem table = d.up(row);
  const void* w_sh = wgu.as<uint32_t>() + size_t(E) * sh.gate_up_words();
  l0::Mem xq = d.filled(size_t(C) * (D + G * 4), 0u), xg = d.filled(size_t(T) * kTm * D * 2, 0u),
          xg8 = d.filled(size_t(T) * kTm * (D + G * 4), 0u), h = d.filled(size_t(T) * kTm * sh.inter * 2, 0u);
  void* xs = xq.as<uint8_t>() + size_t(C) * D;
  void* xsg = xg8.as<uint8_t>() + size_t(T) * kTm * D;
  const std::string wv = kernels::pf_moe_w4a8_variant(D, NG) + "_TBL";
  K quant(d, wv, "pf_quant_g64", 16 * (G > 32 ? G / 2 : G)), gat8(d, wv, "pf_moe_gather_i8g", 64),
      w4a8(d, wv, "pf_moe_w4a8", wgn), shx(d, gu, "pf_moe_q4gemm", wgn / 2), shx_all(d, gu, "pf_moe_q4gemm", wgn / 2),
      gat(d, qk::pf_moe_variant(qs), "q4_pf_gather_routed", 64),
      aix(d, qk::pf_moe_gu_aix_variant(true, qs), "pf_moe_q4gemm", qk::pf_moe_gu_aix_cols(qs) / 2);
  const auto args = [](K& k, std::initializer_list<const void*> a) {
    uint32_t i = 0;
    for (const void* p : a) k.k.arg_ptr(i++, p);
  };
  args(quant, {x.ptr(), xq.ptr(), xs});
  quant.k.arg(3, C);
  args(gat8, {xq.ptr(), xs, hdr.ptr(), row_tok.ptr(), xg8.ptr(), xsg});
  args(w4a8, {items.ptr(), xg8.ptr(), xsg, table.ptr(), nullptr, h.ptr()});
  args(shx, {items.ptr(), xg.ptr(), nullptr, w_sh, h.ptr(), x.ptr(), hdr.ptr(), d.sig()});
  args(shx_all, {items.ptr(), xg.ptr(), table.ptr(), w_sh, h.ptr(), x.ptr(), hdr.ptr(), d.sig()});
  args(gat, {x.ptr(), hdr.ptr(), row_tok.ptr(), xg.ptr()});
  args(aix, {items.ptr(), x.ptr(), table.ptr(), w_sh, h.ptr(), row_tok.ptr(), d.sig()});
  shx.k.indirect_host();
  shx_all.k.indirect_host();
  w4a8.k.indirect_host();
  aix.k.indirect_host();
  const bool use_aix = !tp && qk::pf_moe_gu_aix(qs) && C >= kernels::pf_moe::kQ4AixMinRows;
  const auto int8 = [&](l0::CmdList& l) {
    l.launch(quant.k, C);
    l.launch(gat8.k, T * kTm);
    l.launch(shx.k, NG / wgn, n_it);
    l.launch(w4a8.k, NG / wgn, n_it);
  };
  const auto bf16 = [&](l0::CmdList& l) {
    if (use_aix) {
      l.launch(aix.k, NG / qk::pf_moe_gu_aix_cols(qs), n_it);
    } else {
      l.launch(gat.k, T * kTm);
      l.launch(shx_all.k, NG / wgn, n_it);
    }
  };
  const auto each = [&](const char* what, const std::function<void(l0::CmdList&)>& f) {
    std::printf("    %-26s %8.1f us\n", what, d.time(f));
  };
  std::printf("%s%s C %u (%u items): the int8 pass's gate||up against the bf16 pass's (%s)\n", qs.name,
              tp ? " tp card" : "", C, n_it,
              use_aix ? "_AIX" : "gather + _SHX");
  time_pair(d, "gate||up: l0-int8 (old) against l0 (new)", int8, bf16);
  each("pf_quant_g64", [&](l0::CmdList& l) { l.launch(quant.k, C); });
  each("pf_moe_gather_i8g", [&](l0::CmdList& l) { l.launch(gat8.k, T * kTm); });
  each("_SHX shared only", [&](l0::CmdList& l) { l.launch(shx.k, NG / wgn, n_it); });
  each("pf_moe_w4a8 routed", [&](l0::CmdList& l) { l.launch(w4a8.k, NG / wgn, n_it); });
  std::printf("    pf_moe_w4a8 spill %u B\n", w4a8.spill());
}
}  // namespace

int main(int argc, char** argv) {
  const bool timing = argc > 1 && std::string(argv[1]) == "--time";
  if (l0::Context::gpu_count() < 1) {
    std::printf("SKIP: no GPU\n");
    return 77;
  }
  Dev d;
  if (argc > 1 && std::string(argv[1]) == "--q4m") {
    for (const bool even : {false, true}) {
      q4m(d, moe_ref::e256_shape(), kernels::pf_moe::kQ4AixWgN / 2, even);
      q4m(d, {kE, kK, kD, qk::kInter, kRn}, kernels::pf_moe::kQ4WgN / 2, even);
    }
    std::printf("qwen4exp_pf_glue_test --q4m OK\n");
    return 0;
  }
  if (argc > 1 && std::string(argv[1]) == "--q4m-w4a8") {
    for (const bool tp : {false, true})
      for (const uint32_t C : {4096u, 2048u, 1024u, 512u}) {
        w4a8_vs_bf16(d, moe_ref::e256_shape(), qk::kQwen4Moe, C, tp);
        w4a8_vs_bf16(d, {kE, kK, kD, qk::kInter, kRn}, qk::kFlashNext, C, tp);
      }
    return 0;
  }
  const std::vector<uint32_t> routes = route(d, timing);
  const l0::Mem rt = d.up(routes), x = d.up(random_bf16(size_t(kC) * kD, -0.5f, 0.5f, 600));
  const Sorted s = sort(d, rt, kC);
  gather_gate_up(d, s, x, timing);
  if (timing) gate_up_wide(d, routes, d.read<uint16_t>(x, size_t(kC) * kD));
  combines(d, rt, s, timing);
  downs(d, s, timing);
  std::printf("qwen4exp_pf_glue_test OK\n");
  return 0;
}
