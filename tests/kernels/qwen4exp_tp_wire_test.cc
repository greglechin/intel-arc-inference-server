// The two-card crossing behind out_proj / o_proj in the Qwen4 family's lists: linear_rows with the send as its tail
// (tp_wide_out_variant) into the peer's landing, and cards_step_sum over both cards' rows (_W32). Two cards, no
// checkpoint; exit 77 with one.
// `[q4m|flash-next]`: cards_step_sum with the next combine and norm (_W32_HCT) bitwise cards_step_sum _W32 +
// residual_hyper_combine_norm _S1 - wide_tail() below.
// `--wide <ref dir> [q4m|flash-next]`: the lists' crossing against another build's kernels - wide() below.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "common/bf16.h"
#include "common/int4.h"
#include "kernels/gemv_harness.h"   // tests/kernels: run_gemv, time_list
#include "kernels/gemv_ref.h"       // tests/kernels: random_bf16
#include "kernels/cards/kernels.h"
#include "kernels/kernels.h"
#include "kernels/linear/kernels.h"
#include "kernels/residual/kernels.h"
#include "kernels/shapes.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/fence.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/queue.h"
#include "mqb/blocks/control.h"
#include "mqb/fiber/tp_protocol.h"

namespace {
namespace tp = mqb::fiber::tp;
constexpr uint32_t kSpin = 1u << 22;

int failures = 0;
void report(const std::string& what, bool ok) {
  std::printf("  %s%s\n", ok ? "" : "FAIL ", what.c_str());
  if (!ok) ++failures;
}

// --wide <ref dir> [q4m|flash-next] (two cards): the wide lists' out_proj crossing - linear_rows's send-folded build
// (tp_wide_out_variant, its chunk a work-group's 32 columns) + cards_step_sum _W32 at 8 and 16 rows, each card a list of 40
// pairs (a weight copy a pair: past the L2), this build's kernels against the same-named ones in `ref dir`. Each arm on
// its own landings and counters: the sums bitwise between the arms on both cards and no wait failed; then the list
// timed both cards at once, 3 warm-up replays and 3 rounds of 20 replays A / B interleaved, the median round in us a
// pair.
int wide(const std::string& ref, const std::string& set) {
  if (l0::Context::gpu_count() < 2) {
    std::printf("SKIP: two GPUs needed\n");
    return 77;
  }
  l0::Context d0(0u);
  l0::Context d1(d0, 1u);
  const kernels::ShapeSet& sh = set == "flash-next" ? kernels::kFlashNext : kernels::kQwen4Moe;
  const uint32_t K = sh.z_n() / 2, N = sh.hidden, kPairs = 40;
  const tp::Layout lw{N, 1, N / 32, 16};
  struct Card {
    explicit Card(l0::Context& c) : ctx(c) {}
    l0::Context& ctx;
    l0::Queue q{ctx};
    l0::Fence f{q};
    l0::CmdList imm = l0::CmdList::immediate(ctx);
    std::vector<std::unique_ptr<l0::Mem>> w, sc;
    std::unique_ptr<l0::Mem> x, out[2], land[2], sctr[2], fctr[2], state[2];
    std::vector<std::unique_ptr<l0::Module>> mods;
    std::vector<std::unique_ptr<l0::Kernel>> ks;
    std::unique_ptr<l0::CmdList> list[2];
    l0::Mem& dev(std::unique_ptr<l0::Mem>& m, size_t bytes, l0::MemKind kind = l0::MemKind::Device) {
      m = std::make_unique<l0::Mem>(ctx, kind, bytes, 4096);
      if (kind == l0::MemKind::Shared) std::memset(m->ptr(), 0, bytes);
      else imm.fill(m->ptr(), 0u, bytes);
      return *m;
    }
  };
  std::unique_ptr<Card> c[2] = {std::make_unique<Card>(d0), std::make_unique<Card>(d1)};
  for (uint32_t r = 0; r < 2; ++r) {
    Card& me = *c[r];
    for (uint32_t i = 0; i < kPairs; ++i) {
      const common::Int4Gptq g = common::Int4Gptq::random(K, N, 500 + 2 * i + r);
      me.w.push_back(std::make_unique<l0::Mem>(me.ctx, l0::MemKind::Device, g.qweight.size() * 4));
      me.sc.push_back(std::make_unique<l0::Mem>(me.ctx, l0::MemKind::Device, g.scales.size() * 2));
      me.imm.copy(me.w.back()->ptr(), g.qweight.data(), me.w.back()->size());
      me.imm.copy(me.sc.back()->ptr(), g.scales.data(), me.sc.back()->size());
    }
    const std::vector<uint16_t> x = random_bf16(16 * K, 600 + r);
    me.x = std::make_unique<l0::Mem>(me.ctx, l0::MemKind::Device, x.size() * 2);
    me.imm.copy(me.x->ptr(), x.data(), me.x->size());
  }
  const kernels::linear::SmallMTuning& t = *kernels::linear::small_m_tuning(K, N, kernels::cards::kTpOutS, 0);
  int rc = 0;
  for (uint32_t M : {8u, 16u}) {
    for (uint32_t r = 0; r < 2; ++r)
      for (uint32_t a = 0; a < 2; ++a) {   // a 0: ref, 1: this build
        Card& me = *c[r];
        me.dev(me.out[a], size_t(16) * N * 4);
        me.dev(me.land[a], lw.total_bytes());
        me.dev(me.sctr[a], lw.counter_bytes());
        me.dev(me.fctr[a], lw.counter_bytes());
        me.dev(me.state[a], tp::kStateWords * 4, l0::MemKind::Shared);
      }
    for (uint32_t r = 0; r < 2; ++r)
      for (uint32_t a = 0; a < 2; ++a) {
        Card& me = *c[r];
        const std::string dir = a ? kernels::kernel_dir() : ref;
        me.mods.push_back(std::make_unique<l0::Module>(me.ctx, dir + "/" + kernels::linear::tp_wide_out_variant(K, M, sh) + ".bin"));
        me.ks.push_back(std::make_unique<l0::Kernel>(*me.mods.back(), kernels::linear::gemm_sm_entry(t)));
        l0::Kernel& g = *me.ks.back();
        me.mods.push_back(std::make_unique<l0::Module>(me.ctx, dir + "/" + kernels::cards::tp_wide_sum_variant(r, M, sh) + ".bin"));
        me.ks.push_back(std::make_unique<l0::Kernel>(*me.mods.back(), "cards_step_sum"));
        l0::Kernel& s = *me.ks.back();
        g.group_size(kernels::linear::gemm_sm_wg_size(t));
        s.group_size(kernels::cards::kTpWg);
        s.arg_ptr(0, me.out[a]->ptr());
        s.arg_ptr(1, me.land[a]->ptr());
        s.arg_ptr(2, me.out[a]->ptr());
        s.arg_ptr(3, me.fctr[a]->ptr());
        s.arg_ptr(4, me.state[a]->ptr());
        s.arg<uint32_t>(5, kSpin);
        me.list[a] = std::make_unique<l0::CmdList>(l0::CmdList::regular(me.ctx));
        for (uint32_t i = 0; i < kPairs; ++i) {
          g.arg_ptr(0, me.w[i]->ptr());
          g.arg_ptr(1, me.sc[i]->ptr());
          g.arg_ptr(2, me.x->ptr());
          g.arg_ptr(3, me.out[a]->ptr());
          g.arg_ptr(4, c[1 - r]->land[a]->ptr());
          g.arg_ptr(5, me.sctr[a]->ptr());
          me.list[a]->launch(g, N / kernels::linear::gemm_sm_cols(t), kernels::linear::gemm_sm_grid_y(t));
          me.list[a]->launch(s, kernels::cards::tp_fold_g(sh), M);
        }
        me.list[a]->close();
      }
    const auto run = [&](uint32_t a) {
      const auto t0 = std::chrono::steady_clock::now();
      for (auto& me : c) me->q.execute(*me->list[a], &me->f);
      for (auto& me : c)
        if (!me->f.wait_for(uint64_t(60) * 1000000000ull)) {
          std::printf("FAIL: a card's list did not finish within 60 s\n");
          std::exit(1);
        }
      return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kPairs;
    };
    run(0);
    run(1);
    bool same = true, clear = true;
    for (auto& me : c) {
      std::vector<uint32_t> o[2];
      for (uint32_t a = 0; a < 2; ++a) {
        o[a].resize(size_t(M) * N);
        me->imm.copy(o[a].data(), me->out[a]->ptr(), o[a].size() * 4);
        const uint32_t* st = me->state[a]->as<uint32_t>();
        clear = clear && std::all_of(st, st + tp::kStateWords, [](uint32_t v) { return v == 0; });
      }
      same = same && o[0] == o[1];
    }
    report(sh.name + std::string(" M ") + std::to_string(M) + ": the sums bitwise " + ref + "'s on both cards", same);
    report(sh.name + std::string(" M ") + std::to_string(M) + ": no wait failed", clear);
    if (!same || !clear) rc = 1;
    for (int w = 0; w < 3; ++w) {
      run(0);
      run(1);
    }
    std::vector<double> ra, rb;
    for (int round = 0; round < 3; ++round) {
      std::vector<double> ta, tb;
      for (int i = 0; i < 20; ++i) {
        ta.push_back(run(0));
        tb.push_back(run(1));
      }
      std::sort(ta.begin(), ta.end());
      std::sort(tb.begin(), tb.end());
      ra.push_back(ta[10]);
      rb.push_back(tb[10]);
    }
    std::sort(ra.begin(), ra.end());
    std::sort(rb.begin(), rb.end());
    std::printf("  time %s M %u: ref %.2f us, this build %.2f us a send-folded out_proj + cards_step_sum (x%.3f)\n", sh.name, M,
                ra[1], rb[1], rb[1] / ra[1]);
    for (auto& me : c) {
      me->ks.clear();
      me->mods.clear();
    }
  }
  return rc || failures ? 1 : 0;
}

// cards_step_sum with the next gated residual's combine and norm in its launch (cards/step.cl HC_TAIL, _W32_HCT) against the two
// launches it replaces, cards_step_sum _W32 + residual_hyper_combine_norm _S1, at 5..8 and 16 rows where built: on each card the
// send-folded out_proj into the peer's landing, then each path on its own landing, counters, H and xn from the same
// partials, H, inject weights and norm (n_active M). H and xn bitwise between the paths on both cards, no wait failed.
int wide_tail(const std::string& set) {
  if (l0::Context::gpu_count() < 2) {
    std::printf("SKIP: two GPUs needed\n");
    return 77;
  }
  l0::Context d0(0u);
  l0::Context d1(d0, 1u);
  const kernels::ShapeSet& sh = set == "flash-next" ? kernels::kFlashNext : kernels::kQwen4Moe;
  const uint32_t K = sh.z_n() / 2, N = sh.hidden, HCN = sh.hc_n();
  const tp::Layout lw{N, 1, N / 32, 16};
  const auto bf16_f32 = [](const std::vector<uint16_t>& b) {
    std::vector<float> f(b.size());
    for (size_t i = 0; i < b.size(); ++i) f[i] = common::bf16_to_f32(b[i]);
    return f;
  };
  struct Card {
    explicit Card(l0::Context& c) : ctx(c) {}
    l0::Context& ctx;
    l0::Queue q{ctx};
    l0::Fence f{q};
    l0::CmdList imm = l0::CmdList::immediate(ctx);
    std::unique_ptr<l0::Mem> w, sc, x, inj, nw, out[2], land[2], sctr[2], fctr[2], state[2], H[2], xn[2], ctrl[2];
    std::vector<std::unique_ptr<l0::Module>> mods;
    std::vector<std::unique_ptr<l0::Kernel>> ks;
    std::unique_ptr<l0::CmdList> list[2];
    l0::Mem& dev(std::unique_ptr<l0::Mem>& m, size_t bytes, l0::MemKind kind = l0::MemKind::Device) {
      m = std::make_unique<l0::Mem>(ctx, kind, bytes, 4096);
      if (kind == l0::MemKind::Shared) std::memset(m->ptr(), 0, bytes);
      else imm.fill(m->ptr(), 0u, bytes);
      return *m;
    }
    void up(std::unique_ptr<l0::Mem>& m, const void* data, size_t bytes) {
      m = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, bytes);
      imm.copy(m->ptr(), data, bytes);
    }
    l0::Kernel& kernel(const std::string& variant, const char* entry, uint32_t wg) {
      mods.push_back(std::make_unique<l0::Module>(ctx, kernels::path(variant)));
      ks.push_back(std::make_unique<l0::Kernel>(*mods.back(), entry));
      ks.back()->group_size(wg);
      return *ks.back();
    }
  };
  std::unique_ptr<Card> c[2] = {std::make_unique<Card>(d0), std::make_unique<Card>(d1)};
  for (uint32_t r = 0; r < 2; ++r) {
    Card& me = *c[r];
    const common::Int4Gptq g = common::Int4Gptq::random(K, N, 700 + r);
    const std::vector<uint16_t> x = random_bf16(16 * K, 710 + r);
    const std::vector<float> inj = bf16_f32(random_bf16(16 * 4, 720 + r, 0.25f, 2.f)),
                             nw = bf16_f32(random_bf16(HCN, 730 + r, 0.5f, 1.5f));
    me.up(me.w, g.qweight.data(), g.qweight.size() * 4);
    me.up(me.sc, g.scales.data(), g.scales.size() * 2);
    me.up(me.x, x.data(), x.size() * 2);
    me.up(me.inj, inj.data(), inj.size() * 4);
    me.up(me.nw, nw.data(), nw.size() * 4);
  }
  const kernels::linear::SmallMTuning& t = *kernels::linear::small_m_tuning(K, N, kernels::cards::kTpOutS, 0);
  int rc = 0;
  for (uint32_t M : {5u, 6u, 7u, 8u, 16u}) {
    const std::string cv = kernels::residual::hc_combine_norm_variant(M, kernels::residual::HcSrc::Slices, 1, true, sh);
    bool built = std::ifstream(kernels::path(kernels::linear::tp_wide_out_variant(K, M, sh))).good() &&
                 std::ifstream(kernels::path(cv)).good();
    for (uint32_t r = 0; r < 2; ++r)
      built = built && std::ifstream(kernels::path(kernels::cards::tp_wide_sum_tail_variant(r, M, sh))).good() &&
              std::ifstream(kernels::path(kernels::cards::tp_wide_sum_variant(r, M, sh))).good();
    if (!built) {
      std::printf("%s M %u: the tail not built, skipped\n", sh.name, M);
      continue;
    }
    for (uint32_t r = 0; r < 2; ++r) {
      Card& me = *c[r];
      const std::vector<uint16_t> H0 = random_bf16(size_t(M) * HCN, 740 + 2 * M + r, -2.f, 2.f);
      for (uint32_t a = 0; a < 2; ++a) {   // a 0: cards_step_sum + the combine, 1: the tail
        me.dev(me.out[a], size_t(16) * N * 4);
        me.dev(me.land[a], lw.total_bytes());
        me.dev(me.sctr[a], lw.counter_bytes());
        me.dev(me.fctr[a], lw.counter_bytes());
        me.dev(me.state[a], tp::kStateWords * 4, l0::MemKind::Shared);
        me.dev(me.xn[a], size_t(M) * HCN * 2);
        me.dev(me.ctrl[a], sizeof(mqb::blocks::Control), l0::MemKind::Shared).as<mqb::blocks::Control>()->n_active = M;
        me.up(me.H[a], H0.data(), H0.size() * 2);
      }
    }
    for (uint32_t r = 0; r < 2; ++r)
      for (uint32_t a = 0; a < 2; ++a) {
        Card& me = *c[r];
        l0::Kernel& g = me.kernel(kernels::linear::tp_wide_out_variant(K, M, sh), kernels::linear::gemm_sm_entry(t),
                                  kernels::linear::gemm_sm_wg_size(t));
        g.arg_ptr(0, me.w->ptr());
        g.arg_ptr(1, me.sc->ptr());
        g.arg_ptr(2, me.x->ptr());
        g.arg_ptr(3, me.out[a]->ptr());
        g.arg_ptr(4, c[1 - r]->land[a]->ptr());
        g.arg_ptr(5, me.sctr[a]->ptr());
        me.list[a] = std::make_unique<l0::CmdList>(l0::CmdList::regular(me.ctx));
        me.list[a]->launch(g, N / kernels::linear::gemm_sm_cols(t), kernels::linear::gemm_sm_grid_y(t));
        l0::Kernel& s = a ? me.kernel(kernels::cards::tp_wide_sum_tail_variant(r, M, sh), "cards_step_sum", kernels::residual::kHcTailWg)
                          : me.kernel(kernels::cards::tp_wide_sum_variant(r, M, sh), "cards_step_sum", kernels::cards::kTpWg);
        uint32_t i = 0;
        s.arg_ptr(i++, me.out[a]->ptr());
        s.arg_ptr(i++, me.land[a]->ptr());
        if (!a) s.arg_ptr(i++, me.out[a]->ptr());
        s.arg_ptr(i++, me.fctr[a]->ptr());
        s.arg_ptr(i++, me.state[a]->ptr());
        s.arg<uint32_t>(i++, kSpin);
        if (a) {
          s.arg_ptr(i++, me.ctrl[a]->ptr());
          s.arg_ptr(i++, me.H[a]->ptr());
          s.arg_ptr(i++, me.inj->ptr());
          s.arg_ptr(i++, me.nw->ptr());
          s.arg_ptr(i++, me.xn[a]->ptr());
          me.list[a]->launch(s, 1, M);
        } else {
          me.list[a]->launch(s, kernels::cards::tp_fold_g(sh), M);
          l0::Kernel& k = me.kernel(cv, "residual_hyper_combine_norm", kernels::residual::kHcWg);
          k.arg_ptr(0, me.ctrl[a]->ptr());
          k.arg_ptr(1, me.H[a]->ptr());
          k.arg_ptr(2, me.out[a]->ptr());
          k.arg_ptr(3, me.inj->ptr());
          k.arg_ptr(4, me.nw->ptr());
          k.arg_ptr(5, me.xn[a]->ptr());
          me.list[a]->launch(k, sh.hc, M);
        }
        me.list[a]->close();
      }
    for (uint32_t a = 0; a < 2; ++a) {
      for (auto& me : c) me->q.execute(*me->list[a], &me->f);
      for (auto& me : c)
        if (!me->f.wait_for(uint64_t(60) * 1000000000ull)) {
          std::printf("FAIL: a card's list did not finish within 60 s\n");
          std::exit(1);
        }
    }
    for (uint32_t r = 0; r < 2; ++r) {
      Card& me = *c[r];
      bool clear = true;
      std::vector<uint16_t> h[2], x[2];
      for (uint32_t a = 0; a < 2; ++a) {
        h[a].resize(size_t(M) * HCN);
        x[a].resize(size_t(M) * HCN);
        me.imm.copy(h[a].data(), me.H[a]->ptr(), h[a].size() * 2);
        me.imm.copy(x[a].data(), me.xn[a]->ptr(), x[a].size() * 2);
        const uint32_t* st = me.state[a]->as<uint32_t>();
        clear = clear && std::all_of(st, st + tp::kStateWords, [](uint32_t v) { return v == 0; });
      }
      const std::string at = sh.name + std::string(" M ") + std::to_string(M) + " card " + std::to_string(r);
      report(at + ": " + kernels::cards::tp_wide_sum_tail_variant(r, M, sh) + " H bitwise cards_step_sum + " + cv, h[0] == h[1]);
      report(at + ": " + kernels::cards::tp_wide_sum_tail_variant(r, M, sh) + " xn bitwise cards_step_sum + " + cv, x[0] == x[1]);
      report(at + ": no wait failed", clear);
      if (h[0] != h[1] || x[0] != x[1] || !clear) rc = 1;
    }
    for (auto& me : c) {
      me->list[0].reset();
      me->list[1].reset();
      me->ks.clear();
      me->mods.clear();
    }
  }
  return rc || failures ? 1 : 0;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc > 2 && std::string(argv[1]) == "--wide") return wide(argv[2], argc > 3 ? argv[3] : "q4m");
  const int rc = wide_tail(argc > 1 ? argv[1] : "q4m");
  if (rc != 77) std::printf("qwen4exp_tp_wire_test: %s\n", rc ? "FAIL" : "PASS");
  return rc;
}
