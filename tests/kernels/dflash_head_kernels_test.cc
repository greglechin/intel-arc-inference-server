// full-vocabulary top-64 candidates, then exact int8-row reranking to the selector's top 16.
//   dflash_head_kernels_test                 the checks
//   dflash_head_kernels_test --bench <dir>   the drafters' df_candidate_select1 and df_rerank builds (Qwen4-35B-A3B's
//                                            K 2048, Qwen3.8-Flash-Next's 2560; the full vocabulary and a tp half)
//                                            timed against the same names' binaries in <dir> (another tree's
//                                            build/kernels): a list of 40 launches, A / B interleaved, the median of 7
//                                            rounds in us a launch; the rerank's candidates new random ids a launch;
//                                            the selector walk (df_select at 248320-row codebooks, K 7)
//   dflash_head_kernels_test --bench-attn <NH> <NKV> <A part> <A WG> <A PB> <A reduce> <B part> <B WG> <B PB> <B reduce>
//                                            the drafter's attention (part + reduce, 8 rows, K 7, the window full of a
//                                            2048-slot ring at position 4300) as 5 layers' pairs in one list, A / B
//                                            binaries by path, interleaved, the median of 7 rounds in us a layer
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "check.h"
#include "kernels/dflash_kernels.h"
#include "kernels/dflash_ref.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/fence.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/queue.h"
#include "runtime/control.h"
#include "runtime/dflash/dflash_control.h"

namespace kd = kernels::dflash;

struct Env {
  l0::Context ctx{0};
  l0::Queue q{ctx};
  l0::Fence fence{q};
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  template<class T> l0::Mem up(const std::vector<T>& v) {
    l0::Mem b(ctx, l0::MemKind::Device, v.size() * sizeof(T));
    imm.copy(b.ptr(), v.data(), b.size());
    return b;
  }
  template<class T> std::vector<T> read(const l0::Mem& b, size_t n) {
    std::vector<T> v(n);
    imm.copy(v.data(), b.ptr(), n * sizeof(T));
    return v;
  }
  void run(l0::Kernel& k, unsigned x, unsigned y = 1) {
    auto list = l0::CmdList::regular(ctx);
    list.launch(k, x, y);
    list.close();
    q.execute(list, &fence);
    fence.wait();
  }
};

// C: 64 (the int4 head's) or 80 (2-bit head's default)
void check_candidates(Env& e, unsigned C) {
  constexpr unsigned N = 248320, used = 248077, R = 7, chunks = (N + 4095) / 4096;
  std::mt19937 g(91);
  std::uniform_real_distribution<float> rand(-2, 2);
  std::vector<float> logits(size_t(R) * N);
  for (auto& v : logits) v = rand(g);
  for (unsigned r = 0; r < R; ++r) {
    for (unsigned i = 0; i < (r ? 8u : 80u); ++i) logits[size_t(r) * N + (4093 * i + 7) % used] = 10.0f;   // ties across lanes/chunks
    logits[size_t(r) * N + 5] = NAN;
    for (unsigned i = used; i < N; ++i) logits[size_t(r) * N + i] = INFINITY;
  }
  // a chunk with more ties at the 64th place than places (row 2, chunk 5: 300 x 3.0, row 2's best after
  // its 8 x 10.0) - the lowest ids among the ties win.
  for (unsigned i = 0; i < 300; ++i) logits[size_t(2) * N + 5 * 4096 + 13 * i] = 3.0f;
  auto in = e.up(logits);
  auto part = e.up(std::vector<float>(size_t(R) * chunks * C * 2));
  auto cand = e.up(std::vector<uint32_t>(size_t(R) * C));
  l0::Module mod(e.ctx, kernels::path(kd::candidate_topk_variant(C)));
  l0::Kernel k1(mod, "df_candidate_stage1"), k2(mod, "df_candidate_stage2");
  k1.group_size(256);
  k1.arg_ptr(0, in.ptr());
  k1.arg_ptr(1, part.ptr());
  k2.group_size(256);
  k2.arg_ptr(0, part.ptr());
  k2.arg_ptr(1, cand.ptr());
  l0::Kernel k1r(mod, "df_candidate_select1");   // stage 1 by radix select, the same cand
  k1r.group_size(256);
  k1r.arg_ptr(0, in.ptr());
  k1r.arg_ptr(1, part.ptr());
  for (unsigned repeat = 0; repeat < 4; ++repeat) {
    e.run(repeat < 2 ? k1 : k1r, chunks, R);
    e.run(k2, R);
    const auto got = e.read<uint32_t>(cand, size_t(R) * C);
    for (unsigned r = 0; r < R; ++r) {
      const auto want = dfref::topk(logits.data() + size_t(r) * N, used, C, 1, 0);
      for (unsigned c = 0; c < C; ++c) CHECK_EQ(got[r * C + c], want[c].i);
    }
    if (repeat < 2) continue;
    // select1's pairs: each chunk's C best (larger value, then the lower id; NaN never) in the lanes' order - lane
    // by lane, each lane's ids ascending - byte for byte (the threshold path and, on row 2's tied chunk, the radix)
    const auto parts = e.read<float>(part, size_t(R) * chunks * C * 2);
    for (unsigned r = 0; r < R; ++r)
      for (unsigned ch = 0; ch < chunks; ++ch) {
        std::vector<uint32_t> live;
        for (uint32_t i = ch * 4096; i < std::min(used, (ch + 1) * 4096); ++i)
          if (!std::isnan(logits[size_t(r) * N + i])) live.push_back(i);
        const float* row = logits.data() + size_t(r) * N;
        std::sort(live.begin(), live.end(), [&](uint32_t a, uint32_t b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
        live.resize(std::min<size_t>(C, live.size()));
        std::sort(live.begin(), live.end(), [](uint32_t a, uint32_t b) {
          return a % 256 < b % 256 || (a % 256 == b % 256 && a < b);
        });
        for (unsigned c = 0; c < live.size(); ++c) {
          const size_t at = (size_t(r) * chunks + ch) * C * 2 + c * 2;
          CHECK(std::memcmp(&parts[at], &row[live[c]], 4) == 0);
          CHECK_EQ(uint32_t(parts[at + 1]), live[c]);
        }
      }
  }
  // stage 2 with the values (a sampled verify's candidate rows): the same ids in the same order, each value bitwise its
  // logit, -inf past the live ones
  auto val = e.up(std::vector<float>(size_t(R) * C));
  l0::Kernel k2v(mod, "df_candidate_values");
  k2v.group_size(256);
  k2v.arg_ptr(0, part.ptr());
  k2v.arg_ptr(1, cand.ptr());
  k2v.arg_ptr(2, val.ptr());
  e.run(k1, chunks, R);
  e.run(k2v, R);
  {
    const auto got = e.read<uint32_t>(cand, size_t(R) * C);
    const auto vals = e.read<float>(val, size_t(R) * C);
    for (unsigned r = 0; r < R; ++r) {
      const auto want = dfref::topk(logits.data() + size_t(r) * N, used, C, 1, 0);
      for (unsigned c = 0; c < C; ++c) {
        CHECK_EQ(got[r * C + c], want[c].i);
        const float v = got[r * C + c] == 0x7FFFFFFFu ? -INFINITY : logits[size_t(r) * N + got[r * C + c]];
        CHECK(std::memcmp(&vals[r * C + c], &v, 4) == 0);
      }
    }
  }
  // stage 2 by radix select - the same ids as a set (in no order), ties at the C-th place included
  l0::Kernel k2s(mod, "df_candidate_select2");
  k2s.group_size(256);
  k2s.arg_ptr(0, part.ptr());
  k2s.arg_ptr(1, cand.ptr());
  for (unsigned repeat = 0; repeat < 2; ++repeat) {
    e.run(k1r, chunks, R);
    e.run(k2s, R);
    const auto got = e.read<uint32_t>(cand, size_t(R) * C);
    for (unsigned r = 0; r < R; ++r) {
      const auto want = dfref::topk(logits.data() + size_t(r) * N, used, C, 1, 0);
      std::vector<uint32_t> a(got.begin() + r * C, got.begin() + (r + 1) * C), b;
      for (unsigned c = 0; c < C; ++c) b.push_back(want[c].i);
      std::sort(a.begin(), a.end());
      std::sort(b.begin(), b.end());
      CHECK(a == b);
    }
  }
  std::printf("candidate top%u OK: real shape, padding mask, NaN, ties and deterministic replay; the select stage 1 "
              "the same ids and its pairs in the lanes' order byte for byte, the radix-select stage 2 the same set, the values stage the same ids with their logits\n", C);
}

// The rerank reads the real head's layout (N 248320 rows: k-major tiles at that width, loader::
// int8_tiled_index); rows 0..127 hold random weights, the rest zero. Against the host reference, and byte for byte
// against today's n-major order (the test's own df_rerank_*_NM build over the same rows tiled n-major).
void check_rerank(Env& e, unsigned C) {
  constexpr unsigned K = 5120, N = 248320, ROWS = 128, USED = 248077, R = 7;
  std::mt19937 g(92);
  std::vector<int8_t> w(size_t(N) * K, 0), wn(w.size(), 0);
  for (unsigned n = 0; n < ROWS; ++n)
    for (unsigned k = 0; k < K; ++k) {
      const int8_t v = int8_t(int(g() % 255) - 127);
      w[dfref::i8_index(K, N, k, n)] = v;
      wn[(size_t(n / 16) * (K / 16) + k / 16) * 256 + size_t(k % 16) * 16 + n % 16] = v;
    }
  std::vector<float> scale(N, 0.0f);
  for (unsigned n = 0; n < ROWS; ++n) scale[n] = 0.0007f + float(g() % 100) * 0.00001f;
  std::vector<uint16_t> x(size_t(R) * K);
  for (auto& v : x) v = dfref::rne(float(int(g() % 10001) - 5000) / 10000.0f);
  std::fill(x.begin(), x.begin() + K, uint16_t(0));   // all scores tie: lower real id wins
  std::vector<uint32_t> ids(size_t(R) * C);
  for (unsigned r = 0; r < R; ++r) {
    for (unsigned c = 0; c < C; ++c) ids[r * C + c] = (c * 37 + r * 11) % ROWS;
    ids[r * C] = 0x7FFFFFFFu;
    ids[r * C + 1] = USED;   // padded/masked vocabulary id, never gather it
  }
  auto bs = e.up(scale), bx = e.up(x), bi = e.up(ids);
  auto out = e.up(std::vector<uint32_t>(R * 16));
  auto unary = e.up(std::vector<float>(R * 16));
  // One rerank of build `v` over weights `w`: the candidates and their values.
  auto rerank = [&](const std::string& v, const std::vector<int8_t>& wt, float cap, std::vector<uint32_t>& got,
                    std::vector<float>& vals) {
    l0::Mem bw = e.up(wt);
    l0::Module mod(e.ctx, kernels::path(v));
    l0::Kernel k(mod, "df_rerank");
    k.group_size(kd::rerank_wg(C));
    k.arg_ptr(0, bw.ptr());
    k.arg_ptr(1, bs.ptr());
    k.arg_ptr(2, bx.ptr());
    k.arg_ptr(3, bi.ptr());
    k.arg(4, 1.5f);
    k.arg(5, cap);
    k.arg_ptr(6, out.ptr());
    k.arg_ptr(7, unary.ptr());
    e.run(k, R);
    got = e.read<uint32_t>(out, R * 16);
    vals = e.read<float>(unary, R * 16);
  };
  for (float cap : {0.0f, 30.0f}) {
    std::vector<uint32_t> got, got_nm;
    std::vector<float> vals, vals_nm;
    rerank(kd::rerank_variant(C), w, cap, got, vals);
    rerank(kd::rerank_variant(C) + "_NM", wn, cap, got_nm, vals_nm);
    CHECK(got == got_nm);
    CHECK(std::memcmp(vals.data(), vals_nm.data(), vals.size() * 4) == 0);   // bitwise today's n-major order
    for (unsigned r = 0; r < R; ++r) {
      const auto want = dfref::rerank_candidates(w.data(), scale.data(), K, N, USED, x.data() + size_t(r) * K,
                                                ids.data() + r * C, 1.5f, cap, C);
      for (unsigned c = 0; c < 16; ++c) {
        CHECK_EQ(got[r * 16 + c], want[c].i);
        CHECK(vals[r * 16 + c] == want[c].v ||
              std::fabs(vals[r * 16 + c] - want[c].v) <= 4e-7f * std::fabs(want[c].v));
      }
    }
  }
  std::printf("exact int8 rerank OK: all %u candidates, real K, masked ids, ties, scaling and softcap; bitwise "
              "today's n-major order\n", C);
}

// us a launch of `k` (grid x, y), a list of `L` launches, the median of `rounds` timed replays
template<class Bind>
double time_list(Env& e, l0::Kernel& k, unsigned x, unsigned y, unsigned L, Bind bind) {
  auto list = l0::CmdList::regular(e.ctx);
  for (unsigned i = 0; i < L; ++i) {
    bind(k, i);
    list.launch(k, x, y);
  }
  list.close();
  for (unsigned i = 0; i < 2; ++i) {
    e.q.execute(list, &e.fence);
    e.fence.wait();
  }
  const auto t0 = std::chrono::steady_clock::now();
  e.q.execute(list, &e.fence);
  e.fence.wait();
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / L;
}

void bench(Env& e, const std::string& adir) {
  constexpr unsigned R = 7, L = 40, ROUNDS = 7;
  const auto median = [](std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
  };
  std::mt19937 g(93);
  for (const auto& [N, used] : {std::pair{248320u, 248077u}, std::pair{124160u, 123917u}}) {
    const std::string v = "df_candidate_R7_N" + std::to_string(N) + "_U" + std::to_string(used) + "_K64";
    const std::string a = adir + "/" + v + ".bin";
    if (!std::filesystem::exists(kernels::path(v)) || !std::filesystem::exists(a)) continue;
    std::normal_distribution<float> nd(0, 3);
    std::vector<float> logits(size_t(R) * N);
    for (auto& x : logits) x = nd(g);
    auto in = e.up(logits);
    auto part = e.up(std::vector<float>(size_t(R) * ((N + 4095) / 4096) * 128));
    l0::Module ma(e.ctx, a), mb(e.ctx, kernels::path(v));
    l0::Kernel ka(ma, "df_candidate_select1"), kb(mb, "df_candidate_select1");
    std::vector<double> ta, tb;
    for (l0::Kernel* k : {&ka, &kb}) {
      k->group_size(256);
      k->arg_ptr(0, in.ptr());
      k->arg_ptr(1, part.ptr());
    }
    const auto nop = [](l0::Kernel&, unsigned) {};
    for (unsigned i = 0; i < ROUNDS; ++i) {
      ta.push_back(time_list(e, ka, (N + 4095) / 4096, R, L, nop));
      tb.push_back(time_list(e, kb, (N + 4095) / 4096, R, L, nop));
    }
    std::printf("bench %s select1: A %.2f us, B %.2f us a launch\n", v.c_str(), median(ta), median(tb));
  }
  for (const char* v : {"df_rerank_R7_K2048_U248077_C64_Q4", "df_rerank_R7_K2048_U123917_C64_Q4_B124160",
                        "df_rerank_R7_K2560_U248077_C64_Q4", "df_rerank_R7_K2560_U123917_C64_Q4_B124160"}) {
    const std::string a = adir + "/" + v + ".bin";
    if (!std::filesystem::exists(kernels::path(v)) || !std::filesystem::exists(a)) continue;
    const unsigned K = std::strstr(v, "K2048") ? 2048 : 2560, N = std::strstr(v, "_B") ? 124160 : 248320,
                   used = std::strstr(v, "_B") ? 123917 : 248077;
    auto w = e.up(std::vector<int8_t>(size_t(K) * N, 3));
    auto sc = e.up(std::vector<float>(N, 0.001f));
    std::vector<uint16_t> x(size_t(R) * K);
    for (auto& h : x) h = dfref::rne(float(int(g() % 2001) - 1000) / 1000.0f);
    auto bx = e.up(x);
    std::vector<l0::Mem> ids;
    for (unsigned i = 0; i < L; ++i) {
      std::vector<uint32_t> id(R * 64);
      for (auto& d : id) d = g() % used;
      ids.push_back(e.up(id));
    }
    auto out = e.up(std::vector<uint32_t>(R * 16));
    auto unary = e.up(std::vector<float>(R * 16));
    l0::Module ma(e.ctx, a), mb(e.ctx, kernels::path(v));
    l0::Kernel ka(ma, "df_rerank"), kb(mb, "df_rerank");
    ka.group_size(64 * 4);   // the four-slice form's work-group
    kb.group_size(kd::rerank_wg(64));
    for (l0::Kernel* k : {&ka, &kb}) {
      k->arg_ptr(0, w.ptr());
      k->arg_ptr(1, sc.ptr());
      k->arg_ptr(2, bx.ptr());
      k->arg(4, 1.0f);
      k->arg(5, 0.0f);
      k->arg_ptr(6, out.ptr());
      k->arg_ptr(7, unary.ptr());
    }
    const auto bind = [&](l0::Kernel& k, unsigned i) { k.arg_ptr(3, ids[i].ptr()); };
    std::vector<double> ta, tb;
    for (unsigned i = 0; i < ROUNDS; ++i) {
      ta.push_back(time_list(e, ka, R, 1, L, bind));
      tb.push_back(time_list(e, kb, R, 1, L, bind));
    }
    std::printf("bench %s: A %.2f us, B %.2f us a launch\n", v, median(ta), median(tb));
  }
  {
    const std::string v = kd::select_variant(true);
    const std::string a = adir + "/" + v + ".bin";
    if (!std::filesystem::exists(a)) return;
    constexpr unsigned V = 248320, RK = 256;
    std::vector<uint16_t> book(size_t(V) * RK);
    for (auto& h : book) h = dfref::rne(float(int(g() % 2001) - 1000) / 2000.0f);
    auto pred = e.up(book), succ = e.up(book);
    std::vector<uint32_t> cand(R * 16);
    for (auto& c : cand) c = g() % V;
    std::vector<float> unary(R * 16, 1.0f), hid(8 * RK, 0.5f);
    auto bc = e.up(cand), bu = e.up(unary), bh = e.up(hid);
    runtime::Control c{};
    c.pos = 3000;
    c.cur_token[0] = 1234;
    runtime::dflash::DFlashCtl dc{};
    dc.k = 7;
    l0::Mem ctrl(e.ctx, l0::MemKind::Shared, sizeof c), dctl(e.ctx, l0::MemKind::Shared, sizeof dc),
        out(e.ctx, l0::MemKind::Shared, sizeof(runtime::dflash::DFlashDraftOut));
    std::memcpy(dctl.ptr(), &dc, sizeof dc);
    l0::Module ma(e.ctx, a), mb(e.ctx, kernels::path(v));
    l0::Kernel ka(ma, "df_select"), kb(mb, "df_select");
    for (l0::Kernel* k : {&ka, &kb}) {
      k->group_size(kd::kWg);
      k->arg_ptr(0, ctrl.ptr());
      k->arg_ptr(1, dctl.ptr());
      k->arg_ptr(2, bc.ptr());
      k->arg_ptr(3, bu.ptr());
      k->arg_ptr(4, bh.ptr());
      k->arg_ptr(5, pred.ptr());
      k->arg_ptr(6, succ.ptr());
      k->arg_ptr(7, out.ptr());
    }
    const auto reset = [&](l0::Kernel&, unsigned) { std::memcpy(ctrl.ptr(), &c, sizeof c); };
    std::vector<double> ta, tb;
    for (unsigned i = 0; i < ROUNDS; ++i) {
      ta.push_back(time_list(e, ka, 1, 1, L, reset));
      tb.push_back(time_list(e, kb, 1, 1, L, reset));
    }
    std::printf("bench %s: A %.2f us, B %.2f us a launch\n", v.c_str(), median(ta), median(tb));
  }
}

void bench_attn(Env& e, char** a) {
  const unsigned NH = std::stoul(a[0]), NKV = std::stoul(a[1]), HD = 128, RING = 2048, M = 8;
  const unsigned TGT = RING / 32, LAYERS = 5, REPS = 8, ROUNDS = 7;   // part sized for blocks down to 32 keys
  std::mt19937 g(94);
  std::vector<uint16_t> ring(size_t(RING) * NKV * HD);
  for (auto& h : ring) h = dfref::rne(float(int(g() % 2001) - 1000) / 1000.0f);
  std::vector<l0::Mem> rk, rv;
  for (unsigned l = 0; l < LAYERS; ++l) {
    rk.push_back(e.up(ring));
    rv.push_back(e.up(ring));
  }
  std::vector<float> q(size_t(M) * NH * HD), kv(size_t(M) * NKV * HD);
  for (auto& x : q) x = float(int(g() % 2001) - 1000) / 1000.0f;
  for (auto& x : kv) x = float(int(g() % 2001) - 1000) / 1000.0f;
  auto bq = e.up(q), bk = e.up(kv), bv = e.up(kv);
  auto part = e.up(std::vector<float>(size_t(NH) * TGT * M * (HD + 2)));
  auto out = e.up(std::vector<uint16_t>(size_t(M) * NH * HD));
  runtime::Control c{};
  c.pos = 4300;
  runtime::dflash::DFlashCtl dc{};
  dc.k = 7;
  l0::Mem ctrl(e.ctx, l0::MemKind::Shared, sizeof c), dctl(e.ctx, l0::MemKind::Shared, sizeof dc);
  std::memcpy(ctrl.ptr(), &c, sizeof c);
  std::memcpy(dctl.ptr(), &dc, sizeof dc);
  const float scale = 0.0883883f;
  struct Arm {
    l0::Module mp, mr;
    l0::Kernel kp, kr;
    unsigned wg, tgt;
    l0::CmdList list;
    Arm(l0::Context& ctx, const char* p, const char* r, unsigned w, unsigned t)
        : mp(ctx, p), mr(ctx, r), kp(mp, "df_attn_part"), kr(mr, "df_attn_reduce"), wg(w), tgt(t),
          list(l0::CmdList::regular(ctx)) {}
  };
  const auto arm = [&](const char* pbin, const char* wg, const char* pb, const char* rbin) {
    auto* x = new Arm(e.ctx, pbin, rbin, unsigned(std::stoul(wg)), RING / unsigned(std::stoul(pb)));
    x->kp.group_size(x->wg);
    x->kr.group_size(HD);
    for (unsigned r = 0; r < REPS; ++r)
      for (unsigned l = 0; l < LAYERS; ++l) {
        x->kp.arg_ptr(0, ctrl.ptr());
        x->kp.arg_ptr(1, dctl.ptr());
        x->kp.arg_ptr(2, bq.ptr());
        x->kp.arg_ptr(3, rk[l].ptr());
        x->kp.arg_ptr(4, rv[l].ptr());
        x->kp.arg(5, scale);
        x->kp.arg_ptr(6, part.ptr());
        x->list.launch(x->kp, NKV, x->tgt);
        x->kr.arg_ptr(0, ctrl.ptr());
        x->kr.arg_ptr(1, dctl.ptr());
        x->kr.arg_ptr(2, part.ptr());
        x->kr.arg_ptr(3, bq.ptr());
        x->kr.arg_ptr(4, bk.ptr());
        x->kr.arg_ptr(5, bv.ptr());
        x->kr.arg(6, scale);
        x->kr.arg_ptr(7, out.ptr());
        x->list.launch(x->kr, NH, M);
      }
    x->list.close();
    return x;
  };
  Arm* A = arm(a[2], a[3], a[4], a[5]);
  Arm* B = arm(a[6], a[7], a[8], a[9]);
  const auto run = [&](Arm* x) {
    const auto t0 = std::chrono::steady_clock::now();
    e.q.execute(x->list, &e.fence);
    e.fence.wait();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / (REPS * LAYERS);
  };
  std::vector<uint16_t> oa, ob;
  run(A);
  oa = e.read<uint16_t>(out, size_t(M) * NH * HD);
  run(B);
  ob = e.read<uint16_t>(out, size_t(M) * NH * HD);
  double worst = 0;
  for (size_t i = 0; i < oa.size(); ++i) worst = std::max(worst, double(std::fabs(dfref::bf(oa[i]) - dfref::bf(ob[i]))));
  std::vector<double> ta, tb;
  for (unsigned i = 0; i < ROUNDS; ++i) {
    ta.push_back(run(A));
    tb.push_back(run(B));
  }
  std::sort(ta.begin(), ta.end());
  std::sort(tb.begin(), tb.end());
  std::printf("bench-attn: A %.2f us, B %.2f us a layer (part + reduce); outputs %s, largest difference %.3g\n",
              ta[ROUNDS / 2], tb[ROUNDS / 2], oa == ob ? "bitwise" : "differ", worst);
  delete A;
  delete B;
}

// --bench-head <A variant> <B variant> <N>: two gemm_sm 2-bit candidate pass builds (K 2048, 7 rows, grid split-K)
void bench_head(Env& e, char** a) {
  const unsigned K = 2048, N = std::stoul(a[2]), R = 7, L = 10, ROUNDS = 7;
  std::vector<uint32_t> w(size_t(N / 16) * (K / 64) * 72);
  std::mt19937 g(95);
  for (size_t i = 0; i < w.size(); ++i) w[i] = i % 72 < 64 ? g() : 0x1C001C00u;   // codes, then f16 scales 0.0039
  auto bw = e.up(w);
  std::vector<uint16_t> x(size_t(8) * K);
  for (auto& h : x) h = dfref::rne(float(int(g() % 2001) - 1000) / 1000.0f);
  auto bx = e.up(x);
  auto out = e.up(std::vector<float>(size_t(R) * N));
  l0::Module ma(e.ctx, kernels::path(a[0])), mb(e.ctx, kernels::path(a[1]));
  l0::Kernel ka(ma, "gemm_sm"), kb(mb, "gemm_sm");
  for (l0::Kernel* k : {&ka, &kb}) {
    k->group_size(64);
    k->arg_ptr(0, bw.ptr());
    k->arg_ptr(1, bw.ptr());
    k->arg_ptr(2, bx.ptr());
    k->arg_ptr(3, out.ptr());
  }
  const auto nop = [](l0::Kernel&, unsigned) {};
  std::vector<double> ta, tb;
  for (unsigned i = 0; i < ROUNDS; ++i) {
    ta.push_back(time_list(e, ka, N / 64, 1, L, nop));
    tb.push_back(time_list(e, kb, N / 64, 1, L, nop));
  }
  std::sort(ta.begin(), ta.end());
  std::sort(tb.begin(), tb.end());
  std::printf("bench-head N %u: %s %.2f us, %s %.2f us a launch\n", N, a[0], ta[ROUNDS / 2], a[1], tb[ROUNDS / 2]);
}

int main(int argc, char** argv) {
  Env e;
  if (argc == 5 && std::string(argv[1]) == "--bench-head") {
    bench_head(e, argv + 2);
    return 0;
  }
  if (argc == 12 && std::string(argv[1]) == "--bench-attn") {
    bench_attn(e, argv + 2);
    return 0;
  }
  if (argc == 3 && std::string(argv[1]) == "--bench") {
    bench(e, argv[2]);
    return 0;
  }
  for (unsigned C : {64u, 80u}) {
    check_candidates(e, C);
    check_rerank(e, C);
  }
  std::puts("dflash_head_kernels_test: PASS");
}
