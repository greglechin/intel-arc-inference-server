#pragma once
// The DFlash rounds of a prompt list, shared by the probes that log a drafter's acceptance for its calibration seed
// (tools/oracle/gen_dflash2_seed.py): qwen4_dflash_rounds (Qwen4-35B-A3B, Qwen3.8-Flash-Next) and probe_dflash_iter
// (Qwen3.8-27B). An engine `E` here has the tap drafter's round calls: reset, prefill, draft_tap(k, T, seed), verify(k),
// verify_ids, commit(j, next, defer), set_draft_input, pos, max_draft and max_verify_k (settle_experts where it has one).
//
// run_list: the third argument of the probe's `list` mode names a list of prompts ("<category> <ids file> <max ids>" a
// line, the files beside the list): after `warm` warm-up rounds on the first, each prompt is generated greedily to its
// end (an EOS id, 248046 / 248044, or its max ids) at the deepest K, then once with b70-serve's stop over each seed of
// `seeds` - each stop arm with its own calibration and round costs kept across the list, as one server's are (the
// costs seeded from the first prompt's price, then timed as the rounds run). Per prompt and arm: ids, rounds, ms, ids a
// round, ids / s, the verified counts, the ids; per deepest-K round its drafts' selector probabilities and how many the
// target kept (`rec` lines, the seed's input).
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <functional>
#include <list>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "runtime/dflash/dflash_control.h"
#include "server/adaptive_k.h"
#include "server/spec_accept.h"
#include "server/step_k.h"

namespace probe_dflash {

using Clock = std::chrono::steady_clock;
using Ids = std::vector<uint32_t>;

inline double since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

inline double median(std::vector<double> x) {
  std::sort(x.begin(), x.end());
  return x.empty() ? 0.0 : x[x.size() / 2];
}

// draft j's selector probability at T 1 (b70-serve's stop reads it so, greedy or not)
inline float selector_p(const runtime::dflash::DFlashDraftOut& o, uint32_t j) {
  return float(server::dflash_q(o.cand[j], o.scores[j], runtime::dflash::DFlashDraftOut::kTopK, 1.0f).prob(o.ids[j]));
}

// a deepest-K round: its drafts' selector probabilities and how many the target kept
struct Round {
  std::array<float, server::DraftCalib::kPositions> p;
  uint32_t kept;
};

// each row count's verify (and its one-id commit) at the prompt's depth, 8 timed of 9, the median, and the draft pass
// at the deepest K - the load-time measure b70-serve ran at this prompt; `settle`:
// after the experts lent after the prompt are in place, as that measure ran (else the first widths timed during
// that copy)
template <class E>
std::pair<std::array<double, server::LiveCost::kRows>, double> price(E& e, const Ids& prompt, bool settle = true) {
  e.reset();
  e.prefill(prompt);
  if constexpr (requires { e.settle_experts(); })
    if (settle) e.settle_experts();
  const uint32_t K = std::min(e.max_draft(), e.max_verify_k());
  std::array<double, server::LiveCost::kRows> ms{};
  for (uint32_t rows = 1; rows <= K + 1; ++rows) {
    std::vector<double> t;
    for (uint32_t i = 0; i + 1 < rows; ++i) e.set_draft_input(i, prompt[i]);
    for (uint32_t i = 0; i <= 8; ++i) {
      const auto t0 = Clock::now();
      e.verify(rows - 1);
      e.commit(0, prompt[i]);
      if (i) t.push_back(since(t0));
    }
    ms[rows - 1] = median(t);
  }
  std::vector<double> t;
  for (uint32_t i = 0; i <= 8; ++i) {
    const auto t0 = Clock::now();
    (void)e.draft_tap(K, 0.0f, 0);
    if (i) t.push_back(since(t0));
    e.verify(K);
    e.commit(0, prompt[i]);
  }
  return {ms, median(t)};
}

// a stop arm of run_list: its name in the output and the calibration seed it starts from
struct SeedArm {
  const char* name;
  const server::DraftCalib::SeedTable* seed;
};

// a prompt generated to its end (`list`): at the deepest K, or with `live` the stop's count over `calib`
struct Gen {
  Ids ids;
  uint32_t rounds = 0;
  double ms = 0;
  std::vector<uint32_t> at_k = std::vector<uint32_t>(server::DraftCalib::kPositions + 1, 0);
  std::vector<Round> rec;
};

template <class E>
Gen to_end(E& e, const Ids& prompt, uint32_t max_ids, server::LiveCost* live, server::DraftCalib* calib) {
  e.reset();
  e.prefill(prompt);
  Gen g;
  bool end = false;
  while (!end && g.ids.size() < max_ids) {
    uint32_t k = std::min(e.max_draft(), e.max_verify_k());
    const uint32_t n = e.pos();
    const auto t0 = Clock::now();
    const runtime::dflash::DFlashDraftOut& o = e.draft_tap(k, 0.0f, 0);
    const double t_draft = since(t0);
    std::array<float, server::DraftCalib::kPositions> p{};
    for (uint32_t j = 0; j < k; ++j) p[j] = selector_p(o, j);
    if (live) {
      live->draft(n, k, t_draft);
      k = server::dflash_stop(*calib, live->at(n), p.data(), k);
    }
    const auto t1 = Clock::now();
    e.verify(k);
    const uint32_t* v = e.verify_ids();
    if (live) live->verify(n, k + 1, since(t1));
    uint32_t j = 0;
    while (j < k && o.ids[j] == v[j]) ++j;
    for (uint32_t i = 0; live && i < k && i <= j; ++i) calib->observe(i, p[i], i < j);
    if (!live) g.rec.push_back({p, j});
    e.commit(j, v[j], true);
    g.ms += since(t0);
    ++g.rounds;
    ++g.at_k[k];
    for (uint32_t i = 0; i <= j && !end; ++i) {
      g.ids.push_back(v[i]);
      end = v[i] == 248046 || v[i] == 248044;
    }
  }
  return g;
}

template <class E>
void run_list(E& e, const std::string& list, const std::function<Ids(const std::string&)>& read, uint32_t warm,
              const std::vector<SeedArm>& seeds, const server::MtpCost& prior) {
  struct Prompt {
    std::string cat, file;
    uint32_t max_ids;
  };
  std::vector<Prompt> ps;
  std::ifstream in(list);
  const std::string dir = list.substr(0, list.find_last_of('/') + 1);
  for (Prompt p; in >> p.cat >> p.file >> p.max_ids;) ps.push_back(p);
  if (ps.empty()) throw std::runtime_error("no prompts in " + list);
  const Ids first = read(dir + ps[0].file);
  const auto [ms, draft_ms] = price(e, first);
  std::printf("price: verify by rows at pos %zu (ms):", first.size());
  for (double m : ms) std::printf(" %.3f", m);
  std::printf("; the draft pass %.3f ms\n", draft_ms);
  (void)to_end(e, first, warm * (server::DraftCalib::kPositions + 1), nullptr, nullptr);   // the warm-up
  struct Arm {
    Arm(const SeedArm& s, const server::MtpCost& prior)
        : name(s.name), live({{server::LiveCost::kFirstDepth, prior.padded()}}), calib(*s.seed, 100.0) {}
    const char* name;
    server::LiveCost live;   // not movable: the arms live in a list
    server::DraftCalib calib;
  };
  std::list<Arm> arms;
  for (const SeedArm& s : seeds) arms.emplace_back(s, prior).live.seed(server::LiveCost::kFirstDepth, ms, draft_ms);
  for (const Prompt& p : ps) {
    const Ids prompt = read(dir + p.file);
    const auto report = [&](const char* arm, const Gen& g) {
      std::printf("prompt %s %s %s: %zu ids, %u rounds, %.3f ms, %.3f ids a round, %.2f ids/s, verified:",
                  p.cat.c_str(), p.file.c_str(), arm, g.ids.size(), g.rounds, g.ms, double(g.ids.size()) / g.rounds,
                  g.ids.size() * 1000.0 / g.ms);
      for (uint32_t c : g.at_k) std::printf(" %u", c);
      std::printf("\nids %s %s %s:", p.cat.c_str(), p.file.c_str(), arm);
      for (uint32_t id : g.ids) std::printf(" %u", id);
      std::printf("\n");
    };
    const Gen deep = to_end(e, prompt, p.max_ids, nullptr, nullptr);
    report("deep", deep);
    for (const Round& r : deep.rec) {
      std::printf("rec %s %s %u", p.cat.c_str(), p.file.c_str(), r.kept);
      for (float x : r.p) std::printf(" %.6f", x);
      std::printf("\n");
    }
    for (Arm& a : arms) report(a.name, to_end(e, prompt, p.max_ids, &a.live, &a.calib));
    std::fflush(stdout);
  }
}

}  // namespace probe_dflash
