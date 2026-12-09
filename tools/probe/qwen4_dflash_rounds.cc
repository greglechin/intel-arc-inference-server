// Qwen4-35B-A3B's DFlash 2 rounds on one card, pp or tp, timed by part, and the verify list's launches on the device:
// the model and the drafter planned and loaded as b70-serve does (cli::qwen4exp::settle with the drafter, the int8
// head, the n-gram table on the drive), the prompt prefilled, then
//   - 64 plain greedy ids (generate): the plain step's t/s;
//   - 16 warm-up rounds and `rounds` greedy rounds at the deepest K (draft, verify, the accepted prefix, commit - the
//     adapter's order): each part's median ms, the ids a round and ids / s over the rounds, and an FNV-1a hash of
//     the committed ids (two builds' rounds the same text);
//   - the 8-row verify list's launches timed on the device (8 replays), summed by kernel entry and device, then the
//     linears' and crossings' (gemm_sm, gemv, tp_send, tp_sum) by binary;
//   - tp: the split draft's lists built again with a timestamp a launch (a projection of 3 committed rows and the
//     layers' list on card 0, the head's on card 1), 16 replays through the drafter: each list's wall and launches.
// With `stop` the rounds at the deepest K also count each draft's selector probability (softmax of its 16 scores at
// T 1) against its acceptance, by position and DraftCalib bin, and then the same rounds run again from the prompt
// with b70-serve's stop (server::dflash_stop over the verify's price at each row count, timed here as b70-serve's
// load does, and the model's drafter's calibration seed, as PipelineEngineAdapterT): the verified count's histogram,
// ids a round, ids / s and the ids hash (the target's greedy ids: the same as the deepest K's where a verify row is
// bitwise whatever the list's rows). The plain step and the profiles are not run then, but under tp the 4-row list
// and the 5-row one (the 8-row lists' form) are profiled as the 8-row one is.
// With `rows` (one card) two requests (the prompt, and its first half) step together as b70-serve's several requests
// do: one batched draft of both blocks, one verify over their rows (the 16-row list, 8 rows a request at K 7), each
// request's accepted prefix and deferred commit - 16 warm-up steps and `rounds` timed: each part's median ms, ids a
// step and ids / s of both, the ids hash; then that list's launches profiled by kernel.
// `prompt.ids` may name several files, comma-separated: each runs in turn on the one load (the drafter's acceptance on
// several texts without a load each).
// With `list` the third argument names a list of prompts ("<category> <ids file> <max ids>" a line, the files beside
// the list): after `rounds` warm-up rounds on the first, each prompt is generated greedily to its end (an EOS id,
// generation_config.json's 248046 / 248044, or its max ids) three times - at the deepest K, then with b70-serve's stop
// over Qwen3.8-Flash-Next's calibration seed, then over Qwen4-35B-A3B's - each stop arm with its own calibration and
// round costs kept across the list, as one server's are (the costs seeded from the first prompt's price, then timed
// as the rounds run). Per prompt and arm: ids, rounds, ms, ids a round, ids / s, the verified counts, the ids; per
// deepest-K round its drafts' selector probabilities and how many the target kept (the seed's input,
// tools/oracle/gen_dflash2_seed.py --model qwen4).
// `--kv-cache int8` (anywhere on the line) runs over the int8 cache as b70-serve's flag does; `--max-len N` the
// session's length (default 16384; a 32k prompt needs more).
//   qwen4_dflash_rounds <checkpoint> <drafter> <prompt.ids>[,...]|<prompts.list> one|pp|tp <rounds>
//                       [weights-cache-dir|-] [stop|rows|list] [--kv-cache bf16|int8] [--max-len N]
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#include "cli/qwen4exp_decode.h"
#include "cli/qwen4exp_dflash.h"
#include "cli/stdout_to_stderr.h"
#include "l0/queue.h"
#include "loader/flash_next_dflash.h"
#include "server/adaptive_k.h"
#include "server/flash_next_dflash2_calib_seed.h"
#include "server/qwen4_dflash2_calib_seed.h"
#include "server/spec_accept.h"
#include "server/step_k.h"

namespace {

namespace cq = cli::qwen4exp;
namespace rq = runtime::qwen4exp;
using Clock = std::chrono::steady_clock;
using Ids = std::vector<uint32_t>;

double since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

double median(std::vector<double> x) {
  std::sort(x.begin(), x.end());
  return x.empty() ? 0.0 : x[x.size() / 2];
}

// draft j's selector probability at T 1 (b70-serve's stop reads it so, greedy or not)
float selector_p(const runtime::dflash::DFlashDraftOut& o, uint32_t j) {
  return float(server::dflash_q(o.cand[j], o.scores[j], runtime::dflash::DFlashDraftOut::kTopK, 1.0f).prob(o.ids[j]));
}

// a deepest-K round: its drafts' selector probabilities and how many the target kept
struct Round {
  std::array<float, server::DraftCalib::kPositions> p;
  uint32_t kept;
};

// `rounds` greedy rounds from the prompt after 16 warm-up rounds: at the deepest K, or with `live` the count
// server::dflash_stop chooses (calibrated by `calib`, which observes the verified drafts up to the first rejection, and
// each round's draft and verify timed into `live`, as PipelineEngineAdapterT::step_dflash). At the deepest K with
// `seen` each draft's tested / accepted count by position and bin (a draft is tested when the ones before it were
// accepted), and each round into `rec`.
template <class E>
void rounds_from(E& e, const Ids& prompt, uint32_t rounds, server::LiveCost* live, server::DraftCalib* calib,
                 std::array<std::array<std::pair<uint32_t, uint32_t>, server::DraftCalib::kBins>,
                            server::DraftCalib::kPositions>* seen,
                 std::vector<Round>* rec = nullptr) {
  e.reset();
  e.prefill(prompt);
  std::vector<double> draft, verify, commit;
  double all = 0;
  uint32_t ids = 0;
  uint64_t hash = 1469598103934665603ull;
  std::vector<uint32_t> hist(e.max_draft() + 1, 0), at_k(e.max_draft() + 1, 0);
  Ids out;
  for (uint32_t r = 0; r < 16 + rounds; ++r) {
    uint32_t k = std::min(e.max_draft(), e.max_verify_k());
    const uint32_t n = e.pos();
    const auto t0 = Clock::now();
    const runtime::dflash::DFlashDraftOut& o = e.draft_tap(k, 0.0f, 0);
    const double t_draft = since(t0);
    float p[server::DraftCalib::kPositions] = {};
    for (uint32_t j = 0; (live || seen) && j < k; ++j) p[j] = selector_p(o, j);
    if (live) {
      live->draft(n, k, t_draft);
      k = server::dflash_stop(*calib, live->at(n), p, k);
    }
    const auto t1 = Clock::now();
    e.verify(k);
    const uint32_t* v = e.verify_ids();
    const double t_verify = since(t1);
    if (live) live->verify(n, k + 1, t_verify);
    uint32_t j = 0;
    while (j < k && o.ids[j] == v[j]) ++j;
    for (uint32_t i = 0; live && i < k && i <= j; ++i) calib->observe(i, p[i], i < j);
    for (uint32_t i = 0; seen && r >= 16 && i < k && i <= j; ++i) {
      auto& c = (*seen)[i][server::DraftCalib::bin(p[i])];
      ++c.first;
      c.second += i < j;
    }
    if (rec && r >= 16) rec->push_back({std::to_array(p), j});
    for (uint32_t i = 0; i <= j; ++i) hash = (hash ^ v[i]) * 1099511628211ull;
    out.insert(out.end(), v, v + j + 1);
    const auto t2 = Clock::now();
    e.commit(j, v[j], true);
    const double t_commit = since(t2);
    if (r < 16) continue;
    draft.push_back(t_draft);
    verify.push_back(t_verify);
    commit.push_back(t_commit);
    all += since(t0);
    ids += j + 1;
    ++hist[j];
    ++at_k[k];
  }
  std::printf("rounds%s: %u at K %u, pos %u at the end; draft %.3f ms, verify %.3f ms, commit %.3f ms (medians); "
              "%.2f ids a round, %.2f ids/s over the rounds\n", live ? " (the stop)" : "", rounds, e.max_draft(),
              e.pos(), median(draft), median(verify), median(commit), double(ids) / rounds, ids * 1000.0 / all);
  std::printf("ids hash %016llx (every round's committed ids)\n", static_cast<unsigned long long>(hash));
  std::printf("accepted drafts a round:");
  for (uint32_t j = 0; j < hist.size(); ++j) std::printf(" %u:%u", j, hist[j]);
  std::printf("\n");
  if (live) {
    std::printf("drafts verified a round:");
    for (uint32_t j = 0; j < at_k.size(); ++j) std::printf(" %u:%u", j, at_k[j]);
    std::printf("\n");
  }
  std::printf("ids (the warm-up's too):");
  for (uint32_t id : out) std::printf(" %u", id);
  std::printf("\n");
}

// each row count's verify (and its one-id commit) at the prompt's depth, 8 timed of 9, the median, and the draft pass
// at the deepest K - b70-serve's load-time measure (PipelineEngineAdapterT::measure_costs) at this prompt; `settle`:
// after the experts lent after the prompt are in place, as that measure now runs (else the first widths timed during
// that copy)
template <class E>
std::pair<std::array<double, server::LiveCost::kRows>, double> price(E& e, const Ids& prompt, bool settle = true) {
  e.reset();
  e.prefill(prompt);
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

// server::dflash_stop replayed over the deepest K's rounds `rec` (one text whatever count a round verifies; under tp a
// narrow list's argmax can part from the 8-row list's at a near tie): each round's count from the stop on the verify
// price `ms` (by rows) and the draft pass, its ids min(kept, count) + 1 at the price of count + 1 rows and the pass, the
// calibration observing as in the rounds. `chosen_by`: the table the stop prices by, when not `ms`. Returns ids / s.
double replay(const std::vector<Round>& rec, const server::DraftCalib::SeedTable& seed,
              const std::array<double, server::LiveCost::kRows>& ms, double draft_ms,
              std::vector<uint32_t>* hist, const std::array<double, server::LiveCost::kRows>* chosen_by = nullptr) {
  const std::array<double, server::LiveCost::kRows>& price = chosen_by ? *chosen_by : ms;
  server::LiveCost live({{server::LiveCost::kFirstDepth, server::MtpCost::flash_next_dflash().padded()}});
  live.seed(server::LiveCost::kFirstDepth, price, draft_ms);
  const server::MtpCost c = live.at(server::LiveCost::kFirstDepth);
  server::DraftCalib calib{seed, 100.0};
  const uint32_t K = server::DraftCalib::kPositions;
  double ids = 0, t = 0;
  for (const Round& r : rec) {
    const uint32_t k = server::dflash_stop(calib, c, r.p.data(), K);
    const uint32_t j = std::min(r.kept, k);
    for (uint32_t i = 0; i < k && i <= j; ++i) calib.observe(i, r.p[i], i < j);
    ids += j + 1;
    t += ms[k] + draft_ms;
    ++(*hist)[k];
  }
  return ids * 1000.0 / t;
}

// a profiled list's launches (profile_wide: "d<dev> <where> <entry> <variant>" -> us) summed by kernel entry and device,
// then the linears' and crossings' (gemm_sm, gemv, tp_send, tp_sum) by binary
void by_kernel(const std::vector<std::pair<std::string, double>>& prof, uint32_t M) {
  std::map<std::string, std::pair<double, int>> by;   // "d<dev> <entry>" -> us, launches
  std::map<std::string, std::pair<double, int>> bin;  // "d<dev> <variant>" of the linears and crossings
  double total = 0;
  for (const auto& [label, us] : prof) {
    if (label == "host wall ms") {
      std::printf("%u-row list: %.3f ms wall (profiled)\n", M, us / 1000);
      continue;
    }
    std::istringstream in(label);
    std::string dev, where, entry, variant;
    in >> dev >> where >> entry >> variant;
    auto& b = by[dev + " " + entry];
    b.first += us;
    ++b.second;
    total += us;
    if (entry == "gemm_sm" || entry == "gemv" || entry == "tp_send" || entry == "tp_sum") {
      auto& v = bin[dev + " " + variant];
      v.first += us;
      ++v.second;
    }
  }
  std::vector<std::pair<double, std::string>> rows;
  for (const auto& [k, v] : by) rows.emplace_back(v.first, k + " x" + std::to_string(v.second));
  std::sort(rows.rbegin(), rows.rend());
  std::printf("%u-row list on the devices: %.3f ms of launches (sum), by kernel:\n", M, total / 1000);
  for (const auto& [us, name] : rows) std::printf("  %8.3f ms  %s\n", us / 1000, name.c_str());
  std::printf("the linears and crossings by binary:\n");
  for (const auto& [k, v] : bin)
    std::printf("  %8.3f ms  %s x%d (%.1f us a launch)\n", v.first / 1000, k.c_str(), v.second, v.first / v.second);
  std::fflush(stdout);
}

template <class E>
void run(E& e, const Ids& prompt, uint32_t rounds, bool stop, const server::DraftCalib::SeedTable& seed) {
  if (stop) {
    // timed from right after the prompt (b70-serve's measure before it waited for the lent experts), then settled
    const auto [early, early_draft] = price(e, prompt, false);
    const auto [ms, draft_ms] = price(e, prompt);
    for (const bool settled : {false, true}) {
      const auto& t = settled ? ms : early;
      std::printf("verify by rows at pos %zu, %s (ms, the median of 8):", prompt.size(),
                  settled ? "the lent experts in place" : "from right after the prompt");
      for (uint32_t m = 1; m <= server::LiveCost::kRows; ++m) std::printf(" %u: %.3f", m, t[m - 1]);
      std::printf("; the draft pass %.3f ms\n", settled ? draft_ms : early_draft);
    }
    // tp: the last narrow list (every row the plain step's arithmetic) and the first of the 8-row lists' form
    if constexpr (std::is_same_v<E, rq::Qwen4ExpTpEngine>)
      for (uint32_t M : {rq::kVerifyRows, rq::kVerifyRows + 1}) by_kernel(e.profile_wide(8, M), M);
    std::array<std::array<std::pair<uint32_t, uint32_t>, server::DraftCalib::kBins>, server::DraftCalib::kPositions>
        seen{};
    std::vector<Round> rec;
    rounds_from(e, prompt, rounds, nullptr, nullptr, &seen, &rec);
    // each round at the settled price; the stop choosing by the price from right after the prompt or the settled one
    for (const bool settled : {false, true}) {
      std::vector<uint32_t> hist(server::DraftCalib::kPositions + 1, 0);
      const double r = replay(rec, seed, ms, draft_ms, &hist, settled ? nullptr : &early);
      std::printf("the stop replayed over these rounds, priced %s: %.2f ids/s, drafts verified a round:",
                  settled ? "with the lent experts in place" : "from right after the prompt", r);
      for (uint32_t j = 0; j < hist.size(); ++j) std::printf(" %u:%u", j, hist[j]);
      std::printf("\n");
    }
    std::printf("tested / accepted by position (rows) and selector probability bin (columns, DraftCalib's):\n");
    for (uint32_t i = 0; i < server::DraftCalib::kPositions; ++i) {
      std::printf("  %u:", i);
      for (const auto& [n, ok] : seen[i]) std::printf(" %u/%u", n, ok);
      std::printf("\n");
    }
    server::LiveCost live({{server::LiveCost::kFirstDepth, server::MtpCost::flash_next_dflash().padded()}});
    live.seed(server::LiveCost::kFirstDepth, ms, draft_ms);
    server::DraftCalib calib{seed, 100.0};
    rounds_from(e, prompt, rounds, &live, &calib, nullptr);
    return;
  }
  e.reset();
  e.prefill(prompt);
  e.generate(64);
  std::printf("plain: 64 ids, %.2f t/s, %.3f ms a step\n", e.last_tok_per_s(), 1000.0 / e.last_tok_per_s());
  rounds_from(e, prompt, rounds, nullptr, nullptr, nullptr);
  by_kernel(e.profile_wide(8, rq::kDfRows), rq::kDfRows);
  std::fflush(stdout);
}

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
void run_list(E& e, const std::string& list, uint32_t vocab, const std::string& name, uint32_t warm) {
  struct Prompt {
    std::string cat, file;
    uint32_t max_ids;
  };
  std::vector<Prompt> ps;
  std::ifstream in(list);
  const std::string dir = list.substr(0, list.find_last_of('/') + 1);
  for (Prompt p; in >> p.cat >> p.file >> p.max_ids;) ps.push_back(p);
  if (ps.empty()) throw std::runtime_error("no prompts in " + list);
  const Ids first = cq::read_ids(dir + ps[0].file, vocab, name);
  const auto [ms, draft_ms] = price(e, first);
  std::printf("price: verify by rows at pos %zu (ms):", first.size());
  for (double m : ms) std::printf(" %.3f", m);
  std::printf("; the draft pass %.3f ms\n", draft_ms);
  (void)to_end(e, first, warm * (server::DraftCalib::kPositions + 1), nullptr, nullptr);   // the warm-up
  struct Arm {
    const char* name;
    server::LiveCost live;
    server::DraftCalib calib;
  };
  const auto prior = [] {
    return server::LiveCost({{server::LiveCost::kFirstDepth, server::MtpCost::flash_next_dflash().padded()}});
  };
  Arm arms[2] = {{"fn", prior(), server::DraftCalib{server::kFlashNextDflash2CalibSeed, 100.0}},
                 {"q4", prior(), server::DraftCalib{server::kQwen4Dflash2CalibSeed, 100.0}}};
  for (Arm& a : arms) a.live.seed(server::LiveCost::kFirstDepth, ms, draft_ms);
  for (const Prompt& p : ps) {
    const Ids prompt = cq::read_ids(dir + p.file, vocab, name);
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

// `rows`: two requests' steps on the rows' lists (the header)
void run_rows(rq::Qwen4ExpEngine& e, const Ids& prompt, uint32_t rounds) {
  const Ids p[2] = {prompt, Ids(prompt.begin(), prompt.begin() + prompt.size() / 2)};
  for (uint32_t r = 0; r < 2; ++r) {
    e.select(r);
    e.reset();
    e.prefill(p[r]);
  }
  const uint32_t K = e.rows_max_k(2);
  std::vector<double> draft, verify, commit;
  double all = 0;
  uint32_t ids = 0;
  uint64_t hash = 1469598103934665603ull;
  for (uint32_t s = 0; s < 16 + rounds; ++s) {
    const auto t0 = Clock::now();
    e.draft_tap_rows({{0, K, 0.0f, 0}, {1, K, 0.0f, 0}});
    Ids d[2];
    for (uint32_t r = 0; r < 2; ++r) d[r].assign(e.tap_readback(r).ids, e.tap_readback(r).ids + K);
    const auto t1 = Clock::now();
    e.verify_rows({{0, K}, {1, K}});
    const Ids v(e.rows_ids(), e.rows_ids() + 2 * (K + 1));
    const auto t2 = Clock::now();
    uint32_t n = 0;
    for (uint32_t r = 0; r < 2; ++r) {
      const uint32_t* x = v.data() + r * (K + 1);
      uint32_t j = 0;
      while (j < K && d[r][j] == x[j]) ++j;
      for (uint32_t i = 0; i <= j; ++i) hash = (hash ^ x[i]) * 1099511628211ull;
      n += j + 1;
      e.select(r);
      e.commit(j, x[j], true);
    }
    if (s < 16) continue;
    draft.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    verify.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
    commit.push_back(since(t2));
    all += since(t0);
    ids += n;
  }
  std::printf("two requests' steps: %u at K %u; draft %.3f ms, verify %.3f ms, commit %.3f ms (medians); %.2f ids a "
              "step, %.2f ids/s over the steps\n", rounds, K, median(draft), median(verify), median(commit),
              double(ids) / rounds, ids * 1000.0 / all);
  std::printf("ids hash %016llx (every step's committed ids, request 0 then 1)\n", static_cast<unsigned long long>(hash));
  std::vector<std::pair<std::string, double>> prof;
  for (auto& [label, us] : e.profile_rows({{0, K}, {1, K}}, 8)) prof.emplace_back("d0 " + label, us);
  by_kernel(prof, rq::kWideRows);
}

// tp: the split draft's three lists (the deferred projection at 3 rows, the layers' on card 0, the head's on card 1)
// built again with a timestamp event a launch, replayed `replays` times - the layers' and head's through the drafter's
// split draft (its Control set as a round's): each list's host wall (submit to done) and its launches by entry.
void profile_draft(rq::Qwen4ExpTpEngine& e, cq::Q4Drafter& dr, l0::Context& c0, l0::Context& c1, uint32_t replays) {
  namespace rd = runtime::dflash;
  rd::DFlashDrafter& d = dr.d;
  const rd::DFlashTarget t = dr.target(e.model());
  runtime::ProfileEvents pp(c0), pl(c0), ph(c1);
  runtime::CaptureOptions op, ol, oh;
  op.profile = &pp;
  ol.profile = &pl;
  oh.profile = &ph;
  runtime::CapturedStep proj = rd::build_dflash_project(c0, d.weights(), d.buffers(), op);
  runtime::CapturedStep lay =
      rd::build_dflash_draft_layers(c0, d.weights(), t, d.buffers(), e.control_block(0), d.head_side(), 0, ol);
  runtime::CapturedStep head =
      rd::build_dflash_draft_head(c1, d.weights(), t, d.buffers(), e.control_block(1), d.head_side(), 0, oh);
  l0::Queue q0(c0), q1(c1);
  struct Part {
    const char* name;
    runtime::CapturedStep* step;
    runtime::ProfileEvents* prof;
    double wall = 0;
    std::map<std::string, std::pair<double, int>> by;
  };
  Part parts[3] = {{"projection (3 rows)", &proj, &pp, 0, {}}, {"layers (card 0)", &lay, &pl, 0, {}},
                    {"head (card 1)", &head, &ph, 0, {}}};
  const auto timed = [](l0::Queue& q, Part& p) {
    for (l0::Event& ev : p.prof->events) ev.reset();
    const auto t0 = Clock::now();
    q.execute(p.step->list);
    q.synchronize();
    p.wall += since(t0);
  };
  for (uint32_t i = 0; i < replays; ++i) {
    d.projection(e.pos() - 3, 3);
    timed(q0, parts[0]);
    d.draft_with([&](l0::CmdList&) { timed(q0, parts[1]); }, [&](l0::CmdList&) { timed(q1, parts[2]); },
                 e.max_draft(), 0.0f, 0);
    for (Part& p : parts)
      for (size_t k = 0; k < p.step->kernel_count; ++k) {
        std::istringstream in(p.step->labels[k]);
        std::string where, entry;
        in >> where >> entry;
        auto& b = p.by[entry];
        b.first += p.prof->events[k].duration_us();
        ++b.second;
      }
  }
  for (Part& p : parts) {
    double sum = 0;
    for (const auto& [k, v] : p.by) sum += v.first;
    std::printf("draft %s: %.3f ms wall, %.3f ms of %zu launches (profiled, %u replays)\n", p.name, p.wall / replays,
                sum / 1000 / replays, p.step->kernel_count, replays);
    std::vector<std::pair<double, std::string>> rows;
    for (const auto& [k, v] : p.by) rows.emplace_back(v.first, k + " x" + std::to_string(v.second / replays));
    std::sort(rows.rbegin(), rows.rend());
    for (const auto& [us, name] : rows) std::printf("  %8.3f ms  %s\n", us / 1000 / replays, name.c_str());
  }
  std::fflush(stdout);
}

}  // namespace

int main(int argc_in, char** argv_in) {
  bool kv8 = false;
  uint32_t max_len = 16384;
  std::vector<char*> args;
  for (int i = 0; i < argc_in; ++i) {
    const std::string w = argv_in[i];
    if ((w == "--kv-cache" || w == "--max-len") && i + 1 < argc_in) {
      const std::string v = argv_in[++i];
      if (w == "--max-len") max_len = uint32_t(std::stoul(v));
      else if (v == "int8" || v == "bf16") kv8 = v == "int8";
      else return 2;
    } else {
      args.push_back(argv_in[i]);
    }
  }
  const int argc = int(args.size());
  char** argv = args.data();
  const std::string last = argc == 8 ? argv[7] : "";
  if (argc < 6 || argc > 8 || (argc == 8 && last != "stop" && last != "rows" && last != "list")) {
    std::fprintf(stderr, "usage: qwen4_dflash_rounds <checkpoint> <drafter> <prompt.ids>[,...]|<prompts.list> "
                 "one|pp|tp <rounds> [weights-cache-dir|-] [stop|rows|list] [--kv-cache bf16|int8] [--max-len N]\n");
    return 2;
  }
  const bool stop = last == "stop", rows = last == "rows", list = last == "list";
  const std::string mode = argv[4];
  if ((mode != "one" && mode != "pp" && mode != "tp") || (rows && mode != "one")) return 2;
  const uint32_t rounds = uint32_t(std::stoul(argv[5]));
  cq::DecodeArgs a;
  a.path = loader::resolve_snapshot(argv[1]);
  a.pipe.mode = mode == "tp" ? cli::Parallel::Tp : mode == "pp" ? cli::Parallel::Pp : cli::Parallel::One;
  a.pipe.devices = mode == "pp" ? 2 : 1;
  a.pp_given = mode == "pp";
  a.lm_head = loader::LmHeadForm::Int8;
  a.prefill = true;
  a.max_len = cli::MaxLenArg{false, max_len};
  a.kv8 = kv8;
  if (rows) {
    a.seqs = 2;
    a.host_experts = rq::CpuExperts::Mode::Off;   // the rows' lists are built without the CPU experts route
  }
  if (argc >= 7 && std::string(argv[6]) != "-") a.weights_cache = argv[6];
  loader::DraftFormat f{};
  const loader::DFlashCheckpoint ck = loader::flash_next::open(argv[2], f);
  const model::Qwen4ExpDesc full = cq::checkpoint_desc(a.path, a.kv8, a.pf_int8());
  const model::DFlashTargetShape shape{full.name, full.layers, full.hidden, full.vocab};
  loader::flash_next::check(ck, shape);
  a.dflash = ck.desc();
  a.df_format = f;
  std::vector<std::pair<std::string, Ids>> prompts;
  for (std::istringstream in(list ? std::string() : argv[3]); std::getline(in, prompts.emplace_back().first, ',');)
    prompts.back().second = cq::read_ids(prompts.back().first, full.vocab, model::q4_model_name(full));
  prompts.pop_back();
  const loader::Q4PleHost ple(loader::q4_ple_dir(a.path));
  a.cards = mode == "one" ? 1 : 2;
  auto c0 = std::make_unique<l0::Context>(0u);
  auto c1 = mode == "one" ? nullptr : std::make_unique<l0::Context>(*c0, 1u);
  std::vector<l0::Context*> ctx = {c0.get()};
  if (c1) ctx.push_back(c1.get());
  const std::array<size_t, runtime::kPpDevices> dev{c0->memory_bytes(), (c1 ? c1 : c0)->memory_bytes()};
  const cq::Settled s = cq::settle(full, a, dev, a.path, &ple);
  loader::Q4LoadedModel model = [&] {
    cli::StdoutToStderr redirect;
    return loader::load_qwen4exp(ctx, a.path, s.max_len, s.placement, a.lm_head, 0, false, s.tier ? &*s.tier : nullptr,
                                 s.tier1 ? &*s.tier1 : nullptr, s.pf_rows, a.kv8, s.ple_ssd, a.pf_int8(),
                                 a.weights_cache);
  }();
  model.desc.seqs = s.desc.seqs;
  cq::Q4Drafter drafter(ctx, model, a.pipe.tp(),
                        loader::load_drafter(cq::Q4Drafter::card(ctx, a.pipe.tp()), argv[2], shape,
                                             *model.parts[0].embed, f),
                        s.max_len, ck.desc().max_k());
  std::printf("qwen4_dflash_rounds: %s, max_len %u, the drafter %s (%s)\n", mode.c_str(), s.max_len, argv[2],
              loader::draft_format_name(f));
  const auto& seed =
      model::q4_model_name(full) == "Qwen4-35B-A3B" ? server::kQwen4Dflash2CalibSeed : server::kFlashNextDflash2CalibSeed;
  const auto each = [&](auto&& body) {
    for (const auto& [path, prompt] : prompts) {
      std::printf("prompt %s, %zu ids\n", path.c_str(), prompt.size());
      body(prompt);
    }
  };
  if (mode == "tp") {
    rq::Qwen4ExpTpEngine e(*c0, *c1, std::move(model), s.max_len, {}, a.host_experts, &drafter.d);
    drafter.attach(e, ctx, s.max_len);
    e.prepare_prefill();
    if (list)
      run_list(e, argv[3], full.vocab, model::q4_model_name(full), rounds);
    else
      each([&](const Ids& prompt) {
        run(e, prompt, rounds, stop, seed);
        if (!stop) profile_draft(e, drafter, *c0, *c1, 16);
      });
    return 0;
  }
  rq::Qwen4ExpEngine e(ctx, std::move(model), s.max_len, false, runtime::PipelineOptions{}, {}, a.host_experts,
                       &drafter.d);
  drafter.attach(e, ctx, s.max_len);
  if (rows) e.build_rows();
  e.prepare_prefill();
  if (list)
    run_list(e, argv[3], full.vocab, model::q4_model_name(full), rounds);
  else
    each([&](const Ids& prompt) {
      if (rows)
        run_rows(e, prompt, rounds);
      else
        run(e, prompt, rounds, stop, seed);
    });
  return 0;
}
