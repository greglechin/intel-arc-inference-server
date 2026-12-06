// Qwen4 as two pairs of cards behind cli::ReplicaEngine and server::Scheduler, both pairs on cards 0 and 1 (one Level
// Zero context, a view of each card per pair): the stand-in for four cards on a two-card machine. The second pair's load
// takes the first's host tables. Each prompt runs twice, one request at a time, through the router: the two runs land on
// the two pairs and their greedy ids must be bitwise equal; both pairs must serve, and a lone first request leaves the
// second pair idle.
//   same_cards_replica_q4_test <checkpoint> tp|pp [layers 12]
// Two cards with peer access both ways and the checkpoint, else SKIP (77).
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "check.h"
#include "cli/pipeline_serve_adapter.h"
#include "cli/replica_engine.h"
#include "l0/context.h"
#include "loader/qwen4exp_loader.h"
#include "runtime/qwen4exp/qwen4exp_engine.h"
#include "runtime/qwen4exp/qwen4exp_sizes.h"
#include "runtime/qwen4exp/qwen4exp_tp_engine.h"
#include "runtime/qwen4exp_rig.h"
#include "server/scheduler.h"

namespace rq = runtime::qwen4exp;

namespace {

constexpr uint32_t kMaxLen = 8192, kNew = 24, kVocabUsed = 248044;

struct Req {
  std::vector<uint32_t> prompt;
  std::vector<uint32_t> ids;
  server::Finish fin;
  int done = 0;
};

std::vector<uint32_t> prompt_of(uint32_t seed, size_t n, size_t shared = 0, uint32_t shared_seed = 0) {
  std::vector<uint32_t> p;
  uint64_t x = 0x9E3779B97F4A7C15ull * (seed + 1);
  for (size_t i = 0; i < n; ++i) {
    const uint64_t s = i < shared ? 0x9E3779B97F4A7C15ull * (shared_seed + 1) + i : x + i;
    p.push_back(1000 + uint32_t((s * 0xBF58476D1CE4E5B9ull >> 33) % 20000));
  }
  return p;
}

server::SchedRequest request(Req& r) {
  server::SchedRequest s;
  s.prompt = r.prompt;
  s.max_tokens = kNew;
  s.ignore_eos = true;
  s.on_token = [&r](uint32_t id) {
    r.ids.push_back(id);
    return true;
  };
  s.on_done = [&r](const server::Finish& f) {
    r.fin = f;
    ++r.done;
  };
  return s;
}

void drain(server::Scheduler& s) {
  long n = 0;
  while ((s.waiting() != 0 || s.active() != 0) && n++ < 100000000) s.tick();
  CHECK(s.waiting() == 0 && s.active() == 0);
}

template <bool Tp>
struct Pair {
  using E = std::conditional_t<Tp, rq::Qwen4ExpTpEngine, rq::Qwen4ExpEngine>;
  std::unique_ptr<E> engine;
  std::unique_ptr<cli::pp::PipelineEngineAdapterT<E>> adapter;
  uint32_t chunk = 0;
  Pair(const std::string& snap, uint32_t layers, std::vector<l0::Context*> ctx, const Pair* share) {
    const model::Qwen4ExpDesc d = loader::qwen4exp_checkpoint_desc(snap, layers, false);
    const loader::Q4LoadedModel* host = share ? &share->engine->model() : nullptr;
    if constexpr (Tp) {
      const model::Q4Placement pl = model::Q4Placement::tp2(d, model::Q4TpEnds::Split);
      engine = std::make_unique<E>(
          *ctx[0], *ctx[1],
          loader::load_qwen4exp(ctx, snap, kMaxLen, pl, loader::LmHeadForm::Int8, layers, false, nullptr, nullptr,
                                rq::kPfC, false, false, false, "", host),
          kMaxLen);
      chunk = rq::kTpPfChunks * engine->model().pf_rows;
    } else {
      const model::Q4Placement pl = model::Q4Placement::two(d, rq::pp_split(d, kMaxLen, true, false, true).split);
      engine = std::make_unique<E>(
          ctx,
          loader::load_qwen4exp(ctx, snap, kMaxLen, pl, loader::LmHeadForm::Int8, layers, false, nullptr, nullptr,
                                rq::kPfC, false, false, false, "", host),
          kMaxLen);
      chunk = 2 * engine->model().pf_rows;
    }
    engine->prepare_prefill();
    adapter = std::make_unique<cli::pp::PipelineEngineAdapterT<E>>(*engine, kVocabUsed, engine->vocab(), 0, false, false);
  }
};

template <bool Tp>
int run(const std::string& snap, uint32_t layers) {
  const std::vector<std::vector<uint32_t>> prompts = {prompt_of(1, 300), prompt_of(2, 1500, 700, 9),
                                                      prompt_of(3, 1900, 700, 9), prompt_of(4, 4200)};
  l0::Context root(0u);
  l0::Context b0(root, 1u);   // pair 0: cards 0 and 1
  l0::Context a1(root, 0u);   // pair 1: the same cards
  l0::Context b1(root, 1u);
  server::SchedulerOptions so;
  so.eos_ids = {248046};
  Pair<Tp> p0(snap, layers, {&root, &b0}, nullptr);
  Pair<Tp> p1(snap, layers, {&a1, &b1}, &p0);
  // One request at a time (two pairs on the same two cards cannot run at once: their crossing kernels spin for a
  // partner on the other card and block one another; four cards share none). A fresh router puts a lone request on its
  // first card, so each prompt runs once with the pairs in order (pair 0 serves it) and once swapped (pair 1 serves
  // it, on the first's host tables): the two runs' greedy ids must be bitwise equal.
  uint32_t on[2] = {0, 0};
  const auto serve = [&](Pair<Tp>& x, Pair<Tp>& y, Req& r) {
    std::vector<cli::ReplicaEngine::Card> cards = {{x.adapter.get(), x.chunk, nullptr}, {y.adapter.get(), y.chunk, nullptr}};
    cli::ReplicaEngine router(cards, false, /*wide_stride=*/true);
    server::Scheduler sched(router, so);
    CHECK(sched.submit(request(r)) != nullptr);
    drain(sched);
    CHECK_EQ(r.done, 1);
    CHECK_EQ(r.ids.size(), size_t(kNew));
    CHECK_EQ(r.fin.slot, 0);   // a lone request leaves the second card idle
  };
  for (const auto& prompt : prompts) {
    Req first, again;
    first.prompt = again.prompt = prompt;
    serve(p0, p1, first);
    serve(p1, p0, again);
    CHECK(first.ids == again.ids);
    ++on[0];
    ++on[1];
  }
  CHECK(on[0] > 0 && on[1] > 0);
  std::printf("two %s pairs: %u requests on pair 0, %u on pair 1, each prompt's ids bitwise equal on both\n",
              Tp ? "tp" : "pp", on[0], on[1]);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: same_cards_replica_q4_test <checkpoint> tp|pp [layers]\n");
    return 2;
  }
  std::string why;
  const std::string snap = qwen4exp_rig::qwen4exp_snapshot(argv[1], &why);
  if (snap.empty() || l0::Context::gpu_count() < 2 || !l0::Context::peer_access(0, 1) || !l0::Context::peer_access(1, 0)) {
    std::printf("same_cards_replica_q4_test: needs the checkpoint and two GPUs with peer access - SKIP (%s)\n", why.c_str());
    return 77;
  }
  const uint32_t layers = argc > 3 ? uint32_t(std::atoi(argv[3])) : 12;
  const std::string mode = argv[2];
  CHECK(mode == "tp" || mode == "pp");
  const int rc = mode == "tp" ? run<true>(snap, layers) : run<false>(snap, layers);
  std::printf("same_cards_replica_q4_test %s: passed\n", mode.c_str());
  return rc;
}
