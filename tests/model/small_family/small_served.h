#pragma once
// The small family behind mqb::scheduler::MQBScheduler, for the tests that serve it: one copy or several, with the block drafter
// and a store for chats, ticked by the test. What a request must say is SmallText's.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <span>
#include <thread>
#include <utility>
#include <vector>

#include "check.h"
#include "l0/context.h"
#include "model/small_family/small_drafter.h"
#include "model/small_family/small_family.h"
#include "model/small_family/small_settings.h"
#include "mqb/scheduler/mqb_scheduler.h"
#include "mqb/serve/mqb_served.h"

namespace small::served {
using mqb::scheduler::Finish;
using mqb::scheduler::SchedRequest;

struct Heap final : mqb::mnemosyne::HostAlloc {
  void* alloc(size_t bytes) override {
    held += bytes;
    return std::malloc(bytes);
  }
  void free(void* p, size_t bytes) override {
    held -= bytes;
    std::free(p);
  }
  size_t held = 0;
};

struct Asked {
  std::vector<uint32_t> out, fed;   // on_token's and on_fed's
  Finish fin;
  uint32_t ready = 0, done = 0, forced = 0;
  std::shared_ptr<mqb::scheduler::Job> job;
};

struct Server {
  struct Form {
    model::KvForm kv = model::KvForm::Bf16;
    bool defers = false, drafts = true, copies = true, cache = true, trees = true, tree_kernels = true;
    uint32_t copies_of_it = 1, pages = 0;   // pages 0: enough for every request
    uint32_t length = 3 * mqb::mnemosyne::kKvPage;   // the positions a request may reach
    size_t store = size_t(64) << 20;
    bool warm = true;                       // MqbServed::warm, as the programs do
    uint32_t queue = 64;                    // requests that may wait, a copy
    bool recompute = false;                 // no answer's rows are taken up again (--deterministic)
  };
  Server(std::span<l0::Context* const> all, uint32_t cards, uint32_t requests, Form f)
      : form(f), family({.defers = f.defers, .tree_kernels = f.tree_kernels}), model(f.kv), kind({.kv = f.kv, .window = 512}) {
    const model::CopyAsk ask = model::settled(family.info(), {.max_len = f.length, .requests = requests,
                                              .pool_pages = f.pages != 0 ? f.pages : 2 * requests + 2, .kv = f.kv,
                                              .draft_trees = f.trees, .deterministic = false, .media = true}, cards);
    model::CheckpointFacts facts{};
    facts.hidden = kHidden;
    for (uint32_t c = 0; c < f.copies_of_it; ++c) {
      served.push_back(std::make_unique<mqb::serve::MqbServed>(all.subspan(c * cards, cards), family, small::kSettings.value,
                                                        facts, ask));
      served.back()->copy().conductor().set_bounds_ms(2000);
      const std::array drafter{mqb::serve::MqbServed::Drafter{.kind = &kind}};
      served.back()->draft_with(f.drafts ? std::span(drafter) : std::span(drafter).first(0), f.copies);
      if (f.warm) served.back()->warm();
      copies.push_back(served.back().get());
    }
    places = std::make_unique<mqb::serve::Places>(copies);
    if (f.cache) store = std::make_unique<mqb::mnemosyne::PrefixSlots>(*places, f.store, heap, nullptr, f.recompute);
    mqb::scheduler::SchedulerOptions o;
    o.queue_depth = f.queue;
    o.eos_ids = {kEos};
    o.kv_usage = o.pool_status = true;
    sched = std::make_unique<mqb::scheduler::MQBScheduler>(*places, o, store.get());
  }
  ~Server() {
    sched.reset();
    store.reset();
    CHECK_EQ(heap.held, size_t(0));
  }

  std::shared_ptr<Asked> ask(std::vector<uint32_t> prompt, uint32_t n, std::function<void(SchedRequest&, Asked&)> more = {}) {
    auto a = std::make_shared<Asked>();
    SchedRequest r;
    r.prompt = std::move(prompt);
    r.max_tokens = n;
    r.ignore_eos = true;
    r.on_token = [a](uint32_t id) {
      a->out.push_back(id);
      return true;
    };
    r.on_fed = [a](uint32_t id) { a->fed.push_back(id); };
    r.on_ready = [a] { ++a->ready; };
    r.on_done = [a](const Finish& f) {
      a->fin = f;
      ++a->done;
      if (f.reason == Finish::Error) std::fprintf(stderr, "a request ended with: %s\n", f.error.c_str());
    };
    if (more) more(r, *a);
    a->job = sched->submit(std::move(r));
    CHECK(a->job != nullptr);
    return a;
  }
  // Ticks until `done` says so, or nobody is left.
  void run(const std::function<bool()>& done = {}) {
    uint32_t idle = 0;
    while (sched->active() + sched->waiting() != 0 && !(done && done())) {
      if (sched->tick()) {
        idle = 0;
        continue;
      }
      std::this_thread::sleep_for(std::chrono::microseconds(100));
      CHECK(++idle < 100'000);   // a request nothing moves any more
    }
    while (!done && sched->tick()) {
    }
  }
  std::vector<uint32_t> alone(const std::vector<uint32_t>& prompt, uint32_t n) const {
    std::vector<uint32_t> all = model.write(prompt, n);
    return {all.begin() + std::ptrdiff_t(prompt.size()), all.end()};
  }
  static void same(const std::vector<uint32_t>& out, const std::vector<uint32_t>& want, const char* what) {
    if (out == want) return;
    std::fprintf(stderr, "%s: %zu ids, %zu wanted, what was written and what the model writes:\n", what, out.size(), want.size());
    for (size_t i = 0; i < std::max(out.size(), want.size()); ++i)
      std::fprintf(stderr, " %d/%d", i < out.size() ? int(out[i]) : -1, i < want.size() ? int(want[i]) : -1);
    std::fputc('\n', stderr);
    std::exit(1);
  }
  void right(const Asked& a, const std::vector<uint32_t>& prompt, uint32_t n) const {
    if (a.fin.reason != Finish::Length)
      std::fprintf(stderr, "a prompt of %zu ids, %u from the cache: reason %d %s\n", prompt.size(), a.fin.cached_tokens,
                   int(a.fin.reason), a.fin.error.c_str());
    same(a.out, alone(prompt, n), "a request");
    CHECK_EQ(int(a.fin.reason), int(Finish::Length));
    CHECK_EQ(a.done, 1u);
    CHECK_EQ(a.fin.completion_tokens, n);
    CHECK(a.ready > 0);
    // every id but the last was consumed by its place, in order
    CHECK(std::equal(a.fed.begin(), a.fed.end(), a.out.begin()));
    CHECK_EQ(a.fed.size() + 1, a.out.size());
  }

  static constexpr uint32_t kEos = small::kVocab - 1;
  static constexpr uint32_t kHidden = small::kTapHidden;   // the values of a file's row
  Form form;
  small::SmallFamily family;
  small::SmallText model;
  small::SmallDrafter kind;
  Heap heap;
  std::vector<std::unique_ptr<mqb::serve::MqbServed>> served;
  std::vector<mqb::serve::ServedCopy*> copies;
  std::unique_ptr<mqb::serve::Places> places;
  std::unique_ptr<mqb::mnemosyne::PrefixSlots> store;
  std::unique_ptr<mqb::scheduler::MQBScheduler> sched;
};

inline std::vector<uint32_t> prompt_of(uint32_t n, uint32_t seed) {
  std::vector<uint32_t> ids(n);
  for (uint32_t i = 0; i < n; ++i) ids[i] = ((i + 1) * (2 * seed + 1) * 2654435761u >> 9) % (small::kVocab - 2);
  return ids;
}

}  // namespace small::served
