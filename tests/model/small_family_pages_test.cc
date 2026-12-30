// The K/V memory under the scheduler: random sequences of requests on the small family (small_served.h), whose pool is
// the one every model has.
//
// A sequence mixes new chats, chats that begin as another does (more than a page), next turns, a history rewritten from
// some point on, the same prompt again, sampled requests and clients that leave, on a pool too small for all of them,
// with pages the family lends and without, with drafts and plain, for one request at a time and several, on one card,
// two and two copies, over a store that holds everything and one that holds little. After every tick:
//   - a page's count is the number of requests' tables that hold it, and the pages held and the free ones are all
//   - a request's position lies on the pages it holds
//   - the store uses no more than its budget
// and at the end:
//   - every request ended once with the ids its text has alone, or with a start of them where its client left (a
//     sampled one with as many as it asked for)
//   - with nothing running the lent pages are back, and every page is free once the places are given up
//   - the scheduler and the store gone, no host memory is left
// No card, no model.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <map>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "check.h"
#include "l0/context.h"
#include "l0/ze_null.h"
#include "model/small_family/small_family.h"
#include "model/small_family/small_served.h"

namespace {
using namespace small::served;
using mqb::mnemosyne::kKvPage;

void pages(Server& s, uint32_t requests) {
  for (const auto& m : s.served) {
    const mqb::mnemosyne::MQBMnemosyne& pool = m->copy().conductor().pool();
    std::map<uint32_t, uint32_t> held;
    for (uint32_t q = 0; q < requests; ++q) {
      for (const uint32_t p : pool.pages_of(q)) {
        CHECK(p < pool.pages_total());
        ++held[p];
      }
      CHECK(size_t(m->pos(q)) <= size_t(pool.held(q)) * kKvPage);
    }
    for (const auto& [page, n] : held) CHECK_EQ(pool.refs(page), n);
    CHECK_EQ(held.size() + pool.pages_free(), size_t(pool.pages_total()));
  }
  CHECK(s.store->cache().bytes_used() <= s.store->cache().budget());
}

struct Sent {
  std::vector<uint32_t> prompt;
  uint32_t n = 0;
  std::shared_ptr<Asked> asked;
  bool sampled = false, left = false;
};

void sequence(std::span<l0::Context* const> all, uint32_t seed) {
  std::mt19937 rng(seed);
  const auto pick = [&](uint32_t lo, uint32_t hi) { return std::uniform_int_distribution<uint32_t>(lo, hi)(rng); };
  const uint32_t cards = 1 + seed % 2, requests = pick(1, 5), most = 3 * kKvPage;
  const bool lends = pick(0, 1) != 0, drafts = pick(0, 1) != 0, little = pick(0, 2) == 0;
  small::lends_pages(lends);
  small::drafts_wrong_from(pick(0, 1) != 0 ? 3 : UINT32_MAX);
  const uint32_t pool = pick(3, std::max(3u, 2 * requests)), copies = cards == 1 ? pick(1, 2) : 1;
  Server s(all, cards, requests, {.defers = pick(0, 1) != 0, .drafts = drafts, .copies = drafts, .copies_of_it = copies,
                                  .pages = pool, .store = little ? size_t(256) << 10 : size_t(256) << 20});
  std::vector<Sent> sent;
  const std::vector<uint32_t> starts[2] = {prompt_of(kKvPage + 150, 1000 + seed), prompt_of(kKvPage + 70, 2000 + seed)};
  uint32_t fresh = 3000 + 100 * seed;
  const auto tail = [&](std::vector<uint32_t>& p, uint32_t n) {
    const std::vector<uint32_t> more = prompt_of(n, fresh++);
    p.insert(p.end(), more.begin(), more.end());
  };
  const auto send = [&](std::vector<uint32_t> p) {
    const uint32_t n = pick(1, 120);
    if (p.size() + n > most) return;
    const bool sampled = pick(0, 5) == 0;
    const std::shared_ptr<Asked> asked = s.ask(p, n, [&](SchedRequest& r, Asked&) {
      if (!sampled) return;
      r.sampling.greedy = false;
      r.sampling.temperature = 0.8f;
      r.sampling.seed = rng();
      r.sampling.has_seed = true;
    });
    sent.push_back({std::move(p), n, asked, sampled});
  };
  uint32_t borrowed = 0, turns = 0, left = 0;
  const auto tick = [&] {
    s.sched->tick();
    pages(s, requests);
    for (const auto& m : s.served) borrowed = std::max(borrowed, m->pages().borrowed);
  };
  for (uint32_t step = 0; step < 90; ++step) {
    const uint32_t what = pick(0, 99);
    if (what < 45) {
      for (uint32_t n = pick(1, 24); n-- > 0;) tick();
    } else if (what < 60) {   // a new chat: on a shared start, or its own
      std::vector<uint32_t> p;
      if (pick(0, 3) != 0) p = starts[pick(0, 1)];
      tail(p, pick(1, 300));
      send(std::move(p));
    } else if (what < 90) {   // an earlier chat that ended goes on
      std::vector<const Sent*> ended;
      for (const Sent& x : sent)
        if (x.asked->done == 1) ended.push_back(&x);
      if (ended.empty()) continue;
      const Sent& old = *ended[pick(0, uint32_t(ended.size()) - 1)];
      std::vector<uint32_t> p = old.prompt;
      const uint32_t how = pick(0, 3);
      if (how == 1) p.resize(pick(1, uint32_t(p.size())));   // its history rewritten from some point on
      if (how > 1) p.insert(p.end(), old.asked->out.begin(), old.asked->out.end()), ++turns;   // the next turn
      if (how != 0) tail(p, pick(1, 120));
      send(std::move(p));
    } else if (!sent.empty()) {   // a client leaves
      Sent& x = sent[pick(0, uint32_t(sent.size()) - 1)];
      if (x.asked->done == 0) s.sched->cancel(x.asked->job), x.left = true, ++left;
    }
  }
  for (uint32_t idle = 0; s.sched->active() + s.sched->waiting() != 0;) {
    const uint32_t before = uint32_t(s.sched->waiting());
    tick();
    CHECK((idle = s.sched->waiting() == before && s.sched->active() == 0 ? idle + 1 : 0) < 100'000);
  }
  const auto last = s.ask(prompt_of(40, fresh), 3);
  s.run();
  s.right(*last, prompt_of(40, fresh), 3);
  pages(s, requests);
  uint32_t cached = 0;
  for (const Sent& x : sent) {
    cached += x.asked->fin.cached_tokens != 0;
    if (!x.left && !x.sampled) {
      s.right(*x.asked, x.prompt, x.n);
      continue;
    }
    CHECK_EQ(x.asked->done, 1u);
    if (!x.left) CHECK(x.asked->fin.reason == Finish::Length && x.asked->out.size() == x.n);
    if (x.sampled) continue;
    const std::vector<uint32_t> want = s.alone(x.prompt, x.n);
    CHECK(x.asked->out.size() <= want.size() && std::equal(x.asked->out.begin(), x.asked->out.end(), want.begin()));
  }
  CHECK_EQ(s.sched->kv_usage(), 0.0);
  s.sched.reset();
  for (const auto& m : s.served) {
    for (uint32_t q = 0; q < requests; ++q) m->reset(q);
    CHECK_EQ(m->pages().borrowed, 0u);
    CHECK_EQ(m->pages().free, m->pages().now);
  }
  std::printf("sequence %2u: %u cop%s of %u card%s, %u places on %u pages%s, a %s store%s: %zu requests, %u next turns, "
              "%u left, %u began from the cache\n", seed, copies, copies == 1 ? "y" : "ies", cards,
              cards == 1 ? "" : "s", requests, pool, lends ? std::format(" and up to {} lent", borrowed).c_str() : "", little ? "small" : "large",
              drafts ? ", with drafts" : "", sent.size(), turns, left, cached);
  std::fflush(stdout);
}
}  // namespace

int main(int argc, char** argv) {
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens: a machine's card lock is not asked for
  ze_null::cards(2);
  ze_null::whole(true);
  ze_null::words(true);
  l0::Context first(0), second(first, 1);
  const std::array<l0::Context*, 2> all{&first, &second};
  if (argc > 1) return sequence(all, uint32_t(std::stoul(argv[1]))), 0;   // one seed
  for (uint32_t seed = 0; seed < 24; ++seed) sequence(all, seed);
  std::printf("small_family_pages_test: OK\n");
  return 0;
}
