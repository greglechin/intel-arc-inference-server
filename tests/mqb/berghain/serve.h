#pragma once
// A small scheduler around mqb::berghain::Round for the tests: requests arrive with a prompt or in the middle of their
// answer, read, write and leave; every id is held against the made-up model's text.
#include <algorithm>
#include <functional>
#include <memory>
#include <vector>

#include "fake.h"
#include "mqb/berghain/round.h"

namespace fake {

struct Job {
  Request request = 0;
  uint32_t prompt = 0;              // its ids; 0: it writes from position 0 on
  uint32_t ids = UINT32_MAX;        // it leaves after so many
  double arrives = 0;
  uint32_t burst = 0;
  mqb::berghain::Sampler* sampler = nullptr;
  std::vector<uint32_t> points{};   // the prompt's cuts
  // what it saw
  bool started = false, ended = false, lost = false;
  double first_ms = -1, end_ms = -1;
  std::vector<uint32_t> out{};
  std::vector<uint32_t> text{};     // its prompt
};

constexpr double kRoundMs = 50;   // no round of these prices takes longer

struct Serve {
  Fake& f;
  mqb::berghain::Round round;
  std::vector<Job> jobs;
  uint32_t rounds = 0;
  double pause = mqb::berghain::Reader::kCallMs + kRoundMs;   // the bound on an answer's wait beside prompts
  explicit Serve(Fake& fake, mqb::berghain::Round::Rules rules = {.plain_share = kShare})
      : f(fake), round(fake.cards, fake.drafters, fake.prompts, fake.clock, rules) {}

  // Rounds until `done` says so or nobody is left; asked before each round.
  void run(const std::function<bool()>& done) {
    std::vector<mqb::berghain::Writing> writing;
    std::vector<mqb::berghain::Reading> reading;
    while (!done()) {
      writing.clear();
      reading.clear();
      std::vector<Job*> writes, reads;
      bool later = false;
      for (Job& j : jobs) {
        if (j.ended || j.lost) continue;
        if (j.arrives > f.clock.now) {
          later = true;
          continue;
        }
        if (!std::exchange(j.started, true)) {
          j.text = f.text(j.request, 0, j.prompt);
          f.place(j.request, 0);
          round.begin(j.request, j.text);
        }
        if (j.first_ms >= 0 || j.prompt == 0) {
          writes.push_back(&j);
          writing.push_back({.request = j.request, .sampler = j.sampler, .temperature = j.sampler ? 1.f : 0.f,
                             .burst = j.burst});
        } else {
          const uint32_t pos = f.cards.of[j.request].pos;
          reads.push_back(&j);
          reading.push_back({.request = j.request, .ids = std::span(j.text).subspan(pos), .points = j.points,
                             .sampler = j.sampler, .burst = j.burst});
        }
      }
      if (writing.empty() && reading.empty()) {
        round.step({}, {});
        if (!later) return;
        f.clock.now += 1;
        continue;
      }
      const auto out = round.step(writing, reading);
      f.clock.now += f.cards.facts_.rest_ms;
      ++rounds;
      CHECK_EQ(out.size(), writing.size() + reading.size());
      for (size_t i = 0; i < out.size(); ++i) {
        Job& j = i < writes.size() ? *writes[i] : *reads[i - writes.size()];
        CHECK_EQ(out[i].request, j.request);
        j.lost = out[i].lost;
        for (const uint32_t id : out[i].ids) {
          const uint32_t at = j.prompt + uint32_t(j.out.size()) + (j.prompt == 0 ? 1 : 0);
          CHECK_EQ(id, f.text(j.request, at));
          j.out.push_back(id);
        }
        if (j.first_ms < 0 && !out[i].ids.empty()) j.first_ms = f.clock.now;
        if (j.out.size() >= j.ids) {
          j.ended = true;
          j.end_ms = f.clock.now;
        }
        const std::string_view broken =
            round.ledger().broken(j.request, mqb::berghain::Planner::kWindow, f.prompts.facts_.most_rows,
                                  pause);
        if (!broken.empty()) std::printf("request %u passed the bound \"%.*s\"\n", j.request, int(broken.size()), broken.data());
        CHECK(broken.empty() || j.lost);
      }
    }
  }
  uint32_t least() const {
    uint32_t n = UINT32_MAX;
    for (const Job& j : jobs) n = std::min(n, uint32_t(j.out.size()));
    return n;
  }
  uint64_t total() const {
    uint64_t n = 0;
    for (const Job& j : jobs) n += j.out.size();
    return n;
  }
};

// Answers that write side by side from their first round on, one a given odds; without drafts they are plain rounds.
struct Side {
  Fake f;
  std::unique_ptr<Serve> s;
  explicit Side(const std::vector<double>& q, bool drafts = true, mqb::berghain::Round::Rules rules = {.copies = false, .plain_share = 1})
      : f(uint32_t(q.size())) {
    f.drafters.q = q;
    if (!drafts) f.drafters.facts_.clear();
    s = std::make_unique<Serve>(f, rules);
    for (uint32_t r = 0; r < q.size(); ++r) s->jobs.push_back({.request = r});
  }
  void until(double ms) {
    s->run([&] { return f.clock.now >= ms; });
  }
  void rounds(uint32_t n) {
    s->run([&, to = s->rounds + n] { return s->rounds >= to; });
  }
  double speed() const { return double(s->total()) / f.clock.now * 1000; }   // ids a second
};

}  // namespace fake
