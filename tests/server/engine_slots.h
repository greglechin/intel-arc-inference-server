#pragma once
// Made-up models (tests/server/mock.h), a place each, as a copy that server::Server and mqb::scheduler::MQBScheduler serve: the
// rounds are Berghain's own over fake cards, a fake drafter and a fake prompt pass. Every call comes from the
// scheduler's thread.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "mock.h"
#include "mqb/berghain/round.h"
#include "mqb/prefill/prefill_chunks.h"
#include "mqb/serve/served_copy.h"
#include "never_full_pool.h"

class MockCopy final : public mqb::serve::ServedCopy {
 public:
  static constexpr uint32_t kVocab = 248077, kRows = 8, kBest = 64;
  explicit MockCopy(std::vector<MockModel*> models)
      : models_(std::move(models)), pending_(models_.size(), 0), heads_(models_.size()), cards_(*this), prompts_(*this),
        drafters_(*this) {
    make();
  }

  // where a prompt call left its place, and the snapshot points it passed
  std::vector<uint32_t> stops;
  size_t most_rows = 0;              // the most requests one decode step carried
  uint32_t resets_to_load = 0;
  uint32_t page_total = 0;           // the pool's pages (0: enough for every place)
  bool heads = true;                 // a prompt's head image is kept (PlaceEngine::head_bytes)
  // The drafter drafts up to `most` ids (0: not at all), with `copies` a request's own text drafts too.
  void draft_with(uint32_t most, bool copies) {
    round_->step({}, {});
    copies_ = copies;
    drafters_.load(most);
    make();
  }

  mqb::berghain::Round& rounds() override { return *round_; }
  uint32_t max_len() override {
    uint32_t n = 0;
    for (MockModel* m : models_) n = std::max(n, m->max_len());
    return n;
  }
  uint32_t step_rows() override { return kRows; }
  uint32_t vocab() override { return kVocab; }
  uint32_t vocab_used() override { return kVocab; }
  std::string refuses;   // refused() says this of every prompt (empty: each is read)
  std::string refused(std::span<const uint32_t>, const mqb::media_tower::Placed*) override { return refuses; }
  // Every expect(): where the prompt is read from, its length, and whether the caller still holds the return.
  struct Expected {
    uint32_t from = 0, ids = 0;
    std::weak_ptr<void> held;
  };
  std::vector<Expected> expected() {
    const std::lock_guard<std::mutex> lock(mu_);
    return expected_;
  }
  std::shared_ptr<void> expect(std::span<const uint32_t> prompt, uint32_t from) override {
    std::shared_ptr<void> token = std::make_shared<int>(0);
    const std::lock_guard<std::mutex> lock(mu_);
    expected_.push_back({from, uint32_t(prompt.size()), token});
    return token;
  }
  uint32_t next_point(uint32_t pos, uint32_t end) override {
    const uint32_t b = block(), g = uint32_t(mqb::prefill::restore_grid_point(end, restore_grid()));
    const uint32_t next = std::min(end, (pos / b + 1) * b);
    return pos < g ? std::min(next, g) : next;
  }
  Pages pages() override {
    const uint32_t all = page_total != 0 ? page_total : slots() * ((max_len() + block() - 1) / block());
    return {.now = all, .free = all - std::min(all, pool_.held()), .ceiling = all};
  }
  uint32_t pages_held(uint32_t s) override { return pool_.held(s); }
  bool take_pages(uint32_t s, uint32_t upto) override {
    const uint32_t want = (upto + block() - 1) / block(), has = pool_.held(s);
    if (want > has && want - has > pages().free) return false;
    pool_.take(s, upto, block());
    return true;
  }
  void reset_to_load() override {
    ++resets_to_load;
    round_->step({}, {});
    for (MockModel* m : models_) m->reset_to_load();
    for (uint32_t s = 0; s < slots(); ++s) pool_.drop(s);
  }
  bool state_lost(uint32_t s) override { return on(s).state_lost(); }
  void set_media(uint32_t s, std::shared_ptr<const mqb::media_tower::Placed> rows) override { on(s).set_media(std::move(rows)); }
  std::span<const float> head(uint32_t s) override { return heads_.at(s); }
  void on_stored(std::function<void(uint32_t, uint32_t)> stored) override { stored_ = std::move(stored); }

  uint32_t slots() override { return uint32_t(models_.size()); }
  uint32_t pos(uint32_t s) override { return on(s).pos(); }
  void reset(uint32_t s) override {
    pool_.drop(s);
    on(s).reset();
  }
  uint32_t block() override { return on(0).block(); }
  uint32_t restore_grid() override { return on(0).restore_grid(); }
  size_t state_bytes() override { return on(0).state_bytes(); }
  size_t kv_bytes(uint32_t n) override { return on(0).kv_bytes(n); }
  uint64_t kv_form() override { return 0; }
  uint64_t drafter_key() override { return on(0).drafter_key(); }
  size_t head_bytes() override { return heads ? kVocab * sizeof(float) : 0; }
  void load_head(uint32_t s, const void* host) override {
    const auto* const f = static_cast<const float*>(host);
    heads_.at(s).assign(f, f + kVocab);
  }
  // The places whose copies to the store do not end by themselves, a bit each; save_wait ends them all.
  std::atomic<uint32_t> copying{0};
  void save_state(uint32_t s, void* host) override {
    saves_.push_back(s);
    on(s).save_state(host);
  }
  void save_snapshot(uint32_t s, uint32_t, void* host) override { save_state(s, host); }
  void save_kv(uint32_t s, uint32_t b, uint32_t e, void* host) override {
    saves_.push_back(s);
    on(s).save_kv(b, e, host);
  }
  uint64_t saves(uint32_t) override { return saves_.size(); }
  bool saves_ended(uint32_t, uint64_t after, uint64_t upto) override {
    for (uint64_t i = std::max(after, waited_); i < upto; ++i)
      if (copying >> saves_[i] & 1) return false;
    return true;
  }
  bool saved() override { return saves_ended(0, 0, saves_.size()); }
  void save_wait() override { waited_ = saves_.size(); }
  void load_state(uint32_t s, const void* host, uint32_t pos) override { on(s).load_state(host, pos); }
  void load_kv(uint32_t s, uint32_t b, uint32_t e, const void* host) override {
    if (!take_pages(s, e)) throw std::runtime_error("mock: no pages for a restore");
    on(s).load_kv(b, e, host);
  }
  void restore_beside(uint32_t, bool) override {}
  bool restore_done(uint32_t) override { return true; }
  void restore_wait(uint32_t) override {}
  void keep_pages(uint32_t s, uint32_t upto) override { pool_.keep(s, upto, block()); }
  bool share_page(uint32_t, uint32_t, uint32_t) override { return false; }

 private:
  std::vector<uint32_t> saves_;   // the place of each save
  uint64_t waited_ = 0;           // so many of them save_wait() has ended
  std::mutex mu_;
  std::vector<Expected> expected_;
  static mqb::berghain::Timed timed(uint32_t rows, double ms) { return {.rows = rows, .ms = ms}; }
  MockModel& on(uint32_t s) { return *models_.at(s); }
  void row_of(uint32_t s, uint32_t after, uint32_t id, std::span<float> logits) {
    std::ranges::fill(logits, 0.f);
    on(s).offer(after, id, logits);
  }

  struct Cards final : mqb::berghain::Cards {
    explicit Cards(MockCopy& copy) : c(copy) {
      const uint32_t n = c.slots();
      f.requests = n;
      f.vocab = kVocab;
      mqb::berghain::ListFacts one, all;
      one.rows = one.most = 1;
      one.ms = {timed(one.rows, 1.0)};
      all.rows = kRows * n, all.most = n, all.run = kRows;
      all.ms = {timed(all.rows, 1.1)};
      f.lists = {one, all};
    }
    const mqb::berghain::CardFacts& facts() const override { return f; }
    uint32_t pos(mqb::berghain::Request r) const override { return c.on(r).pos(); }
    uint32_t pending(mqb::berghain::Request r) const override { return c.pending_[r]; }
    uint32_t room(mqb::berghain::Request r) const override {
      const uint32_t at = c.on(r).pos(), held = c.pool_.held(r) * c.block(), most = c.on(r).max_len();
      return std::min(most, held > at ? held : at + 1) - std::min(most, at);
    }
    bool in_order(mqb::berghain::Request) const override { return true; }
    std::span<const uint32_t> verify(uint32_t, std::span<const mqb::berghain::Run> runs,
                                     std::span<const mqb::berghain::Request>) override {
      c.most_rows = std::max(c.most_rows, runs.size());
      wrote.clear();
      row_request.clear();
      read.clear();
      filled = UINT32_MAX;
      run.clear();
      for (const mqb::berghain::Run& r : runs) c.on(r.request).step_begins();
      for (const mqb::berghain::Run& r : runs) {
        const std::vector<uint32_t> next = c.on(r.request).after(r.ids);
        wrote.insert(wrote.end(), next.begin(), next.end());
        row_request.insert(row_request.end(), next.size(), r.request);
        read.insert(read.end(), r.ids.begin(), r.ids.end());
        run.push_back({r.request, {r.ids.begin(), r.ids.end()}});
      }
      return wrote;
    }
    // Its kBest best ids; a sampler they do not decide reads the whole row.
    mqb::berghain::Row row(uint32_t index) override {
      const std::vector<float>& all = whole(index);
      const auto above = [&](uint32_t a, uint32_t b) { return all[a] > all[b] || (all[a] == all[b] && a < b); };
      best.resize(kVocab);
      std::iota(best.begin(), best.end(), 0u);
      std::ranges::partial_sort(best, best.begin() + kBest, above);
      best.resize(kBest);
      best_logits.clear();
      for (const uint32_t id : best) best_logits.push_back(all[id]);
      return {best, best_logits};
    }
    void read_row(uint32_t index, std::span<float> logits) override { std::ranges::copy(whole(index), logits.begin()); }
    const std::vector<float>& whole(uint32_t index) {   // the model is asked once a row
      if (std::exchange(filled, index) != index) {
        logits_.resize(kVocab);
        c.row_of(row_request.at(index), read.at(index), wrote.at(index), logits_);
      }
      return logits_;
    }
    void commit(std::span<const mqb::berghain::Keep> keeps) override {
      for (const mqb::berghain::Keep& k : keeps) {
        const auto r = std::ranges::find(run, k.request, &std::pair<mqb::berghain::Request, std::vector<uint32_t>>::first);
        c.on(k.request).eat(std::span<const uint32_t>(r->second).first(k.rows + 1));
        c.pending_[k.request] = k.next;
        c.on(k.request).step_ends(k.rows + 1);
      }
    }
    uint32_t head(mqb::berghain::Request r) override { return c.pending_[r]; }
    void read_head(mqb::berghain::Request r, std::span<float> logits) override {
      c.on(r).sampled();
      c.row_of(r, 0, c.on(r).next(), logits);
    }
    void set_pending(mqb::berghain::Request r, uint32_t id) override { c.pending_[r] = id; }
    bool lost(mqb::berghain::Request r) const override { return c.on(r).state_lost(); }

    MockCopy& c;
    mqb::berghain::CardFacts f;
    std::vector<uint32_t> wrote, read, row_request;   // a row's next id, the id it reads, its request
    std::vector<uint32_t> best;
    std::vector<float> best_logits, logits_;
    uint32_t filled = UINT32_MAX;                     // the row logits_ holds
    std::vector<std::pair<mqb::berghain::Request, std::vector<uint32_t>>> run;
  };

  struct Prompts final : mqb::berghain::Prompts {
    explicit Prompts(MockCopy& copy) : c(copy) {
      f.call_ms = {timed(1, 1.0), timed(2048, 2.0)};
      f.most_rows = 2048;
      f.least_rows = 1;
      f.requests = c.slots();
    }
    const mqb::berghain::PromptFacts& facts() const override { return f; }
    std::span<const uint32_t> read(std::span<const mqb::berghain::PromptRun> runs, const std::function<bool()>& stop) override {
      rows.clear();
      bool stopped = false;
      for (const mqb::berghain::PromptRun& r : runs) {
        MockModel& m = c.on(r.request);
        uint32_t done = 0;
        const uint32_t from = m.pos(), end = from + uint32_t(r.ids.size());
        for (const uint32_t snap : r.snaps) {
          if (snap <= from || snap >= end) continue;
          m.prefill(r.ids.subspan(done, snap - from - done));
          done = snap - from;
          c.stops.push_back(snap);
          if (c.stored_) c.stored_(r.request, snap);
          if ((stopped = stopped || (stop && stop()))) break;
        }
        if (!stopped || done == 0) {
          m.prefill(r.ids.subspan(done));
          done = uint32_t(r.ids.size());
          c.stops.push_back(m.pos());
          if (r.last) c.pending_[r.request] = m.next();
        }
        rows.push_back(done);
      }
      return rows;
    }
    MockCopy& c;
    mqb::berghain::PromptFacts f;
    std::vector<uint32_t> rows;
  };

  // Drafts the model's own next ids, as many of them right as the model's `bursts` says.
  struct Drafters final : mqb::berghain::Drafters {
    explicit Drafters(MockCopy& copy) : c(copy) {
      ids.resize(c.slots());
      odds.assign(kRows, 0.9);
      load(c.on(0).mtp);
    }
    void load(uint32_t most) {
      f.clear();
      if (most == 0) return;
      mqb::berghain::SourceFacts s{.name = "mock"};
      s.most = std::min(most, kRows - 1);
      s.whole_block = s.samples = true;
      for (uint32_t n = 1; n <= c.slots(); ++n) s.pass_ms.push_back(timed(n * kRows, 0.1));
      f.push_back(std::move(s));
    }
    std::span<const mqb::berghain::SourceFacts> sources() const override { return f; }
    std::span<const double> expect(uint32_t s, mqb::berghain::Request) override { return std::span(odds).first(f[s].most); }
    std::span<const mqb::berghain::PassRows> passes(uint32_t, std::span<const mqb::berghain::DraftAsk> asks) override {
      pass.rows = uint32_t(asks.size()) * kRows;
      pass.requests = uint32_t(asks.size());
      return {&pass, 1};
    }
    void draft(uint32_t, std::span<const mqb::berghain::DraftAsk> asks) override {
      for (const mqb::berghain::DraftAsk& a : asks) {
        MockModel& m = c.on(a.request);
        const uint32_t right = m.bursts[m.drafts++ % m.bursts.size()] - 1;
        m.widest = std::max(m.widest, a.depth);
        std::vector<uint32_t> run{a.anchor};
        while (run.size() <= a.depth) run.push_back(m.after(run).back() + (run.size() > right ? 1 : 0));
        ids[a.request].assign(run.begin() + 1, run.end());
      }
    }
    bool draft_behind(uint32_t, std::span<const mqb::berghain::DraftAsk>) override { return false; }
    void go(std::span<const mqb::berghain::DraftAsk>) override {}
    void drop() override {}
    mqb::draft_tree::DraftTree offer(uint32_t, mqb::berghain::Request r, uint32_t) override {
      return mqb::draft_tree::chain(ids[r], std::span<const double>(odds).first(ids[r].size()));
    }
    void checked(uint32_t, mqb::berghain::Request, std::span<const uint8_t>, std::span<const uint8_t>) override {}
    MockCopy& c;
    std::vector<mqb::berghain::SourceFacts> f;
    std::vector<std::vector<uint32_t>> ids;
    std::vector<double> odds;
    mqb::berghain::PassRows pass;
  };

  struct Clock final : mqb::berghain::Clock {
    double ms() override { return t += 1.0; }
    double t = 0;
  };
  void make() {
    round_ = std::make_unique<mqb::berghain::Round>(cards_, drafters_, prompts_, clock_,
                                                    mqb::berghain::Round::Rules{.copies = copies_, .plain_share = 0.65});
  }

  std::vector<MockModel*> models_;
  std::vector<uint32_t> pending_;
  std::vector<std::vector<float>> heads_;
  NeverFullPool pool_;
  std::function<void(uint32_t, uint32_t)> stored_;
  bool copies_ = false;
  Cards cards_;
  Prompts prompts_;
  Drafters drafters_;
  Clock clock_;
  std::unique_ptr<mqb::berghain::Round> round_;
};

// One copy of a place a model, or a copy a list: what a test hands the server. EngineSlots{{&a, &b}}: one copy that runs
// two requests at once; EngineSlots{{&a}, {&b}}: two copies of one request each.
struct EngineSlots {
  explicit EngineSlots(MockModel& model) : EngineSlots{{&model}} {}
  explicit EngineSlots(const std::vector<MockModel*>& one) : EngineSlots{one} {}
  EngineSlots(std::initializer_list<std::vector<MockModel*>> copies) {
    std::vector<mqb::serve::ServedCopy*> each;
    for (const std::vector<MockModel*>& m : copies) each.push_back(copies_.emplace_back(std::make_unique<MockCopy>(m)).get());
    places_.emplace(each);
  }
  operator mqb::serve::Places&() { return *places_; }
  uint32_t copies() const { return uint32_t(copies_.size()); }
  MockCopy& copy(uint32_t c = 0) { return *copies_.at(c); }

 private:
  std::vector<std::unique_ptr<MockCopy>> copies_;
  std::optional<mqb::serve::Places> places_;
};
