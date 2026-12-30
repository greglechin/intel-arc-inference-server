#pragma once
// A copy of any model of the registry on the cards, for the tests that need its real weights (family_*_test.cc): made
// from a checkpoint as a program makes one, read and stepped through the calls the server's rounds use. The model is
// an argument; nothing here names one.
//   the arguments every such test takes:
//     --cards N        the cards that share the copy (1)
//     --requests N     requests at once at most; fewer where their K/V does not fit (the model's most)
//     --int8-kv        the int8 K/V cache
//     --int8-pass      the int8 prompt pass, on the K/V form it runs on
//     --draft D        a drafter beside it: `own`, the model's own drafting head, or a drafter's checkpoint
//     --most N         the drafts a request at most (as many as its kind gives)
//     --trees          the drafter's drafts may branch, whatever the model's settings say
//     --chunk N        the rows of a prompt's chunk at most (the width a start plans first)
//     --option N=V     an option of the model's own
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "mqb/berghain/book.h"
#include "check.h"
#include "mqb/serve/family_copy.h"
#include "mqb/serve/family_drafter.h"
#include "l0/context.h"
#include "mqb/loader/snapshot.h"
#include "model/registry.h"
#include "mqb/engine/copy.h"
#include "mqb/engine/sides/prices.h"
#include "mqb/serve/family_copy.h"
#include "mqb/serve/family_drafter.h"
#include "mqb/serve/memory_plan.h"
#include "mqb/media_tower/media.h"

namespace family {
using Ids = std::vector<uint32_t>;

inline Ids read_ids(const std::string& path) {
  std::ifstream in(path);
  Ids out;
  for (std::string word; in >> word;) {   // numbers apart by spaces or commas, a list's brackets around them
    std::erase_if(word, [](char c) { return c < '0' || c > '9'; });
    if (!word.empty()) out.push_back(uint32_t(std::stoul(word)));
  }
  if (out.empty()) std::fprintf(stderr, "no ids in %s\n", path.c_str()), std::exit(1);
  return out;
}
inline Ids join(std::span<const uint32_t> a, std::span<const uint32_t> b) {
  Ids out(a.begin(), a.end());
  out.insert(out.end(), b.begin(), b.end());
  return out;
}
// How far two texts agree, said and held.
inline void same(const char* what, const Ids& a, const Ids& b) {
  const size_t n = std::min(a.size(), b.size());
  size_t i = 0;
  while (i < n && a[i] == b[i]) ++i;
  std::printf("%-58s %zu of %zu ids\n", what, i, n);
  std::fflush(stdout);
  if (i != n) std::printf("  id %zu: %u and %u\n", i, a[i], b[i]), std::exit(1);
}

struct Args {
  std::vector<std::string> files;   // what is no option, in order: the snapshot first
  uint32_t cards = 1, requests = 0, most = 0, chunk = 0;
  bool int8_kv = false, int8_pass = false, free = false, trees = false;
  std::string draft;
  std::vector<std::pair<std::string, std::string>> options;

  // `more` takes an option of the test's own (and moves the index past its value); false: it knows none of that name.
  Args(int argc, char** argv, const std::function<bool(int&)>& more = {}) {
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      const auto value = [&] {
        if (i + 1 >= argc) std::fprintf(stderr, "%s needs a value\n", a.c_str()), std::exit(2);
        return std::string(argv[++i]);
      };
      if (!a.starts_with("--")) files.push_back(a);
      else if (a == "--cards") cards = uint32_t(std::stoul(value()));
      else if (a == "--requests") requests = uint32_t(std::stoul(value()));
      else if (a == "--most") most = uint32_t(std::stoul(value()));
      else if (a == "--chunk") chunk = uint32_t(std::stoul(value()));
      else if (a == "--int8-kv") int8_kv = true;
      else if (a == "--int8-pass") int8_pass = true;
      else if (a == "--free") free = true;
      else if (a == "--trees") trees = true;
      else if (a == "--draft") draft = value();
      else if (a == "--option") {
        const std::string v = value();
        const size_t eq = v.find('=');
        CHECK(eq != std::string::npos);
        options.emplace_back(v.substr(0, eq), v.substr(eq + 1));
      } else if (!more || !more(i)) {
        std::fprintf(stderr, "%s: no such option\n", a.c_str());
        std::exit(2);
      }
    }
  }
};

// The drafter the arguments name, chosen as a program chooses it.
inline mqb::serve::FamilyDrafter drafter_of(const Args& a, const model::FamilyInfo& info) {
  const bool own = a.draft == "own";
  mqb::serve::FamilyDrafter d = mqb::serve::family_drafter(info, a.draft.empty() ? "off" : own ? "mtp" : "dflash",
                                                           own ? "" : a.draft, a.most != 0 ? std::optional(a.most) : std::nullopt);
  if (a.trees) d.trees = d.kind != nullptr;
  return d;
}

// The snapshot named, or the program ends with 77.
inline std::string snapshot_of(const Args& a) {
  CHECK(!a.files.empty());
  try {
    return mqb::loader::resolve_snapshot(a.files[0]);
  } catch (const std::runtime_error& e) {
    std::printf("SKIP: %s\n", e.what());
    std::exit(77);
  }
}
inline const model::ModelFamily& family_of(const Args& a, const cli::Checkpoint& c) {
  const model::ModelFamily* const f = model::family_of(c.facts());
  if (!f) std::fprintf(stderr, "%s: a model of no family in this build\n", a.files[0].c_str()), std::exit(1);
  return *f;
}
inline std::vector<model::CopyAsk::Option> options_of(const Args& a) {   // they point into the arguments
  std::vector<model::CopyAsk::Option> out;
  for (const auto& [name, value] : a.options) out.push_back({name, value});
  return out;
}

inline model::PromptPass pass_of(const Args& a) {
  return a.int8_pass ? model::PromptPass::L0Int8 : model::PromptPass::L0;
}

class Run {
 public:
  // `each`: the positions a request may reach; `least`: the requests the test needs at least. Ends the program with
  // 77 where the machine has too few cards or the checkpoint is not there.
  // `kept_free`: bytes left free on the first card. `on`: the cards, where the test has opened them itself, each used up to
  // its memory divided by `share`.
  Run(const Args& a, uint32_t each, uint32_t least, bool media = false, size_t kept_free = 0,
      std::span<l0::Context* const> on = {}, uint32_t share = 1)
      : checkpoint_(snapshot_of(a)),
        family_(&family_of(a, checkpoint_)),
        options_(options_of(a)),
        drafter_(drafter_of(a, family_->info())) {
    if (l0::Context::gpu_count() < a.cards) std::printf("SKIP: %u cards\n", a.cards), std::exit(77);
    const model::FamilyInfo& info = family_->info();
    constexpr uint32_t kGrid = mqb::serve::kMaxLenQuantum;   // as every program rounds it
    ask_ = {.max_len = std::min((each + kGrid - 1) / kGrid * kGrid, info.trained_context),
            .kv = mqb::serve::kv_form(info, pass_of(a), a.int8_kv ? "int8" : ""),
            .pass = pass_of(a),
            .chunk_rows = a.chunk,
            .media = media,
            .options = options_};
    CHECK(each <= ask_.max_len);
    ask_.deterministic = !a.free;
    drafter_.into(ask_);

    if (on.empty()) cards_ = mqb::serve::open_cards(a.cards);
    for (const auto& c : cards_) ctx_.push_back(c.get());
    ctx_.insert(ctx_.end(), on.begin(), on.end());
    CHECK_EQ(ctx_.size(), size_t(a.cards));
    const auto room = [&](const l0::Context* c) { return c->memory_bytes() / share - (c == ctx_[0] ? kept_free : 0); };
    ask_.requests = info.requests_a_card * a.cards;
    if (a.requests != 0) ask_.requests = std::min(ask_.requests, a.requests);
    const model::CopyAsk asked = ask_;
    for (;; --ask_.requests) {
      CHECK(ask_.requests >= least);
      ask_.chunk_rows = asked.chunk_rows;
      ask_ = model::settled(info, ask_, a.cards);
      ask_.pool_pages = info.writes ? ask_.requests * mqb::mnemosyne::kv_pages(each) : 0;   // a reader keeps no K/V
      bool fits = true;
      for (uint32_t r = 0; r < a.cards; ++r)
        fits = fits && mqb::serve::total(plan(r)) + mqb::serve::of_card(beside(), r) + reserve() <= room(ctx_[r]);
      if (fits) break;
    }
    std::vector<size_t> memory;
    for (const l0::Context* c : ctx_) memory.push_back(room(c));
    spare_ = mqb::serve::spare(*family_, checkpoint_.facts(), ask_, memory,
                        reserve(), [this](const model::CopyAsk&, uint32_t) { return beside(); });
    const model::Prices& prices = info.settings->prices.at(a.cards);
    copy_ = std::make_unique<mqb::engine::Copy>(ctx_, *family_, checkpoint_.facts(), ask_,
                                                 mqb::engine::Copy::prompt_of(*info.settings, a.cards, ask_),
                                                 mqb::engine::BatchCards::Prices{
                                                     .ms = [&prices, kv = ask_.kv](const model::ListRow& l) {
                                                       return mqb::engine::step_ms(prices, l.rows, l.role == model::ListRole::Tree, kv);
                                                     },
                                                     .rest_ms = prices.rest},
                                                 spare_);
    book_ = std::make_unique<mqb::berghain::Book>(copy_->batch().facts(), std::span<const mqb::berghain::SourceFacts>{},
                                             mqb::berghain::PromptFacts{});
    held_.resize(a.cards);
    for (uint32_t r = 0; r < a.cards; ++r) held_[r] = ctx_[r]->held_bytes();   // a context of the test's holds nothing before
    const mqb::speculation::Kind* const kind = drafter_.kind;
    if (kind) {
      const mqb::prefill::Pass pass = a.int8_pass ? mqb::prefill::Pass::L0Int8 : mqb::prefill::Pass::L0;
      const mqb::speculation::Load load =
          mqb::serve::drafter_load(drafter_.path, ask_.draft_most, ask_.draft_trees, mqb::prefill::cut_of(*info.settings, a.cards, pass, ask_.deterministic),
                            copy_->prompt_copy().units(0).room(pass));
      std::vector<mqb::speculation::Taps*> taps;
      for (uint32_t r = 0; r < a.cards; ++r) taps.push_back(&copy_->share(r).taps());
      std::string why;
      if (!kind->fits(taps, load, &why)) std::fprintf(stderr, "%s: %s\n", a.draft.c_str(), why.c_str()), std::exit(1);
      const std::vector<size_t> plan = kind->plan(taps, load);
      source_ = copy_->drafters().load(*kind, load);
      // the plan is what it takes, and what a start counted before there was a copy; a share whose experts lie in host
      // memory has fewer lists than its plan, for whose kept rows the start counts a few more words
      const std::vector<size_t> start = beside();
      for (uint32_t r = 0; r < a.cards; ++r) {
        std::printf("drafter, card %u: %zu bytes, %zu more in the start's plan\n", r, plan[r], start[r] - plan[r]);
        CHECK_EQ(copy_->drafters().bytes(r), plan[r]);
        CHECK(start[r] >= plan[r] && start[r] - plan[r] < size_t(1) << 20);
      }
    }
    std::printf("%s: %u card%s, %u requests of %u positions, %s K/V, the %s prompt pass%s%s\n",
                std::string(info.name).c_str(), a.cards, a.cards == 1 ? "" : "s", ask_.requests, each,
                ask_.kv == model::KvForm::Int8 ? "int8" : "bf16", a.int8_pass ? "int8" : "lossless",
                kind ? ", drafter " : "", kind ? std::string(kind->name()).c_str() : "");
    std::fflush(stdout);
  }

  const model::ModelFamily& family() const { return *family_; }
  model::CheckpointFacts facts() const { return checkpoint_.facts(); }
  const model::CopyAsk& ask() const { return ask_; }
  mqb::engine::Copy& copy() { return *copy_; }
  mqb::engine::Conductor& conductor() { return copy_->conductor(); }
  mqb::engine::BatchCards& cards() { return copy_->batch(); }
  uint32_t requests() const { return ask_.requests; }
  uint32_t card_count() const { return uint32_t(ctx_.size()); }
  l0::Context& card(uint32_t r) { return *ctx_.at(r); }
  model::FamilyCard::Memory plan(uint32_t r) const {
    return family_->plan(checkpoint_.facts(), ask_, r, uint32_t(ctx_.size()));
  }
  size_t spare(uint32_t r) const { return spare_.at(r); }   // what its share may hold weights in a second form in
  size_t held(uint32_t r) const { return held_.at(r); }   // the card memory the copy took, before a drafter's
  std::vector<size_t> beside() const {   // what a start keeps free for the drafter, by card
    return drafter_.bytes(*family_, checkpoint_.facts(), ask_, card_count());
  }
  static size_t reserve() { return size_t(mqb::serve::kDefaultReserveGb * 1e9); }
  bool drafts() const { return drafter_.kind != nullptr; }
  uint32_t source() const { return source_; }

  // ---- a request's rows ----
  void read(std::span<const mqb::prefill::Run> runs, const std::function<void(uint32_t, uint32_t)>& stored = {}) {
    const mqb::prefill::Read r = copy_->read({.runs = runs, .stored = stored});
    CHECK(!r.lost);
    for (size_t i = 0; i < runs.size(); ++i) CHECK_EQ(size_t(r.rows.at(i)), runs[i].ids.size());
  }
  // A whole prompt from the start; its first id.
  uint32_t prompt(uint32_t request, std::span<const uint32_t> ids) {
    reset(request);
    const mqb::prefill::Run run{.request = request, .ids = ids, .last = true};
    read({&run, 1});
    return head(request);
  }
  uint32_t head(uint32_t request) { return copy_->prompt().head(request); }
  void reset(uint32_t request) { conductor().reset(request); }
  // A request's image rows, before its prompt (null: none).
  void media(uint32_t request, const std::shared_ptr<const mqb::media_tower::Placed>& rows) {
    for (uint32_t r = 0; r < card_count(); ++r) conductor().card(r).media(request, rows);
  }

  // The narrowest list for `rows[i]` rows of request `who[i]`, rising, as they stand now; -1: none.
  int list(std::span<const uint32_t> rows, std::span<const uint32_t> who) {
    const auto& lists = cards().facts().lists;
    uint32_t deepest = 0;
    std::vector<uint32_t> room;
    for (const uint32_t q : who) deepest = std::max(deepest, cards().pos(q)), room.push_back(cards().room(q));
    int best = -1;
    for (uint32_t i = 0; i < lists.size(); ++i) {
      const mqb::berghain::ListFacts& l = lists[i];
      if (l.trees || who.size() < l.least || who.size() > l.most || deepest < l.from || deepest >= l.until ||
          (l.one_request && !cards().in_order(who[0])))
        continue;
      if (!l.deal.empty() && who.size() != l.deal.size() &&   // fewer requests than places only where those are alike
          (who.size() > l.deal.size() || std::ranges::count(l.deal, l.deal[0]) != std::ssize(l.deal)))
        continue;
      if (!book_->takes(int(i), rows, room) || !book_->fills(int(i), rows)) continue;
      if (best < 0 || l.rows < lists[size_t(best)].rows) best = int(i);
    }
    return best;
  }
  // The rounds' list, one with its time, for a row of each of `n` requests that stand at `pos`, one alone with its
  // rows in order; -1: none.
  int plain(uint32_t n, uint32_t pos) const {
    const std::vector<uint32_t> one(n, 1);
    return book_->list({.requests = n, .one_in_order = n == 1, .depth = pos, .deepest = pos}, false, one, one).list;
  }
  // The ids behind the rows of `runs`, in the narrowest list that takes them; `rows_of`: whose rows are read behind it.
  Ids step(std::span<const mqb::berghain::Run> runs, std::span<const uint32_t> rows_of = {}) {
    uint32_t rows = 0;
    std::vector<uint32_t> each, who;
    for (const mqb::berghain::Run& r : runs)
      rows += uint32_t(r.ids.size()), each.push_back(uint32_t(r.ids.size())), who.push_back(r.request);
    const int l = list(each, who);
    CHECK(l >= 0);
    const std::span<const uint32_t> ids = cards().verify(uint32_t(l), runs, rows_of);
    CHECK(ids.size() >= rows);
    return {ids.begin(), ids.begin() + rows};
  }
  void keep(std::span<const mqb::berghain::Keep> keeps) { cards().commit(keeps); }
  // One row: the id behind `id`. `row`: its logits, whole. `then`: the next pending id where it is not that one.
  uint32_t one(uint32_t request, uint32_t id, std::vector<float>* row = nullptr, const uint32_t* then = nullptr) {
    const mqb::berghain::Run run{request, {&id, 1}, {}};
    const uint32_t next = step({&run, 1}, row ? std::span<const uint32_t>(&request, 1) : std::span<const uint32_t>{})[0];
    if (row) {
      row->resize(cards().facts().vocab);
      cards().read_row(0, *row);
    }
    const mqb::berghain::Keep k{request, 0, then ? *then : next, {}};
    keep({&k, 1});
    return next;
  }
  // `n` ids of the request's text from `id` on, which is the first of them.
  Ids write(uint32_t request, uint32_t id, uint32_t n) {
    Ids out{id};
    while (out.size() < n) out.push_back(id = one(request, id));
    return out;
  }

  // ---- a chat in host memory ----
  struct Chat {
    std::vector<uint8_t> state, kv;
    uint32_t pos = 0, pending = 0;
  };
  Chat save(uint32_t request) {
    mqb::engine::Conductor& c = conductor();
    c.settle(request);
    Chat s{.state = std::vector<uint8_t>(c.state_bytes()), .kv = std::vector<uint8_t>(c.kv_bytes(c.pos(request))),
           .pos = c.pos(request), .pending = c.pending(request)};
    c.save_state(request, s.state.data());
    c.save_kv(request, 0, s.pos, s.kv.data());
    c.copier().save_wait();
    return s;
  }
  void load(uint32_t request, const Chat& s) {
    mqb::engine::Conductor& c = conductor();
    c.reset(request);
    CHECK(c.take_pages(request, s.pos));
    c.load_kv(request, 0, s.pos, s.kv.data());
    c.load_state(request, s.state.data(), s.pos);
    c.set_pending(request, s.pending);
  }

 private:
  const cli::Checkpoint checkpoint_;
  const model::ModelFamily* const family_;
  const std::vector<model::CopyAsk::Option> options_;
  const mqb::serve::FamilyDrafter drafter_;
  model::CopyAsk ask_;
  std::vector<std::unique_ptr<l0::Context>> cards_;
  std::vector<l0::Context*> ctx_;
  std::vector<size_t> spare_;
  std::unique_ptr<mqb::engine::Copy> copy_;
  std::unique_ptr<mqb::berghain::Book> book_;   // whether a list takes the rows of a step
  std::vector<size_t> held_;
  uint32_t source_ = 0;
};

}  // namespace family
