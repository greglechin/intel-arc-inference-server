// SpeculationEngine's flows, for every kind and every number of cards: sources, the passes of a draft and their
// stages, the draft that waits behind a step, the follows of kept rows, a chat's memory, the prompt part, the odds.
#include "mqb/speculation/speculation_engine.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "common/round_parts.h"
#include "mqb/speculation/draft_pass.h"
#include "mqb/speculation/odds.h"

namespace mqb::speculation {
namespace {

using mqb::engine::Candidates;

// A pass as it is planned: the kind's list and the blocks, owned.
struct Planned {
  uint32_t list = 0, index = 0;
  std::vector<Block> blocks;
  std::vector<uint32_t> ask;   // each block's ask
  Pass pass() const { return {list, index, blocks}; }
};

// What a request's last draft offers.
struct Drafted {
  uint32_t pos = 0, anchor = 0;
  float T = 0.0f;
  uint64_t seed = 0;
  draft_tree::TreeNodes chain;   // as the drafter chose them
  bool scored = false;           // its odds are the curve's; else the request's rate
};

struct Source {
  uint32_t kind = 0;               // its number
  std::unique_ptr<Drafter> d;
  DraftTable table;
  Curve curve{};
  std::vector<Rate> rate;
  std::vector<Drafted> drafted;
  std::vector<std::unique_ptr<draft_tree::Growing>> trees;   // a request's drafts with branches; null: its last offer was the chain
  std::vector<KeptRows> pending;   // follows put off
  std::vector<bool> took;          // the cards whose front has taken `pending`
  bool tabled = false;             // its tables are written
  std::vector<double> expect;
  std::vector<PassRows> rows;
  const Facts& f() const { return d->facts(); }
  const draft_tree::TreeNodes& offered(Request r) const { return trees.at(r) ? trees[r]->taken() : drafted.at(r).chain; }
};

// The candidates of a request's last draft as the source's curve reads their scores behind any of them.
class PairScores final : public draft_tree::Scores {
 public:
  PairScores(Source& x, Request r) : x_(x), r_(r), rb_(x.d->readback(r)) {}
  uint32_t id(uint32_t j, uint32_t c) const override { return rb_.cand[size_t(j) * x_.f().width + c]; }
  void odds(uint32_t j, uint32_t sender, double* out) override {
    const Drafted& d = x_.drafted[r_];
    const uint32_t width = x_.f().width;
    float scores[draft_tree::kMostCandidates];
    x_.d->scores_after(r_, j, sender, scores);
    RowOdds{x_.curve, width, rb_.unit, d.T, d.seed, d.pos}(j, rb_.cand + size_t(j) * width, scores, out);
  }

 private:
  Source& x_;
  Request r_;
  Readback rb_;
};

uint64_t mix(uint64_t h, uint64_t v) {
  for (int i = 0; i < 8; ++i) h = (h ^ ((v >> (8 * i)) & 0xff)) * 0x100000001b3ull;
  return h;
}

}  // namespace

struct SpeculationEngine::State {
  Cards& cards;
  std::vector<l0::Context*> ctx;
  std::vector<Taps*> taps;
  std::vector<Source> src;
  std::vector<std::vector<Candidates>> found;   // a card's candidates of a submission's passes, chained
  std::vector<Request> requests;

  // The draft behind a step.
  enum class At : uint8_t {
    None,
    Asked,    // for the next step
    Handed,   // to the conductor, with that step: on the cards behind the gate where the step took it
    Runs,     // the gate is open
  };
  struct Held {
    At at = At::None;
    uint32_t source = 0;
    bool empty = false;
    bool named = false;   // draft_behind() took it and neither go() nor drop() has come
    std::vector<Ask> asks;
    std::vector<Planned> plans;
    std::vector<KeptRows> most, kept;
    std::vector<Request> requests;
    std::function<void(uint32_t, std::vector<l0::CmdList*>&)> lists;
    std::function<Candidates(uint32_t)> cands;
  } held;

  State(Cards& c, std::span<l0::Context* const> x, std::span<Taps* const> t)
      : cards(c), ctx(x.begin(), x.end()), taps(t.begin(), t.end()), found(c.count()) {
    if (ctx.size() != c.count() || taps.size() != c.count() || taps.empty())
      throw std::invalid_argument("speculation: a context and the model's taps for every card of the copy");
  }

  uint32_t n_cards() const { return uint32_t(taps.size()); }
  Source& at(uint32_t source) {
    if (source >= src.size() || !src[source].d)
      throw std::invalid_argument("speculation: no drafter is loaded as source " + std::to_string(source));
    return src[source];
  }

  // ---- passes ----------------------------------------------------------------------------------------------------
  // The passes of the asks `of` on the source's lists; a step drafter's asks take a row each.
  std::vector<Planned> place(Source& s, std::span<const Ask> asks, std::span<const uint32_t> of) {
    const Facts& f = s.f();
    std::vector<DraftAsk> a;
    for (uint32_t i : of) {
      const Ask& k = asks[i];
      if (k.depth == 0 || k.depth > f.most)
        throw std::invalid_argument("speculation: " + std::string(f.name) + " drafts 1 to " + std::to_string(f.most) +
                                    " ids a request, not " + std::to_string(k.depth));
      a.push_back({k.request, f.stepwise ? 1 : f.whole_block ? s.table.deepest : k.depth + 1, 0});
    }
    std::vector<Planned> out;
    for (const DraftPass& p : draft_passes(s.table, a)) {
      Planned& pl = out.emplace_back();
      pl.list = p.list;
      pl.index = f.together ? uint32_t(out.size() - 1) : 0;
      for (const DraftBlock& b : p.blocks) {
        const Ask& k = asks[of[b.ask]];
        pl.blocks.push_back({k.request, b.row0, k.depth, k.pos, k.anchor, k.temperature, k.seed});
        pl.ask.push_back(of[b.ask]);
      }
    }
    return out;
  }
  std::vector<Planned> place(Source& s, std::span<const Ask> asks) {
    std::vector<uint32_t> of(asks.size());
    for (uint32_t i = 0; i < of.size(); ++i) of[i] = i;
    return place(s, asks, of);
  }

  // ---- follows put off -------------------------------------------------------------------------------------------
  bool any_pending() const {
    return std::ranges::any_of(src, [](const Source& s) { return s.d && !s.pending.empty(); });
  }
  void pending_requests(std::vector<Request>& out) const {
    for (const Source& s : src)
      if (s.d)
        for (const KeptRows& k : s.pending)
          if (std::ranges::find(out, k.request) == out.end()) out.push_back(k.request);
  }
  // Card `card`'s lists of every follow put off; once every card has taken them they are no longer put off.
  void take_front(uint32_t card, std::vector<l0::CmdList*>& out) {
    for (Source& s : src) {
      if (!s.d || s.pending.empty()) continue;
      if (!s.tabled) {
        s.d->follow(s.pending, s.pending, 0);
        s.tabled = true;
      }
      s.d->part(card).follow(s.pending, 0, out);
      s.took[card] = true;
      if (std::ranges::all_of(s.took, [](bool b) { return b; })) {
        s.pending.clear();
        s.tabled = false;
        s.took.assign(n_cards(), false);
      }
    }
  }
  // A request's keep of a step into `into`. A second keep of the same rows of the same step (a commit shortened
  // before anything else ran) takes the first one's place.
  static void keep(std::vector<KeptRows>& into, const KeptRows& k) {
    const auto same = std::ranges::find_if(into, [&](const KeptRows& o) {
      return o.request == k.request && o.list == k.list && o.row0 == k.row0 && o.pos == k.pos;
    });
    if (same == into.end()) {
      if (k.n != 0) into.push_back(k);
    } else if (k.n != 0) {
      same->n = k.n;
    } else {
      into.erase(same);
    }
  }
  void put_off(std::span<const KeptRows> keeps) {
    for (Source& s : src) {
      if (!s.d || !s.f().follows.lists) continue;
      for (const KeptRows& k : keeps) keep(s.pending, k);
    }
  }
  // Every follow put off, now.
  void flush() {
    if (!any_pending()) return;
    requests.clear();
    pending_requests(requests);
    const auto lists = [&](uint32_t card, std::vector<l0::CmdList*>& out) { take_front(card, out); };
    const auto none = [](uint32_t) { return Candidates{}; };
    cards.run({requests, lists, none});
  }

  // ---- a draft's stages ------------------------------------------------------------------------------------------
  // A card's candidates of the passes' stage, one behind the other.
  Candidates chain(Source& s, std::span<const Planned> plans, std::span<const uint32_t> of, uint32_t stage,
                   uint32_t card) {
    std::vector<Candidates>& v = found[card];
    v.clear();
    for (uint32_t p : of) v.push_back(s.d->part(card).found(plans[p].pass(), stage));
    for (size_t i = 0; i + 1 < v.size(); ++i) v[i].more = &v[i + 1];
    return v.empty() ? Candidates{} : v[0];
  }
  // Stage `stage` of the passes `of` as one submission: the follows put off in front, then each pass's list.
  void submit(Source& s, std::span<const Planned> plans, std::span<const uint32_t> of, uint32_t stage) {
    requests.clear();
    for (uint32_t p : of)
      for (const Block& b : plans[p].blocks) requests.push_back(b.request);
    pending_requests(requests);
    const auto lists = [&](uint32_t card, std::vector<l0::CmdList*>& out) {
      take_front(card, out);
      for (uint32_t p : of)
        if (l0::CmdList* l = s.d->part(card).list(plans[p].pass(), stage)) out.push_back(l);
    };
    const auto cands = [&](uint32_t card) { return chain(s, plans, of, stage, card); };
    cards.run({requests, lists, cands, s.f().stepwise ? stage + 1 : 0});
  }
  // One stage of the passes `of`: one submission for all where the kind's passes ride together, else one a pass.
  void stage_of(Source& s, std::span<const Planned> plans, std::span<const uint32_t> of, uint32_t stage) {
    if (s.f().together) return submit(s, plans, of, stage);
    for (const uint32_t p : of) submit(s, plans, {&p, 1}, stage);
  }
  // The stages from `from` on of the passes that have not ended (`done`).
  void stages(Source& s, std::span<const Planned> plans, std::vector<bool>& done, uint32_t from) {
    std::vector<uint32_t> of;
    for (uint32_t stage = from;; ++stage) {
      of.clear();
      for (uint32_t p = 0; p < plans.size(); ++p)
        if (!done[p]) of.push_back(p);
      if (of.empty()) return;
      if (stage >= s.f().stages)
        throw std::logic_error("speculation: a pass of " + std::string(s.f().name) + " has not ended after its " +
                               std::to_string(s.f().stages) + " stages");
      stage_of(s, plans, of, stage);
      for (uint32_t p : of) done[p] = s.d->joined(plans[p].pass(), stage);
    }
  }

  // ---- what a draft left -----------------------------------------------------------------------------------------
  void tell(const Drafted& d, Request r) {
    for (Taps* t : taps) t->drafted(r, d.pos, d.chain.ids);
  }
  static Drafted fresh(const Ask& k) {
    Drafted d;
    d.pos = k.pos;
    d.anchor = k.anchor;
    d.T = k.temperature;
    d.seed = k.seed;
    return d;
  }
  // A block drafter's readbacks of the asks into their offers.
  void read(Source& s, std::span<const Ask> asks) {
    const Facts& f = s.f();
    double odds[draft_tree::kMostCandidates];
    for (const Ask& k : asks) {
      const Readback rb = s.d->readback(k.request);
      Drafted& d = s.drafted.at(k.request) = fresh(k);
      s.trees.at(k.request).reset();
      const uint32_t n = std::min<uint32_t>({k.depth, rb.depth, uint32_t(rb.ids.size())});
      d.scored = f.width != 0 && rb.cand && rb.scores && rb.chosen.size() >= n;
      const RowOdds row{s.curve, f.width, rb.unit, d.T, d.seed, d.pos};
      for (uint32_t j = 0; j < n; ++j) {
        if (d.scored) row(j, rb.cand + size_t(j) * f.width, rb.scores + size_t(j) * f.width, odds);
        d.chain.follow(rb.ids[j], d.scored ? odds[rb.chosen[j]] : s.rate.at(k.request).at(j));
      }
      tell(d, k.request);
    }
  }

  void draft_block(Source& s, std::span<const Ask> asks) {
    const std::vector<Planned> plans = place(s, asks);
    common::round_count(common::RoundCount::Passes, uint32_t(plans.size()));
    // Passes that do not ride together run one after the other to their end: they share a place of the words and what
    // a stage leaves on the cards for the next.
    const size_t n = s.f().together ? plans.size() : 1;
    for (size_t p = 0; p < plans.size(); p += n) {
      const std::span<const Planned> of(plans.data() + p, n);
      for (const Planned& x : of) s.d->fill(x.pass(), false);
      std::vector<bool> done(n, false);
      stages(s, of, done, 0);
    }
    read(s, asks);
  }

  // A step drafter: a stage a draft, each over the requests that go on.
  void draft_steps(Source& s, std::span<const Ask> asks) {
    std::vector<Ask> at(asks.begin(), asks.end());   // each ask's next step: its position and the id it reads
    std::vector<bool> on(asks.size(), true);
    uint32_t deepest = 0;
    for (const Ask& k : asks) {
      s.drafted.at(k.request) = fresh(k);
      s.trees.at(k.request).reset();
      deepest = std::max(deepest, k.depth);
    }
    std::vector<uint32_t> of, all;
    for (uint32_t stage = 0; stage < deepest; ++stage) {
      of.clear();
      for (uint32_t i = 0; i < asks.size(); ++i)
        if (on[i] && asks[i].depth > stage) of.push_back(i);
      if (of.empty()) break;
      const std::vector<Planned> plans = place(s, at, of);
      common::round_count(common::RoundCount::Passes, uint32_t(plans.size()));
      const size_t n = s.f().together ? plans.size() : 1;   // as a block drafter's passes
      for (size_t p = 0; p < plans.size(); p += n) {
        const std::span<const Planned> now(plans.data() + p, n);
        for (const Planned& x : now) s.d->fill(x.pass(), false);
        all.resize(n);
        for (uint32_t x = 0; x < n; ++x) all[x] = x;
        stage_of(s, now, all, stage);
        for (const Planned& x : now) s.d->joined(x.pass(), stage);
      }
      for (uint32_t i : of) {
        const Drafter::Stepped st = s.d->stepped(asks[i].request);
        Drafted& d = s.drafted[asks[i].request];
        const double each = s.curve.measured(std::clamp(double(st.p), 0.0, 1.0));
        const double stand = (d.chain.odds.empty() ? 1.0 : d.chain.odds.back()) * each;
        if (stand < asks[i].stop_below) {
          on[i] = false;
          continue;
        }
        d.chain.follow(st.id, each);
        d.scored = true;
        ++at[i].pos;
        at[i].anchor = st.id;
      }
    }
    for (const Ask& k : asks) tell(s.drafted[k.request], k.request);
  }

  // ---- the draft behind a step -----------------------------------------------------------------------------------
  // The held draft given up: where it waits on the cards its tables are written with nothing in them, the gate is
  // opened and its end waited for. The rows its step kept follow in the front of the next submission: their taps
  // stand until the next step.
  void give_up() {
    Held& h = held;
    if (h.at == At::Asked) h.at = At::None;
    if (h.at != At::Handed) return;
    Source& s = src[h.source];
    const std::vector<KeptRows> kept = std::move(h.kept);
    h.kept.clear();
    if (!cards.held()) {
      h.at = At::None;
      put_off(kept);
      return;
    }
    if (s.f().follows.lists) s.d->follow(h.most, {}, 1);
    for (const Planned& p : h.plans) s.d->fill(p.pass(), true);
    h.empty = true;
    h.at = At::Runs;
    cards.open();
    put_off(kept);
    finish();
  }
  // A held draft ended: one that never ran is given up, one that runs is waited for and its later stages run.
  void finish() {
    Held& h = held;
    if (h.at == At::None) return;
    if (h.at != At::Runs) return give_up();
    h.at = At::None;
    cards.end();
    if (h.empty) return;
    Source& s = src[h.source];
    std::vector<bool> done(h.plans.size(), false);
    for (uint32_t p = 0; p < h.plans.size(); ++p) done[p] = s.d->joined(h.plans[p].pass(), 0);
    stages(s, h.plans, done, 1);
    read(s, h.asks);
  }
};

SpeculationEngine::SpeculationEngine(Cards& cards, std::span<l0::Context* const> ctx, std::span<Taps* const> taps)
    : s_(std::make_unique<State>(cards, ctx, taps)) {}
SpeculationEngine::~SpeculationEngine() = default;

// ---- load and unload ---------------------------------------------------------------------------------------------

uint32_t SpeculationEngine::load(const Kind& kind, const Load& load) {
  State& s = *s_;
  s.finish();
  s.flush();
  std::string why;
  if (!kind.fits(s.taps, load, &why))
    throw std::runtime_error("speculation: " + std::string(kind.name()) + " does not fit this model: " + why);
  const model::CrossingAsk ask = kind.crossings(s.taps, load);
  std::vector<model::CardSeat> own;
  if (!ask.landings.empty() || ask.events != 0) own = s.cards.crossings(ask);
  Source src;
  src.d = kind.make(s.ctx, s.taps, own, load);
  src.kind = kind.number();
  const Facts& f = src.f();
  if (f.logits) src.curve = Curve(1.0, Curve::kPlain);
  src.table = {s.n_cards(), f.passes.edge, f.passes.deepest, {}};
  for (const PassList& l : f.passes.lists) src.table.lists.push_back({l.rows, l.first, l.span, l.holds, l.deepest});
  if (const char* bad = draft_table_error(src.table))
    throw std::logic_error("speculation: " + std::string(f.name) + "'s lists are no table: " + bad);
  if (f.most == 0 || f.stages == 0 || f.key == 0 || f.width > 64)
    throw std::logic_error("speculation: " + std::string(f.name) +
                           " states no depth, no stage, no key or a row of more than 64 candidates");
  const uint32_t requests = s.taps[0]->requests();
  src.rate.assign(requests, {});
  src.drafted.assign(requests, {});
  src.trees.resize(requests);
  src.took.assign(s.n_cards(), false);
  const auto free = std::ranges::find_if(s.src, [](const Source& x) { return !x.d; });
  const uint32_t n = uint32_t(free - s.src.begin());
  if (free == s.src.end())
    s.src.push_back(std::move(src));
  else
    *free = std::move(src);
  s.cards.retap();
  return n;
}

void SpeculationEngine::unload(uint32_t source) {
  State& s = *s_;
  s.at(source);
  s.finish();
  s.flush();
  s.src[source] = Source{};
  s.cards.retap();
}

uint32_t SpeculationEngine::sources() const { return uint32_t(s_->src.size()); }
bool SpeculationEngine::loaded(uint32_t source) const { return source < s_->src.size() && s_->src[source].d; }
const Facts& SpeculationEngine::facts(uint32_t source) const { return s_->at(source).f(); }
uint32_t SpeculationEngine::kind(uint32_t source) const { return s_->at(source).kind; }
bool SpeculationEngine::reads_taps() const {
  return std::ranges::any_of(s_->src, [](const Source& x) {
    return x.d && (x.f().follows.lists || x.f().follows.every_row);
  });
}
size_t SpeculationEngine::bytes(uint32_t card) const {
  size_t n = 0;
  for (const Source& x : s_->src)
    if (x.d) n += x.d->part(card).bytes();
  return n;
}

// ---- the rounds --------------------------------------------------------------------------------------------------

std::span<const PassRows> SpeculationEngine::passes(uint32_t source, std::span<const Ask> asks) {
  Source& x = s_->at(source);
  x.rows.clear();
  if (asks.empty()) return x.rows;
  if (!x.f().stepwise) {
    for (const Planned& p : s_->place(x, asks)) {
      uint32_t depth = 0;
      for (const Block& b : p.blocks) depth = std::max(depth, b.depth);
      x.rows.push_back({x.table.lists[p.list].rows, uint32_t(p.blocks.size()), depth});
    }
    return x.rows;
  }
  uint32_t deepest = 0;
  for (const Ask& k : asks) deepest = std::max(deepest, k.depth);
  std::vector<uint32_t> of;
  for (uint32_t stage = 0; stage < deepest; ++stage) {
    of.clear();
    for (uint32_t i = 0; i < asks.size(); ++i)
      if (asks[i].depth > stage) of.push_back(i);
    for (const Planned& p : s_->place(x, asks, of))
      x.rows.push_back({x.table.lists[p.list].rows, uint32_t(p.blocks.size()), 1});   // a stage drafts one id a request
  }
  return x.rows;
}

std::span<const double> SpeculationEngine::expect(uint32_t source, Request r) {
  Source& x = s_->at(source);
  x.rate.at(r).chain(x.f().most, x.expect);
  return x.expect;
}

void SpeculationEngine::draft(uint32_t source, std::span<const Ask> asks) {
  State& s = *s_;
  Source& x = s.at(source);
  s.finish();
  if (asks.empty()) return;
  if (x.f().stepwise)
    s.draft_steps(x, asks);
  else
    s.draft_block(x, asks);
}

bool SpeculationEngine::draft_behind(uint32_t source, std::span<const Ask> asks) {
  State& s = *s_;
  Source& x = s.at(source);
  s.finish();
  const Facts& f = x.f();
  if (asks.empty() || f.stepwise || f.held_passes == 0) return false;
  std::vector<Planned> plans = s.place(x, asks);
  // passes that do not ride together share a place of their words: only one of them can wait at the gate
  if (plans.size() > f.held_passes || (plans.size() > 1 && !f.together)) return false;
  State::Held& h = s.held;
  h.at = State::At::Asked;
  h.named = true;
  h.source = source;
  h.empty = false;
  h.asks.assign(asks.begin(), asks.end());
  h.plans = std::move(plans);
  h.most.clear();
  h.kept.clear();
  return true;
}

void SpeculationEngine::step(std::span<const KeptRows> most) {
  State& s = *s_;
  State::Held& h = s.held;
  if (h.at == State::At::Runs || h.at == State::At::Handed) s.finish();
  if (h.at != State::At::Asked) return;
  h.most.assign(most.begin(), most.end());
  h.requests.clear();
  for (const Ask& k : h.asks) h.requests.push_back(k.request);
  for (const KeptRows& k : h.most)
    if (std::ranges::find(h.requests, k.request) == h.requests.end()) h.requests.push_back(k.request);
  // Behind the gate, in the order they run: the follow of the rows this step keeps, then the draft's first stage.
  State* const sp = &s;
  h.lists = [sp](uint32_t card, std::vector<l0::CmdList*>& out) {
    State::Held& hh = sp->held;
    Source& x = sp->src[hh.source];
    if (x.f().follows.lists) x.d->part(card).follow(hh.most, 1, out);
    for (const Planned& p : hh.plans)
      if (l0::CmdList* l = x.d->part(card).list(p.pass(), 0)) out.push_back(l);
  };
  h.cands = [sp](uint32_t card) {
    State::Held& hh = sp->held;
    std::vector<uint32_t> all(hh.plans.size());
    for (uint32_t p = 0; p < all.size(); ++p) all[p] = p;
    return sp->chain(sp->src[hh.source], hh.plans, all, 0, card);
  };
  h.at = State::At::Handed;
  s.cards.hold({h.requests, h.lists, h.cands});
}

void SpeculationEngine::go(std::span<const Ask> asks) {
  State& s = *s_;
  State::Held& h = s.held;
  if (!std::exchange(h.named, false)) throw std::logic_error("speculation: no draft waits behind a step");
  const uint32_t source = h.source;
  const auto again = [&] {
    common::round_count(common::RoundCount::Again, uint32_t(h.plans.size()));
    draft(source, asks);
  };
  if (h.at != State::At::Handed) return again();   // a chat saved, reset or restored since has ended it
  Source& x = s.src[source];
  bool same = asks.size() == h.asks.size();
  for (size_t i = 0; same && i < asks.size(); ++i)
    same = asks[i].request == h.asks[i].request && asks[i].depth == h.asks[i].depth;
  if (!same || !s.cards.held()) {   // the step did not take it, or the asks are others: drafted now
    s.give_up();
    return again();
  }
  h.asks.assign(asks.begin(), asks.end());
  for (Planned& p : h.plans)
    for (size_t b = 0; b < p.blocks.size(); ++b) {
      const Ask& k = asks[p.ask[b]];
      p.blocks[b].pos = k.pos;
      p.blocks[b].anchor = k.anchor;
      p.blocks[b].temperature = k.temperature;
      p.blocks[b].seed = k.seed;
    }
  try {
    if (x.f().follows.lists) x.d->follow(h.most, h.kept, 1);
    for (const Planned& p : h.plans) x.d->fill(p.pass(), false);
  } catch (...) {   // a table that cannot be written: the lists run with nothing in them
    s.give_up();
    throw;
  }
  h.kept.clear();
  h.at = State::At::Runs;
  common::round_count(common::RoundCount::Passes, uint32_t(h.plans.size()));
  s.cards.open();
}

void SpeculationEngine::drop() {
  s_->held.named = false;
  s_->give_up();
}

void SpeculationEngine::ends_waiting() { s_->finish(); }

draft_tree::Growing* SpeculationEngine::grows(uint32_t source, Request r, uint32_t nodes) {
  State& s = *s_;
  Source& x = s.at(source);
  s.finish();
  const Drafted& d = x.drafted.at(r);
  std::unique_ptr<draft_tree::Growing>& tree = x.trees.at(r);
  tree.reset();
  if (nodes == 0 || !x.f().pairs || !d.scored) return nullptr;
  tree = std::make_unique<draft_tree::Growing>(d.anchor, nodes, d.chain.size(), x.f().width,
                                               std::make_unique<PairScores>(x, r), d.chain.ids);
  return tree.get();
}

draft_tree::DraftTree SpeculationEngine::offer(uint32_t source, Request r, uint32_t nodes) {
  if (draft_tree::Growing* const tree = grows(source, r, nodes)) {
    tree->whole();
    return tree->take(true).tree();
  }
  return s_->at(source).drafted.at(r).chain.tree();
}

void SpeculationEngine::checked(uint32_t source, Request r, std::span<const uint8_t> verified,
                                std::span<const uint8_t> stood) {
  Source& x = s_->at(source);
  const Drafted& d = x.drafted.at(r);
  const draft_tree::TreeNodes& t = x.offered(r);
  const auto stands = [&](uint8_t n) { return std::ranges::contains(stood, n); };
  std::vector<uint32_t> depth(t.size());
  uint32_t deepest = 0;
  for (const uint8_t n : verified) {
    const uint8_t parent = t.parent.at(n);
    depth[n] = parent == draft_tree::kRoot ? 1 : depth[parent] + 1;
    deepest = std::max(deepest, depth[n]);
    if (d.scored && (parent == draft_tree::kRoot || stands(parent)))   // else its sender was not the model's id
      x.curve.observe(t.given[n], stands(n));
  }
  for (uint32_t j = 0; j < deepest && j <= stood.size(); ++j)   // up to and with the first depth at which none stood
    x.rate[r].observe(j, j < stood.size());
}

// ---- the card engine ---------------------------------------------------------------------------------------------

void SpeculationEngine::front(uint32_t card, std::vector<l0::CmdList*>& lists, std::vector<Request>& also) {
  State& s = *s_;
  if (card == 0 && s.held.at == State::At::Runs) s.finish();
  s.pending_requests(also);
  s.take_front(card, lists);
}

void SpeculationEngine::behind(uint32_t card, const model::ListKey& list, uint32_t rows,
                               std::vector<l0::CmdList*>& lists) {
  for (Source& x : s_->src)
    if (x.d && x.f().follows.every_row) x.d->part(card).behind(list, rows, lists);
}

void SpeculationEngine::kept(std::span<const KeptRows> keeps, bool defer) {
  State& s = *s_;
  State::Held& h = s.held;
  // The model's Keep list puts a path's rows in order. Where it does not wait at the gate itself it can only ride behind
  // what does: the draft there runs with nothing in it, and go() drafts as after a step that did not take it.
  if (h.at == State::At::Handed && s.cards.held() && !s.cards.orders_paths() && std::ranges::any_of(keeps, &KeptRows::moved)) {
    s.give_up();
    h.at = State::At::Handed;
  }
  if (h.at == State::At::Handed && s.cards.held()) {   // the step the draft waits behind: its follow is at the gate
    for (const KeptRows& k : keeps) State::keep(h.kept, k);
    return;
  }
  s.put_off(keeps);
  if (!defer) s.flush();
}

void SpeculationEngine::settle() {
  s_->finish();
  s_->flush();
}

void SpeculationEngine::record_keep(uint32_t card, const model::ListKey& list, l0::CmdList& into) {
  for (Source& x : s_->src)
    if (x.d && x.f().follows.in_keep) x.d->part(card).record_keep(list, into);
}

// ---- a chat ------------------------------------------------------------------------------------------------------

void SpeculationEngine::reset(Request r) {
  State& s = *s_;
  s.finish();
  for (Source& x : s.src) {
    if (!x.d) continue;
    std::erase_if(x.pending, [&](const KeptRows& k) { return k.request == r; });
    for (uint32_t c = 0; c < s.n_cards(); ++c) x.d->part(c).reset(r, s.cards.now(c));
    x.rate.at(r) = {};
    x.drafted.at(r) = {};
    x.trees.at(r).reset();
  }
}

void SpeculationEngine::restoring(Request r) {
  State& s = *s_;
  s.finish();
  for (Source& x : s.src) {
    if (!x.d) continue;
    std::erase_if(x.pending, [&](const KeptRows& k) { return k.request == r; });
    x.rate.at(r) = {};
    x.drafted.at(r) = {};
    x.trees.at(r).reset();
  }
}

void SpeculationEngine::lost(Request r) {
  const auto its = [&](const KeptRows& k) { return k.request == r; };
  for (Source& x : s_->src) std::erase_if(x.pending, its);
  std::erase_if(s_->held.kept, its);
}

size_t SpeculationEngine::state_bytes() const {
  size_t n = 0;
  for (const Source& x : s_->src)
    if (x.d) n += x.f().chat_bytes;
  return n;
}
size_t SpeculationEngine::kv_row_bytes() const {
  size_t n = 0;
  for (const Source& x : s_->src)
    if (x.d) n += x.f().kv_row_bytes;
  return n;
}

void SpeculationEngine::state_pieces(Request r, uint32_t card, uint32_t pos, size_t at, bool load, bool snapshot,
                                     std::vector<mnemosyne::CopyPiece>& out) {
  for (Source& x : s_->src) {
    if (!x.d) continue;
    if (x.f().chat_bytes != 0) x.d->part(card).state_pieces(r, pos, at, load, snapshot, out);
    at += x.f().chat_bytes;
  }
}

void SpeculationEngine::kv_pieces(Request r, uint32_t card, uint32_t begin, uint32_t end, size_t at, bool load,
                                  std::vector<mnemosyne::CopyPiece>& out) {
  for (Source& x : s_->src) {
    if (!x.d) continue;
    if (x.f().kv_row_bytes != 0) x.d->part(card).kv_pieces(r, begin, end, at, load, out);
    at += x.f().kv_row_bytes * size_t(end - begin);
  }
}

uint64_t SpeculationEngine::key() const {
  uint64_t h = 0;
  for (const Source& x : s_->src)
    if (x.d && (x.f().chat_bytes != 0 || x.f().kv_row_bytes != 0))
      h = mix(h == 0 ? 0xcbf29ce484222325ull : h, x.f().key);
  return h;
}

// ---- the prompt pass ---------------------------------------------------------------------------------------------

SpeculationEngine::Staged SpeculationEngine::staged(uint32_t base, uint32_t n, uint32_t snap, uint32_t reach) const {
  uint32_t window = 0;
  for (const Source& x : s_->src)
    if (x.d && !x.f().stepwise) window = std::max(window, x.f().window);
  const uint64_t end = uint64_t(base) + n;
  if (window == 0) return {uint32_t(end), 0};
  const uint64_t to = snap ? snap : std::max<uint64_t>(end, reach);
  const uint64_t from = std::min(end, to > window ? std::max<uint64_t>(base, to - window) : base);
  return {uint32_t(from), uint32_t(end - from)};
}

void SpeculationEngine::record_prompt(uint32_t card, const PromptTaps& taps, l0::CmdList& into, void* scratch,
                                      size_t scratch_bytes) {
  std::vector<Bytes> over;
  for (Source& x : s_->src) {
    if (!x.d || x.f().stepwise || x.f().window == 0) continue;
    over.clear();
    x.d->part(card).overwrites(taps, over);
    for (const Bytes& b : over) s_->cards.saved(card, b.base, b.bytes);
    x.d->part(card).record_prompt(taps, into, scratch, scratch_bytes);
  }
}

void SpeculationEngine::points_over() {
  for (Source& x : s_->src)
    for (uint32_t c = 0; x.d && c < s_->n_cards(); ++c) x.d->part(c).points_over();
}

}  // namespace mqb::speculation
