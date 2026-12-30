#include "mqb/prefill/xmx_caesar.h"

#include <algorithm>
#include <array>
#include <bit>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mqb::prefill {

using Fiber = fiber::UbersMeerFiber;

namespace {

// A run's rows out of the cards' host memory: the hidden rows card 0's, each logit that of the card that holds its id.
RunRead taken(const Reads& asked, std::span<const PromptUnits::ReadOut> cards, const Embedding& from) {
  const auto rows = [&](const uint16_t* at, size_t n) {
    if (n != 0 && !at) throw std::logic_error("xmx: rows were asked for and the units name none");
    return n == 0 ? std::vector<uint16_t>() : std::vector<uint16_t>(at, at + n * from.hidden);
  };
  RunRead out;
  out.hidden = rows(cards[0].hidden, asked.hidden.size());
  out.prefix = rows(cards[0].prefix, asked.prefix);
  for (size_t h = 0, at = 0; h < asked.head.size(); ++h) {
    const std::span<const uint32_t> ids = asked.head_ids.empty() ? std::span<const uint32_t>() : asked.head_ids[h];
    const size_t n = ids.empty() ? from.vocab : ids.size();
    for (size_t j = 0; j < n; ++j, ++at) {
      const uint32_t id = ids.empty() ? uint32_t(j) : ids[j];
      const auto holds = std::ranges::find_if(
          cards, [&](const PromptUnits::ReadOut& c) { return c.logits && id >= c.first && id - c.first < c.ids; });
      if (holds == cards.end()) throw std::logic_error("xmx: no card holds the logit of id " + std::to_string(id));
      out.logits.push_back(holds->logits[at]);
    }
  }
  return out;
}

// A unit's numbers to five binary digits: prompts of nearly the same length have one order, found once.
Unit rounded(Unit u) {
  const auto top = [](uint64_t v) {
    const int below = std::max(int(std::bit_width(v)) - 5, 0);
    return v >> below << below;
  };
  u.macs = top(u.macs), u.bytes = top(u.bytes), u.sends = top(u.sends), u.holds = top(u.holds);
  return u;
}

}  // namespace

struct XMXCaesar::State {
  Copy& copy;
  Cut cut;
  Split split;
  Pass pass;
  Room room{};
  Facts facts{};
  Plan plan{};
  Fiber::WalkStop stop{};          // the walk's own; a test's for the next call
  Fiber::WalkStop next_stop{};
  std::vector<uint32_t> heads{};   // the requests whose prompt ended in a call and whose head nobody has asked for
  bool pending = false;            // lists that did not end are waited for again before the next call
  bool undropped = false;          // ... and what the units staged for that call is let go behind them
  // The walks' orders. A walk is known by its chunks' units at each of the Cuts, each list of units kept once.
  std::map<std::vector<Unit>, uint32_t> lists{};
  std::map<std::vector<uint32_t>, Order> orders{};
  const Order& ordered(std::span<Chunk> chunks) {
    std::array<std::vector<std::vector<Unit>>, kCuts> forms;
    std::vector<uint32_t> key;
    for (uint32_t f = 0; f < kCuts; ++f)
      for (Chunk& ch : chunks) {
        ch.cuts = Cuts(f);
        std::vector<Unit>& units = forms[f].emplace_back(copy.units(0).units(ch));
        std::ranges::transform(units, units.begin(), rounded);
        key.push_back(lists.try_emplace(units, uint32_t(lists.size())).first->second);
      }
    const auto [at, fresh] = orders.try_emplace(std::move(key));
    if (fresh) at->second = order(forms, cut.lanes);
    for (Chunk& ch : chunks) ch.cuts = at->second.cuts;
    return at->second;
  }
  // Behind an error: the lists go on and are waited for. True: they have ended.
  bool let_go() {
    if (pending && copy.lists().release() && copy.lists().ended()) pending = false;
    return !pending;
  }
};

XMXCaesar::XMXCaesar(Copy& copy, Cut cut, Split split, Pass pass)
    : s_(new State{copy, std::move(cut), std::move(split), pass}) {
  if (copy.embedding().vocab == 0) throw std::logic_error("xmx: a copy that does not say what its ids are read from");
  s_->room = copy.units(0).room(pass);
  for (uint32_t r = 1; r < copy.cards(); ++r)
    if (copy.units(r).room(pass) != s_->room)
      throw std::logic_error("xmx: the cards' prompt units differ in what a chunk holds");
  if (s_->cut.joined && s_->room.image && s_->room.images < s_->cut.lanes)
    throw std::logic_error("xmx: joined chunks need an image of the state for every chunk in flight");
  s_->facts = prefill::facts(s_->cut, s_->room);
}
XMXCaesar::~XMXCaesar() = default;

const Facts& XMXCaesar::facts() const { return s_->facts; }
const Plan& XMXCaesar::last_plan() const { return s_->plan; }
void XMXCaesar::stop_next(const Fiber::WalkStop& stop) { s_->next_stop = stop; }

std::string XMXCaesar::refused(std::span<const uint32_t> prompt, const media_tower::Placed* media) const {
  return prefill::refused(prompt, 0, /*last=*/true, media, s_->copy.embedding());
}

std::shared_ptr<void> XMXCaesar::expect(std::span<const uint32_t> prompt, uint32_t from) {
  return s_->copy.units(0).expect(prompt, from, s_->facts.most_rows);
}

Read XMXCaesar::read(const Call& call) {
  State& s = *s_;
  Copy& c = s.copy;
  const uint32_t cards = c.cards();
  const size_t K = call.runs.size();

  std::vector<RunAt> at(K);
  for (size_t k = 0; k < K; ++k) {
    const Run& r = call.runs[k];
    at[k] = {r.request, c.pos(r.request), uint32_t(r.ids.size()), r.reach, r.cut_from, r.cut_end, r.to_read,
             r.last, r.snaps, r.whole()};
  }
  const PlanAsk ask{at, s.pass, cards, s.room, call.rows, c.window(), c.max_len()};
  if (const std::string why = prefill::refused(ask, s.cut); !why.empty()) throw std::invalid_argument("a prompt call: " + why);
  const Embedding from = c.embedding();
  for (size_t k = 0; k < K; ++k) {
    std::string why = prefill::refused(call.runs[k].ids, at[k].pos, at[k].last, c.media(at[k].request), from);
    if (why.empty()) why = prefill::refused(call.runs[k], s.room, from.vocab);
    if (!why.empty()) throw Refused(Refused::By::Ids, at[k].request, why);
  }
  if (!s.let_go()) c.fail("the prompt pass's lists did not end");   // a failed call's
  if (std::exchange(s.undropped, false))
    for (uint32_t r = 0; r < cards; ++r) c.units(r).dropped();
  // every run's committed rows into its state and its pages, before the call reads or writes either
  for (const Run& r : call.runs) c.flush(r.request);
  for (size_t k = 0; k < K; ++k) c.reserve(at[k].request, std::max(at[k].pos + at[k].n, at[k].reach));
  for (const Run& r : call.runs) std::erase(s.heads, r.request);
  s.plan = plan(ask, s.cut, s.split);
  std::vector<const Order*> orders;   // by walk
  for (const Walk& w : s.plan.walks) orders.push_back(&s.ordered(std::span(s.plan.chunks).subspan(w.chunk0, w.chunks)));
  const Plan& p = s.plan;

  // The requests are lost. What the units staged is let go once no list runs over it any more: now, or before the
  // next call where the lists did not end within the bound.
  const auto lose = [&] {
    if (s.pending) s.undropped = true;
    for (uint32_t r = 0; !s.pending && r < cards; ++r) c.units(r).dropped();
    for (const Run& r : call.runs) c.lose(r.request);
  };
  uint32_t begun = 0;
  try {
    for (; begun < cards; ++begun) c.units(begun).begin(p, call.runs);
  } catch (...) {   // a call the first card refuses leaves the requests as they were
    for (uint32_t r = 0; r <= begun; ++r) c.units(r).dropped();
    if (begun > 0)
      for (const Run& r : call.runs) c.lose(r.request);
    throw;
  }

  for (size_t k = 0; k < K; ++k)   // rows left out of a drafter's memory: it starts empty, once every card took the call
    if (ask.window != 0 && p.tap_from[k] != at[k].pos && p.tap_from[k] != at[k].pos + at[k].n)
      c.reset_taps(at[k].request);

  using At = Fiber::Exchange::At;
  Fiber::Exchange& x = c.exchange();
  Fiber::Lists& lists = c.lists();
  s.stop = std::exchange(s.next_stop, {});
  x.stop_at(&s.stop);
  uint32_t ran_chunks = 0;   // the plan's chunks that ran, in order
  bool stopped = false, cut_short = false;
  std::vector<PromptUnits::ReadOut> handed(K * cards);   // by run and card
  // Card `r`'s units of a chunk are recorded: the drafters' launches for its staged rows there, and the rows its runs
  // hand back.
  const auto behind_units = [&](uint32_t r, const Chunk& ch) {
    for (const Part& t : ch.parts) {
      if (t.tap0 < t.rows)
        c.record_taps(r, t.request, t.pos + t.tap0, t.rows - t.tap0, t.snap ? t.pos + t.rows : 0,
                      c.units(r).staged(ch, t));
      if (const Reads& asked = call.runs[t.run].reads; asked.any()) handed[t.run * cards + r] = c.units(r).read(ch, t, asked);
    }
  };
  std::vector<uint32_t> in_place;   // requests whose state a save reads where it lives: the next walk writes it
  // A chunk has ended on every card: the host's step, then its snapshot points.
  const auto land = [&](const Chunk& ch) {
    if (!ch.lands) return;
    for (uint32_t r = 0; r < cards; ++r) c.units(r).landed(ch);
    if (call.stored)
      for (const Part& t : ch.parts)
        if (t.snap) {
          c.storing(t.request, t.image);
          if (!t.image) in_place.push_back(t.request);
          call.stored(t.request, t.pos + t.rows);
        }
  };
  try {
    for (uint32_t w = 0; w < p.walks.size() && !stopped && !cut_short; ++w) {
      const Walk wk = p.walks[w];
      const Chunk* const chunks = p.chunks.data() + wk.chunk0;
      for (const uint32_t request : std::exchange(in_place, {})) c.stored_wait(request);
      lists.prepare(Fiber::Exchange::events(x.shape(), wk.chunks), c.timeout_ns());
      s.pending = true;
      std::function<void(uint32_t, uint32_t, At&)> tail;
      if (c.units(0).tails(p, w)) tail = [&](uint32_t card, uint32_t h, At& a) { c.units(card).tail(chunks[h], a); };
      const uint32_t ran = x.walk(
          wk.chunks, orders[w]->steps,
          [&](uint32_t card, uint32_t h, uint32_t unit, At& a) {
            if (unit == 0)   // what it writes over of a request's state: no save reads it any more
              if (const PromptUnits::Image im = c.units(card).image(chunks[h]); im.base) c.image_free(card, im.base, im.bytes);
            const bool more = c.units(card).unit(chunks[h], unit, a);
            if (!more && !tail) behind_units(card, chunks[h]);   // before the chunk's end: its saves read what they leave
            return more;
          },
          [&](uint32_t h) {
            for (uint32_t r = 0; r < cards; ++r) c.units(r).recorded(chunks[h]);
            if (s.cut.joined) {
              const auto wait_end = [&](uint32_t chunk) {
                for (uint32_t r = 0; r < cards; ++r)
                  if (!lists.host_wait(x.done_event(chunk, r)))
                    c.fail("a prompt chunk did not end within the call's bound");
              };
              // The chunk whose lane this one took has ended, at no cost: so no more than two walks of the lanes are
              // ever recorded ahead of the cards, and what a model stages a chunk stays bounded.
              if (h >= x.shape().lanes) wait_end(h - x.shape().lanes);
              // The host's step for this chunk runs beside the chunks behind it.
              if (chunks[h].lands) {
                wait_end(h);
                land(chunks[h]);
                c.points_over();
              }
            }
            if (h + 1 < wk.chunks && call.stop && call.stop()) {
              stopped = true;
              return false;
            }
            return true;
          },
          tail);
      for (uint32_t h = 0; tail && h < ran; ++h)
        for (uint32_t r = 0; r < cards; ++r) behind_units(r, chunks[h]);   // behind the tails, which read the chunks' scratch
      if (!lists.ended()) c.fail("the prompt pass did not finish within the call's bound");
      s.pending = false;
      if (!s.cut.joined)
        for (uint32_t h = 0; h < ran; ++h) land(chunks[h]);
      c.points_over();
      for (uint32_t r = 0; r < cards; ++r) c.units(r).walked(p, w, ran);
      ran_chunks += ran;
      if (ran < wk.chunks && !stopped) cut_short = true;   // a test's stop inside the walk
      if (!stopped && !cut_short && w + 1 < p.walks.size() && call.stop && call.stop()) stopped = true;
    }
  } catch (...) {
    // whatever leaves a walk leaves chunks in flight over the requests' state: it is lost
    s.let_go();
    lose();
    throw;
  }
  Read out;
  out.rows.assign(K, 0);
  if (cut_short) {
    lose();
    out.lost = true;
    return out;
  }
  for (uint32_t i = 0; i < ran_chunks; ++i)
    for (const Part& t : p.chunks[i].parts) out.rows[t.run] += t.rows;
  try {
    s.pending = true;   // what the cards append to their prompt lists behind the walk
    for (uint32_t r = 0; r < cards; ++r) c.units(r).end(p, out.rows);
    if (!lists.ended()) c.fail("the prompt pass's last lists did not finish within the call's bound");
    s.pending = false;
  } catch (...) {   // the rows are written and no request stands at them
    s.let_go();
    lose();
    throw;
  }
  out.reads.resize(K);
  for (size_t k = 0; k < K; ++k) {
    const Run& r = call.runs[k];
    if (out.rows[k] != r.ids.size()) continue;
    if (r.last) s.heads.push_back(r.request);
    if (r.reads.any()) out.reads[k] = taken(r.reads, std::span(handed).subspan(k * cards, cards), from);
  }
  return out;
}

uint32_t XMXCaesar::head(uint32_t request) {
  State& s = *s_;
  if (std::erase(s.heads, request) == 0)
    throw std::logic_error("xmx: request " + std::to_string(request) + " has no prompt that just ended");
  try {
    s.pending = true;
    for (uint32_t r = 0; r < s.copy.cards(); ++r) s.copy.units(r).head(request);
    if (!s.copy.lists().ended()) s.copy.fail("a prompt's head did not finish within the call's bound");
    s.pending = false;
    return s.copy.joined_head(request);
  } catch (...) {   // its prompt is read and its first id never comes: it is read again
    s.let_go();
    s.copy.lose(request);
    throw;
  }
}

std::vector<XMXCaesar::WarmCall> XMXCaesar::warm_calls() const {
  const State& s = *s_;
  const PlanAsk ask{{}, s.pass, s.copy.cards(), s.room, 0, s.copy.window(), s.copy.max_len()};
  std::vector<WarmCall> calls;
  const uint32_t one = split_call(ask, s.cut, s.split, 1, 1);
  if (one == 0) return calls;
  calls.push_back({1, one});
  if (s.cut.lanes > 1)
    if (const uint32_t two = split_call(ask, s.cut, s.split, 1, 2); two > one) calls.push_back({1, two});
  if (s.facts.requests > 1 && s.room.requests > 1)
    if (const uint32_t shared = split_call(ask, s.cut, s.split, 2, 1); shared != 0) calls.push_back({2, shared});
  return calls;
}

void XMXCaesar::warm(std::span<const uint32_t> requests, uint32_t rows) {
  const uint32_t n = uint32_t(requests.size());
  const std::vector<uint32_t> ids(rows, 0);
  std::vector<Run> runs;
  for (uint32_t k = 0; k < n; ++k)
    runs.push_back({.request = requests[k], .ids = std::span(ids).first(start_share(rows, n, k)), .last = true});
  read(Call{.runs = runs});
  for (const uint32_t r : requests) head(r);
}

}  // namespace mqb::prefill
