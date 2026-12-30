#include "mqb/berghain/round.h"

#include <algorithm>
#include <exception>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <utility>

#include "common/round_parts.h"
#include "mqb/draft_tree/path.h"
#include "mqb/draft_tree/rows.h"

namespace mqb::berghain {

namespace {
double promised(std::span<const double> odds) { return std::accumulate(odds.begin(), odds.end(), 0.0); }   // ids
}  // namespace

Round::Round(Cards& cards, Drafters& drafters, Prompts& prompts, Clock& clock, Rules rules)
    : cards_(cards), drafters_(drafters), prompts_(prompts), clock_(clock), rules_(rules),
      book_(cards.facts(), drafters.sources(), prompts.facts()), planner_(book_, rules.plain_share), reader_(book_),
      copy_(cards.facts().requests), ledger_(cards.facts().requests) {
  for (const SourceFacts& s : book_.sources()) window_ = std::max(window_, s.window);
  for (const ListFacts& l : book_.cards().lists) copy_rows_ = std::max(copy_rows_, (l.run != 0 ? l.run : l.rows) - 1);
  sure_.assign(copy_rows_, 1.0);
}

void Round::begin(Request r, std::span<const uint32_t> prompt, Past* past) {
  planner_.reset(r);
  ledger_.reset(r);
  if (rules_.copies) copy_.begin(r, prompt, past);
}

void Round::pend(Request r, uint32_t id, bool instead) {
  cards_.set_pending(r, id);
  if (instead) copy_.instead(r, id);
  else copy_.wrote(r, {&id, 1});
}

template <class F>
bool Round::call(F&& f) {
  try {
    f();
    return true;
  } catch (const std::exception& e) {
    bool took = false;
    for (Outcome& o : out_)
      if (!o.lost && cards_.lost(o.request)) took = o.lost = true;
    if (!took) throw;
    failure_ = e.what();
    return false;
  }
}

void Round::alive(std::span<const Writing> writing) {
  on_.clear();
  for (uint32_t i = 0; i < writing.size(); ++i)
    if (!out_[i].lost) on_.push_back(i);
  std::ranges::sort(on_, {}, [&](uint32_t i) { return writing[i].request; });
}

void Round::alive(std::span<const Writing> writing, std::span<const uint32_t> among) {
  alive(writing);
  std::erase_if(on_, [&](uint32_t i) { return !std::ranges::contains(among, i); });
}

bool Round::rides(std::span<const Writing> writing) const {
  const std::vector<uint32_t> one(on_.size(), 1);
  std::vector<uint32_t> room;
  for (const uint32_t i : on_) room.push_back(cards_.room(writing[i].request));
  return book_.list(shape(writing), false, one, room).list >= 0;
}

std::vector<Round::Part> Round::parts(std::span<const Writing> writing) {
  parted_ = false;
  std::vector<Part> all;
  if (on_.empty()) return all;
  if (rides(writing)) return {on_};
  Part left = on_;
  std::vector<Book::Stand> stand;
  while (!left.empty()) {
    stand.clear();
    for (const uint32_t i : left) {
      const Request r = writing[i].request;
      stand.push_back({.pos = cards_.pos(r), .room = cards_.room(r), .in_order = cards_.in_order(r)});
    }
    const std::vector<uint32_t> take = book_.together(stand);
    if (take.empty())
      throw std::logic_error("Round: no list takes a row of request " + std::to_string(writing[left[0]].request));
    Part& part = all.emplace_back();
    for (const uint32_t k : take) part.push_back(left[k]);
    std::erase_if(left, [&](uint32_t x) { return std::ranges::contains(part, x); });
  }
  parted_ = all.size() > 1;
  planner_.parts();
  for (const Part& p : all) {
    on_ = p;
    std::vector<Request> of;
    for (const uint32_t x : p) of.push_back(writing[x].request);
    if (parted_) planner_.part(of, shape(writing));
  }
  return all;
}

Book::Shape Round::shape(std::span<const Writing> writing) const {
  Book::Shape s{.requests = uint32_t(on_.size()), .parted = parted_};
  uint64_t sum = 0;
  for (const uint32_t i : on_) {
    const uint32_t pos = cards_.pos(writing[i].request);
    sum += pos;
    s.deepest = std::max(s.deepest, pos);
  }
  if (on_.empty()) return s;
  s.depth = uint32_t(sum / on_.size());
  s.one_in_order = on_.size() == 1 && cards_.in_order(writing[on_[0]].request);
  return s;
}

uint32_t Round::draw(Sampler* sampler, uint32_t row, uint32_t best) {
  if (!sampler) return best;
  if (const std::optional<uint32_t> id = sampler->draw(cards_.row(row))) return *id;
  logits_.resize(book_.cards().vocab);
  cards_.read_row(row, logits_);
  return sampler->draw_whole(logits_);
}

// The draft that waits behind the last verify runs where every request it was made for is still here; else it is
// given up.
bool Round::take_held(std::span<const Writing> writing, Planner::Mode mode) {
  if (held_.source < 0) return false;
  bool all = !on_.empty() && mode == Planner::Mode::Draft;
  for (DraftAsk& a : held_.asks) {
    const auto w = std::ranges::find(on_, a.request, [&](uint32_t i) { return writing[i].request; });
    all = all && w != on_.end() && a.depth < cards_.room(a.request);
    if (!all) break;
    a.pos = cards_.pos(a.request);
    a.anchor = cards_.pending(a.request);
  }
  if (!all) {
    held_ = {};
    call([&] { drafters_.drop(); });
    return false;
  }
  if (call([&] { drafters_.go(held_.asks); })) return true;
  held_ = {};
  return false;
}

void Round::read(std::span<const Writing> writing, std::span<const Reading> reading,
                 const std::function<bool()>& stop, bool& owed) {
  std::vector<Reading> prompts;
  std::vector<uint32_t> pos, at;
  for (uint32_t i = 0; i < reading.size(); ++i) {
    if (out_[writing.size() + i].lost) continue;
    prompts.push_back(reading[i]);
    pos.push_back(cards_.pos(reading[i].request));
    at.push_back(uint32_t(writing.size()) + i);
  }
  const Reader::Call c = reader_.plan(prompts, pos, writing);
  if (c.runs.empty()) return;
  owed = c.owed;
  const auto refuse = [&](uint32_t k, Refused::By by, const char* why) {
    out_[at[c.prompt[k]]].refused = {.by = by, .why = why};
  };
  // A call that fails and takes no state ends the prompt at fault, and the others are read in a call without it. Where
  // it names none, each is read alone: the one that fails there is it.
  std::vector<std::vector<uint32_t>> calls(1);   // the runs of each, by their place in the plan
  for (uint32_t k = 0; k < c.runs.size(); ++k) calls[0].push_back(k);
  std::vector<PromptRun> runs;
  std::vector<uint32_t> rows;
  for (size_t n = 0; n < calls.size(); ++n) {
    std::vector<uint32_t> of = calls[n];   // calls grows
    runs.clear();
    for (const uint32_t k : of) runs.push_back(c.runs[k]);
    // a run that hands rows back is read whole
    const bool stops = writing.empty() && std::ranges::none_of(runs, [](const PromptRun& run) { return run.reads; });
    const double t = clock_.ms();
    try {
      if (!call([&] {
            const std::span<const uint32_t> r = prompts_.read(runs, stops ? stop : std::function<bool()>{});
            rows.assign(r.begin(), r.end());
          }))
        continue;
    } catch (const std::exception& e) {
      const Refused* const r = dynamic_cast<const Refused*>(&e);
      const auto who = r ? std::ranges::find(of, r->request, [&](uint32_t k) { return c.runs[k].request; }) : of.end();
      if (who != of.end()) {
        refuse(*who, r->by, e.what());
        of.erase(who);
        if (!of.empty()) calls.push_back(std::move(of));
      } else if (of.size() == 1) {
        refuse(of[0], Refused::By::Cards, e.what());
      } else {
        for (const uint32_t k : of) calls.push_back({k});
      }
      continue;
    }
    const double ms = clock_.ms() - t;
    if (rows.size() != of.size()) throw std::logic_error("Round: a prompt call says the rows of every run");
    uint32_t all = 0, deepest = 0;
    for (size_t i = 0; i < of.size(); ++i) {
      const uint32_t k = of[i];
      const PromptRun& run = c.runs[k];
      const Reading& prompt = prompts[c.prompt[k]];
      Outcome& o = out_[at[c.prompt[k]]];
      o.read = rows[i];
      o.read_ms = ms;
      all += rows[i];
      deepest = std::max(deepest, pos[c.prompt[k]] + rows[i]);
      // Both counts are the oldest prompt's: its own rows, and those of others read while it waits.
      if (!writing.empty())
        (c.prompt[k] == 0 ? ledger_.of[prompts[0].request].rows : ledger_.of[prompts[0].request].others) += rows[i];
      if (!run.last || rows[i] < run.ids.size() || run.reads) continue;
      bool has = false;
      try {
        has = call([&] {
          const uint32_t best = cards_.head(run.request);
          std::span<float> row = prompt.head;
          if (row.empty() && prompt.sampler) {
            logits_.resize(book_.cards().vocab);
            row = logits_;
          }
          if (!row.empty()) cards_.read_head(run.request, row);
          const uint32_t id = prompt.sampler ? prompt.sampler->draw_whole(row) : best;
          if (id != best) cards_.set_pending(run.request, id);
          o.ids.push_back(id);
          copy_.wrote(run.request, o.ids);
        });
      } catch (const std::exception& e) {   // its first id: nobody else's
        o.ids.clear();
        refuse(k, Refused::By::Cards, e.what());
      }
      if (has && prompt.text) (void)prompt.text->takes(o.ids, 0);
    }
    book_.prompt_took(all, deepest, ms);
  }
}

std::span<const Planner::Asker> Round::askers(std::span<const Writing> writing, bool gone) {
  askers_.clear();
  for (size_t k = 0; k < on_.size(); ++k) {
    const Writing& w = writing[on_[k]];
    const uint32_t used = gone ? uint32_t(answers_[k].ids.size()) : 0, room = cards_.room(w.request);
    askers_.push_back({.request = w.request, .pos = cards_.pos(w.request) + used, .anchor = cards_.pending(w.request),
                       .room = room > used ? room - used : 1, .sampled = w.temperature > 0,
                       .temperature = w.temperature, .seed = w.seed, .copy = answers_[k].copy.odds});
  }
  return askers_;
}

// Each answer's place among answers_, with the drafts its own text gives where they promise more than any drafter does.
void Round::start_answers(std::span<const Writing> writing, bool drafts) {
  if (answers_.size() < on_.size()) answers_.resize(on_.size());
  for (size_t k = 0; k < on_.size(); ++k) {
    Answer& a = answers_[k];
    const Writing& w = writing[on_[k]];
    a.copy = a.offer = {};
    a.grows = nullptr;
    a.copied = false;
    a.nodes.clear();
    a.ids.clear();
    a.parent.clear();
    a.path.clear();
    if (!w.fed.empty()) {
      const size_t most = std::min<size_t>({w.fed.size(), copy_rows_, cards_.room(w.request) - 1});
      a.copy = draft_tree::chain(w.fed.first(most), std::span<const double>(sure_).first(most));
      continue;
    }
    if (!rules_.copies || !drafts) continue;
    const draft_tree::DraftTree o = copy_.offer(w.request, std::min(copy_rows_, cards_.room(w.request) - 1), window_);
    if (o.empty()) continue;
    double drafter = 0;
    for (uint32_t s = 0; s < book_.sources().size(); ++s)
      if (w.temperature <= 0 || book_.sources()[s].samples)
        drafter = std::max(drafter, promised(drafters_.expect(s, w.request)));
    if (promised(o.odds) > drafter) a.copy = o;
  }
}

bool Round::decode(std::span<const Writing> writing, Planner::Mode mode, bool held, bool owed) {
  using common::RoundPart, common::round_part;
  const double from = clock_.ms();
  const std::vector<uint32_t> mine = on_;
  round_part(RoundPart::Ask);
  Book::Shape s = shape(writing);
  Planner::Ask ask = std::exchange(held_, {});
  start_answers(writing, mode != Planner::Mode::Plain);
  const auto without = [&] {   // a call for the drafts failed: the others go on without a drafter's
    ask = {};
    alive(writing, mine);
    s = shape(writing);
    start_answers(writing, true);
  };
  bool first = held && book_.first_pass(uint32_t(ask.source), ask.passes);   // a call of the round is its list's first
  if (!held) {
    ask = planner_.ask(askers(writing, false), s, drafters_);
    if (ask.source >= 0) {
      const double t = clock_.ms();
      if (call([&] { drafters_.draft(uint32_t(ask.source), ask.asks); })) {
        first = book_.first_pass(uint32_t(ask.source), ask.passes);
        if (!first) book_.pass_took(uint32_t(ask.source), ask.passes, s.depth, clock_.ms() - t);
      } else {
        without();
      }
    }
  }
  round_part(RoundPart::Offer);
  uint32_t nodes = 0;   // what the lists of trees take; without one no offer branches
  for (const ListFacts& l : book_.cards().lists)
    if (l.trees) nodes = std::max(nodes, l.rows - 1);
  // the offers wait for a draft that ran behind the last step, which may have failed there
  if (ask.source >= 0 && !call([&] {
        for (size_t k = 0; k < on_.size(); ++k) {
          const Request r = writing[on_[k]].request;
          if (!std::ranges::contains(ask.asks, r, &DraftAsk::request)) continue;
          Answer& a = answers_[k];
          const uint32_t most = std::min(nodes, cards_.room(r) - 1);
          a.grows = drafters_.grows(uint32_t(ask.source), r, most);
          a.offer = a.grows ? a.grows->line().tree() : drafters_.offer(uint32_t(ask.source), r, most);
        }
      }))
    without();
  if (on_.empty()) return true;
  if (on_.size() < mine.size() && !rides(writing)) return false;
  const bool passed = ask.source >= 0;

  round_part(RoundPart::Cut);
  candidates_.clear();
  for (size_t k = 0; k < on_.size(); ++k) {
    const Request r = writing[on_[k]].request;
    const uint32_t room = cards_.room(r);
    Answer& a = answers_[k];
    draft_tree::trunk(a.offer, trunk_);   // the text's own ids are a chain: held against the drafter's
    double drafter = 0;
    for (const uint8_t n : trunk_) drafter += a.offer.odds[n];
    if (!writing[on_[k]].fed.empty() || promised(a.copy.odds) > drafter) {
      a.offer = a.copy;
      a.grows = nullptr;
      a.copied = true;
    }
    candidates_.push_back({.request = r, .room = room, .drafts = a.offer, .grows = a.grows});
  }
  const Planner::Plan plan = planner_.cut(candidates_, s, passed && !held ? ask.ms : 0.0);
  planner_.planned(candidates_, plan);

  // the runs: each request's pending id, then its drafts
  runs_.clear();
  sampled_.clear();
  uint32_t rows = 0;
  for (size_t k = 0; k < on_.size(); ++k) {
    const Writing& w = writing[on_[k]];
    Answer& a = answers_[k];
    if (a.grows) {
      common::round_count(common::RoundCount::Nodes, a.grows->grown().size());
      a.offer = a.grows->take(plan.trees).tree();
    }
    // the nodes it verifies: a list of trees takes the offer's first, any other the first of its trunk; a node's row
    // follows its parent's
    draft_tree::trunk(a.offer, a.nodes);
    if (plan.trees) a.nodes.resize(a.offer.size());
    for (uint32_t n = 0; plan.trees && n < a.nodes.size(); ++n) a.nodes[n] = uint8_t(n);
    a.nodes.resize(plan.n[k]);
    a.ids.push_back(cards_.pending(w.request));
    a.parent.push_back(0);
    for (const uint8_t n : a.nodes) {
      const uint8_t behind = a.offer.parent[n];
      a.ids.push_back(a.offer.ids[n]);
      a.parent.push_back(behind == draft_tree::kRoot ? 0 : uint8_t(std::ranges::find(a.nodes, behind) - a.nodes.begin() + 1));
    }
    runs_.push_back({.request = w.request, .ids = a.ids,
                     .parent = plan.trees ? std::span<const uint8_t>(a.parent) : std::span<const uint8_t>()});
    if (w.sampler) sampled_.push_back(w.request);
    a.row0 = rows;
    rows += uint32_t(a.ids.size());
  }

  round_part(RoundPart::Ask);
  // The next round's draft behind this verify, for the requests as they stand if each keeps all its rows: asked only
  // where a source's draft can wait at this many requests, and where a list takes them all then. Near the end of a
  // request's pages none may: the next round finds its lists by the pages it holds.
  const auto waits = [&](const SourceFacts& f) {
    return f.held_passes != 0 && s.requests >= f.behind_least && s.requests <= f.behind_most;
  };
  if (!parted_ && mode == Planner::Mode::Draft && std::ranges::any_of(book_.sources(), waits)) {
    const std::span<const Planner::Asker> then = askers(writing, true);
    const std::vector<uint32_t> one(then.size(), 1);
    std::vector<uint32_t> room;
    for (const Planner::Asker& a : then) room.push_back(a.room);
    Planner::Ask next;
    if (book_.list(s, false, one, room).list >= 0) next = planner_.ask(then, s, drafters_);
    if (next.source >= 0) {
      const SourceFacts& f = book_.sources()[size_t(next.source)];
      if (waits(f) && next.passes.size() <= f.held_passes && drafters_.draft_behind(uint32_t(next.source), next.asks))
        held_ = std::move(next);
    }
  }

  const auto failed = [&] {
    if (held_.source >= 0) call([&] { drafters_.drop(); });
    held_ = {};
  };
  round_part(RoundPart::Step);
  const double t = clock_.ms();
  if (!call([&] {
        const std::span<const uint32_t> w = cards_.verify(uint32_t(plan.list), runs_, sampled_);
        wrote_.assign(w.begin(), w.end());
      }))
    return failed(), true;
  if (book_.first_list(plan.list)) first = true;
  else book_.list_took(plan.list, s, clock_.ms() - t);

  round_part(RoundPart::Accept);
  // A request keeps its drafts as far as they are the ids it writes itself.
  kept_.assign(on_.size(), 0);
  keeps_.clear();
  for (size_t k = 0; k < on_.size(); ++k) {
    const Writing& w = writing[on_[k]];
    Answer& a = answers_[k];
    Outcome& o = out_[on_[k]];
    uint32_t row = 0;
    if (!w.fed.empty()) {   // a chain of given ids, in a list of trees too
      row = kept_[k] = plan.n[k];
      for (uint32_t j = 1; j <= row; ++j) a.path.push_back(uint8_t(j));
      o.fed = std::min(row + 1, uint32_t(w.fed.size()));
      copy_.wrote(w.request, w.fed.first(o.fed));
    }
    if (kept_[k] < w.fed.size()) {   // the next one is its pending id
      keeps_.push_back({.request = w.request, .rows = row, .next = w.fed[row]});
      if (plan.trees) keeps_.back().path = a.path;
      continue;
    }
    draft_tree::stand(
        a.ids, a.parent,
        [&](uint32_t r) { return o.ids.emplace_back(draw(w.sampler, a.row0 + r, wrote_[a.row0 + r])); }, a.path);
    kept_[k] = uint32_t(a.path.size());
    uint32_t rows = kept_[k];
    if (w.text)
      if (const uint32_t n = w.text->takes(o.ids, w.fed.empty() ? plan.n[k] : 0); n < o.ids.size()) {
        rows = n - 1;
        o.ids.resize(n);
      }
    keeps_.push_back({.request = w.request, .rows = rows, .next = o.ids.back()});
    if (plan.trees) keeps_.back().path = std::span<const uint8_t>(a.path).first(rows);
  }
  round_part(RoundPart::Keep);
  if (!call([&] { cards_.commit(keeps_); })) {
    failed();
    for (const uint32_t i : on_) {
      if (!out_[i].lost)
        throw std::logic_error("Round: a failed commit left request " + std::to_string(writing[i].request) + " its state");
      out_[i].ids.clear();
      out_[i].fed = 0;
    }
    return true;
  }
  round_part(RoundPart::Learn);
  const double now = clock_.ms();
  for (size_t k = 0; k < on_.size(); ++k) {
    const Request r = writing[on_[k]].request;
    Answer& a = answers_[k];
    if (plan.n[k] != 0 && writing[on_[k]].fed.empty()) {
      out_[on_[k]].drafts = {.source = a.copied ? std::string_view{} : book_.sources()[size_t(ask.source)].name,
                             .verified = plan.n[k], .depth = draft_tree::depth_of(a.parent), .kept = kept_[k],
                             .tree = !draft_tree::is_chain(a.parent)};
    }
    if (!passed || a.copied || plan.n[k] == 0) continue;
    for (uint8_t& row : a.path) row = a.nodes[row - 1];
    drafters_.checked(uint32_t(ask.source), r, a.nodes, a.path);
  }
  planner_.wrote(candidates_, plan, kept_, s, first ? plan.ms : now - from + book_.rest(), passed);
  for (const uint32_t i : on_) {
    const Request r = writing[i].request;
    copy_.wrote(r, out_[i].ids);
    ledger_.of[r].undrafted = planner_.waited(r);
    ledger_.wrote(r, uint32_t(out_[i].ids.size()), now, owed);
  }
  return true;
}

std::span<const Round::Outcome> Round::step(std::span<const Writing> writing, std::span<const Reading> reading,
                                            const std::function<bool()>& stop) {
  failure_.clear();
  out_.resize(writing.size() + reading.size());
  for (size_t i = 0; i < out_.size(); ++i) {
    out_[i].ids.clear();
    out_[i].read = out_[i].fed = 0;
    out_[i].read_ms = 0;
    out_[i].drafts = {};
    out_[i].refused.reset();
    out_[i].request = i < writing.size() ? writing[i].request : reading[i - writing.size()].request;
    out_[i].lost = cards_.lost(out_[i].request);
  }
  // The draft that waits on the cards runs, or is given up, before anything else is put behind it.
  alive(writing);
  size_t answers = on_.size();
  std::vector<Part> left = parts(writing);
  Planner::Mode mode = left.size() == 1 ? planner_.begin(shape(writing)) : Planner::Mode::Plain;
  if (parted_) on_.clear();   // no draft waits for a part
  common::round_part(common::RoundPart::Open);
  bool held = take_held(writing, mode);
  common::round_part(common::RoundPart::Rest);
  const auto again = [&] {   // a failed call took answers: who is left may ride otherwise
    alive(writing);
    if (on_.size() == answers) return;
    answers = on_.size();
    left = parts(writing);
  };
  again();
  bool owed = false;
  if (!reading.empty()) {
    common::round_part(common::RoundPart::Prompt);
    read(writing, reading, stop, owed);
    common::round_part(common::RoundPart::Rest);
    again();
  }
  while (!left.empty()) {
    const Part part = std::move(left.front());
    left.erase(left.begin());
    alive(writing, part);
    if (on_.empty()) continue;
    bool done = on_.size() == part.size() || rides(writing);
    if (done) {
      if (parted_) mode = planner_.begin(shape(writing));
      done = decode(writing, mode, std::exchange(held, false), owed);
      common::round_part(common::RoundPart::Rest);
    }
    if (done) continue;
    Part rest = part;
    for (const Part& p : left) rest.insert(rest.end(), p.begin(), p.end());
    alive(writing, rest);
    left = parts(writing);
  }
  for (size_t i = writing.size(); i < out_.size(); ++i)   // a first id leaves with the step
    if (!out_[i].ids.empty()) ledger_.wrote(out_[i].request, 1, clock_.ms(), false);
  if (failure_.empty())
    for (size_t i = 0; i < writing.size(); ++i)
      ledger_.of[writing[i].request].skipped += out_[i].ids.empty() && out_[i].fed == 0 && !out_[i].lost;
  return out_;
}

}  // namespace mqb::berghain
