// SpeculationEngine with a block drafter (model/small_family/small_drafter.h) on a whole copy of the small test family
// (mqb/engine/copy.h), driven as the rounds drive it, on one card, two and four. The drafter proposes the model's ids
// only where its rings hold every kept row in its place, so each draft is held against SmallText. No card, no model.
//   - drafts of 1, 2, 4 and 8 requests kept whole and in part, the walk on the cards and on the host
//   - a tree of the drafter's pairs verified and a path of it kept, also while another place's chat changes
//   - a draft held behind a step: let go, dropped, let go for other asks, and one whose step never comes
//   - ... behind a step of trees whose branches are kept, of one request and of three: it goes on from the branches and is
//     not made again; dropped, ended by a save or a reset, or its step lost, each branch's rows are put in order once
//   - pages copied and zeroed while a draft waits at the gate: chats that change places then
//   - whole rows read while a draft waits at the gate: those of requests that sample in the step it waits behind, and the
//     head's of a prompt that ended before that step
//   - a chat saved, its request reset for another text, the chat loaded into another request
//   - a prompt whose rows fill the ring, with a snapshot point inside it saved and loaded elsewhere
//   - rings shorter than the text: after every step, prompt and load each position's row lies in its slot
//   - a crossing lost inside a draft: the call fails, its requests lose their state, the others go on
//   - a drafter loaded beside chats that stand, unloaded and loaded again
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "check.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/ze_null.h"
#include "model/small_family/small_drafter.h"
#include "model/small_family/small_family.h"
#include "model/small_family/small_kernels.h"
#include "mqb/draft_tree/draft_tree.h"
#include "mqb/draft_tree/rows.h"
#include "mqb/engine/copy.h"

namespace {
using mqb::engine::BatchCards;
using mqb::speculation::Ask;

struct Chat {
  uint32_t request = 0;
  std::vector<uint32_t> text{};   // the ids read so far, and the pending one behind them
  uint32_t given = 1;             // the first of them that are not the model's
  uint32_t pos() const { return uint32_t(text.size()) - 1; }
};
constexpr uint32_t kRequests = 8, kMaxLen = 120;

struct Form {
  model::KvForm kv = model::KvForm::Bf16;
  bool defers = false, host_walks = false, pairs = false;
  uint32_t window = 128;
};

mqb::engine::Copy::Prompt prompt_of(uint32_t cards) {
  mqb::engine::Copy::Prompt p;
  p.cut.rows = {{0, small::kPromptRows}};
  p.cut.lanes = 2, p.cut.multiple = 8, p.cut.runs = 3, p.cut.even = 8;
  p.cut.block = small::kBlock, p.cut.grid = 8, p.cut.stride = small::kBlock;
  p.split = [cards](uint32_t rows, uint32_t) {
    return mqb::fiber::UbersMeerFiber(cards, mqb::fiber::UbersMeerFiber::Rule{.min_rows = 8}, rows);
  };
  p.waits = model::Wait::Word;
  return p;
}
std::vector<uint32_t> ids_of(uint32_t n, uint32_t seed) {
  std::vector<uint32_t> ids(n);
  for (uint32_t i = 0; i < n; ++i) ids[i] = ((i + seed) * 2654435761u >> 11) % small::kVocab;
  return ids;
}

// The first `n` nodes of an offer.
std::vector<uint8_t> first(uint32_t n) {
  std::vector<uint8_t> nodes(n);
  for (uint32_t i = 0; i < n; ++i) nodes[i] = uint8_t(i);
  return nodes;
}

struct Bench {
  Bench(std::span<l0::Context* const> cards, const Form& f)
      : ctx(cards.begin(), cards.end()),
        form(f),
        family({.defers = f.defers}),
        model(f.kv),
        kind({.kv = f.kv, .window = f.window, .host_walks = f.host_walks}),
        copy(cards, family, {}, {.max_len = kMaxLen, .requests = kRequests, .pool_pages = 40, .kv = f.kv, .draft_trees = f.pairs},
             prompt_of(uint32_t(cards.size())), {}) {
    copy.conductor().set_bounds_ms(2000);
    small::drafts_wrong_from(UINT32_MAX);
    load();
  }
  void load() {
    mqb::speculation::Load l;
    l.pairs = form.pairs, l.aside.points = 2;
    source = drafters().load(kind, l);
  }
  mqb::speculation::SpeculationEngine& drafters() { return copy.drafters(); }
  uint32_t offered = 0;   // the requests whose drafts were taken since the last step
  bool samples = false;   // a step's requests sample: its whole rows are read, while a draft waits behind it

  Chat start(uint32_t request, uint32_t id) {
    copy.conductor().reset(request);
    copy.conductor().set_pending(request, id);
    return {request, {id}};
  }
  std::vector<Ask> asks(std::span<Chat* const> chats, uint32_t depth) const {
    std::vector<Ask> out;
    for (const Chat* c : chats)
      out.push_back({.request = c->request, .pos = c->pos(), .anchor = c->text.back(), .depth = depth});
    return out;
  }
  // The offers of the last draft, held against the model: right up to `right`, wrong there.
  std::vector<std::vector<uint32_t>> offers(std::span<Chat* const> chats, uint32_t depth, uint32_t right) {
    std::vector<std::vector<uint32_t>> out;
    for (const Chat* c : chats) {
      const mqb::draft_tree::DraftTree o = drafters().offer(source, c->request);
      CHECK_EQ(o.ids.size(), size_t(depth));
      CHECK_EQ(o.odds.size(), size_t(depth));
      const std::vector<uint32_t> ahead = model.write(c->text, depth);
      for (uint32_t j = 0; j < depth; ++j) {
        if (j <= right && (o.ids[j] == ahead[c->text.size() + j]) != (j < right)) {
          std::fprintf(stderr, "request %u at %u, %zu requests: draft %u is %u, the model's %u, right up to %u\n",
                       c->request, c->pos(), chats.size(), j, o.ids[j], ahead[c->text.size() + j], right);
          std::exit(1);
        }
        CHECK(o.odds[j] >= 0.0 && o.odds[j] <= (j ? o.odds[j - 1] : 1.0));
      }
      out.emplace_back(o.ids.begin(), o.ids.end());
      offered |= 1u << c->request;
    }
    return out;
  }
  uint32_t list(uint32_t rows, uint32_t requests, uint32_t pos, bool trees = false) {
    const std::vector<mqb::berghain::ListFacts>& all = copy.batch().facts().lists;
    for (uint32_t i = 0; i < all.size(); ++i)
      if (const mqb::berghain::ListFacts& l = all[i];
          l.rows >= rows && l.trees == trees && l.deal.empty() && requests >= l.least && requests <= l.most &&
          l.one_request <= (requests == 1) && pos >= l.from && pos < l.until)
        return i;
    std::fprintf(stderr, "no list of %u rows for %u requests\n", rows, requests);
    std::exit(1);
  }
  // A step over each chat's pending id and drafts; what stands is kept, `less` rows fewer.
  void step(std::span<Chat* const> chats, const std::vector<std::vector<uint32_t>>& drafts, uint32_t less = 0) {
    std::vector<std::vector<uint32_t>> ids;
    std::vector<mqb::berghain::Run> runs;
    uint32_t rows = 0, deepest = 0;
    for (size_t i = 0; i < chats.size(); ++i) {
      ids.push_back({chats[i]->text.back()});
      ids.back().insert(ids.back().end(), drafts[i].begin(), drafts[i].end());
      rows += uint32_t(ids.back().size()), deepest = std::max(deepest, chats[i]->pos());
    }
    for (size_t i = 0; i < chats.size(); ++i) runs.push_back({chats[i]->request, ids[i], {}});
    std::vector<mqb::berghain::Request> samplers;
    for (size_t i = 0; samples && i < chats.size(); ++i) samplers.push_back(chats[i]->request);
    const std::span<const uint32_t> best =
        copy.batch().verify(list(rows, uint32_t(chats.size()), deepest), runs, samplers);
    if (samples) {
      CHECK(copy.conductor().held());
      std::vector<float> row(small::kVocab);
      for (uint32_t i = 0; i < rows; ++i) {
        copy.batch().read_row(i, row);
        CHECK_EQ(uint32_t(std::ranges::max_element(row) - row.begin()), best[i]);
      }
    }
    std::vector<mqb::berghain::Keep> keeps;
    for (size_t i = 0, row = 0; i < chats.size(); row += ids[i].size(), ++i) {
      uint32_t kept = 0;
      while (kept + 1 < ids[i].size() && best[row + kept] == ids[i][kept + 1]) ++kept;
      kept -= std::min(kept, less);
      keeps.push_back({chats[i]->request, kept, best[row + kept], {}});
      if (offered >> chats[i]->request & 1)   // else the drafts are the test's own
        drafters().checked(source, chats[i]->request, first(uint32_t(drafts[i].size())), first(kept));
      chats[i]->text.insert(chats[i]->text.end(), ids[i].begin() + 1, ids[i].begin() + 1 + kept);
      chats[i]->text.push_back(best[row + kept]);
    }
    offered = 0;
    copy.batch().commit(keeps);
    for (size_t i = 0; i < chats.size(); ++i) {
      if (right(*chats[i])) continue;
      const Chat& c = *chats[i];
      std::fprintf(stderr, "request %u, %zu requests a step, %zu drafts, %u kept: its text and the model's\n", c.request,
                   chats.size(), drafts[i].size(), keeps[i].rows);
      const std::vector<uint32_t> own = model.write({c.text.begin(), c.text.begin() + c.given},
                                                    uint32_t(c.text.size()) - c.given);
      for (size_t k = 0; k < own.size(); ++k) std::fprintf(stderr, " %u/%u", c.text[k], own[k]);
      std::fputc('\n', stderr);
      std::exit(1);
    }
  }
  // Draft, verify, keep.
  void round(std::span<Chat* const> chats, uint32_t depth, uint32_t right = UINT32_MAX, uint32_t less = 0) {
    small::drafts_wrong_from(right);
    drafters().draft(source, asks(chats, depth));
    const auto drafts = offers(chats, depth, std::min(right, depth));
    small::drafts_wrong_from(UINT32_MAX);
    step(chats, drafts, less);
  }
  void round(Chat& c, uint32_t depth, uint32_t right = UINT32_MAX, uint32_t less = 0) {
    Chat* const one[] = {&c};
    round(one, depth, right, less);
  }
  bool right(const Chat& c) const {
    return c.text == model.write({c.text.begin(), c.text.begin() + c.given}, uint32_t(c.text.size()) - c.given);
  }

  struct Image {
    std::vector<uint8_t> state, kv;
    uint32_t pos = 0;
  };
  Image save(const Chat& c) {
    auto& q = copy.conductor();
    Image i{std::vector<uint8_t>(q.state_bytes()), std::vector<uint8_t>(q.kv_bytes(c.pos())), c.pos()};
    q.save_state(c.request, i.state.data());
    q.save_kv(c.request, 0, c.pos(), i.kv.data());
    q.copier().save_wait();
    return i;
  }
  void load(uint32_t request, const Image& i, uint32_t pending) {
    auto& q = copy.conductor();
    q.reset(request);
    CHECK(q.take_pages(request, i.pos));
    q.load_kv(request, 0, i.pos, i.kv.data());
    q.load_state(request, i.state.data(), i.pos);
    q.set_pending(request, pending);
  }
  // Every position the ring reaches has the row of its text, and no card another's heads.
  void ring_holds(const Chat& c) {
    drafters().settle();
    std::vector<uint8_t> bytes(drafters().state_bytes());
    std::vector<mqb::mnemosyne::CopyPiece> pieces;
    for (uint32_t r = 0; r < ctx.size(); ++r)
      drafters().state_pieces(c.request, r, c.pos(), 0, false, false, pieces);
    for (const mqb::mnemosyne::CopyPiece& p : pieces)
      for (size_t i = 0; i < p.count; ++i)
        ze_null::read(p.dev + i * p.dev_step(), bytes.data() + p.at + i * p.host_step(), p.row_bytes);
    const uint32_t w = form.window;
    CHECK_EQ(bytes.size(), size_t(2) * w * small::kHeads * 4);
    small::Walk text(form.kv == model::KvForm::Int8 ? 1 : 4);
    for (uint32_t p = 0; p < c.pos(); ++p) {
      const small::Hidden& h = text.next(c.text[p]);
      for (uint32_t head = 0; p + w >= c.pos() && head < small::kHeads; ++head) {
        std::array<uint32_t, 2> there{};
        std::memcpy(&there[0], bytes.data() + (size_t(p % w) * small::kHeads + head) * 4, 4);
        std::memcpy(&there[1], bytes.data() + (size_t(w + p % w) * small::kHeads + head) * 4, 4);
        CHECK_EQ(there[0], small::key_of(h.in, head, 4));
        CHECK_EQ(there[1], h.s * (2 * head + 3) + head);
      }
    }
  }

  std::vector<l0::Context*> ctx;
  Form form;
  small::SmallFamily family;
  small::SmallText model;
  small::SmallDrafter kind;
  mqb::engine::Copy copy;
  uint32_t source = 0;
};

// The rounds of `n` requests at once, each request's drafts right up to a depth of the round's choice.
void rounds(Bench& b) {
  std::vector<Chat> chats;
  for (uint32_t r = 0; r < kRequests; ++r) chats.push_back(b.start(r, 5 + 7 * r));
  std::vector<Chat*> all;
  for (Chat& c : chats) all.push_back(&c);
  for (uint32_t right : {7u, 0u, 3u, 7u}) b.round(chats[0], 7, right);
  b.round(chats[0], 7, 7, 2);   // fewer kept than stood
  b.round(chats[0], 3);
  for (const auto& [n, depth] : {std::pair{2u, 7u}, {4u, 3u}, {8u, 1u}})
    for (uint32_t i = 0; i < 4; ++i) {
      std::ranges::rotate(all, all.begin() + 3);   // other requests, in another order
      b.round(std::span(all).first(n), depth, i == 1 ? 0 : i == 2 ? depth / 2 : depth);
    }
  b.round(all, 1);
  for (const Chat& c : chats) b.ring_holds(c);
}

// Trees: the drafter's own by its pairs, and one whose kept rows do not lie one behind the other.
void trees(Bench& b) {
  Chat c = b.start(1, 40);
  b.round(c, 7);
  for (uint32_t i = 0; i < 4; ++i) {
    std::vector<uint32_t> ids{c.text.back()};
    std::vector<uint8_t> parent{0};
    if (i % 2 == 0) {
      small::drafts_wrong_from(i == 0 ? UINT32_MAX : 2);
      Chat* const one[] = {&c};
      b.drafters().draft(b.source, b.asks(one, 5));
      const mqb::draft_tree::DraftTree o = b.drafters().offer(b.source, c.request, 7);
      CHECK(o.size() >= 7);
      for (size_t n = 0; n < 7; ++n) {
        ids.push_back(o.ids[n]);
        parent.push_back(mqb::draft_tree::row_of(o.parent[n]));
        CHECK(parent.back() <= n);
      }
      small::drafts_wrong_from(UINT32_MAX);
    } else {
      const std::vector<uint32_t> ahead = b.model.write(c.text, 3);
      const auto at = [&](uint32_t j) { return ahead[c.text.size() + j]; };
      const auto wrong = [&](uint32_t j) { return (at(j) + 3) % small::kVocab; };
      ids.insert(ids.end(), {wrong(0), at(0), wrong(1), at(1), wrong(2), at(2)});
      parent.insert(parent.end(), {0, 0, 2, 2, 4, 4});
    }
    Chat* const alone[] = {&c};
    const bool waits = i % 2 == 1 && b.drafters().draft_behind(b.source, b.asks(alone, 4));
    const mqb::berghain::Run run{c.request, ids, parent};
    const std::span<const uint32_t> best =
        b.copy.batch().verify(b.list(uint32_t(ids.size()), 1, c.pos(), true), {&run, 1}, {});
    std::vector<uint8_t> path;
    uint32_t row = 0;
    for (uint32_t n = 1; n < ids.size(); ++n)
      if (parent[n] == row && ids[n] == best[row]) path.push_back(uint8_t(row = n)), c.text.push_back(ids[n]);
    CHECK(!path.empty());   // the drafter's first draft is the model's
    if (i % 2 == 1) CHECK(path == (std::vector<uint8_t>{2, 4, 6}));
    c.text.push_back(best[row]);
    const mqb::berghain::Keep keep{c.request, uint32_t(path.size()), best[row], path};
    b.copy.batch().commit({&keep, 1});
    CHECK(b.right(c));
    CHECK_EQ(b.copy.conductor().held(), waits);   // the branch that was kept did not end it
    if (waits) {   // the path's rows are in order before the waiting draft's follow reads them
      b.drafters().go(b.asks(alone, 4));
      b.step(alone, b.offers(alone, 4, 4));
    }
    b.round(c, 4);
  }
  b.ring_holds(c);
}

// Trees whose kept rows do not lie one behind the other, one a chat in one list: `depth` wrong ids, each before the
// right one.
void branched(Bench& b, std::span<Chat* const> chats, uint32_t depth) {
  std::vector<uint8_t> parent{0}, path;
  for (uint32_t j = 0; j < depth; ++j) {
    parent.insert(parent.end(), 2, uint8_t(2 * j));
    path.push_back(uint8_t(2 * j + 2));
  }
  std::vector<std::vector<uint32_t>> ids;
  std::vector<mqb::berghain::Run> runs;
  uint32_t deepest = 0;
  for (Chat* c : chats) {
    const std::vector<uint32_t> ahead = b.model.write(c->text, depth);
    ids.push_back({c->text.back()});
    deepest = std::max(deepest, c->pos());
    for (uint32_t j = 0; j < depth; ++j) {
      c->text.push_back(ahead[c->text.size()]);
      ids.back().insert(ids.back().end(), {(c->text.back() + 3) % small::kVocab, c->text.back()});
    }
  }
  const uint32_t rows = 2 * depth + 1, n = uint32_t(chats.size());
  for (uint32_t k = 0; k < n; ++k) runs.push_back({chats[k]->request, ids[k], parent});
  // the list any requests share, for one too: nine rows are more than a request's own has
  const uint32_t list = b.list(std::max(n * rows, 9u), n, deepest, true);
  const std::span<const uint32_t> best = b.copy.batch().verify(list, runs, {});
  std::vector<mqb::berghain::Keep> keeps;
  for (uint32_t k = 0; k < n; ++k) {
    chats[k]->text.push_back(best[k * rows + rows - 1]);
    keeps.push_back({chats[k]->request, depth, chats[k]->text.back(), path});
  }
  b.copy.batch().commit(keeps);
}

// While the kept branch of one chat waits for the next submission, another place changes: a new chat takes it, its own
// leaves, or comes back, or pauses and comes back. The place's last step ran in the same list, long before the branch
// or in the same step. The branch's rows go where they belong, and both texts go on as the model writes them.
void changes_beside(Bench& b) {
  enum class Place { New, Leaves, Returns, Pauses };
  for (const bool together : {false, true})
    for (const Place how : {Place::New, Place::Leaves, Place::Returns, Place::Pauses}) {
      Chat c = b.start(1, 40), d = b.start(3, 11);
      Chat* const both[] = {&c, &d};
      Chat* const one[] = {&c};
      Chat* const other[] = {&d};
      b.round(both, 3);
      branched(b, other, 1);
      const Bench::Image before = b.save(d);
      const uint32_t next = d.text.back();
      const Chat then = d;
      together ? branched(b, both, 1) : branched(b, one, 3);
      if (how == Place::New) {
        d = b.start(3, 12);
      } else if (how == Place::Leaves) {
        (void)b.save(d);
        d = b.start(3, 13);
      } else if (how == Place::Returns) {
        b.load(3, before, next);
        d = then;
      } else {
        const Bench::Image image = b.save(d);
        b.copy.conductor().reset(3);
        b.load(3, image, d.text.back());
      }
      CHECK(b.right(c));
      b.round(c, 4);
      b.ring_holds(c);
      b.round(d, 4);
      b.round(both, 3);
    }
}

void held_branches(Bench& b) {
  enum class Way { Go, Again, Behind, Drop, Others, Saved, Reset };
  auto& d = b.drafters();
  for (const uint32_t n : {1u, 3u})
    for (const Way way : {Way::Go, Way::Again, Way::Behind, Way::Drop, Way::Others, Way::Saved, Way::Reset}) {
      Chat x = b.start(0, 17), y = b.start(3, 18), z = b.start(6, 19);
      Chat* const all[] = {&x, &y, &z};
      const std::span<Chat* const> chats = std::span(all).first(n);
      const uint32_t depth = n == 1 ? 3 : 2;   // three trees fit in 16 rows
      const auto waits = [&] {
        CHECK(d.draft_behind(b.source, b.asks(chats, 3)));
        branched(b, chats, depth);
        CHECK(b.copy.conductor().held());
      };
      const auto goes = [&] {
        d.go(b.asks(chats, 3));
        CHECK(b.copy.conductor().held());   // it runs: none was made in its place
        return b.offers(chats, 3, 3);
      };
      b.round(all, 3);
      if (way == Way::Behind) branched(b, chats, depth);   // its rows are put in order in front of the step with the gate
      waits();
      switch (way) {
        case Way::Go:
        case Way::Behind: b.step(chats, goes()); break;
        case Way::Again:   // branch after branch, a draft behind each
          (void)goes();
          b.offered = 0;   // the test's own trees are verified in place of them
          waits();
          b.step(chats, goes());
          break;
        case Way::Drop: d.drop(); break;
        case Way::Others:
          d.go(b.asks(chats, 2));
          b.step(chats, b.offers(chats, 2, 2));
          break;
        case Way::Saved:
          (void)b.save(*chats.back());
          d.go(b.asks(chats, 3));
          b.step(chats, b.offers(chats, 3, 3));
          break;
        case Way::Reset:
          *chats.back() = b.start(chats.back()->request, 23);
          d.drop();
          break;
      }
      for (const Chat* c : chats) CHECK(b.right(*c));
      b.round(all, 3);
      for (const Chat* c : all) b.ring_holds(*c);
    }
  if (b.ctx.size() == 1) return;
  // the step of trees is lost with the draft behind it: the lists at the gate move no row of the step before, whose own
  // have run
  Chat x = b.start(0, 1), y = b.start(3, 2);
  Chat* const one[] = {&y};
  b.round(x, 3);
  (void)b.save(x);
  b.round(y, 3);
  (void)b.save(y);
  b.round(x, 3);
  (void)b.save(x);
  CHECK(d.draft_behind(b.source, b.asks(one, 3)));
  small::lose_send(1);
  bool failed = false;
  try {
    branched(b, one, 3);
  } catch (const std::exception&) {
    failed = true;
  }
  CHECK(failed);
  d.drop();
  CHECK(b.copy.conductor().lost(y.request) && !b.copy.conductor().lost(x.request));
  y = b.start(3, 2);
  b.round(x, 3);
  b.round(y, 3);
  b.ring_holds(x);
}

void held(Bench& b) {
  Chat x = b.start(0, 11), y = b.start(5, 12), z = b.start(6, 13);
  Chat* const two[] = {&x, &y};
  Chat* const three[] = {&x, &y, &z};
  b.round(three, 2);
  auto& d = b.drafters();
  const auto step_with = [&](std::span<Chat* const> chats, uint32_t right) {   // a draft behind this step
    small::drafts_wrong_from(right);
    d.draft(b.source, b.asks(chats, 3));
    const auto drafts = b.offers(chats, 3, right);
    small::drafts_wrong_from(UINT32_MAX);
    CHECK(d.draft_behind(b.source, b.asks(chats, 3)));
    b.step(chats, drafts);
  };
  for (uint32_t right : {3u, 0u, 1u}) {   // let go: what the step kept is in the rings before the draft reads them
    b.samples = right != 0;
    step_with(two, right);
    b.samples = false;
    d.go(b.asks(two, 3));
    b.step(two, b.offers(two, 3, 3));
  }
  // a prompt that samples ends, and its head's row is read while another request's next draft waits at the gate
  Chat* const one[] = {&x};
  const std::vector<uint32_t> ids = ids_of(20, 7);
  b.copy.conductor().reset(3);
  const mqb::prefill::Run run{.request = 3, .ids = ids, .last = true};
  CHECK(!b.copy.read({.runs = {&run, 1}}).lost);
  const uint32_t first_id = b.copy.batch().head(3);
  step_with(one, 3);   // its list keeps no logits: the head's stay
  CHECK(b.copy.conductor().held());
  std::vector<float> row(small::kVocab);
  b.copy.batch().read_head(3, row);
  CHECK_EQ(uint32_t(std::ranges::max_element(row) - row.begin()), first_id);
  d.go(b.asks(one, 3));
  b.step(one, b.offers(one, 3, 3));
  step_with(two, 2);   // dropped: the rows its step kept still reach the rings
  d.drop();
  b.round(two, 3);
  step_with(two, 3);   // let go for other asks: drafted anew
  d.go(b.asks(three, 2));
  b.step(three, b.offers(three, 2, 2));
  CHECK(d.draft_behind(b.source, b.asks(three, 1)));   // its step never comes
  b.round(three, 2);
  // chats change places while a draft waits: one gets a page of its own in place of one it shares, the other's pages
  // go back to the pool; the first goes on from the shared rows, the draft is neither lost nor waited for
  const Bench::Image shared = b.save(z);
  auto& q = b.copy.conductor();
  q.reset(2);
  CHECK(q.share_page(2, 0, z.request));
  q.load_state(2, shared.state.data(), shared.pos);
  q.set_pending(2, z.text.back());
  Chat w{2, z.text, z.given};
  step_with(two, 3);
  CHECK(q.take_pages(w.request, w.pos() + 4));
  q.keep_pages(z.request, 0);
  CHECK(q.held());
  d.go(b.asks(two, 3));
  b.step(two, b.offers(two, 3, 3));
  b.round(w, 2);
  b.ring_holds(w);
  z = b.start(z.request, 51);
  b.round(three, 2);
  step_with(two, 3);   // a request reset while its draft waits
  y = b.start(5, 50);
  b.round(three, 2);
  for (const Chat* c : three) b.ring_holds(*c);
}

void chats(Bench& b) {
  Chat a = b.start(2, 21);
  for (uint32_t i = 0; i < 4; ++i) b.round(a, 7, 2 + i);
  const Bench::Image image = b.save(a);
  Chat other = b.start(2, 30);   // the same request, another text
  b.round(other, 7);
  b.round(other, 7, 1);
  b.load(4, image, a.text.back());
  Chat again = a;
  again.request = 4;
  b.ring_holds(again);
  b.round(again, 7);
  b.round(other, 3);
  Chat* const both[] = {&other, &again};
  b.round(both, 3);

  // a prompt with a snapshot point inside
  const std::vector<uint32_t> ids = ids_of(70, 6), point{3 * small::kBlock};
  auto& q = b.copy.conductor();
  q.reset(3);
  Bench::Image there;
  const mqb::prefill::Run run{.request = 3, .ids = ids, .last = true, .snaps = point};
  const mqb::prefill::Read read = b.copy.read({.runs = {&run, 1}, .stored = [&](uint32_t request, uint32_t at) {
                                        CHECK_EQ(at, point[0]);
                                        there = {std::vector<uint8_t>(q.state_bytes()),
                                                 std::vector<uint8_t>(q.kv_bytes(at)), at};
                                        q.save_snapshot(request, at, there.state.data());
                                        q.save_kv(request, 0, at, there.kv.data());
                                      }});
  CHECK(!read.lost);
  q.copier().save_wait();
  Chat p{3, ids, uint32_t(ids.size())};
  p.text.push_back(b.copy.prompt().head(3));
  CHECK(b.right(p));
  b.ring_holds(p);
  if (b.form.window >= kMaxLen) b.round(p, 7);
  b.load(7, there, ids[point[0]]);
  Chat from{7, {ids.begin(), ids.begin() + point[0] + 1}, point[0] + 1};
  b.ring_holds(from);
  if (b.form.window >= kMaxLen) b.round(from, 7);
  // ... and the rest of the prompt read from there
  b.load(7, there, ids[point[0]]);
  const mqb::prefill::Run rest{.request = 7, .ids = std::span(ids).subspan(point[0]), .last = true};
  b.copy.read({.runs = {&rest, 1}});
  from = {7, ids, uint32_t(ids.size())};
  from.text.push_back(b.copy.prompt().head(7));
  CHECK(b.right(from));
  b.ring_holds(from);
  if (b.form.window >= kMaxLen) b.round(from, 7);
}

// Rings of 32 positions and texts of more: the drafts say nothing, each position's row does.
void short_rings(std::span<l0::Context* const> cards, Form f) {
  f.window = 2 * small::kBlock;
  Bench b(cards, f);
  Chat x = b.start(0, 3), y = b.start(1, 4);
  Chat* const two[] = {&x, &y};
  for (uint32_t i = 0; i < 12; ++i) {
    std::vector<std::vector<uint32_t>> drafts;
    for (Chat* c : two) {
      std::vector<uint32_t> ahead = b.model.write(c->text, 5);
      drafts.emplace_back(ahead.end() - 5, ahead.end());
      if (i % 3 != 0) drafts.back()[i % 5] ^= 1;
    }
    b.step(two, drafts);
    if (i % 2) b.ring_holds(x), b.ring_holds(y);
  }
  CHECK(x.pos() > b.form.window);
  chats(b);
}

void failures(Bench& b) {
  if (b.ctx.size() == 1) return;
  Chat x = b.start(0, 1), y = b.start(1, 2), z = b.start(2, 3);
  Chat* const three[] = {&x, &y, &z};
  Chat* const two[] = {&x, &y};
  b.round(three, 3);
  b.drafters().settle();   // no kept row of the third waits to ride in front of the call that fails
  small::lose_send(1);
  bool failed = false;
  try {
    b.drafters().draft(b.source, b.asks(two, 3));
  } catch (const std::exception&) {
    failed = true;
  }
  CHECK(failed);
  CHECK_EQ(small::sends_to_lose(), 0u);
  auto& q = b.copy.conductor();
  CHECK(q.lost(0) && q.lost(1) && !q.lost(2));
  b.round(z, 7);
  x = b.start(0, 1), y = b.start(1, 2);
  b.round(three, 3);
  b.round(three, 3, 1);
}

void loads(Bench& b) {
  Chat x = b.start(3, 9);
  b.round(x, 7);
  auto& q = b.copy.conductor();
  const size_t with = q.state_bytes();
  b.drafters().unload(b.source);
  CHECK(q.state_bytes() < with);
  const auto plain = [&](Chat& c) {
    const std::vector<uint32_t> ids{c.text.back()};
    const mqb::berghain::Run run{c.request, ids, {}};
    const uint32_t next = b.copy.batch().verify(b.list(1, 1, c.pos()), {&run, 1}, {})[0];
    const mqb::berghain::Keep keep{c.request, 0, next, {}};
    b.copy.batch().commit({&keep, 1});
    c.text.push_back(next);
    CHECK(b.right(c));
  };
  for (uint32_t i = 0; i < 3; ++i) plain(x);
  b.load();
  CHECK_EQ(q.state_bytes(), with);
  for (uint32_t i = 0; i < 3; ++i) plain(x);   // its ring lacks what was read without the drafter; its text goes on
  Chat y = b.start(4, 10);
  b.round(y, 7);
  b.round(y, 7, 3);
}
}  // namespace

int main() {
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens: a machine's card lock is not asked for
  ze_null::cards(4);
  ze_null::whole(true);
  ze_null::words(true);
  l0::Context first(0);
  std::vector<std::unique_ptr<l0::Context>> views;
  std::vector<l0::Context*> all{&first};
  for (uint32_t r = 1; r < 4; ++r) all.push_back(views.emplace_back(std::make_unique<l0::Context>(first, r)).get());
  for (uint32_t n : {1u, 2u, 4u}) {
    const std::span<l0::Context* const> cards(all.data(), n);
    for (const Form& f : {Form{.pairs = true}, Form{.kv = model::KvForm::Int8, .defers = true},
                          Form{.kv = model::KvForm::Int8, .host_walks = true, .pairs = true},
                          Form{.defers = true, .host_walks = true}}) {
      Bench b(cards, f);
      rounds(b);
      if (f.pairs) trees(b), changes_beside(b), held_branches(b);
      held(b);
      chats(b);
      failures(b);
      loads(b);
      short_rings(cards, f);
    }
    std::printf("small_family_drafter_test: %u card%s OK\n", n, n == 1 ? "" : "s");
  }
  return 0;
}
