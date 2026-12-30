// The small test family (model/small_family/small_family.h) as a whole copy (mqb/engine/copy.h): through the card
// engine and the conductor, driven as the rounds drive them (mqb/engine/sides/batch_cards.h), on one card, two and
// four. No card, no model.
//   - one row at a time over the pages and into the list for far positions: every id is SmallText's
//   - drafts of which some are right, in the lists of 4 and 8 rows: the kept rows and the id behind them are
//     SmallText's, and so is the text that follows
//   - two requests in the list that takes any requests, and one that steps alone beside them
//   - a chat saved and loaded into another request goes on with the same ids
//   - a request that was reset starts a new text
//   - a profile: every launch of the lists that ran has its label and its time, the ids are the same, and a list
//     recorded without one has none
//   - a list the model has twice, once without logits: one list for the rounds, a step without a reader of its rows
//     takes the form without, and a request that reads them gets their best ids
//   - a pool too small for its requests grows by loans of the model's pages, the same on every card, and gives a loan
//     back once no request holds a page of it: asked for, and by itself
//   - a prompt read by the prompt pass over the copy, its first id and the steps behind it
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <span>
#include <vector>

#include "check.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/sync_event.h"
#include "l0/ze_null.h"
#include "model/registry.h"
#include "model/small_family/small_family.h"
#include "mqb/engine/copy.h"
#include "mqb/engine/launch_times.h"

namespace {
using mqb::engine::BatchCards;
using mqb::engine::Conductor;

struct Chat {
  uint32_t request = 0;
  std::vector<uint32_t> text{};   // the ids read so far, and the pending one behind them
};

// The first list of chains of `rows` rows for so many requests, the deepest of them at `pos`.
uint32_t list_of(const BatchCards& cards, uint32_t rows, uint32_t requests, uint32_t pos) {
  const std::vector<mqb::berghain::ListFacts>& lists = cards.facts().lists;
  for (uint32_t i = 0; i < lists.size(); ++i)
    if (const mqb::berghain::ListFacts& l = lists[i]; l.rows == rows && !l.trees && requests >= l.least &&
                                                 requests <= l.most && pos >= l.from && pos < l.until)
      return i;
  CHECK(false);
  return 0;
}

// `rows` rows of one request: its pending id and drafts of which the first `right` are the model's own.
void verify(BatchCards& cards, const small::SmallText& model, Chat& c, uint32_t list, uint32_t rows, uint32_t right) {
  const std::vector<uint32_t> ahead = model.write(c.text, rows);
  const size_t at = c.text.size() - 1;
  std::vector<uint32_t> ids(ahead.begin() + at, ahead.begin() + at + rows);
  if (right + 1 < rows) ids[right + 1] = (ids[right + 1] + 1) % small::kVocab;
  CHECK_EQ(cards.pos(c.request), uint32_t(at));
  CHECK_EQ(cards.pending(c.request), c.text.back());
  const mqb::berghain::Run run{c.request, ids, {}};
  const std::span<const uint32_t> best = cards.verify(list_of(cards, list, 1, uint32_t(at)), {&run, 1}, {});
  uint32_t kept = 1;
  while (kept < rows && best[kept - 1] == ids[kept]) ++kept;
  CHECK_EQ(kept, std::min(right + 1, rows));
  const mqb::berghain::Keep keep{c.request, kept - 1, best[kept - 1], {}};
  cards.commit({&keep, 1});
  c.text.insert(c.text.end(), ids.begin() + 1, ids.begin() + kept);
  c.text.push_back(best[kept - 1]);
}

void test(std::span<l0::Context* const> ctx, model::KvForm kv, bool defers) {
  model::CheckpointFacts facts;
  facts.model_type = defers ? "small-defers" : "small";
  const model::ModelFamily* family = model::family_of(facts);
  CHECK(family != nullptr);
  const small::SmallText model(kv);
  const model::CopyAsk ask{.max_len = 80, .requests = 4, .pool_pages = 40, .kv = kv};
  const uint32_t n = uint32_t(ctx.size());

  // the whole copy as the programs make it; the prompt's cut is the family's own test's
  mqb::engine::Copy::Prompt prompt;
  prompt.cut.rows = {{0, small::kPromptRows}};
  prompt.cut.lanes = 2, prompt.cut.multiple = 8, prompt.cut.runs = 3, prompt.cut.even = 8;
  prompt.cut.block = small::kBlock, prompt.cut.grid = 8, prompt.cut.stride = small::kBlock;
  prompt.split = [n](uint32_t rows, uint32_t) { return mqb::fiber::UbersMeerFiber::whole(n, rows); };
  prompt.waits = model::Wait::Word;
  mqb::engine::Copy copy(ctx, *family, facts, ask, prompt, {});
  Conductor& conductor = copy.conductor();
  conductor.set_bounds_ms(2000);
  BatchCards& cards = copy.batch();
  const auto right_text = [&](const Chat& c) {
    return c.text == model.write({c.text[0]}, uint32_t(c.text.size()) - 1);
  };
  const auto start = [&](uint32_t request, uint32_t id) {
    conductor.reset(request);
    conductor.set_pending(request, id);
    return Chat{request, {id}};
  };

  // one row at a time, past the near list's positions
  Chat a = start(0, 5);
  for (uint32_t i = 0; i < 40; ++i) verify(cards, model, a, 1, 1, 0);
  CHECK(right_text(a));

  // drafts in the lists of 4 and 8 rows, every number of right ones
  Chat b = start(1, 9);
  for (uint32_t right = 0; right < 4; ++right) verify(cards, model, b, 4, 4, right);
  for (uint32_t right : {0u, 3u, 7u}) verify(cards, model, b, 8, 8, right);
  CHECK(right_text(b));

  // two requests in one list, another alone beside them
  Chat c = start(2, 17), d = start(3, 23);
  for (uint32_t i = 0; i < 6; ++i) {
    std::array<std::vector<uint32_t>, 2> ids;
    std::array<mqb::berghain::Run, 2> runs;
    Chat* const two[2] = {i % 2 ? &d : &c, i % 2 ? &c : &d};   // in another order each step
    for (uint32_t k = 0; k < 2; ++k) {
      const std::vector<uint32_t> ahead = model.write(two[k]->text, 2);
      ids[k].assign(ahead.end() - 3, ahead.end() - 1);
      runs[k] = {two[k]->request, ids[k], {}};
    }
    const std::span<const uint32_t> best = cards.verify(list_of(cards, 16, 2, 0), runs, {});
    std::array<mqb::berghain::Keep, 2> keeps;
    for (uint32_t k = 0; k < 2; ++k) {
      CHECK_EQ(best[2 * k], ids[k][1]);
      keeps[k] = {two[k]->request, 1, best[2 * k + 1], {}};
      two[k]->text.push_back(ids[k][1]);
      two[k]->text.push_back(best[2 * k + 1]);
    }
    cards.commit(keeps);
    verify(cards, model, b, 1, 1, 0);
  }
  CHECK(right_text(c) && right_text(d) && right_text(b));

  // a chat saved, its request reset for a new text, the chat loaded into it again
  std::vector<uint8_t> state(conductor.state_bytes()), rows(conductor.kv_bytes(cards.pos(a.request)));
  const uint32_t at = cards.pos(a.request);
  conductor.save_state(a.request, state.data());
  conductor.save_kv(a.request, 0, at, rows.data());
  conductor.copier().save_wait();
  Chat e = start(a.request, 31);
  for (uint32_t i = 0; i < 5; ++i) verify(cards, model, e, 1, 1, 0);
  CHECK(right_text(e));
  conductor.reset(a.request);
  CHECK(conductor.take_pages(a.request, at));
  conductor.load_kv(a.request, 0, at, rows.data());
  conductor.load_state(a.request, state.data(), at);
  conductor.set_pending(a.request, a.text.back());
  for (uint32_t i = 0; i < 5; ++i) verify(cards, model, a, 1, 1, 0);
  CHECK(right_text(a));

  // a profile: steps of one row and drafts kept in part, then the lists plain again
  conductor.profile(true);
  verify(cards, model, a, 1, 1, 0);
  verify(cards, model, a, 4, 4, 1);
  verify(cards, model, a, 1, 1, 0);
  verify(cards, model, a, 4, 4, 1);
  CHECK(right_text(a));
  conductor.settle(a.request);   // the last step's Keep list, or the list that settles a deferred state
  for (uint32_t r = 0; r < n; ++r) {
    bool steps = false, keeps = false;
    const std::vector<mqb::engine::card::Card::Ran> ran = conductor.card(r).ran();
    mqb::engine::LaunchTimes times;
    times.add(ran);
    size_t all = 0;
    for (const auto& [key, launches] : ran) {
      all += launches->size();
      const std::span<const std::string> what = launches->labels();
      const model::ListRole role = conductor.card(r).table()[key.list].role;
      if (role == model::ListRole::Step) {
        steps = true;
        // the attention, the experts' embedding, route and two products, the rest; a send and a take a further card
        CHECK_EQ(what.size(), 6 + 2 * size_t(n - 1));
        CHECK_EQ(what.front(), std::string("L0 small_attend small"));
        CHECK_EQ(what.back(), std::string("L0 small_finish small"));
      } else {
        keeps |= role == (defers ? model::ListRole::Settle : model::ListRole::Keep);
        CHECK_EQ(what.size(), 1u);
        CHECK(what[0] == "-- small_keep small" || what[0] == "-- small_best small");
      }
      for (size_t i = 0; i < what.size(); ++i) CHECK_EQ(launches->us(i), 1.0);
    }
    CHECK(steps && keeps);
    CHECK_EQ(times.launches, all);
    CHECK_EQ(times.us, double(all));
    CHECK_EQ(times.kernels.at(0).name, std::string("small_attend small"));
    CHECK_EQ(times.layers.size(), 2u);   // the step's layer, and what belongs to none
    CHECK(conductor.card(r).ran().empty());
  }
  {   // the time ahead of a launch, by the kernel it is and the one before: from the last end of all before it
    mqb::engine::LaunchTimes times;
    const std::vector<std::string> labels{"L0 a x", "L0 b y", "L1 a x", "L1 b y"};
    const std::vector<l0::Event::Span> spans{{10, 20}, {23, 40}, {30, 35}, {45, 46}};
    times.add_stood(labels, spans);
    CHECK_EQ(times.stood.size(), 2u);
    CHECK_EQ(times.stood.at(0).name, std::string("b y behind a"));
    CHECK_EQ(times.stood.at(0).us, 8.0);   // 3 of the first pair, 5 of the second
    CHECK_EQ(times.stood.at(1).us, 0.0);   // it began before the one ahead of it ended
  }
  conductor.profile(false);
  verify(cards, model, a, 1, 1, 0);
  CHECK(right_text(a));
  for (uint32_t r = 0; r < n; ++r) CHECK(conductor.card(r).ran().empty());

  // the list of 4 rows has a form without logits
  {
    const auto logits = [&] { return conductor.card(0).table()[conductor.card(0).list(b.request).list].logits; };
    for (const bool reads : {true, false, true}) {
      const uint32_t at = cards.pos(b.request), list = list_of(cards, 4, 1, at);
      const std::vector<uint32_t> ahead = model.write(b.text, 4);
      const std::vector<uint32_t> ids4(ahead.begin() + at, ahead.begin() + at + 4);
      const mqb::berghain::Run r4{b.request, ids4, {}};
      const mqb::berghain::Request reader = b.request;
      const std::span<const uint32_t> best = cards.verify(list, {&r4, 1}, {&reader, reads ? 1u : 0u});
      CHECK_EQ(logits(), reads);
      for (uint32_t j = 0; j < 4; ++j) {
        CHECK_EQ(best[j], ahead[at + j + 1]);
        if (reads) CHECK_EQ(cards.row(j).ids[0], best[j]);
      }
      const mqb::berghain::Keep all{b.request, 3, best[3], {}};
      cards.commit({&all, 1});
      b.text.assign(ahead.begin(), ahead.begin() + at + 5);
    }
    CHECK(right_text(b));
  }

  // a prompt read by the prompt pass, its first id joined from the cards, and steps behind it
  std::vector<uint32_t> ids(40);
  for (uint32_t i = 0; i < ids.size(); ++i) ids[i] = ((i + 6) * 2654435761u >> 11) % small::kVocab;
  conductor.reset(d.request);
  const mqb::prefill::Run run{.request = d.request, .ids = ids, .last = true, .to_read = uint32_t(ids.size())};
  copy.prompt_copy().profile(true);
  copy.read({.runs = {&run, 1}});   // twice: the second call's launches take the first's events
  copy.prompt().head(d.request);
  const size_t launched = copy.prompt_copy().launches(0).size();
  conductor.reset(d.request);
  const mqb::prefill::Read read = copy.read({.runs = {&run, 1}});
  CHECK(!read.lost);
  CHECK_EQ(read.rows.at(0), uint32_t(ids.size()));
  CHECK_EQ(cards.pos(d.request), uint32_t(ids.size()));
  Chat p{d.request, ids};
  p.text.push_back(cards.head(d.request));   // as the rounds ask: the head runs now, its row is read behind it
  for (uint32_t r = 0; r < n; ++r) {   // the call's launches: its units' and the head's
    const l0::Launches& l = copy.prompt_copy().launches(r);
    if (r == 0) CHECK_EQ(l.size(), launched);
    CHECK_EQ(l.labels().front(), std::string("L0 small_prompt_attend small"));
    CHECK_EQ(l.labels().back(), std::string("-- small_prompt_head small"));
    for (size_t i = 0; i < l.size(); ++i) CHECK_EQ(l.us(i), 1.0);
  }
  copy.prompt_copy().profile(false);
  // the head's whole row: its largest is the first id. It does not wait for what runs on the copy engines
  std::vector<std::unique_ptr<l0::SyncEvent>> ends;
  std::vector<l0::CmdList> busy;
  for (l0::Context* const c : ctx) {
    ends.push_back(std::make_unique<l0::SyncEvent>(*c, std::vector<const l0::Context*>{c}));
    ends.back()->host_reset();
    busy.push_back(l0::CmdList::immediate_copy(*c));
    busy.back().wait_event(ends.back()->handle());
  }
  std::vector<float> row(small::kVocab);
  conductor.read_head(d.request, row.data(), row.size());
  for (size_t i = 0; i < busy.size(); ++i) ends[i]->host_signal(), busy[i].host_synchronize();
  CHECK_EQ(uint32_t(std::ranges::max_element(row) - row.begin()), p.text.back());
  for (uint32_t i = 0; i < 5; ++i) verify(cards, model, p, 1, 1, 0);
  CHECK(p.text == model.write(ids, 6));
}

// A snapshot point without an image: the save reads the state where it lives, the step right behind the call waits
// for it, and what it saved is the state of a prompt that ends at the point.
void in_place(std::span<l0::Context* const> ctx) {
  const small::SmallFamily family({.images = 0, .pool_experts = true});
  model::CheckpointFacts facts;
  facts.model_type = "small";
  const small::SmallText model;
  const model::CopyAsk ask{.max_len = 80, .requests = 2, .pool_pages = 2};
  mqb::engine::Copy::Prompt prompt;
  prompt.cut.rows = {{0, small::kPromptRows}};
  prompt.cut.block = small::kBlock, prompt.cut.grid = 8, prompt.cut.stride = small::kBlock;
  prompt.split = [n = uint32_t(ctx.size())](uint32_t rows, uint32_t) { return mqb::fiber::UbersMeerFiber::whole(n, rows); };
  prompt.waits = model::Wait::Word;
  mqb::engine::Copy copy(ctx, family, facts, ask, prompt, {});
  Conductor& c = copy.conductor();
  c.set_bounds_ms(2000);
  c.copier().save_beside(true);
  std::vector<uint32_t> ids(40);
  for (uint32_t i = 0; i < ids.size(); ++i) ids[i] = ((i + 3) * 2654435761u >> 11) % small::kVocab;
  const uint32_t point = small::kBlock;
  // the position is a word no card has: the family writes it when the save has ended
  const size_t bytes = c.state_bytes(), word = 4 + 4 * small::kHeads;
  std::vector<uint8_t> there(bytes), alone(bytes);
  const auto position = [&](const std::vector<uint8_t>& image) {
    uint32_t at = 0;
    std::memcpy(&at, image.data() + word, 4);
    return at;
  };
  c.reset(0);
  bool stop = false;
  const mqb::prefill::Run run{.request = 0, .ids = ids, .last = true, .snaps = {&point, 1}};
  const mqb::prefill::Read read = copy.read({.runs = {&run, 1},
                                    .stored = [&](uint32_t request, uint32_t at) {
                                      c.save_snapshot(request, at, there.data());
                                      stop = true;
                                    },
                                    .stop = [&] { return stop; }});
  CHECK(!read.lost);
  CHECK_EQ(read.rows.at(0), point);
  CHECK_EQ(position(there), 0u);   // nobody has asked for the save's end
  c.set_pending(0, ids[point]);
  Chat chat{0, {ids.begin(), ids.begin() + point + 1}};
  verify(copy.batch(), model, chat, 1, 1, 0);
  CHECK_EQ(position(there), point);   // the step waited for it
  c.reset(1);
  const mqb::prefill::Run whole{.request = 1, .ids = std::span(ids).first(point), .last = true};
  CHECK(!copy.read({.runs = {&whole, 1}}).lost);
  c.save_state(1, alone.data());
  c.copier().save_wait();
  CHECK(there == alone);
}

// Four requests on a pool of two pages; each takes one.
void loans(std::span<l0::Context* const> ctx, const model::ModelFamily& family, const model::CheckpointFacts& facts) {
  const small::SmallText model;
  const model::CopyAsk ask{.max_len = 80, .requests = 4, .pool_pages = 2};
  mqb::engine::Copy::Prompt prompt;
  prompt.cut.rows = {{0, small::kPromptRows}};
  prompt.cut.block = small::kBlock, prompt.cut.grid = 8, prompt.cut.stride = small::kBlock;
  prompt.split = [n = uint32_t(ctx.size())](uint32_t rows, uint32_t) { return mqb::fiber::UbersMeerFiber::whole(n, rows); };
  prompt.waits = model::Wait::Word;
  mqb::engine::Copy copy(ctx, family, facts, ask, prompt, {});
  Conductor& c = copy.conductor();
  c.set_bounds_ms(2000);
  BatchCards& cards = copy.batch();
  std::vector<Chat> chats;
  for (uint32_t r = 0; r < 4; ++r) {
    c.reset(r);
    c.set_pending(r, 11 + r);
    chats.push_back({r, {11 + r}});
  }
  const auto on = [&](Chat& chat) {
    for (uint32_t right : {0u, 2u, 3u}) verify(cards, model, chat, 4, 4, right);
    CHECK(chat.text == model.write({chat.text[0]}, uint32_t(chat.text.size()) - 1));
  };
  on(chats[0]), on(chats[1]);
  CHECK(!c.take_pages(2, 16));
  CHECK(!c.give_back_pages());   // nothing is borrowed
  CHECK(c.borrow_pages());
  const uint32_t loan = c.pool().pages_total() - 2;
  CHECK_EQ(loan, ctx.size() == 1 ? small::kLends : small::kLendsLast);   // the least any card gave
  CHECK_EQ(c.loans(), 1u);
  on(chats[2]), on(chats[0]);
  CHECK_EQ(c.pages_in_last(2), 1u);
  CHECK_EQ(c.pages_in_last(0), 0u);
  CHECK(!c.give_back_pages());   // request 2 writes in it
  c.reset(2);
  CHECK(c.give_back_pages());
  CHECK_EQ(c.pool().pages_total(), 2u);
  CHECK(!c.take_pages(2, 16));
  c.borrows_itself();   // from here on the pool asks before it refuses
  for (uint32_t r : {2u, 3u}) {
    chats[r].text.resize(1);
    c.reset(r);
    c.set_pending(r, chats[r].text[0]);
    on(chats[r]);
  }
  CHECK_EQ(c.loans(), 1u);
  on(chats[0]), on(chats[1]);
}
}  // namespace

int main() {
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens: a machine's card lock is not asked for
  ze_null::cards(4);
  ze_null::whole(true);
  l0::Context first(0);
  std::vector<std::unique_ptr<l0::Context>> views;
  std::vector<l0::Context*> all{&first};
  for (uint32_t r = 1; r < 4; ++r) all.push_back(views.emplace_back(std::make_unique<l0::Context>(first, r)).get());
  for (uint32_t n : {1u, 2u, 4u}) {
    for (model::KvForm kv : {model::KvForm::Bf16, model::KvForm::Int8})
      for (bool defers : {false, true}) test(std::span<l0::Context* const>(all.data(), n), kv, defers);
    model::CheckpointFacts facts;
    facts.model_type = "small";
    loans(std::span<l0::Context* const>(all.data(), n), *model::family_of(facts), facts);
    in_place(std::span<l0::Context* const>(all.data(), n));
    std::printf("small_family_conductor_test: %u card%s OK\n", n, n == 1 ? "" : "s");
  }
  return 0;
}
