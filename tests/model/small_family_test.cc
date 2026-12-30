// The small test family (model/small_family/small_family.h) by itself, asked as model/model_family.h says, for copies
// of one, two and four cards, both widths of its K/V rows, its rows kept by a Keep list and deferred. No card, no
// model.
// small_copy.h asks it what a card engine asks.
//   - one row at a time over four pages and into the list for far positions, a list recorded again where its recording
//     ends: every id is SmallText's; the best ids of the list behind a step are too, and the row's logits agree
//   - drafts of which some are right: the ids behind the kept rows are the same, for every number of kept rows, also
//     where a keep is made shorter before its list has ridden
//   - a draft tree of which a path is kept, and steps behind it
//   - all of it again with the experts that lie in host memory computed by the CPU
//   - several requests in one list through its table, in another order each step; two in a list bound to their states,
//     one of them without rows for a step; one request's rows kept while others step
//   - a chat saved after a step and loaded into another request on other pages goes on with the same ids, and so does
//     the request it was saved from
//   - the rows a drafter reads are SmallText's for every row of a step, and for a kept path once its Keep list has run;
//     the drafting layer's drafts are SmallText's for one request and for three in a list, kept rows in place or not
//   - refused, with the words as they were: a run off its request's position, more rows kept than the step had, a list
//     outside its positions, pages the table does not hold
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

#include "check.h"
#include "l0/context.h"
#include "l0/ze_null.h"
#include "model/registry.h"
#include "model/small_family/small_copy.h"
#include "model/small_family/small_family.h"

namespace {
using namespace small;

// Drafts of which the first `right` are the model's own ids; the rows up to the first wrong one are kept, and with
// `less` one row fewer, by a second keep.
void verify(Copy& copy, const small::SmallText& model, Chat& c, uint32_t rows, uint32_t right, bool less = false) {
  const std::vector<uint32_t> ahead = model.write(c.text, rows);
  std::vector<uint32_t> ids(ahead.begin() + c.pos(), ahead.begin() + c.pos() + rows);
  if (right + 1 < rows) ids[right + 1] = (ids[right + 1] + 1) % small::kVocab;
  const ListKey key = list_for(copy, ListRole::Step, rows, c.pos(), std::array{c.request});
  const std::array runs{run_of(c, ids)};
  const std::vector<uint32_t> best = copy.step(key, runs);
  std::vector<uint32_t> read = c.text;
  for (uint32_t j = 0; j < rows; ++j) {   // the rows a drafter reads
    if (j > 0) read.push_back(ids[j]);
    CHECK(copy.tap(key, j) == model.taps(read));
  }
  uint32_t kept = 1;
  while (kept < rows && best[kept - 1] == ids[kept]) ++kept;
  CHECK_EQ(kept, std::min(right + 1, rows));
  const auto keep = [&](uint32_t n) {
    copy.keep(std::array{Kept{.list = key, .request = c.request, .had = rows, .rows = n, .pos = c.pos(),
                              .next = best[n - 1]}});
  };
  keep(kept);
  if (less) keep(--kept);
  c.text.insert(c.text.end(), ids.begin() + 1, ids.begin() + kept);
  c.text.push_back(best[kept - 1]);
}
// The drafting layer's drafts are the ones it makes of the chats' whole texts.
void drafted(Copy& copy, const small::SmallText& model, const std::vector<const Chat*>& chats, uint32_t rows) {
  const std::vector<std::vector<uint32_t>> got = copy.drafts(chats, rows, small::kDraftDepth);
  for (size_t i = 0; i < chats.size(); ++i) {
    std::vector<uint32_t> text = chats[i]->text;
    for (uint32_t id : got[i]) {
      CHECK_EQ(id, model.draft(text));
      text.push_back(id);
    }
  }
}
bool refuses(const std::function<void()>& f) {
  try {
    f();
  } catch (const std::logic_error&) {
    return true;
  }
  return false;
}

// `family`: another one than the registry's.
void test(std::span<l0::Context* const> cards, model::KvForm kv, bool defers, const model::ModelFamily* family = nullptr) {
  model::CheckpointFacts facts;
  facts.model_type = defers ? "small-defers" : "small";
  if (!family) family = model::family_of(facts);
  CHECK(family != nullptr);
  const small::SmallText model(kv);
  const auto right_text = [&](const Chat& c) {
    return c.text == model.write({c.text[0]}, uint32_t(c.text.size()) - 1);
  };
  Copy copy(cards, *family, {.max_len = 80, .requests = kRequests, .pool_pages = kPages, .kv = kv, .draft_trees = true});
  for (const ListRow& l : copy.card(0).lists()) CHECK(l.exact);

  // one row at a time, past the end of the near list and of its first recording
  Chat a = chat(copy, 0, 5, 0);
  for (uint32_t i = 0; i < 60; ++i) plain(copy, a);
  CHECK(right_text(a));
  CHECK_EQ(copy.recordings, 3u);   // near for 32 positions, near again, far

  // the list behind a step, and the row's logits
  Chat b = chat(copy, 1, 9, 1);
  {
    const ListKey one = list_for(copy, ListRole::Step, 1, 0, std::array{b.request});
    const std::array ids{b.text[0]};
    const uint32_t top = copy.step(one, std::array{run_of(b, ids)})[0];
    const std::vector<uint32_t> best = copy.best(1)[0];
    CHECK_EQ(best[0], top);
    CHECK(best == model.best(ids, uint32_t(best.size())));
    const std::vector<float> row = copy.logits(one, 0);
    CHECK_EQ(row.size(), size_t(small::kVocab));
    CHECK_EQ(uint32_t(std::ranges::max_element(row) - row.begin()), top);
    copy.reset(b.request);   // nothing of it kept
  }

  // drafts, every number of right ones, on the lists of 4 (two variants) and 8 rows
  for (uint32_t right = 0; right < 4; ++right) verify(copy, model, b, 4, right);
  for (uint32_t right : {7u, 0u, 5u}) verify(copy, model, b, 8, right);
  verify(copy, model, b, 4, 2, true);
  plain(copy, b);
  CHECK(right_text(b));

  // a tree: two children at the root, the second one right, then a wrong and a right child of it, twice
  {
    const std::vector<uint32_t> next = model.write(b.text, 3);
    const uint32_t p = b.pos();
    const auto wrong = [&](uint32_t i) { return (next[p + i] + 3) % small::kVocab; };
    const std::array ids{next[p], wrong(1), next[p + 1], wrong(2), next[p + 2], wrong(3)};
    const std::array<uint8_t, 6> parent{0, 0, 0, 2, 2, 4};
    const ListKey key = list_for(copy, ListRole::Tree, 6, p, std::array{b.request});
    const std::vector<uint32_t> best = copy.step(key, std::array{run_of(b, ids, 0, parent)});
    CHECK_EQ(best[0], ids[2]);
    CHECK_EQ(best[2], ids[4]);
    CHECK_EQ(best[4], next[p + 3]);
    std::vector<uint32_t> branch = b.text;   // a wrong branch is computed as its own text
    branch.push_back(ids[1]);
    CHECK_EQ(best[1], model.best(branch)[0]);
    const std::array<uint8_t, 3> path{0, 2, 4};
    copy.keep(std::array{Kept{.list = key, .request = b.request, .had = 6, .rows = 3, .pos = p, .next = best[4],
                              .path = path}});
    if (!defers) {   // the kept path's taps are in order once its Keep list has run
      copy.settle(b.request);
      for (uint32_t j = 0; j < 3; ++j) CHECK(copy.tap(key, j) == model.taps(std::span(next).first(p + 1 + j)));
    } else {
      CHECK(copy.card(0).taps().step_taps(key) == nullptr);
    }
    b.text.insert(b.text.end(), {ids[2], ids[4], best[4]});
    drafted(copy, model, {&b}, 1);   // it reads the path's rows, moved or not
    verify(copy, model, b, 4, 2);
    plain(copy, b);
    CHECK(right_text(b));
  }

  // several requests in one list, another order and other row counts each step
  Chat c = chat(copy, 2, 33, 2), d = chat(copy, 3, 60, 3);
  std::vector<Chat*> all{&b, &c, &d};
  for (uint32_t i = 0; i < 4; ++i) {
    std::ranges::rotate(all, all.begin() + 1);
    std::vector<std::vector<uint32_t>> ids;
    std::vector<StepRun> runs;
    std::vector<uint32_t> requests;
    for (uint32_t k = 0; k < all.size(); ++k) {
      const std::vector<uint32_t> ahead = model.write(all[k]->text, 1 + k);
      ids.emplace_back(ahead.begin() + all[k]->pos(), ahead.end() - 1);
      requests.push_back(all[k]->request);
    }
    for (uint32_t k = 0, row0 = 0; k < all.size(); row0 += uint32_t(ids[k].size()), ++k)
      runs.push_back(run_of(*all[k], ids[k], row0));
    const ListKey key = list_for(copy, ListRole::Step, 16, 0, requests);
    const std::vector<uint32_t> best = copy.step(key, runs);
    std::vector<Kept> kept;
    for (uint32_t k = 0; k < all.size(); ++k) {
      const uint32_t n = uint32_t(ids[k].size());
      kept.push_back({.list = key, .request = all[k]->request, .row0 = runs[k].row0, .had = n, .rows = n,
                      .pos = all[k]->pos(), .next = best[runs[k].row0 + n - 1]});
    }
    // one call for all of them, or one a request: the Keep list rides once either way
    if (i % 2 == 0) copy.keep(kept);
    else for (const Kept& k : kept) copy.keep(std::array{k});
    for (uint32_t k = 0; k < all.size(); ++k) {
      all[k]->text.insert(all[k]->text.end(), ids[k].begin() + 1, ids[k].end());
      all[k]->text.push_back(kept[k].next);
    }
    // two of them step again by themselves; what the third keeps waits
    if (i == 1) plain(copy, *all[0]), verify(copy, model, *all[1], 4, 1);
  }
  drafted(copy, model, {&d, &b, &c}, small::kDraftRows);
  // a list bound to the states of two requests; the second has no rows in every other step
  for (uint32_t i = 0; i < 4; ++i) {
    const ListKey key = list_for(copy, ListRole::Step, 8, 0, std::array{c.request, d.request}, true);
    const std::array idc{c.text.back()}, idd{d.text.back()};
    std::vector<StepRun> runs{run_of(c, idc, 0)};
    if (i % 2 == 0) runs.push_back(run_of(d, idd, 4));
    const std::vector<uint32_t> best = copy.step(key, runs);
    std::vector<Kept> kept;
    for (const StepRun& r : runs)
      kept.push_back({.list = key, .request = r.request, .row0 = r.row0, .had = 1, .rows = 1, .pos = r.pos,
                      .next = best[r.row0]});
    copy.keep(kept);
    c.text.push_back(best[0]);
    if (i % 2 == 0) d.text.push_back(best[4]);
  }
  for (const Chat* x : {&b, &c, &d}) CHECK(right_text(*x));

  // a chat through its pieces: into request 0, whose own chat ends, on other pages
  verify(copy, model, d, 4, 1);
  CHECK_EQ(copy.card(0).settled(d.request), !defers);
  Copy::Image image = copy.save(d);
  Chat e = chat(copy, 0, 0, 4);
  e.text = d.text;
  copy.load(e, image);
  for (uint32_t i = 0; i < 3; ++i) plain(copy, e);
  for (uint32_t i = 0; i < 3; ++i) plain(copy, d);
  CHECK(e.text == d.text);
  CHECK(right_text(d));

  // refused, and the chat goes on
  const ListKey own = list_for(copy, ListRole::Step, 1, 0, std::array{d.request});
  const std::array id{d.text.back()};
  StepRun off = run_of(d, id);
  ++off.pos;
  CHECK(refuses([&] { copy.card(0).set_step(own, std::array{off}); }));
  std::vector<ListKey> none;
  CHECK(refuses([&] {
    copy.card(0).keep(std::array{Kept{.list = own, .request = d.request, .had = 1, .rows = 2, .pos = d.pos()}}, none);
  }));
  const ListKey far = list_for(copy, ListRole::Step, 1, 48, std::array{d.request});
  CHECK(refuses([&] { copy.card(0).set_step(far, std::array{run_of(d, id)}); }));
  Chat elsewhere = d;
  std::swap(elsewhere.pages[0], elsewhere.pages[1]);
  CHECK(refuses([&] { copy.card(0).set_step(own, std::array{run_of(elsewhere, id)}); }));
  std::vector<uint8_t> state = image.state;
  CHECK(refuses([&] { copy.card(0).restored(d.request, d.pos(), state); }));   // the image stands elsewhere
  plain(copy, d);
  CHECK(right_text(d));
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
    const small::SmallFamily on_cpu({.host_experts = true});
    test(std::span<l0::Context* const>(all.data(), n), model::KvForm::Bf16, false, &on_cpu);
    std::printf("small_family_test: %u card%s OK\n", n, n == 1 ? "" : "s");
  }
  return 0;
}
