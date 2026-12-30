// MTP's flow (mqb/speculation/kinds/mtp/kind.h) over the small test family's drafting layer, the family as a whole
// copy (mqb/engine/copy.h) on one card, two and four. No card, no checkpoint. The layer reads the request's history
// back out of the model's K/V rows, so a draft is SmallText::draft() only for the asked request at its place.
//   - every request of the copy alone, all of them together, more than a list has rows, at different depths and in
//     any order, behind steps that kept whole and part runs
//   - the same with lists bound to their requests: a list runs for the requests it is recorded for, also when they are
//     fewer than its rows and when more sets come by than are kept
//   - a draft's odds are its softmax over the whole vocabulary; a sampled request takes the largest of its row's
//     logits over the temperature plus the model's noise, of the row its own step left, also behind a prompt
//   - a request that stops leaves the others their drafts
//   - a chat loaded into another request drafts there as it did
//   - all of it for a model whose requests' kept rows wait for their next step, and for one whose layer lies whole on
//     the last card: the others wait on the device for its rows, and a call in which they never come fails alone
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "check.h"
#include "common/noise.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/kernel.h"
#include "l0/module.h"
#include "l0/ze_null.h"
#include "model/registry.h"
#include "model/small_family/small_family.h"
#include "mqb/engine/copy.h"
#include "mqb/speculation/kinds/mtp/kind.h"
#include "mqb/speculation/speculation_engine.h"

namespace {

using namespace mqb::speculation;
using mqb::engine::BatchCards;
using mqb::engine::Conductor;

constexpr uint32_t kRequests = 4;
using Four = std::array<uint32_t, kRequests>;
constexpr Four kNone{99, 99, 99, 99};

// ---- the family's layer with lists bound to their requests ----------------------------------------------------------

Four g_set[4];           // by card: the requests the last table was written for
uint32_t g_recorded = 0, g_kept = 0;   // lists recorded, and those whose launches are still held

// bound(requests): the list runs for the requests it was recorded for
bool bound_kernel(const ze_null::Launch& l) {
  CHECK(l.value<Four>(0) == g_set[l.card]);
  return true;
}

class BoundHead final : public StepHead {
 public:
  BoundHead(l0::Context& ctx, StepHead& in, uint32_t card)
      : in_(in), card_(card),
        module_(ctx.module((std::filesystem::temp_directory_path() / "small_family" / "small.bin").string())) {}
  uint32_t depth() const override { return in_.depth(); }
  std::span<const uint32_t> rows() const override { return kRows; }
  bool bound() const override { return true; }
  uint32_t kept_sets() const override { return 2; }
  std::shared_ptr<void> record(const StepList& list, l0::CmdList& into) override {
    l0::Kernel k = module_->kernel("bound_step");
    k.arg(0, of(list));
    into.launch(k, 1);
    ++g_recorded;
    ++g_kept;
    return {nullptr, [in = in_.record(inner(list), into)](void*) { --g_kept; }};
  }
  std::vector<model::ListWords> words(const StepList& list) override { return in_.words(inner(list)); }
  void set(const StepList& list, std::span<const Row> table) override {
    CHECK_EQ(table.size(), list.requests.size());
    for (uint32_t i = 0; i < table.size(); ++i) CHECK_EQ(table[i].request, list.requests[i]);
    g_set[card_] = of(list);
    in_.set(inner(list), table);
  }
  mqb::engine::Candidates found(const StepList& list) override { return of(list), in_.found(inner(list)); }
  const float* stat(const StepList& list) const override { return of(list), in_.stat(inner(list)); }
  const void* logits(const StepList& list, uint32_t row) const override { return in_.logits(inner(list), row); }
  bool layer_here() const override { return in_.layer_here(); }

 private:
  static constexpr std::array<uint32_t, 3> kRows{1, 2, 4};   // three requests take the list of four
  static StepList inner(const StepList& list) { return {.rows = list.rows == 1 ? 1u : 4u, .step = list.step, .requests = {}}; }
  static Four of(const StepList& list) {
    CHECK(!list.requests.empty() && list.requests.size() <= list.rows);
    Four f = kNone;
    for (uint32_t i = 0; i < list.requests.size(); ++i) {
      CHECK(i == 0 || list.requests[i - 1] < list.requests[i]);
      f[i] = list.requests[i];
    }
    return f;
  }
  StepHead& in_;
  const uint32_t card_;
  std::shared_ptr<l0::Module> module_;
};

class BoundTaps final : public Taps {
 public:
  BoundTaps(l0::Context& ctx, Taps& in, uint32_t card) : in_(in), head_(ctx, *in.step_head(), card) {}
  TapRows rows() const override { return in_.rows(); }
  bool here() const override { return in_.here(); }
  const void* step_taps(const model::ListKey& list) const override { return in_.step_taps(list); }
  uint32_t most_step_rows() const override { return in_.most_step_rows(); }
  Embedding embedding() const override { return in_.embedding(); }
  Head head() const override { return in_.head(); }
  const model::CardSeat::Landing* landing(uint32_t rows) const override { return in_.landing(rows); }
  StepHead* step_head() override { return &head_; }
  uint32_t max_len() const override { return in_.max_len(); }
  uint32_t requests() const override { return in_.requests(); }

 private:
  Taps& in_;
  BoundHead head_;
};

// The kind over the family's layer as it is, or with bound lists; keeps the drafter it made.
struct TestKind final : Kind {
  const bool binds;
  mutable std::vector<std::unique_ptr<BoundTaps>> taps;   // they outlive the drafter
  mutable Drafter* made = nullptr;
  explicit TestKind(bool b) : binds(b) {}
  std::string_view name() const override { return "MTP"; }
  uint32_t number() const override { return kMtp; }
  bool fits(std::span<Taps* const>, const Load&, std::string*) const override { return true; }
  std::vector<size_t> plan(std::span<Taps* const> cards, const Load& load) const override {
    return mtp::mtp().plan(cards, load);
  }
  std::unique_ptr<Drafter> make(std::span<l0::Context* const> ctx, std::span<Taps* const> of,
                                std::span<const model::CardSeat> own, const Load& load) const override {
    std::vector<Taps*> v;
    for (uint32_t c = 0; c < of.size(); ++c)
      v.push_back(binds ? taps.emplace_back(std::make_unique<BoundTaps>(*ctx[c], *of[c], c)).get() : of[c]);
    std::string why;
    CHECK(mtp::mtp().fits(v, load, &why));
    auto d = mtp::mtp().make(ctx, v, own, load);
    made = d.get();
    return d;
  }
};

// ---- the copy -------------------------------------------------------------------------------------------------------

struct Chat {
  uint32_t request = 0;
  std::vector<uint32_t> text{};   // the ids read so far, and the pending one behind them
  uint32_t pos() const { return uint32_t(text.size()) - 1; }
};

struct World {
  std::span<l0::Context* const> ctx;
  small::SmallText model{};
  TestKind kind;
  std::unique_ptr<mqb::engine::Copy> copy;
  uint32_t source = 0;

  World(std::span<l0::Context* const> cards, const char* name, bool binds) : ctx(cards), kind(binds) {
    model::CheckpointFacts facts;
    facts.model_type = name;
    const model::ModelFamily* family = model::family_of(facts);
    CHECK(family != nullptr);
    const model::CopyAsk ask{.max_len = 80, .requests = kRequests, .pool_pages = 40, .kv = model::KvForm::Bf16};
    mqb::engine::Copy::Prompt prompt;
    prompt.cut.rows = {{0, small::kPromptRows}};
    prompt.cut.lanes = 2, prompt.cut.multiple = 8, prompt.cut.runs = 3, prompt.cut.even = 8;
    prompt.cut.block = small::kBlock, prompt.cut.grid = 8, prompt.cut.stride = small::kBlock;
    prompt.split = [n = uint32_t(cards.size())](uint32_t rows, uint32_t) {
      return mqb::fiber::UbersMeerFiber::whole(n, rows);
    };
    prompt.waits = model::Wait::Word;
    copy = std::make_unique<mqb::engine::Copy>(ctx, *family, facts, ask, prompt, BatchCards::Prices{});
    copy->conductor().set_bounds_ms(2000);
    CHECK(kind_of(kMtp) == &mtp::mtp());
    source = spec().load(kind, {});
    CHECK_EQ(spec().facts(source).most, small::kDraftDepth);
    CHECK_EQ(spec().bytes(0), size_t(0));
  }
  SpeculationEngine& spec() { return copy->drafters(); }
  Conductor& conductor() { return copy->conductor(); }

  Chat start(uint32_t request, uint32_t id) {
    conductor().reset(request);
    conductor().set_pending(request, id);
    return {request, {id}};
  }
  // A step of `rows` rows whose drafts up to `right` are the model's own.
  void step(Chat& c, uint32_t rows, uint32_t right) {
    const std::vector<uint32_t> ahead = model.write(c.text, rows);
    std::vector<uint32_t> ids(ahead.begin() + c.pos(), ahead.begin() + c.pos() + rows);
    if (right + 1 < rows) ids[right + 1] = (ids[right + 1] + 1) % small::kVocab;
    const std::vector<mqb::berghain::ListFacts>& lists = copy->batch().facts().lists;
    const auto l = std::ranges::find_if(lists, [&](const mqb::berghain::ListFacts& x) {
      return x.rows == rows && !x.trees && x.least <= 1 && c.pos() >= x.from && c.pos() < x.until;
    });
    CHECK(l != lists.end());
    const mqb::berghain::Run run{c.request, ids, {}};
    const std::span<const uint32_t> best = copy->batch().verify(uint32_t(l - lists.begin()), {&run, 1}, {});
    const uint32_t kept = std::min(right + 1, rows);
    CHECK_EQ(best[kept - 1], ahead[c.pos() + kept]);
    const mqb::berghain::Keep keep{c.request, kept - 1, best[kept - 1], {}};
    copy->batch().commit({&keep, 1});
    c.text.insert(c.text.end(), ids.begin() + 1, ids.begin() + kept);
    c.text.push_back(best[kept - 1]);
  }

  static Ask ask(const Chat& c, uint32_t depth, float T = 0, uint64_t seed = 0) {
    return {.request = c.request, .pos = c.pos(), .anchor = c.text.back(), .depth = depth, .temperature = T, .seed = seed};
  }
  void check(const Chat& c, uint32_t depth) {
    const mqb::draft_tree::DraftTree o = spec().offer(source, c.request, 0);
    CHECK_EQ(o.ids.size(), size_t(depth));
    std::vector<uint32_t> text = c.text;
    for (uint32_t j = 0; j < depth; ++j) {
      CHECK_EQ(o.ids[j], model.draft(text));
      CHECK(o.odds[j] > 0 && o.odds[j] <= (j ? o.odds[j - 1] : 1.0));
      text.push_back(o.ids[j]);
    }
  }
  // `chats` in this order, each at its depth; at a temperature near 0 a draw is the best id.
  void draft(std::span<const Chat* const> chats, std::span<const uint32_t> depths, float T = 0) {
    std::vector<Ask> v;
    for (size_t i = 0; i < chats.size(); ++i) v.push_back(ask(*chats[i], depths[i], T, 5 + i));
    spec().draft(source, v);
    for (size_t i = 0; i < chats.size(); ++i) check(*chats[i], depths[i]);
  }
  void draft(const Chat& c, uint32_t depth, float T = 0) {
    const Chat* const one[1] = {&c};
    draft(one, {&depth, 1}, T);
  }
  // Row `row` of the last first step in the family's list of `rows` rows, over the whole vocabulary.
  std::vector<float> logits(uint32_t rows, uint32_t row) {
    std::vector<float> all;
    for (uint32_t c = 0; c < ctx.size(); ++c) {
      Taps& t = copy->share(c).taps();
      std::vector<float> part(t.head().rows);
      l0::CmdList now = l0::CmdList::immediate_copy(*ctx[c]);
      now.copy(part.data(), t.step_head()->logits({.rows = rows, .step = 0, .requests = {}}, row), part.size() * 4);
      all.insert(all.end(), part.begin(), part.end());
    }
    CHECK_EQ(all.size(), size_t(small::kVocab));
    return all;
  }
  // The first draft of four requests against their rows: the id and its share of the softmax.
  void rows(std::span<const Chat* const> chats, float T) {
    std::vector<Ask> v;
    for (const Chat* c : chats) v.push_back(ask(*c, 1, T, 0xABCDEF0123ull + c->request));
    spec().draft(source, v);
    bool drew = false;
    for (uint32_t i = 0; i < chats.size(); ++i) {
      const uint32_t row = kind.binds ? chats[i]->request : i;   // a bound list has them in rising order
      std::vector<float> l = logits(4, row);
      const uint32_t best = uint32_t(std::ranges::max_element(l) - l.begin());
      for (uint32_t id = 0; id < l.size() && T > 0; ++id)
        l[id] = l[id] / T - std::log(-std::log1p(-common::murmur3_uniform(v[i].seed, v[i].pos + (1u << 30), id)));
      const uint32_t want = uint32_t(std::ranges::max_element(l) - l.begin());
      double sum = 0;
      for (float x : l) sum += std::exp(double(x) - l[want]);
      const mqb::draft_tree::DraftTree o = spec().offer(source, chats[i]->request, 0);
      CHECK_EQ(o.ids.size(), size_t(1));
      CHECK_EQ(o.ids[0], want);
      CHECK_NEAR(kind.made->stepped(chats[i]->request).p, 1 / sum, 1e-4);
      drew = drew || want != best;
    }
    CHECK_EQ(drew, T > 0);
  }
};

void test(std::span<l0::Context* const> ctx, const char* family, bool binds) {
  World w(ctx, family, binds);
  std::vector<Chat> chats;
  for (uint32_t r = 0; r < kRequests; ++r) chats.push_back(w.start(r, 5 + 7 * r));
  const std::array<const Chat*, 4> all{&chats[2], &chats[0], &chats[3], &chats[1]};
  const auto together = [&] {
    w.draft(all, std::array<uint32_t, 4>{3, 1, 2, 3});
    const std::array<const Chat*, 2> two{&chats[3], &chats[1]};
    w.draft(two, std::array<uint32_t, 2>{2, 3});
    const std::array<const Chat*, 3> three{&chats[3], &chats[1], &chats[2]};
    w.draft(three, std::array<uint32_t, 3>{3, 3, 1});
  };
  for (uint32_t i = 0; i < 4; ++i) {   // each at another place, whole and part runs kept
    for (Chat& c : chats) {
      w.step(c, 4, (i + c.request) % 4);
      w.draft(c, 1 + (i + c.request) % 3);
    }
    together();
  }
  w.rows(all, 0);

  // a prompt's own head row lies elsewhere: a sampled draft of several behind it reads its step's rows
  std::vector<uint32_t> ids(40);
  for (uint32_t i = 0; i < ids.size(); ++i) ids[i] = ((i + 6) * 2654435761u >> 11) % small::kVocab;
  w.conductor().reset(3);
  const mqb::prefill::Run run{.request = 3, .ids = ids, .last = true, .to_read = uint32_t(ids.size())};
  CHECK(!w.copy->read({.runs = {&run, 1}}).lost);
  chats[3].text = ids;
  chats[3].text.push_back(w.copy->prompt().head(3));
  w.draft(all, std::array<uint32_t, 4>{3, 2, 3, 3});
  w.rows(all, 0.05f);
  w.draft(all, std::array<uint32_t, 4>{3, 2, 3, 3}, 1e-12f);
  for (const Chat& c : chats) w.draft(c, 3, 1e-12f);

  // one stops at its first draft, the other goes on
  std::array<Ask, 2> asks{World::ask(chats[1], 3), World::ask(chats[2], 3)};
  asks[0].stop_below = 1.1;
  w.spec().draft(w.source, asks);
  CHECK_EQ(w.spec().offer(w.source, 1, 0).ids.size(), size_t(0));
  w.check(chats[2], 3);

  // a chat in another request
  const Chat& a = chats[0];
  std::vector<uint8_t> state(w.conductor().state_bytes()), rows(w.conductor().kv_bytes(a.pos()));
  w.conductor().save_state(0, state.data());
  w.conductor().save_kv(0, 0, a.pos(), rows.data());
  w.conductor().copier().save_wait();
  w.conductor().reset(2);
  CHECK(w.conductor().take_pages(2, a.pos()));
  w.conductor().load_kv(2, 0, a.pos(), rows.data());
  w.conductor().load_state(2, state.data(), a.pos());
  w.conductor().set_pending(2, a.text.back());
  chats[2].text = a.text;
  w.draft(chats[2], 3);
  w.step(chats[2], 4, 2);
  together();

  // the last card's rows never come: the drafts' requests lose their state, the others go on
  Taps& last = w.copy->share(uint32_t(ctx.size()) - 1).taps();
  CHECK(last.step_head()->layer_here());
  CHECK_EQ(w.copy->share(0).taps().step_head()->layer_here(), ctx.size() == 1 || last.event(1) == nullptr);
  if (last.event(1)) {
    w.conductor().set_bounds_ms(200);
    ze_null::lose(uint32_t(ctx.size()) - 1, ze_null::Signal::Event, 2);   // the second step's
    const std::array<Ask, 2> pair{World::ask(chats[1], 3), World::ask(chats[3], 3)};
    bool failed = false;
    try {
      w.spec().draft(w.source, pair);
    } catch (const std::exception&) {
      failed = true;
    }
    CHECK(failed);
    CHECK_EQ(ze_null::to_lose(uint32_t(ctx.size()) - 1, ze_null::Signal::Event), 0u);
    w.conductor().set_bounds_ms(2000);
    CHECK(w.conductor().lost(1) && w.conductor().lost(3) && !w.conductor().lost(0) && !w.conductor().lost(2));
    w.step(chats[0], 4, 1);
    w.draft(chats[0], 3);
    w.draft(chats[2], 3);
    for (uint32_t r : {1u, 3u}) {
      chats[r] = w.start(r, 40 + r);
      w.step(chats[r], 4, 3);
    }
    together();
  }
  if (binds) CHECK(g_kept <= 2 * 4 * small::kDraftDepth * ctx.size());   // kept_sets() a number of rows and step
}

}  // namespace

int main() {
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens: a machine's card lock is not asked for
  ze_null::cards(4);
  ze_null::whole(true);
  ze_null::kernel("bound_step", bound_kernel);
  l0::Context first(0);
  std::vector<std::unique_ptr<l0::Context>> views;
  std::vector<l0::Context*> all{&first};
  for (uint32_t r = 1; r < 4; ++r) all.push_back(views.emplace_back(std::make_unique<l0::Context>(first, r)).get());
  for (uint32_t n : {1u, 2u, 4u}) {
    for (const char* family : {"small", "small-defers", "small-last"})
      for (bool binds : {false, true}) test(std::span<l0::Context* const>(all.data(), n), family, binds);
    CHECK(g_recorded > 0);
    CHECK_EQ(g_kept, 0u);   // the copy is gone
    std::printf("mtp_kind_test: %u card%s OK\n", n, n == 1 ? "" : "s");
  }
  return 0;
}
