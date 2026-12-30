// The flow of a model's own block drafter (mqb/speculation/kinds/dspark/kind.h) beside the small test family as a
// whole copy (mqb/engine/copy.h), on one card, two and four. No card, no checkpoint: the drafter's launches and memory
// are this file's, its kernels compute in host code on the driver that is not there, and a draft follows from every
// position its layers read and from the newest position's tap row. So a draft is the expected one only where every
// kept row and every prompt row is in its place in the right request's memory, and nothing else is.
//   - a request alone, past its window, behind steps that kept whole and part runs; several requests in one step and
//     in one round, at different depths
//   - a chat's image has the same bytes on any number of cards; loaded into another request it drafts as it did
//   - a request that was reset starts from nothing
//   - a prompt read with two snapshot points: a chat loaded from each drafts as one that wrote the same text
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "check.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/ze_null.h"
#include "model/registry.h"
#include "model/small_family/small_family.h"
#include "mqb/blocks/control.h"
#include "mqb/engine/copy.h"
#include "mqb/speculation/dflash/dflash_control.h"
#include "mqb/speculation/kinds/dspark/kind.h"
#include "mqb/speculation/speculation_engine.h"

namespace {

using namespace mqb::speculation;
using mqb::engine::BatchCards;
using mqb::engine::Conductor;

constexpr uint32_t kRequests = 4, kMaxLen = 80, kHeads = 4, kHeadDim = 4, kDepth = 7;
constexpr uint32_t kWindowLayers = 2, kLayers = 3, kWindow = 16;   // the last layer reads every position

uint32_t mix(uint32_t h, uint32_t v) {
  h = (h ^ v) * 0x01000193u;
  return h ^ (h >> 15);
}
template <class T>
T get(const uint8_t* p, size_t i = 0) {
  T v;
  ze_null::read(p + i * sizeof(T), &v, sizeof v);
  return v;
}
template <class T>
void put(uint8_t* p, const T& v, size_t i = 0) {
  ze_null::write(p + i * sizeof(T), &v, sizeof v);
}

// ---- the drafter's arithmetic ---------------------------------------------------------------------------------------

using Tap = std::array<uint32_t, 2>;
static_assert(sizeof(Tap) == kHeadDim * 2);
// What position p leaves in a head's place of a layer: K, then V.
std::array<Tap, 2> slot(const Tap& tap, uint32_t p, uint32_t layer, uint32_t head) {
  return {Tap{tap[0] ^ (layer * 0x10001), tap[1] + head}, Tap{p, tap[0] + 31 * layer + head}};
}
uint32_t first_read(uint32_t layer, uint32_t pos) {
  return layer < kWindowLayers && pos > kWindow ? pos - kWindow : 0;
}
uint32_t next_id(uint32_t digest, uint32_t pos, uint32_t j, uint32_t before) {
  return mix(mix(mix(digest, pos), j), before) % small::kVocab;
}

// ---- the kernels ----------------------------------------------------------------------------------------------------

struct Card {
  uint32_t heads = 0, first = 0;   // this card's K/V heads
};
// The arguments window_k, window_v, full_k, full_v from argument `at` on: head h of position p of a layer.
uint8_t* place(const ze_null::Launch& l, uint32_t at, const Card& c, uint32_t layer, uint32_t p, uint32_t h, bool v) {
  const bool window = layer < kWindowLayers;
  const size_t row = window ? size_t(layer) * kWindow + p % kWindow : p;
  return l.ptr(at + (window ? 0 : 2) + v) + (row * c.heads + h) * sizeof(Tap);
}
void store(const ze_null::Launch& l, uint32_t at, const Card& c, const Tap& tap, uint32_t p) {
  for (uint32_t layer = 0; layer < kLayers; ++layer)
    for (uint32_t h = 0; h < c.heads; ++h) {
      const std::array<Tap, 2> kv = slot(tap, p, layer, c.first + h);
      for (uint32_t v : {0u, 1u}) put(place(l, at, c, layer, p, h, v != 0), kv[v]);
    }
}
// draft(card, ctrl, window k, v, full k, v, tap): every head of a card says the same but for its number, so the cards
// draft the same ids.
bool draft_kernel(const ze_null::Launch& l) {
  const auto c = l.value<Card>(0);
  auto ctrl = get<mqb::blocks::Control>(l.ptr(1));
  const uint32_t pos = ctrl.pos;
  uint32_t digest = 0;
  for (uint32_t h = 0; h < c.heads; ++h) {
    uint32_t d = 0;
    for (uint32_t layer = 0; layer < kLayers; ++layer)
      for (uint32_t p = first_read(layer, pos); p < pos; ++p)
        for (bool v : {false, true}) {
          const Tap t = get<Tap>(place(l, 2, c, layer, p, h, v));
          d = mix(mix(d, t[0]), t[1] - (c.first + h));
        }
    if (h == 0) digest = d;
    CHECK_EQ(d, digest);
  }
  for (uint32_t w : get<Tap>(l.ptr(6))) digest = mix(digest, w);
  for (uint32_t j = 0; j < kDepth; ++j) ctrl.cur_token[j + 1] = next_id(digest, pos, j, ctrl.cur_token[j]);
  put(l.ptr(1), ctrl);
  return true;
}
// follow(card, rows, dctl, window k, v, full k, v, tap, taps)
bool follow_kernel(const ze_null::Launch& l) {
  const auto d = get<mqb::speculation::dflash::DFlashCtl>(l.ptr(2));
  CHECK(d.proj_n >= 1 && d.proj_n <= l.value<uint32_t>(1));
  for (uint32_t r = 0; r < d.proj_n; ++r) store(l, 3, l.value<Card>(0), get<Tap>(l.ptr(8), r), d.proj_pos + r);
  put(l.ptr(7), get<Tap>(l.ptr(8), d.proj_n - 1));
  return true;
}
// prompt(card, pos, n, window k, v, full k, v, tap, taps, scratch, its bytes)
bool prompt_kernel(const ze_null::Launch& l) {
  const uint32_t pos = l.value<uint32_t>(1), n = l.value<uint32_t>(2);
  CHECK(n >= 1);
  std::vector<Tap> rows(n);
  for (uint32_t r = 0; r < n; ++r) rows[r] = get<Tap>(l.ptr(8), r);
  const std::vector<uint8_t> used(l.value<uint64_t>(10), 0xEE);   // what the drafter does with its scratch
  if (!used.empty()) ze_null::write(l.ptr(9), used.data(), used.size());
  for (uint32_t r = 0; r < n; ++r) store(l, 3, l.value<Card>(0), rows[r], pos + r);
  put(l.ptr(7), rows[n - 1]);
  return true;
}

// ---- the model's side -----------------------------------------------------------------------------------------------

class SmallHead final : public BlockHead {
 public:
  SmallHead(l0::Context& ctx, uint32_t card, uint32_t cards)
      : card_{kHeads / cards, card * (kHeads / cards)}, row_(card_.heads * sizeof(Tap)),
        module_(ctx.module((std::filesystem::temp_directory_path() / "small_family" / "small.bin").string())),
        window_k_(ctx, l0::MemKind::Device, kRequests * window()), window_v_(ctx, l0::MemKind::Device, window_k_.size()),
        full_k_(ctx, l0::MemKind::Device, kRequests * full()), full_v_(ctx, l0::MemKind::Device, full_k_.size()),
        tap_(ctx, l0::MemKind::Device, kRequests * sizeof(Tap)) {}
  Shape shape() const override {
    return {.depth = kDepth, .window_layers = kWindowLayers, .window = kWindow, .full_layers = kLayers - kWindowLayers,
            .heads = card_.heads, .head_dim = kHeadDim, .tap_bytes = sizeof(Tap)};
  }
  Memory memory(Request r) const override {
    const auto of = [&](const l0::Mem& m, size_t one) { return static_cast<void*>(m.as<uint8_t>() + r * one); };
    return {of(window_k_, window()), of(window_v_, window()), of(full_k_, full()), of(full_v_, full()),
            of(tap_, sizeof(Tap)), r * window(), r * full()};
  }
  void draft(const Memory& m, void* ctrl, const void*, l0::CmdList& into) override {
    l0::Kernel k = module_->kernel("small_own_draft");
    k.arg(0, card_);
    k.arg_ptr(1, ctrl);
    memory(k, 2, m);
    into.launch(k, 1);
  }
  void follow(const Memory& m, const void* dctl, const void* taps, uint32_t rows, l0::CmdList& into) override {
    l0::Kernel k = module_->kernel("small_own_follow");
    k.arg(0, card_);
    k.arg(1, rows);
    k.arg_ptr(2, dctl);
    memory(k, 3, m);
    k.arg_ptr(8, taps);
    into.launch(k, 1);
  }
  void prompt(const Memory& m, const void* taps, uint32_t pos, uint32_t n, void* scratch, size_t scratch_bytes,
              l0::CmdList& into) override {
    l0::Kernel k = module_->kernel("small_own_prompt");
    k.arg(0, card_);
    k.arg(1, pos);
    k.arg(2, n);
    memory(k, 3, m);
    k.arg_ptr(8, taps);
    k.arg_ptr(9, scratch);
    k.arg(10, uint64_t(scratch_bytes));
    into.launch(k, 1);
  }

 private:
  static void memory(l0::Kernel& k, uint32_t at, const Memory& m) {
    for (const void* p : {m.window_k, m.window_v, m.full_k, m.full_v, m.tap}) k.arg_ptr(at++, p);
  }
  size_t window() const { return kWindowLayers * kWindow * row_; }
  size_t full() const { return size_t(kLayers - kWindowLayers) * kMaxLen * row_; }
  const Card card_;
  const size_t row_;
  std::shared_ptr<l0::Module> module_;
  l0::Mem window_k_, window_v_, full_k_, full_v_, tap_;
};

// The small family's taps with a block drafter beside them.
class OwnTaps final : public Taps {
 public:
  OwnTaps(l0::Context& ctx, Taps& in, uint32_t card, uint32_t cards) : in_(in), head_(ctx, card, cards) {}
  TapRows rows() const override { return in_.rows(); }
  bool here() const override { return in_.here(); }
  const void* step_taps(const model::ListKey& list) const override { return in_.step_taps(list); }
  uint32_t most_step_rows() const override { return in_.most_step_rows(); }
  Embedding embedding() const override { return in_.embedding(); }
  Head head() const override { return in_.head(); }
  const model::CardSeat::Landing* landing(uint32_t rows) const override { return in_.landing(rows); }
  BlockHead* block_head() override { return &head_; }
  uint32_t max_len() const override { return in_.max_len(); }
  uint32_t requests() const override { return in_.requests(); }

 private:
  Taps& in_;
  SmallHead head_;
};

struct OwnKind final : Kind {
  mutable std::vector<std::unique_ptr<OwnTaps>> taps;   // they outlive the drafter
  std::string_view name() const override { return "DSpark"; }
  uint32_t number() const override { return kDSpark; }
  Wants wants(const Load& load) const override { return dspark::dspark().wants(load); }
  bool fits(std::span<Taps* const>, const Load&, std::string*) const override { return true; }
  std::vector<size_t> plan(std::span<Taps* const> cards, const Load&) const override {
    return std::vector<size_t>(cards.size(), 0);
  }
  std::unique_ptr<Drafter> make(std::span<l0::Context* const> ctx, std::span<Taps* const> of,
                                std::span<const model::CardSeat> own, const Load& load) const override {
    std::string why;
    CHECK(!dspark::dspark().fits(of, load, &why) && !why.empty());   // the family has none of its own
    std::vector<Taps*> v;
    for (uint32_t c = 0; c < of.size(); ++c)
      v.push_back(taps.emplace_back(std::make_unique<OwnTaps>(*ctx[c], *of[c], c, uint32_t(of.size()))).get());
    CHECK(dspark::dspark().fits(v, load, &why));
    CHECK(!dspark::dspark().fits(v, {.path = {}, .most = kDepth + 1}, &why));
    auto d = dspark::dspark().make(ctx, v, own, load);
    const std::vector<size_t> plan = dspark::dspark().plan(v, load);
    for (uint32_t c = 0; c < of.size(); ++c) CHECK_EQ(d->part(c).bytes(), plan[c]);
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
  small::SmallText model{};
  OwnKind kind;
  std::unique_ptr<mqb::engine::Copy> copy;
  uint32_t source = 0;

  explicit World(std::span<l0::Context* const> ctx) {
    model::CheckpointFacts facts;
    facts.model_type = "small";
    const model::ModelFamily* family = model::family_of(facts);
    CHECK(family != nullptr);
    const model::CopyAsk ask{.max_len = kMaxLen, .requests = kRequests, .pool_pages = 40, .kv = model::KvForm::Bf16};
    mqb::engine::Copy::Prompt prompt;
    prompt.cut.rows = {{0, small::kPromptRows}};
    prompt.cut.lanes = 2, prompt.cut.multiple = 8, prompt.cut.runs = 3, prompt.cut.even = 8;
    prompt.cut.block = small::kBlock, prompt.cut.grid = 8, prompt.cut.stride = small::kBlock;
    prompt.split = [n = uint32_t(ctx.size())](uint32_t rows, uint32_t) { return mqb::fiber::UbersMeerFiber::whole(n, rows); };
    prompt.waits = model::Wait::Word;
    copy = std::make_unique<mqb::engine::Copy>(ctx, *family, facts, ask, prompt, BatchCards::Prices{});
    copy->conductor().set_bounds_ms(2000);
    CHECK(kind_of(kDSpark) == &dspark::dspark());
    source = spec().load(kind, {.path = {}, .aside = {.points = small::kImages}});
    CHECK_EQ(spec().facts(source).most, kDepth);
  }
  SpeculationEngine& spec() { return copy->drafters(); }
  Conductor& conductor() { return copy->conductor(); }

  Chat start(uint32_t request, uint32_t id) {
    conductor().reset(request);
    conductor().set_pending(request, id);
    return {request, {id}};
  }
  // `chats` step together, `rows` rows each, of which the drafts up to `right` are the model's own.
  void step(std::span<Chat* const> chats, uint32_t rows, uint32_t right) {
    const uint32_t all = rows * uint32_t(chats.size()), pos = chats[0]->pos();
    const std::vector<mqb::berghain::ListFacts>& lists = copy->batch().facts().lists;
    const auto list = std::ranges::find_if(lists, [&](const mqb::berghain::ListFacts& l) {
      return l.rows == all && !l.trees && chats.size() >= l.least && chats.size() <= l.most && pos >= l.from &&
             pos < l.until;
    });
    CHECK(list != lists.end());
    std::vector<std::vector<uint32_t>> ids;
    std::vector<mqb::berghain::Run> runs;
    ids.reserve(chats.size());
    for (Chat* c : chats) {
      const std::vector<uint32_t> ahead = model.write(c->text, rows);
      std::vector<uint32_t>& v = ids.emplace_back(ahead.begin() + c->pos(), ahead.begin() + c->pos() + rows);
      if (right + 1 < rows) v[right + 1] = (v[right + 1] + 1) % small::kVocab;
      runs.push_back({c->request, v, {}});
    }
    const std::span<const uint32_t> best = copy->batch().verify(uint32_t(list - lists.begin()), runs, {});
    const uint32_t kept = std::min(right + 1, rows);
    std::vector<mqb::berghain::Keep> keeps;
    for (size_t i = 0; i < chats.size(); ++i) {
      const uint32_t next = best[i * rows + kept - 1];
      keeps.push_back({chats[i]->request, kept - 1, next, {}});
      chats[i]->text.insert(chats[i]->text.end(), ids[i].begin() + 1, ids[i].begin() + kept);
      chats[i]->text.push_back(next);
    }
    copy->batch().commit(keeps);
  }
  void step(Chat& c, uint32_t rows, uint32_t right) {
    Chat* const one[1] = {&c};
    step(one, rows, right);
  }

  // What the drafter proposes behind the chat's text, from the text alone.
  std::vector<uint32_t> want(const Chat& c, uint32_t depth) const {
    const uint32_t pos = c.pos();
    std::vector<Tap> taps;
    for (uint32_t p = 0; p < pos; ++p) taps.push_back(model.taps(std::span(c.text).first(p + 1)));
    uint32_t digest = 0;
    for (uint32_t layer = 0; layer < kLayers; ++layer)
      for (uint32_t p = first_read(layer, pos); p < pos; ++p)
        for (const Tap& t : slot(taps[p], p, layer, 0)) digest = mix(mix(digest, t[0]), t[1]);
    for (uint32_t w : pos ? taps.back() : Tap{}) digest = mix(digest, w);
    std::vector<uint32_t> ids{c.text.back()};
    for (uint32_t j = 0; j < depth; ++j) ids.push_back(next_id(digest, pos, j, ids.back()));
    return {ids.begin() + 1, ids.end()};
  }
  // `chats` in this order, each at its depth, in one round.
  void draft(std::span<const Chat* const> chats, std::span<const uint32_t> depths) {
    std::vector<Ask> v;
    for (size_t i = 0; i < chats.size(); ++i)
      v.push_back({.request = chats[i]->request, .pos = chats[i]->pos(), .anchor = chats[i]->text.back(),
                   .depth = depths[i]});
    spec().draft(source, v);
    for (size_t i = 0; i < chats.size(); ++i) {
      const mqb::draft_tree::DraftTree o = spec().offer(source, chats[i]->request, 0);
      CHECK(std::ranges::equal(o.ids, want(*chats[i], depths[i])));
    }
  }
  void draft(const Chat& c, uint32_t depth) {
    const Chat* const one[1] = {&c};
    draft(one, {&depth, 1});
  }
};

void rounds(World& w, std::vector<uint8_t>& image) {
  Chat a = w.start(0, 5), b = w.start(1, 9), c = w.start(2, 17), d = w.start(3, 23);
  w.draft(a, kDepth);   // behind nothing
  for (uint32_t i = 0; i < 8; ++i) w.step(a, 4, i % 4), w.draft(a, 1 + i % kDepth);   // past the window
  CHECK(a.pos() > kWindow);
  for (uint32_t right : {0u, 3u, 7u}) w.step(b, 8, right);
  w.draft(b, kDepth);
  for (uint32_t i = 0; i < 4; ++i) {   // two requests in one step, in either order
    Chat* const two[2] = {i % 2 ? &d : &c, i % 2 ? &c : &d};
    w.step(two, 4, i);
  }
  const std::array<const Chat*, 4> all{&d, &a, &c, &b};
  w.draft(all, std::array<uint32_t, 4>{3, 7, 1, 5});
  w.draft(all, std::array<uint32_t, 4>{7, 2, 7, 7});

  // the image of a chat, the same whatever the cards; loaded into a request that held another
  Conductor& of = w.conductor();
  std::vector<uint8_t> state(of.state_bytes()), rows(of.kv_bytes(a.pos()));
  of.save_state(a.request, state.data());
  of.save_kv(a.request, 0, a.pos(), rows.data());
  of.copier().save_wait();
  const std::vector<uint8_t> now(state.end() - ptrdiff_t(w.spec().state_bytes()), state.end());
  if (image.empty()) image = now;
  CHECK(!now.empty() && image == now);
  of.reset(b.request);
  CHECK(of.take_pages(b.request, a.pos()));
  of.load_kv(b.request, 0, a.pos(), rows.data());
  of.load_state(b.request, state.data(), a.pos());
  of.set_pending(b.request, a.text.back());
  b.text = a.text;
  w.draft(b, 6);
  w.step(b, 4, 2);
  w.draft(b, 6);
  Chat f = w.start(0, 33);   // a new text where the old one was
  w.draft(f, 2);
  w.step(f, 4, 3);
  w.draft(f, kDepth);
  w.draft(std::array<const Chat*, 3>{&c, &f, &b}, std::array<uint32_t, 3>{4, 4, 4});
}

// A prompt over two snapshot points read in one call, the chats of both saved while it goes on.
void prompt(World& w) {
  std::vector<uint32_t> ids(40);
  for (uint32_t i = 0; i < ids.size(); ++i) ids[i] = ((i + 6) * 2654435761u >> 11) % small::kVocab;
  const std::array<uint32_t, 2> points{16, 32};
  Conductor& of = w.conductor();
  of.reset(3);
  std::map<uint32_t, std::vector<uint8_t>> states;
  mqb::prefill::Call call;
  const mqb::prefill::Run run{.request = 3, .ids = ids, .last = true, .snaps = points, .to_read = uint32_t(ids.size())};
  call.runs = {&run, 1};
  call.stored = [&](uint32_t request, uint32_t at) {
    std::vector<uint8_t>& s = states[at];
    s.resize(of.state_bytes());
    of.save_snapshot(request, at, s.data());
  };
  CHECK(!w.copy->read(call).lost);
  CHECK_EQ(states.size(), size_t(2));
  of.copier().save_wait();
  Chat p{3, ids};
  p.text.push_back(w.copy->prompt().head(3));
  w.draft(p, kDepth);
  w.step(p, 4, 1);
  w.draft(p, 5);
  std::array<std::vector<uint8_t>, 2> rows;   // from one point to the next: an image is read back as it was saved
  for (uint32_t i = 0, from = 0; i < 2; from = points[i++]) {
    rows[i].resize(of.kv_bytes(points[i] - from));
    of.save_kv(3, from, points[i], rows[i].data());
  }
  of.copier().save_wait();
  for (uint32_t n = 1; n <= 2; ++n) {
    const uint32_t at = points[n - 1];
    const Chat c{1, {ids.begin(), ids.begin() + at + 1}};
    of.reset(1);
    CHECK(of.take_pages(1, at));
    for (uint32_t i = 0, from = 0; i < n; from = points[i++]) of.load_kv(1, from, points[i], rows[i].data());
    of.load_state(1, states.at(at).data(), at);
    of.set_pending(1, c.text.back());
    w.draft(c, kDepth);
  }
}

}  // namespace

int main() {
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens: a machine's card lock is not asked for
  ze_null::cards(4);
  ze_null::whole(true);
  ze_null::kernel("small_own_draft", draft_kernel);
  ze_null::kernel("small_own_follow", follow_kernel);
  ze_null::kernel("small_own_prompt", prompt_kernel);
  l0::Context first(0);
  std::vector<std::unique_ptr<l0::Context>> views;
  std::vector<l0::Context*> all{&first};
  for (uint32_t r = 1; r < 4; ++r) all.push_back(views.emplace_back(std::make_unique<l0::Context>(first, r)).get());
  std::vector<uint8_t> image;
  for (uint32_t n : {1u, 2u, 4u}) {
    World w(std::span<l0::Context* const>(all.data(), n));
    rounds(w, image);
    prompt(w);
    std::printf("dspark_kind_test: %u card%s OK\n", n, n == 1 ? "" : "s");
  }
  return 0;
}
