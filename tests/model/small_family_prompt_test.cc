// XMXCaesar (mqb/prefill/xmx_caesar.h) reading prompts of the small test family (model/small_family/small_family.h) on
// the Level Zero driver that is not there, over the exchange and the lists every model's prompt pass takes, for copies
// of one, two and four cards. Its kernels compute, so the first id behind a prompt and the ids of the steps after it
// are the model's only where every row, page, state and crossing was right. No card, no model.
//   - prompts of 1 to 75 ids, chunks joined and apart, a chunk's rows whole and cut between the cards, one to three
//     requests a call, both widths of the K/V rows: head and steps
//   - a prompt over the seam of two pages, and one loaded there
//   - a prompt read in two calls, a stop between chunks and the rest in another call
//   - a request's state at two snapshot points, copied into an image while later chunks run or read where it lives:
//     loaded into another request on other pages, that one reads the rest of the prompt to the same id
//   - as many snapshot points as make an image serve twice, each saved by copies that have not started when the image
//     is due again: the next chunk waits for them, and the saved bytes are the state at the point
//   - the rows a drafter reads, inside its window before a snapshot point and before the end
//   - a walk that ends between two units, one that ends inside a unit, a crossing whose event or word never comes: the
//     call fails within its bound, its requests are lost and the next call is right
//   - the start's call, and its request reset
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "l0/ze_null.h"
#include "model/small_family/small_copy.h"
#include "model/small_family/small_family.h"
#include "mqb/fiber/ubers_meer_fiber_lists.h"
#include "mqb/mnemosyne/mqb_copier.h"
#include "mqb/prefill/xmx_caesar.h"

namespace {
using namespace small;
using Fiber = mqb::fiber::UbersMeerFiber;

// The small copy as XMXCaesar sees it, on the lists every model's prompt pass runs on.
class PromptCopy final : public mqb::prefill::Copy {
 public:
  PromptCopy(std::span<l0::Context* const> cards, small::Copy& copy, uint32_t lanes, model::Wait waits)
      : copy_(copy), cards_(cards.begin(), cards.end()), lists_({cards.begin(), cards.end()}, waits) {
    for (uint32_t r = 0; r < cards.size(); ++r) {
      compute_.push_back(std::make_unique<l0::CmdList>(l0::CmdList::immediate_async(*cards[r])));
      copies_.push_back(std::make_unique<l0::CmdList>(l0::CmdList::immediate_copy(*cards[r])));
      lists_.bind(r, compute_[r].get(), copies_[r].get());
      taps_.push_back(std::make_unique<l0::Mem>(*cards[r], l0::MemKind::Host,
                                                size_t(kRequests) * max_len() * sizeof(Tap)));
      units_.push_back(&copy.card(r).prompt_units({compute_[r].get(), copies_[r]->handle()}));
    }
    const mqb::prefill::PromptUnits::Crossings c = units_[0]->crossings();
    exchange_ = std::make_unique<Fiber::Exchange>(
        Fiber::Shape{uint32_t(cards.size()), lanes, c.points, c.groups, true}, lists_,
        [this](uint32_t card, uint32_t lane, uint32_t buffer) { return units_[card]->buffer(lane, buffer); });
  }
  uint32_t cards() const override { return uint32_t(units_.size()); }
  mqb::prefill::PromptUnits& units(uint32_t card) override { return *units_.at(card); }
  Fiber::Exchange& exchange() override { return *exchange_; }
  Fiber::Lists& lists() override { return lists_; }
  uint32_t pos(uint32_t request) const override { return at.at(request); }
  uint32_t max_len() const override { return copy_.card(0).taps().max_len(); }
  mqb::prefill::Embedding embedding() const override { return {.vocab = small::kVocab, .hidden = 1}; }
  const mqb::media_tower::Placed* media(uint32_t) const override { return nullptr; }
  void reserve(uint32_t, uint32_t to) override { CHECK(to <= max_len()); }
  void flush(uint32_t request) override { copy_.settle(request); }
  // A drafter that writes down what it is handed: a request's taps by position, a card at a time.
  uint32_t window() const override { return taps_window; }
  void reset_taps(uint32_t request) override {
    std::erase_if(taps, [&](const Handed& t) { return t.request == request; });
  }
  void record_taps(uint32_t card, uint32_t request, uint32_t pos, uint32_t n, uint32_t,
                   const mqb::prefill::PromptUnits::Staged& staged) override {
    CHECK(pos + n <= max_len());
    taps.push_back({card, request, pos, n});
    compute_[card]->copy(tap_rows(card, request) + pos, staged.rows, n * sizeof(Tap));
  }
  uint32_t joined_head(uint32_t request) override {
    return copy_.joined(list_for(copy_, ListRole::Step, 1, 0, std::array{request}), 0)[0][0];
  }
  void lose(uint32_t request) override { lost.push_back(request); }
  // The saves of snapshot images that have not ended: their copies start once somebody waits for them.
  void image_free(uint32_t card, void* base, size_t bytes) override {
    const auto* from = static_cast<const uint8_t*>(base);
    for (LateSave& s : saves)
      for (const mqb::mnemosyne::CopyPiece& p : s.pieces)
        if (!s.ended && p.card == card && p.dev < from + bytes && from < p.dev + p.row_bytes) {
          ++waited;
          end(s);
          break;
        }
  }
  // A save that reads a request's state where it lives has ended before a further walk writes that state.
  void storing(uint32_t, bool) override {}
  void stored_wait(uint32_t request) override {
    for (LateSave& s : saves)
      if (!s.ended && s.request == request) {
        ++waited;
        end(s);
      }
  }
  void save_late(uint32_t request, uint32_t pos) {
    LateSave& s = saves.emplace_back();
    s.request = request;
    s.bytes = std::make_unique<l0::Mem>(*cards_[0], l0::MemKind::Host, copy_.card(0).state_bytes());
    std::memset(s.bytes->ptr(), 0, s.bytes->size());
    for (uint32_t r = 0; r < cards(); ++r) copy_.card(r).state_pieces(request, pos, false, true, s.pieces);
  }
  uint64_t timeout_ns() const override { return bound_ns; }
  [[noreturn]] void fail(const std::string& what) override { throw std::runtime_error(what); }

  std::array<uint32_t, kRequests> at{};   // where each request stands
  std::vector<uint32_t> lost{};
  uint64_t bound_ns = kSecond;
  using Tap = std::array<uint32_t, 2>;
  struct Handed {
    uint32_t card = 0, request = 0, pos = 0, n = 0;
  };
  struct LateSave {
    uint32_t request = 0;
    bool ended = false;
    std::vector<mqb::mnemosyne::CopyPiece> pieces{};
    std::unique_ptr<l0::Mem> bytes{};
  };
  std::vector<LateSave> saves{};
  uint32_t waited = 0;   // the saves an image had to wait for
  void end(LateSave& s) {
    for (uint32_t r = 0; r < cards(); ++r) {
      l0::CmdList list = l0::CmdList::immediate_copy(*cards_[r]);
      for (const mqb::mnemosyne::CopyPiece& p : s.pieces)
        if (p.card == r) list.copy(s.bytes->as<uint8_t>() + p.at, p.dev, p.row_bytes);
      CHECK(list.host_synchronize(kSecond));
    }
    s.ended = true;
  }
  uint32_t taps_window = 0;
  std::vector<Handed> taps{};
  Tap* tap_rows(uint32_t card, uint32_t request) { return taps_.at(card)->as<Tap>() + request * max_len(); }

 private:
  small::Copy& copy_;
  std::vector<l0::Context*> cards_;
  std::vector<std::unique_ptr<l0::CmdList>> compute_, copies_;
  std::vector<std::unique_ptr<l0::Mem>> taps_;
  mqb::fiber::UbersMeerImmediateLists lists_;
  std::vector<mqb::prefill::PromptUnits*> units_;
  std::unique_ptr<Fiber::Exchange> exchange_;
};

struct Form {
  bool joined = false, split = false;
  uint32_t images = kImages;
  model::KvForm kv = model::KvForm::Bf16;
  model::Wait waits = model::Wait::Word;
};
constexpr uint32_t kTwoLanes = 2;
mqb::prefill::Cut cut_of(const Form& f) {
  mqb::prefill::Cut c;
  c.rows = {{0, kPromptRows}};
  c.lanes = kTwoLanes, c.multiple = 8, c.runs = 3;
  c.joined = f.joined, c.even = f.joined ? 0 : 8;
  c.block = kBlock, c.grid = 8, c.stride = kBlock;
  return c;
}
std::vector<uint32_t> prompt_ids(uint32_t n, uint32_t seed) {
  std::vector<uint32_t> ids(n);
  for (uint32_t i = 0; i < n; ++i) ids[i] = ((i + seed) * 2654435761u >> 11) % kVocab;
  return ids;
}

struct Bench {
  Bench(std::span<l0::Context* const> cards, const Form& f, uint32_t max_len = 80)
      : family({.images = f.images}),
        model(f.kv),
        copy(cards, family, {.max_len = max_len, .requests = kRequests, .pool_pages = kPages, .kv = f.kv}),
        prompt(cards, copy, kTwoLanes, f.waits),
        xmx(prompt, cut_of(f),
            [n = uint32_t(cards.size()), split = f.split](uint32_t rows, uint32_t) {
              return split ? Fiber(n, Fiber::Rule{.min_rows = 8}, rows) : Fiber::whole(n, rows);
            },
            mqb::prefill::Pass::L0) {}
  // A request starts anew on pages of its own.
  Chat start(uint32_t request) {
    copy.reset(request);
    prompt.at[request] = 0;
    return chat(copy, request, 0, request);
  }
  mqb::prefill::Read read(const mqb::prefill::Call& call) {
    const mqb::prefill::Read r = xmx.read(call);
    for (size_t k = 0; !r.lost && k < call.runs.size(); ++k) prompt.at[call.runs[k].request] += r.rows[k];
    return r;
  }
  // The head's id and three steps behind it are the model's.
  void goes_on(Chat& c, const std::vector<uint32_t>& ids) {
    c.text = ids;
    c.text.push_back(xmx.head(c.request));
    for (uint32_t i = 0; i < 3; ++i) plain(copy, c);
    const std::vector<uint32_t> right = model.write(ids, 4);
    if (c.text != right) {
      std::fprintf(stderr, "request %u, %zu ids, %zu chunks: behind them", c.request, ids.size(),
                   xmx.last_plan().chunks.size());
      for (size_t i = ids.size(); i < right.size(); ++i) std::fprintf(stderr, " %u (%u)", c.text[i], right[i]);
      std::fputc('\n', stderr);
    }
    CHECK(c.text == right);
  }

  small::SmallFamily family;
  small::SmallText model;
  small::Copy copy;
  PromptCopy prompt;
  mqb::prefill::XMXCaesar xmx;
};

void reads(std::span<l0::Context* const> cards, const Form& f) {
  Bench b(cards, f);
  // one request, by length: one chunk, two, walks of them
  for (uint32_t n : {1u, 7u, 8u, 31u, 32u, 33u, 64u, 75u}) {
    Chat c = b.start(0);
    const std::vector<uint32_t> ids = prompt_ids(n, n);
    const std::array run{mqb::prefill::Run{.request = 0, .ids = ids, .last = true}};
    CHECK_EQ(b.read({.runs = run}).rows.at(0), n);
    for (const mqb::prefill::Chunk& ch : b.xmx.last_plan().chunks)
      CHECK_EQ(ch.split.split(), f.split && cards.size() > 1 && ch.rows >= 8);
    b.goes_on(c, ids);
  }
  // three requests in a call, their rows side by side in its chunks
  {
    std::vector<Chat> chats;
    std::vector<std::vector<uint32_t>> ids;
    std::vector<mqb::prefill::Run> runs;
    for (uint32_t q : {2u, 0u, 3u}) chats.push_back(b.start(q)), ids.push_back(prompt_ids(20 + 13 * q, 5 * q));
    for (uint32_t k = 0; k < 3; ++k) runs.push_back({.request = chats[k].request, .ids = ids[k], .last = true});
    b.read({.runs = runs});
    bool side_by_side = false;
    for (const mqb::prefill::Chunk& ch : b.xmx.last_plan().chunks) side_by_side = side_by_side || ch.parts.size() > 1;
    CHECK(side_by_side);
    for (uint32_t k : {1u, 2u, 0u}) b.goes_on(chats[k], ids[k]);
  }
  // a prompt in two calls; a stop behind the first chunk, and the rest in another call
  const std::vector<uint32_t> ids = prompt_ids(70, 3);
  {
    Chat c = b.start(1);
    const std::array first{mqb::prefill::Run{.request = 1, .ids = std::span(ids).first(24)}};
    b.read({.runs = first});
    const std::array rest{mqb::prefill::Run{.request = 1, .ids = std::span(ids).subspan(24), .last = true}};
    b.read({.runs = rest});
    b.goes_on(c, ids);
  }
  {
    Chat c = b.start(1);
    const std::array run{mqb::prefill::Run{.request = 1, .ids = ids, .last = true}};
    const uint32_t read = b.read({.runs = run, .stop = [] { return true; }}).rows.at(0);
    CHECK(read > 0 && read < ids.size());
    const std::array rest{mqb::prefill::Run{.request = 1, .ids = std::span(ids).subspan(read), .last = true}};
    b.read({.runs = rest});
    b.goes_on(c, ids);
  }
  // the start's call
  {
    constexpr std::array both{2u, 0u};
    b.start(2), b.start(0);
    const std::vector<mqb::prefill::XMXCaesar::WarmCall> calls = b.xmx.warm_calls();
    CHECK_EQ(calls.empty(), !f.split || cards.size() == 1);
    for (const auto& call : calls) {
      b.start(2), b.start(0);
      b.xmx.warm(std::span(both).first(call.requests), call.rows);
      const mqb::prefill::Plan& p = b.xmx.last_plan();
      CHECK(std::ranges::any_of(p.chunks, [&](const mqb::prefill::Chunk& ch) {
        return ch.split.split() && ch.parts.size() >= call.requests;
      }));
    }
    b.start(0);
    Chat c = b.start(2);
    const std::array run{mqb::prefill::Run{.request = 2, .ids = ids, .last = true}};
    b.read({.runs = run});
    b.goes_on(c, ids);
  }
}

// A prompt that goes on in its second page, and a request loaded there from a snapshot point behind the seam.
void second_page(std::span<l0::Context* const> cards, const Form& f) {
  Bench b(cards, f, kPage + 60);
  const std::vector<uint32_t> ids = prompt_ids(kPage + 40, 13);
  const std::array points{kPage + kBlock};
  Chat c = b.start(0);
  small::Copy::Image there;
  const std::array run{mqb::prefill::Run{.request = 0, .ids = ids, .last = true, .snaps = points}};
  b.read({.runs = run, .stored = [&](uint32_t, uint32_t at) {
            Chat now = c;
            now.text.assign(at + 1, 0);
            there = b.copy.save(now, true);
          }});
  b.start(1);
  Chat other = chat(b.copy, 1, 0, 5);
  other.text.assign(ids.begin(), ids.begin() + points[0] + 1);
  b.copy.load(other, there);
  b.prompt.at[1] = points[0];
  const std::array rest{mqb::prefill::Run{.request = 1, .ids = std::span(ids).subspan(points[0]), .last = true}};
  b.goes_on(c, ids);
  b.read({.runs = rest});
  b.goes_on(other, ids);
}

void snapshots(std::span<l0::Context* const> cards, const Form& f) {
  Bench b(cards, f);
  const std::vector<uint32_t> ids = prompt_ids(70, 9);
  const std::vector<uint32_t> points{kBlock, 3 * kBlock};
  Chat c = b.start(0);
  std::vector<std::pair<uint32_t, small::Copy::Image>> kept;
  const std::array run{mqb::prefill::Run{.request = 0, .ids = ids, .last = true, .snaps = points}};
  b.read({.runs = run, .stored = [&](uint32_t request, uint32_t at) {
            CHECK_EQ(request, 0u);
            Chat there = c;
            there.text.assign(at + 1, 0);
            kept.push_back({at, b.copy.save(there, true)});
          }});
  CHECK_EQ(kept.size(), points.size());
  for (size_t i = 0; i < kept.size(); ++i) {
    CHECK_EQ(kept[i].first, points[i]);
    b.start(1);
    Chat other = chat(b.copy, 1, 0, 5);   // other pages
    other.text.assign(ids.begin(), ids.begin() + points[i] + 1);
    b.copy.load(other, kept[i].second);
    b.prompt.at[1] = points[i];
    const std::array rest{mqb::prefill::Run{.request = 1, .ids = std::span(ids).subspan(points[i]), .last = true}};
    b.read({.runs = rest});
    b.goes_on(other, ids);
  }
  // the request the images were taken from goes on
  const std::array again{mqb::prefill::Run{.request = 0, .ids = ids, .last = true}};
  c = b.start(0);
  b.read({.runs = again});
  b.goes_on(c, ids);
}

// An image is written again only once the save that reads it has ended. Joined chunks have an image a lane and two
// lanes, so the third point takes the first one's; chunks apart have one, so the second does.
void late_saves(std::span<l0::Context* const> cards, Form f) {
  f.images = f.joined ? kTwoLanes : 1;
  Bench b(cards, f);
  const std::vector<uint32_t> ids = prompt_ids(70, 11);
  std::vector<uint32_t> points{kBlock, 2 * kBlock};
  if (f.joined) points.push_back(3 * kBlock);
  Chat c = b.start(0);
  std::vector<small::Copy::Image> there;   // the same states, copied at once
  const std::array run{mqb::prefill::Run{.request = 0, .ids = ids, .last = true, .snaps = points}};
  b.read({.runs = run, .stored = [&](uint32_t request, uint32_t at) {
            Chat now = c;
            now.text.assign(at + 1, 0);
            there.push_back(b.copy.save(now, true));
            b.prompt.save_late(request, at);
          }});
  CHECK_EQ(b.prompt.saves.size(), points.size());
  CHECK_EQ(b.prompt.waited, 1u);   // the first save, the last ones' images are free
  for (size_t i = 0; i < points.size(); ++i) {
    PromptCopy::LateSave& s = b.prompt.saves[i];
    CHECK_EQ(s.ended, i == 0);
    if (!s.ended) b.prompt.end(s);
    for (const mqb::mnemosyne::CopyPiece& p : s.pieces)
      CHECK(std::memcmp(s.bytes->as<uint8_t>() + p.at, there[i].state.data() + p.at, p.row_bytes) == 0);
    CHECK(i == 0 || there[i].state != there[i - 1].state);
  }
  b.goes_on(c, ids);
}

// Without images the walk ends at each point and the state is saved where it lives: the save has ended before the next
// walk writes the state, so a save that runs late holds the state of its point.
void late_in_place(std::span<l0::Context* const> cards, Form f) {
  f.images = 0;
  Bench b(cards, f);
  const std::vector<uint32_t> ids = prompt_ids(70, 11);
  const std::vector<uint32_t> points{kBlock, 2 * kBlock};
  Chat c = b.start(0);
  std::vector<small::Copy::Image> there;   // the same states, copied at once
  const std::array run{mqb::prefill::Run{.request = 0, .ids = ids, .last = true, .snaps = points}};
  b.read({.runs = run, .stored = [&](uint32_t request, uint32_t at) {
            Chat now = c;
            now.text.assign(at + 1, 0);
            there.push_back(b.copy.save(now, true));
            b.prompt.save_late(request, at);
          }});
  CHECK_EQ(b.prompt.saves.size(), points.size());
  CHECK_EQ(b.prompt.waited, uint32_t(points.size()));   // rows follow each point
  for (size_t i = 0; i < points.size(); ++i) {
    const PromptCopy::LateSave& s = b.prompt.saves[i];
    CHECK(s.ended);
    for (const mqb::mnemosyne::CopyPiece& p : s.pieces)
      CHECK(std::memcmp(s.bytes->as<uint8_t>() + p.at, there[i].state.data() + p.at, p.row_bytes) == 0);
    CHECK(i == 0 || there[i].state != there[i - 1].state);
  }
  b.goes_on(c, ids);
}

// A drafter's rows of a prompt, on every card: the ones inside its window before each snapshot point and the end.
void taps(std::span<l0::Context* const> cards, const Form& f) {
  constexpr uint32_t kWindow = 10;
  Bench b(cards, f);
  b.prompt.taps_window = kWindow;
  const std::vector<uint32_t> ids = prompt_ids(70, 6), other = prompt_ids(5, 2), points{kBlock};
  Chat c0 = b.start(0), c1 = b.start(1);
  const std::array runs{mqb::prefill::Run{.request = 0, .ids = ids, .last = true, .snaps = points},
                        mqb::prefill::Run{.request = 1, .ids = other, .last = true}};
  b.read({.runs = runs, .stored = [](uint32_t, uint32_t) {}});
  std::vector<uint32_t> handed(cards.size() * kRequests * 80);
  for (const PromptCopy::Handed& t : b.prompt.taps)
    for (uint32_t p = t.pos; p < t.pos + t.n; ++p) {
      const std::vector<uint32_t>& text = t.request == 0 ? ids : other;
      CHECK(b.prompt.tap_rows(t.card, t.request)[p] == b.model.taps(std::span(text).first(p + 1)));
      ++handed[(t.card * kRequests + t.request) * 80 + p];
    }
  for (uint32_t card = 0; card < cards.size(); ++card)
    for (uint32_t p = 0; p < ids.size(); ++p) {
      const bool wanted = (p >= kBlock - kWindow && p < kBlock) || p >= ids.size() - kWindow;
      CHECK_EQ(handed[card * kRequests * 80 + p], uint32_t(wanted));
      if (p < other.size()) CHECK_EQ(handed[(card * kRequests + 1) * 80 + p], 1u);
    }
  b.goes_on(c0, ids);
  b.goes_on(c1, other);
}

void failures(std::span<l0::Context* const> cards, const Form& f) {
  Bench b(cards, f);
  const uint32_t n = uint32_t(cards.size());
  const std::vector<uint32_t> ids = prompt_ids(70, 4), other = prompt_ids(12, 8);
  const std::array runs{mqb::prefill::Run{.request = 0, .ids = ids, .last = true},
                        mqb::prefill::Run{.request = 3, .ids = other, .last = true}};
  const auto fails = [&] {
    b.start(0), b.start(3);
    b.prompt.lost.clear();
    bool lost = false;
    try {
      lost = b.read({.runs = runs}).lost;
    } catch (const std::exception&) {
      lost = true;
    }
    CHECK(lost);
    CHECK(b.prompt.lost == (std::vector<uint32_t>{0, 3}));
    // the next call is right
    b.prompt.bound_ns = kSecond;
    Chat c0 = b.start(0), c3 = b.start(3);
    CHECK(!b.read({.runs = runs}).lost);
    b.goes_on(c0, ids);
    b.goes_on(c3, other);
  };
  for (const bool inside : {false, true})
    for (uint32_t parts : {1u, n + 1, 2 * n + 1}) {
      if (n == 1 && parts > 2) continue;
      b.xmx.stop_next({.parts = parts, .inside = inside});
      fails();
    }
  if (n == 1) return;
  const ze_null::Signal kind = f.waits == model::Wait::Word ? ze_null::Signal::Word : ze_null::Signal::Event;
  for (uint32_t card : {0u, n - 1})
    for (uint32_t nth : {1u, 3u}) {
      ze_null::lose(card, kind, nth);
      b.prompt.bound_ns = kSecond / 50;
      fails();
      CHECK_EQ(ze_null::to_lose(card, kind), 0u);
    }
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
    for (const bool joined : {false, true})
      for (const bool split : {false, true}) {
        reads(cards, {.joined = joined, .split = split, .kv = split ? model::KvForm::Int8 : model::KvForm::Bf16});
        for (const uint32_t images : {kImages, 0u})
          snapshots(cards, {.joined = joined, .split = split, .images = images});
        if (joined != split) second_page(cards, {.joined = joined, .split = split});
        late_saves(cards, {.joined = joined, .split = split});
        late_in_place(cards, {.joined = joined, .split = split});
        taps(cards, {.joined = joined, .split = split});
        failures(cards, {.joined = joined, .split = split, .waits = joined ? model::Wait::Event : model::Wait::Word});
      }
    std::printf("small_family_prompt_test: %u card%s OK\n", n, n == 1 ? "" : "s");
  }
  return 0;
}
