// The small test family (small_family.h): its arithmetic, its kernels in host code, its lists and its share on a card.
#include "model/small_family/small_family.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <cstddef>
#include <initializer_list>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/kernel.h"
#include "l0/launches.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/ze_null.h"
#include "model/small_family/small_experts.h"
#include "model/small_family/small_kernels.h"
#include "model/small_family/small_media.h"
#include "model/small_family/small_settings.h"
#include "mqb/mnemosyne/mqb_copier.h"
#include "mqb/prefill/units.h"
#include "mqb/speculation/speculation_engine.h"

namespace small {
namespace {

std::atomic<bool> lending{true};   // lends_pages
uint32_t spoils = kVocab;          // spoil_prompts
bool spoils_half_way = false;
std::vector<uint32_t> spoiled_calls;
using model::CardSeat;
using model::CopyAsk;
using model::FamilyCard;
using model::Kept;
using model::KvForm;
using model::ListKey;
using model::ListRole;
using model::ListRow;
using model::ListWords;
using model::StepRows;
using model::StepRun;

// --- what lies in card memory ----------------------------------------------------------------------------------------

struct State {   // a request's: `s` whole on every card, `g` the card's heads from 0 on
  uint32_t s = 0;
  std::array<uint32_t, kHeads> g{};
};
constexpr uint32_t kNoParent = UINT32_MAX;
constexpr uint32_t kTop = 3;   // the ids a row gives where a sampler reads them

// Rows a request keeps of a step: K/V row path[j] of the step goes to place j, the state behind the last is the
// request's. `rows` 0: nothing.
struct KeepRun {
  uint32_t request = 0, pos = 0, rows = 0, row0 = 0;   // row0: the first in its list, where its taps lie
  std::array<uint32_t, kMaxRows> path{};
};
struct Run {
  uint32_t request = 0, pos = 0, rows = 0, row0 = 0;
  KeepRun first;   // kept rows the step brings into the state before its own
};
// A step list's words. The same place on the card and in the host's copy.
struct StepWords {
  std::array<Run, kMaxRows> run{};
  std::array<uint32_t, kMaxRows> id{}, parent{};   // the parent row inside the run
  std::array<uint32_t, kMaxRows> best{}, value{};
};
struct BestWords {
  std::array<std::array<uint32_t, kTop>, kMaxRows> best{}, value{};
};
// A list of the drafting layer: its rows, and what each found.
struct DraftWords {
  struct Row {
    uint32_t on = 0, request = 0, pos = 0, id = 0;
    KeepRun first;   // kept rows no list has brought into their places yet
  };
  std::array<Row, kDraftRows> row{};
  std::array<uint32_t, kDraftRows> best{}, value{};
  std::array<std::array<float, 2>, kDraftRows> stat{};
};
struct KeepWords {
  std::array<KeepRun, kMaxRows> run{};
};

// A launch's constants.
struct Shape {
  uint32_t rank = 0, cards = 1, width = 4;
  uint32_t rows = 1;      // the list's
  uint32_t direct = 0;    // one row: its state is the request's at once
  uint32_t bound = 0;     // the runs' states are arguments 6 and 7, not places in the table
  uint32_t reach = 0;     // the positions the recording holds for
  uint32_t heads() const { return kHeads / cards; }
  uint32_t head0() const { return rank * heads(); }
};
struct Kv {   // a request's rows, through its part of the table of pages
  uint8_t* base;
  const Shape& s;
  std::array<uint32_t, kMaxPages> pages;
  Kv(uint8_t* kv, const Shape& shape, const uint8_t* table, uint32_t request)
      : base(kv), s(shape), pages(get<std::array<uint32_t, kMaxPages>>(table + size_t(request) * 4 * kMaxPages)) {}
  uint8_t* at(uint32_t pos, uint32_t h) const {
    return base + (size_t(pages.at(pos / kPage)) * kPage + pos % kPage) * s.heads() * s.width + h * s.width;
  }
  uint32_t load(uint32_t pos, uint32_t h) const {
    return s.width == 1 ? get<uint8_t>(at(pos, h)) : get<uint32_t>(at(pos, h));
  }
  void store(uint32_t pos, uint32_t h, uint32_t v) const {
    if (s.width == 1) put(at(pos, h), uint8_t(v));
    else put(at(pos, h), v);
  }
};
uint8_t* row_state(uint8_t* rows, uint32_t request, uint32_t row) {
  return rows + (size_t(request) * kMaxRows + row) * sizeof(State);
}
void keep_rows(const KeepRun& k, const Shape& s, uint8_t* kv, uint8_t* state, uint8_t* rows,
               const uint8_t* table) {
  if (k.rows == 0) return;
  const Kv at(kv, s, table, k.request);
  for (uint32_t j = 0; j < k.rows; ++j)   // path[j] >= j: no row is overwritten before it has moved
    for (uint32_t h = 0; h < s.heads() && k.path[j] != j; ++h) at.store(k.pos + j, h, at.load(k.pos + k.path[j], h));
  put(state, get<State>(row_state(rows, k.request, k.path[k.rows - 1])));
}

// A prompt chunk's words, in host memory: its kernels read them where they lie.
struct PromptPart {
  uint32_t request = 0, pos = 0, rows = 0, row0 = 0;
  uint32_t image = UINT32_MAX;   // where the state behind the part's rows is copied to
  uint32_t tap0 = 0, stage = 0;   // its rows from tap0 on are staged for a drafter, the first at row `stage`
};
struct PromptWords {
  std::array<PromptPart, 2 * kPromptRequests> part{};
  std::array<uint32_t, kPromptRows> id{};
};
struct Last {   // what the head of a prompt's last row reads
  uint32_t x = 0, s = 0;
};
using PromptRows = std::array<uint32_t, kPromptRows>;

// --- the kernels -----------------------------------------------------------------------------------------------------
// A step's launches: attend; send, one a card that takes; take, one a card that sent; finish.

// attend(words, kv, state, rows, partial, shape, table of pages, state of run 0, state of run 1): the K/V rows, the
// split state of every row, and this card's part of the attention sums
bool attend_rows(const ze_null::Launch& l) {
  const Shape s = l.value<Shape>(5);
  const auto w = get<StepWords>(l.ptr(0));
  for (uint32_t i = 0; i < w.run.size(); ++i) {
    const Run& r = w.run[i];
    if (r.rows == 0) continue;
    if (r.pos + r.rows > s.reach)
      throw std::logic_error("small family: a list ran past the positions it was recorded for");
    uint8_t* state = s.bound ? l.ptr(7 + i) : l.ptr(2) + r.request * sizeof(State);
    keep_rows(r.first, s, l.ptr(1), state, l.ptr(3), l.ptr(6));
    const Kv kv(l.ptr(1), s, l.ptr(6), r.request);
    std::array<uint32_t, kMaxRows> depth{};
    for (uint32_t j = 0; j < r.rows; ++j) {
      const uint32_t x = embed(w.id[r.row0 + j]), parent = w.parent[r.row0 + j];
      State now = get<State>(parent == kNoParent ? state : row_state(l.ptr(3), r.request, parent));
      depth[j] = parent == kNoParent ? 0 : depth[parent] + 1;
      uint32_t sum = 0;
      for (uint32_t h = 0; h < s.heads(); ++h) {
        const uint32_t head = s.head0() + h;
        kv.store(r.pos + j, h, key_of(x, head, s.width));
        for (uint32_t q = 0; q < r.pos; ++q) sum += attend(kv.load(q, h), q, head);
        for (uint32_t a = j; a != kNoParent; a = w.parent[r.row0 + a])   // the row and the rows it hangs on
          sum += attend(kv.load(r.pos + a, h), r.pos + depth[a], head);
        now.g[h] = head_state(now.g[h], x, head);
        sum += now.g[h];
      }
      put(row_state(l.ptr(3), r.request, j), now);
      put(l.ptr(4) + 4 * (r.row0 + j), sum);
    }
  }
  return true;
}
// finish(words, logits (none: not kept), state, rows, sums, shape, -, state of run 0, state of run 1, taps): the recurrent layer, the
// head, the rows a drafter reads
bool finish_rows(const ze_null::Launch& l) {
  const Shape s = l.value<Shape>(5);
  auto w = get<StepWords>(l.ptr(0));
  const uint32_t share = kVocab / s.cards;
  for (uint32_t i = 0; i < w.run.size(); ++i) {
    const Run& r = w.run[i];
    uint8_t* state = r.rows == 0 ? nullptr : s.bound ? l.ptr(7 + i) : l.ptr(2) + r.request * sizeof(State);
    for (uint32_t j = 0; j < r.rows; ++j) {
      const uint32_t row = r.row0 + j, parent = w.parent[row];
      const uint32_t x = embed(w.id[row]) + get<uint32_t>(l.ptr(4) + 4 * row);
      const uint32_t before = get<State>(parent == kNoParent ? state : row_state(l.ptr(3), r.request, parent)).s;
      State now = get<State>(row_state(l.ptr(3), r.request, j));
      now.s = recur(before, x);
      put(row_state(l.ptr(3), r.request, j), now);
      put(l.ptr(9) + row * sizeof(Tap), Tap{embed(w.id[row]), now.s});
      std::vector<float> logits(share);
      for (uint32_t v = 0; v < share; ++v) logits[v] = logit(x, now.s, s.rank * share + v);
      if (l.ptr(1)) ze_null::write(l.ptr(1) + size_t(row) * share * 4, logits.data(), share * 4);
      const uint32_t at = uint32_t(std::ranges::max_element(logits) - logits.begin());
      w.best[row] = s.rank * share + at;
      w.value[row] = std::bit_cast<uint32_t>(logits[at]);
    }
    if (s.direct && r.rows) put(state, get<State>(row_state(l.ptr(3), r.request, 0)));
  }
  put(l.ptr(0) + offsetof(StepWords, best), w.best);
  put(l.ptr(0) + offsetof(StepWords, value), w.value);
  return true;
}
// best(words, logits, -, -, -, shape): the best ids of the rows the step before it has left
bool best_rows(const ze_null::Launch& l) {
  const Shape s = l.value<Shape>(5);
  const uint32_t share = kVocab / s.cards;
  BestWords w;
  std::vector<float> logits(share);
  std::vector<uint32_t> ids(share);
  for (uint32_t row = 0; row < s.rows; ++row) {
    ze_null::read(l.ptr(1) + size_t(row) * share * 4, logits.data(), share * 4);
    for (uint32_t v = 0; v < share; ++v) ids[v] = v;
    std::ranges::stable_sort(ids, [&](uint32_t a, uint32_t b) { return logits[a] > logits[b]; });
    for (uint32_t t = 0; t < kTop; ++t) {
      w.best[row][t] = s.rank * share + ids[t];
      w.value[row][t] = std::bit_cast<uint32_t>(logits[ids[t]]);
    }
  }
  put(l.ptr(0), w);
  return true;
}
// keep(words, kv, state, rows, -, shape, table of pages, -, -, taps)
bool keep_kernel(const ze_null::Launch& l) {
  const auto w = get<KeepWords>(l.ptr(0));
  const Shape s = l.value<Shape>(5);
  for (const KeepRun& k : w.run) {
    keep_rows(k, s, l.ptr(1), l.ptr(2) + k.request * sizeof(State), l.ptr(3), l.ptr(6));
    for (uint32_t j = 0; j < k.rows; ++j)
      if (k.path[j] != j)
        put(l.ptr(9) + (k.row0 + j) * sizeof(Tap), get<Tap>(l.ptr(9) + (k.row0 + k.path[j]) * sizeof(Tap)));
  }
  return true;
}

// embed(words, rows), prompt_embed(words, rows): a list's or a chunk's embeddings, what the experts read
template <class Words>
bool embed_rows(const ze_null::Launch& l) {
  const auto w = get<Words>(l.ptr(0));
  for (uint32_t row = 0; row < l.groups[0]; ++row) put(l.ptr(1) + 4 * row, embed(w.id.at(row)));
  return true;
}

// prompt_attend(words, kv, state, sums, shape, table of pages): the K/V rows, the split state, this card's sums
bool prompt_attend(const ze_null::Launch& l) {
  const Shape s = l.value<Shape>(4);
  const auto w = get<PromptWords>(l.ptr(0));
  PromptRows sums{};
  for (const PromptPart& p : w.part) {
    if (p.rows == 0) continue;
    const Kv kv(l.ptr(1), s, l.ptr(5), p.request);
    uint8_t* state = l.ptr(2) + p.request * sizeof(State);
    auto g = get<std::array<uint32_t, kHeads>>(state + offsetof(State, g));
    for (uint32_t h = 0; h < s.heads(); ++h) {
      const uint32_t head = s.head0() + h;
      uint32_t sum = 0;
      for (uint32_t q = 0; q < p.pos; ++q) sum += attend(kv.load(q, h), q, head);
      for (uint32_t j = 0; j < p.rows; ++j) {
        const uint32_t x = embed(w.id[p.row0 + j]);
        kv.store(p.pos + j, h, key_of(x, head, s.width));
        sum += attend(kv.load(p.pos + j, h), p.pos + j, head);
        g[h] = head_state(g[h], x, head);
        sums[p.row0 + j] += sum + g[h];
      }
    }
    put(state + offsetof(State, g), g);
    if (p.image != UINT32_MAX) put(l.ptr(2) + p.image * sizeof(State) + offsetof(State, g), g);
  }
  put(l.ptr(3), sums);
  return true;
}
// prompt_join(words, sums, landing, rows, first, count, shape): the rows [first, first + count) as the next layer reads
// them, from every card's sums
bool prompt_join(const ze_null::Launch& l) {
  const Shape s = l.value<Shape>(6);
  const auto w = get<PromptWords>(l.ptr(0));
  const auto own = get<PromptRows>(l.ptr(1));
  for (uint32_t row = l.value<uint32_t>(4), end = row + l.value<uint32_t>(5); row < end; ++row) {
    uint32_t x = embed(w.id[row]) + own[row];
    for (uint32_t k = 0; k + 1 < s.cards; ++k) x += get<uint32_t>(l.ptr(2) + k * sizeof(PromptRows) + 4 * row);
    put(l.ptr(3) + 4 * row, x);
  }
  return true;
}
// prompt_finish(words, rows, state, last rows, staged taps): the recurrent layer, the rows a drafter reads
bool prompt_finish(const ze_null::Launch& l) {
  const auto w = get<PromptWords>(l.ptr(0));
  const auto rows = get<PromptRows>(l.ptr(1));
  for (const PromptPart& p : w.part) {
    if (p.rows == 0) continue;
    uint8_t* state = l.ptr(2) + p.request * sizeof(State) + offsetof(State, s);
    Last last{0, get<uint32_t>(state)};
    for (uint32_t j = 0; j < p.rows; ++j) {
      last = {rows[p.row0 + j], recur(last.s, rows[p.row0 + j])};
      if (j >= p.tap0) put(l.ptr(4) + (p.stage + j - p.tap0) * sizeof(Tap), Tap{embed(w.id[p.row0 + j]), last.s});
    }
    put(state, last.s);
    if (p.image != UINT32_MAX) put(l.ptr(2) + p.image * sizeof(State) + offsetof(State, s), last.s);
    put(l.ptr(3) + p.request * sizeof(Last), last);
  }
  return true;
}
// prompt_head(words of the request's plain step, logits, its last row, shape): the row lies where that step's lies
bool prompt_head(const ze_null::Launch& l) {
  const Shape s = l.value<Shape>(3);
  const auto last = get<Last>(l.ptr(2));
  const uint32_t share = kVocab / s.cards;
  std::vector<float> logits(share);
  for (uint32_t v = 0; v < share; ++v) logits[v] = logit(last.x, last.s, s.rank * share + v);
  ze_null::write(l.ptr(1), logits.data(), share * 4);
  const uint32_t at = uint32_t(std::ranges::max_element(logits) - logits.begin());
  put(l.ptr(0) + offsetof(StepWords, best), s.rank * share + at);
  put(l.ptr(0) + offsetof(StepWords, value), std::bit_cast<uint32_t>(logits[at]));
  return true;
}

// The drafting layer, step Shape::reach of it: a row's history is what the request's K/V rows say, then the ids it
// read at the steps before and at this one. A row it leaves, for the head.
struct DraftHidden {
  uint32_t x = 0, s = 0, other = 0;   // other: it proposes the neighbour of the model's own id
};
DraftHidden draft_hidden(const DraftWords::Row& r, const Shape& s, uint8_t* kv_rows, uint8_t* drafted,
                         const uint8_t* pages) {
  const uint32_t step = s.reach;
  const Kv kv(kv_rows, s, pages, r.request);
  uint8_t* const read = drafted + r.request * kDraftDepth * 4;
  put(read + 4 * step, r.id);
  std::vector<uint32_t> history(r.pos - step);
  for (uint32_t q = 0; q < history.size(); ++q) {
    const uint32_t j = q - r.first.pos;
    const bool moves = q >= r.first.pos && j < r.first.rows;
    history[q] = id_of(kv.load(moves ? r.first.pos + r.first.path[j] : q, 0), s.head0());
  }
  for (uint32_t j = 0; j <= step; ++j) history.push_back(get<uint32_t>(read + 4 * j));
  const Hidden h = hidden_of(history, s.width);
  return {h.x, h.s, SmallText::draft_right(history.size()) ? 0u : 1u};
}
// Row i against the card's share of the head.
void draft_best(DraftWords& w, uint32_t i, const DraftHidden& h, const Shape& s, uint8_t* logits_to) {
  const uint32_t share = kVocab / s.cards;
  std::vector<float> logits(share);
  for (uint32_t v = 0; v < share; ++v) logits[v] = logit(h.x, h.s, (s.rank * share + v) ^ h.other) * 0x1p-20f;
  ze_null::write(logits_to + size_t(i) * share * 4, logits.data(), share * 4);
  const uint32_t at = uint32_t(std::ranges::max_element(logits) - logits.begin());
  w.best[i] = s.rank * share + at;
  w.value[i] = std::bit_cast<uint32_t>(logits[at]);
  w.stat[i] = {logits[at], 0.0f};
  for (float v : logits) w.stat[i][1] += std::exp(v - logits[at]);
}
// draft(words, kv, drafted ids, logits, shape, table of pages): both, on every card
bool draft_rows(const ze_null::Launch& l) {
  const Shape s = l.value<Shape>(4);
  auto w = get<DraftWords>(l.ptr(0));
  for (uint32_t i = 0; i < s.rows; ++i)
    if (w.row[i].on) draft_best(w, i, draft_hidden(w.row[i], s, l.ptr(1), l.ptr(2), l.ptr(5)), s, l.ptr(3));
  put(l.ptr(0), w);
  return true;
}
// draft_layer(words, kv, drafted ids, hidden rows, shape, table of pages): the layer alone, on the card that has it
bool draft_layer(const ze_null::Launch& l) {
  const Shape s = l.value<Shape>(4);
  const auto w = get<DraftWords>(l.ptr(0));
  for (uint32_t i = 0; i < s.rows; ++i)
    if (w.row[i].on)
      put(l.ptr(3) + i * sizeof(DraftHidden), draft_hidden(w.row[i], s, l.ptr(1), l.ptr(2), l.ptr(5)));
  return true;
}
// draft_head(words, hidden rows, logits, shape): the card's share of the head over the rows the layer left. It takes
// them out of its memory: a list that does not wait for the next step's finds none and drafts id 0 at no chance.
bool draft_head(const ze_null::Launch& l) {
  const Shape s = l.value<Shape>(3);
  auto w = get<DraftWords>(l.ptr(0));
  for (uint32_t i = 0; i < s.rows; ++i) {
    if (!w.row[i].on) continue;
    const auto h = get<DraftHidden>(l.ptr(1) + i * sizeof(DraftHidden));
    draft_best(w, i, h, s, l.ptr(2));
    put(l.ptr(1) + i * sizeof(DraftHidden), DraftHidden{});
  }
  put(l.ptr(0), w);
  return true;
}

// --- the lists -------------------------------------------------------------------------------------------------------

constexpr uint8_t kPair[] = {4, 4};
std::vector<ListRow> table(const CopyAsk& ask, bool defers, bool tree_kernels) {
  std::vector<ListRow> t = {
      {.role = ListRole::Step, .rows = 1, .upto = 48},   // the plain step, near
      {.role = ListRole::Step, .rows = 1, .from = 48},   // ... and far, another kernel in a real model
      {.role = ListRole::Step, .rows = 4, .variants = 2},
      {.role = ListRole::Step, .rows = 8, .at_start = false},
      {.role = ListRole::Step, .rows = 8, .least = 2, .most = 2, .deal = kPair, .at_start = false, .bound = true,
       .kept_sets = 2},
      {.role = ListRole::Step, .rows = 16, .least = 1, .most = 16},
  };
  if (ask.draft_trees && tree_kernels) {
    t.push_back({.role = ListRole::Tree, .rows = 8});   // a request's own
    t.push_back({.role = ListRole::Tree, .rows = 16, .least = 1, .most = 4});
  }
  if (defers) t.push_back({.role = ListRole::Settle, .rows = kMaxRows, .kept = ListRow::kAny});
  else t.push_back({.role = ListRole::Keep, .rows = kMaxRows, .kept = ListRow::kAny, .least = 1, .most = 16});
  t.push_back({.role = ListRole::Step, .rows = 4, .logits = false, .variants = 2});   // the third again, ids alone
  for (uint32_t rows : {1u, 4u, 8u, 16u}) t.push_back({.role = ListRole::Best, .rows = rows, .least = 1, .most = 16});
  if (!ask.deterministic) t.push_back({.role = ListRole::Step, .rows = 4, .least = 1, .most = 4, .exact = false});
  return t;
}

FamilyCard::Memory sizes(const CopyAsk& ask, uint32_t cards) {
  const size_t page = size_t(kPage) * (kHeads / cards) * width_of(ask.kv);
  return {.weights = kLends * page,   // of its own behind the pool, until it lends them
          .kv = ask.pool_pages * page,
          .state = size_t(ask.requests + kImages) * sizeof(State),
          .scratch = size_t(ask.requests) * kMaxRows * sizeof(State) + kMaxRows * (kVocab / cards) * 4};
}

uint32_t id_with(uint32_t word) {   // whose embedding is `word`
  for (uint32_t id = 0; id < kVocab; ++id)
    if (embed(id) == word) return id;
  throw std::logic_error("small family: a file's row that is no word of the embedding");
}

// --- the share on a card ---------------------------------------------------------------------------------------------

class SmallCard final : public FamilyCard, public mqb::prefill::PromptUnits, public mqb::speculation::Taps {
 public:
  SmallCard(l0::Context& ctx, const CopyAsk& ask, const CardSeat& seat, const Options& options)
      : ctx_(ctx),
        ask_(ask),
        defers_(options.defers),
        drafts_last_(options.drafts_last && seat.cards > 1),
        int8_by_room_(options.int8_by_room && seat.rank + 1 == seat.cards),
        image_count_(options.images),
        rank_(seat.rank),
        cards_(seat.cards),
        table_(table(ask, options.defers, options.tree_kernels)),
        memory_(sizes(ask, seat.cards)),
        module_(ctx.module(module_file())),
        kv_(ctx, l0::MemKind::Device, memory_.kv + memory_.weights),
        state_(ctx, l0::MemKind::Device, memory_.state),
        rows_(ctx, l0::MemKind::Device, size_t(ask.requests) * kMaxRows * sizeof(State)),
        logits_(ctx, l0::MemKind::Device, kMaxRows * logits_row()),
        pages_(ctx, l0::MemKind::Device, size_t(ask.requests) * 4 * kMaxPages),
        pages_host_(ctx, l0::MemKind::Host, size_t(ask.requests) * 4 * kMaxPages),
        last_(ctx, l0::MemKind::Device, size_t(ask.requests) * sizeof(Last)),
        sums_(ctx, l0::MemKind::Device, kLanes * sizeof(PromptRows)),
        sent_(ctx, l0::MemKind::Device, kLanes * kHeads * sizeof(PromptRows)),
        joined_(ctx, l0::MemKind::Device, kLanes * sizeof(PromptRows)),
        taps_(ctx, l0::MemKind::Device, kMaxRows * sizeof(Tap)),
        staged_(ctx, l0::MemKind::Device, kStagedRows * sizeof(Tap)),
        drafted_(ctx, l0::MemKind::Device, size_t(ask.requests) * kDraftDepth * 4),
        draft_logits_(ctx, l0::MemKind::Device, kDraftRows * size_t(kVocab / seat.cards) * 4),
        embedding_(ctx, l0::MemKind::Device, kVocab * 4),
        hidden_(ctx, l0::MemKind::Device, kDraftRows * sizeof(DraftHidden)),
        experts_(ctx, *module_, seat.cards, seat.rank, kMaxRows, kPromptRows, options.pool_experts),
        draft_head_(*this),
        requests_(ask.requests),
        media_(ask.requests) {
    if (kHeads % cards_ != 0) throw std::invalid_argument("small family: its heads do not divide by the cards");
    if (ask.max_len > kMaxPages * kPage)
      throw std::invalid_argument("small family: a request has at most " + std::to_string(kMaxPages * kPage) +
                                  " positions");
    if (!seat.landings.empty()) {   // the spans are the caller's: copied
      const CardSeat::Landing& l = seat.landings[0];
      out_.assign(l.out.begin(), l.out.end());
      in_.assign(l.in.begin(), l.in.end());
      event_ = static_cast<ze_event_handle_t>(seat.events[0]);
      landing_ = l;
      landing_.out = out_, landing_.in = in_;
      if (drafts_last_) {
        draft_out_.assign(seat.landings[1].out.begin(), seat.landings[1].out.end());
        draft_in_ = seat.landings[1].in.back();   // the last card's, for every other one
        draft_event_ = static_cast<ze_event_handle_t>(seat.events[1]);
      }
    }
    std::array<uint32_t, kVocab> table;
    for (uint32_t id = 0; id < kVocab; ++id) table[id] = embed(id);
    ze_null::write(embedding_.as<uint8_t>(), table.data(), sizeof table);
    own(0, kLends);
  }

  std::span<const ListRow> lists() const override { return table_; }

  uint32_t record(const ListKey& key, uint32_t reach, l0::CmdList& into) override {
    const ListRow& row = table_.at(key.list);
    Recorded& r = list_of(key);
    Shape s{.rank = rank_, .cards = cards_, .width = width_of(ask_.kv), .rows = row.rows, .bound = row.bound};
    if (row.role == ListRole::Settle || row.role == ListRole::Keep) {
      launch(into, "small_keep", r.words->ptr(), kv_.ptr(), nullptr, s, key);
      return UINT32_MAX;
    }
    if (row.role == ListRole::Best) {
      launch(into, "small_best", r.words->ptr(), logits_.ptr(), nullptr, s, key);
      return UINT32_MAX;
    }
    if (!r.partial) r.partial = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Device, 4 * kMaxRows);
    s.direct = row.rows == 1;
    // a recording holds for 32 positions at a time, as one whose launches grow with the depth
    s.reach = std::min((std::max(reach, 1u) + 31) / 32 * 32, ask_.max_len);
    into.layer(0);
    launch(into, "small_attend", r.words->ptr(), kv_.ptr(), r.partial->ptr(), s, key);
    embeddings(into, "small_embed", r.words->ptr(), row.rows);
    experts_.step(into, row.rows, !own_list(row), host_of(key), r.partial->ptr());
    if (event_ && rank_ == 0) into.barrier_signal(event_);
    send(*module_, into, r.partial->ptr(), landing_);
    if (event_ && rank_ != 0) into.wait_event(event_);
    take(*module_, into, r.partial->ptr(), landing_);
    launch(into, "small_finish", r.words->ptr(), row.logits ? logits_.ptr() : nullptr, r.partial->ptr(), s, key);
    return s.reach == ask_.max_len ? UINT32_MAX : s.reach;
  }
  std::vector<ListWords> words(const ListKey& key) override {
    Recorded& r = list_of(key);
    return {{r.words->ptr(), r.host->ptr(), r.words->size()}};
  }
  model::PageTable page_table() override { return {pages_.ptr(), pages_host_.as<uint32_t>(), kMaxPages}; }

  uint32_t set_step(const ListKey& key, std::span<const StepRun> runs) override {
    const ListRow& row = table_.at(key.list);
    if (row.role == ListRole::Settle) {
      if (runs.size() != 1 || !runs[0].ids.empty() || runs[0].request != key.requests[0])
        throw std::logic_error("small family: a Settle list takes its request's run without ids");
      KeepWords w;
      w.run[0] = requests_.at(runs[0].request).kept.value_or(KeepRun{});
      *list_of(key).host->as<KeepWords>() = w;
      return 0;
    }
    if (row.role != ListRole::Step && row.role != ListRole::Tree)
      throw std::logic_error("small family: a Keep or a Best list has no step's words");
    StepWords w;
    std::array<bool, kMaxRows> used{};
    for (const StepRun& run : runs) {
      Request& q = requests_.at(run.request);
      const uint32_t n = uint32_t(run.ids.size());
      if (run.pos != q.pos)
        throw std::logic_error("small family: a run starts at " + std::to_string(run.pos) + ", its request stands at " +
                               std::to_string(q.pos));
      if (n == 0 || run.row0 + n > row.rows) throw std::logic_error("small family: a run outside its list's rows");
      if (run.pos < row.from || (row.upto != 0 && run.pos + n > row.upto))
        throw std::logic_error("small family: a list outside its positions");
      if (run.pages.size() * kPage < run.pos + n) throw std::logic_error("small family: a run without its pages");
      const uint32_t* held = pages_host_.as<uint32_t>() + size_t(run.request) * kMaxPages;
      if (!std::ranges::equal(run.pages, std::span(held, run.pages.size())))
        throw std::logic_error("small family: the table of pages does not hold a run's pages");
      if (row.role != ListRole::Tree && !run.parent.empty())
        throw std::logic_error("small family: no tree in this list");
      const uint32_t slot = slot_of(key, row, run, uint32_t(&run - runs.data()));
      Run& out = w.run.at(slot);
      if (out.rows != 0) throw std::logic_error("small family: two runs of one request");
      out = {.request = run.request, .pos = run.pos, .rows = n, .row0 = run.row0, .first = {}};
      if (q.kept) out.first = *q.kept;
      for (uint32_t j = 0; j < n; ++j) {
        if (std::exchange(used.at(run.row0 + j), true)) throw std::logic_error("small family: two runs on one row");
        if (run.ids[j] >= kVocab) throw std::logic_error("small family: an id outside its vocabulary");
        w.id[run.row0 + j] = run.ids[j];
        w.parent[run.row0 + j] = j == 0 ? kNoParent : run.parent.empty() ? j - 1 : run.parent[j];
      }
    }
    *list_of(key).host->as<StepWords>() = w;   // whole or not at all
    if (rank_ == 0 && host_of(key)) host_of(key)->before_step(row.rows);
    ++steps_;
    for (const StepRun& run : runs) requests_[run.request].stepping = true, requests_[run.request].step = steps_;
    return row.variants == 2 ? runs[0].ids[0] % 2 : 0;
  }
  void stepped(const ListKey& key, bool ended) override {
    const ListRow& row = table_.at(key.list);
    if (!ended) {   // its requests are placed anew
      if (rank_ == 0 && host_of(key)) host_of(key)->reset();
      return;
    }
    if (row.role == ListRole::Settle) requests_.at(key.requests[0]).kept.reset();
    if (row.role != ListRole::Step && row.role != ListRole::Tree) return;
    for (Request& q : requests_)
      if (std::exchange(q.stepping, false)) q.kept.reset();
  }
  StepRows step_rows(const ListKey& key, uint32_t run) override {
    const ListRow& row = table_.at(key.list);
    l0::Mem& host = *list_of(key).host;
    const uint32_t row0 = row.bound ? run * row.deal[0] : 0;   // a bound list answers a request at a time
    const bool best = row.role == ListRole::Best;
    uint32_t* ids = best ? host.as<BestWords>()->best[0].data() : &host.as<StepWords>()->best[row0];
    uint32_t* values = best ? host.as<BestWords>()->value[0].data() : &host.as<StepWords>()->value[row0];
    return {.rows = row.bound ? row.deal[0] : row.rows, .width = best ? kTop : 1, .ids = ids,
            .values = cards_ == 1 ? nullptr : values,   // one card holds the head whole
            .logits = row.logits ? logits_.as<uint8_t>() + row0 * logits_row() : nullptr, .logits_row = logits_row(),
            .logits_first = rank_ * (kVocab / cards_)};
  }

  void keep(std::span<const Kept> kept, std::vector<ListKey>& run) override {
    const auto keeping = std::ranges::find_if(
        table_, [](const ListRow& l) { return l.role == ListRole::Keep || l.role == ListRole::Settle; });
    const ListKey key{.list = uint32_t(keeping - table_.begin())};
    bool lists = false;
    for (const Kept& k : kept) {
      Request& q = requests_.at(k.request);
      // The table the Keep list reads is the last step's: of an earlier one nothing is kept or dropped any more.
      if (q.step != steps_) throw std::logic_error("small family: a keep of a step before the last one");
      // the last step's, or the same rows again: a keep made shorter
      if ((k.pos != q.pos && k.pos != q.step_pos) || k.rows > k.had)
        throw std::logic_error("small family: kept rows that are not the last step's");
      q.step_pos = k.pos;
      q.pos = k.pos + k.rows;
      if (table_.at(k.list.list).rows == 1) continue;   // the step wrote the state itself
      KeepRun r{.request = k.request, .pos = k.pos, .rows = k.rows, .row0 = k.row0, .path = {}};
      for (uint32_t j = 0; j < k.rows; ++j) r.path[j] = k.path.empty() ? j : k.path[j];
      if (defers_) {
        q.kept.reset();
        if (k.rows) q.kept = r;
        continue;
      }
      // one table for all runs of a step, filled by one keep() or several
      auto* w = list_of(key).host->as<KeepWords>();
      if (std::exchange(keep_step_, steps_) != steps_) *w = {};
      w->run.at(k.request) = r;
      lists = lists || k.rows != 0;
    }
    if (lists) run.push_back(key);
  }
  void path_lists(const ListKey&, std::span<const StepRun>, std::vector<ListKey>& run) const override {
    if (!defers_) run.push_back({.list = uint32_t(std::ranges::find(table_, ListRole::Keep, &ListRow::role) - table_.begin())});
  }
  void no_path(const ListKey&, std::span<const StepRun>) override {
    if (!defers_) *list_of({.list = uint32_t(std::ranges::find(table_, ListRole::Keep, &ListRow::role) - table_.begin())}).host->as<KeepWords>() = {};
  }
  bool settled(uint32_t request) const override { return !requests_.at(request).kept; }

  void state_pieces(uint32_t request, uint32_t pos, bool load, bool snapshot,
                    std::vector<mqb::mnemosyne::CopyPiece>& out) override {
    uint8_t* at = state_.as<uint8_t>() + (snapshot && image_count_ ? image_of(request, pos) : request) * sizeof(State);
    if (load || rank_ == 0) out.push_back({.card = rank_, .dev = at + offsetof(State, s), .at = 0, .row_bytes = 4});
    out.push_back({.card = rank_, .dev = at + offsetof(State, g), .at = 4 + 4 * size_t(rank_) * heads(),
                   .row_bytes = 4 * size_t(heads())});
  }
  void page_pieces(uint32_t page, uint32_t rows, std::vector<mqb::mnemosyne::CopyPiece>& out) override {
    const size_t row = size_t(heads()) * width_of(ask_.kv);
    out.push_back({.card = rank_, .dev = kv_.as<uint8_t>() + size_t(page) * kPage * row, .row_bytes = rows * row});
  }
  void kv_pieces(uint32_t begin, uint32_t end, std::span<const uint32_t> pages, bool load,
                 std::vector<mqb::mnemosyne::CopyPiece>& out) override {
    (void)load;
    const size_t width = width_of(ask_.kv), row = heads() * width;
    for (uint32_t q = begin; q < end;) {
      const uint32_t n = std::min(end - q, kPage - q % kPage);
      const size_t dev = (size_t(pages[q / kPage - begin / kPage]) * kPage + q % kPage) * row;
      out.push_back({.card = rank_, .dev = kv_.as<uint8_t>() + dev, .at = (q - begin) * kv_row_bytes() + rank_ * row,
                     .row_bytes = row, .count = n, .host_pitch = kv_row_bytes(), .dev_end = dev + n * row});
      q += n;
    }
  }
  void saved(uint32_t, uint32_t pos, std::span<uint8_t> image) override {   // a word no card has: the position
    std::memcpy(image.data() + 4 + 4 * kHeads, &pos, 4);
  }
  void restored(uint32_t, uint32_t pos, std::span<const uint8_t> image) override {
    uint32_t at = 0;
    std::memcpy(&at, image.data() + 4 + 4 * kHeads, 4);
    if (at != pos)
      throw std::logic_error("small family: a state saved at " + std::to_string(at) + " is restored at " +
                             std::to_string(pos));
  }
  uint64_t kv_key() const override { return width_of(ask_.kv); }
  size_t state_bytes() const override { return 4 + 4 * kHeads + 4; }
  size_t kv_row_bytes() const override { return size_t(kHeads) * width_of(ask_.kv); }
  void placed(uint32_t request, uint32_t pos, uint32_t) override {
    requests_.at(request) = {.pos = pos, .step_pos = pos};
  }

  void media(uint32_t request, std::shared_ptr<const mqb::media_tower::Placed> rows) override {
    if (rows && !ask_.media) throw std::invalid_argument("small family: this copy was loaded without file rows");
    media_.at(request) = std::move(rows);
  }

  // The prompt pass.
  mqb::prefill::PromptUnits& prompt_units(const PromptLists& prompt) override {
    prompt_ = prompt.compute;
    return *this;
  }
  mqb::prefill::Room room(mqb::prefill::Pass) const override {
    return {.rows = kPromptRows, .requests = kPromptRequests, .image = image_count_ != 0,
            .images = image_count_ != 0 ? image_count_ : kImages};
  }
  Crossings crossings() const override { return {.points = 1, .groups = 2}; }
  void* buffer(uint32_t lane, uint32_t buffer) const override {
    if (lane >= kLanes) throw std::logic_error("small family: more lanes than its prompt pass has");
    if (buffer == kSent) return sent_.as<uint8_t>() + lane * kHeads * sizeof(PromptRows);
    return (buffer == kSums ? sums_ : joined_).as<uint8_t>() + lane * sizeof(PromptRows);
  }
  void begin(const mqb::prefill::Plan& plan, std::span<const mqb::prefill::Run> runs) override {
    runs_ = uint32_t(runs.size());
    const auto spoiled = [](const mqb::prefill::Run& r) { return std::ranges::contains(r.ids, spoils); };
    if (!spoils_half_way && std::ranges::any_of(runs, spoiled)) {
      spoiled_calls.push_back(runs_);
      throw std::runtime_error("small family: a prompt call that is refused");
    }
    if (plan.staged > kStagedRows) throw std::logic_error("small family: more staged taps than it has rows for");
    plan_ = &plan;
    uint32_t widest = 0;
    for (const mqb::prefill::Chunk& c : plan.chunks) widest = std::max(widest, c.rows);
    experts_.prompt_begins(plan.chunks.size() == 1, widest);
    std::vector<uint32_t> read(runs.size());
    for (const mqb::prefill::Run& r : runs)
      if (requests_.at(r.request).kept)
        throw std::logic_error("small family: a prompt call before its request settled");
    while (prompt_words_.size() < plan.chunks.size())
      prompt_words_.push_back(std::make_unique<l0::Mem>(ctx_, l0::MemKind::Host, sizeof(PromptWords)));
    for (uint32_t c = 0; c < plan.chunks.size(); ++c) {
      const mqb::prefill::Chunk& chunk = plan.chunks[c];
      PromptWords w;
      uint32_t row = 0;
      if (chunk.parts.size() > w.part.size()) throw std::logic_error("small family: a chunk of too many parts");
      for (uint32_t i = 0; i < chunk.parts.size(); ++i) {
        const mqb::prefill::Part& p = chunk.parts[i];
        if (p.request != runs[p.run].request || p.pos != requests_[p.request].pos + read[p.run] || p.row0 != row)
          throw std::logic_error("small family: a prompt's parts do not follow each other");
        w.part[i] = {.request = p.request, .pos = p.pos, .rows = p.rows, .row0 = p.row0};
        w.part[i].tap0 = p.tap0, w.part[i].stage = p.stage;
        if (p.snap && image_count_) w.part[i].image = ask_.requests + next_image_++ % image_count_;
        for (uint32_t j = 0; j < p.rows; ++j) w.id.at(p.row0 + j) = runs[p.run].ids[read[p.run] + j];
        // a file's row is a word of the embedding: the id it is of reads the same
        mqb::media_tower::rows_in(media_[p.request].get(), p.pos, p.rows, kTapHidden,
                       [&](uint32_t first, uint32_t rows, std::span<const uint16_t> values) {
                         for (uint32_t j = 0; j < rows; ++j)
                           w.id.at(p.row0 + first + j) = id_with(values[2 * j] | uint32_t(values[2 * j + 1]) << 16);
                       });
        read[p.run] += p.rows, row += p.rows;
      }
      if (row != chunk.rows) throw std::logic_error("small family: a chunk's parts are not its rows");
      *prompt_words_[c]->as<PromptWords>() = w;
    }
  }
  Image image(const mqb::prefill::Chunk& chunk) const override {   // from the first of the chunk's images to its last
    const auto* w = prompt_words_[plan_->walks[chunk.walk].chunk0 + chunk.index]->as<PromptWords>();
    uint32_t first = UINT32_MAX, last = 0;
    for (const PromptPart& p : w->part)
      if (p.rows != 0 && p.image != UINT32_MAX) first = std::min(first, p.image), last = std::max(last, p.image);
    if (first == UINT32_MAX) return {};
    return {state_.as<uint8_t>() + first * sizeof(State), (last - first + 1) * sizeof(State)};
  }
  bool unit(const mqb::prefill::Chunk& chunk, uint32_t unit, At& at) override {
    using Fiber = mqb::fiber::UbersMeerFiber;
    prompt_->layer(0);
    l0::Mem& words = *prompt_words_[plan_->walks[chunk.walk].chunk0 + chunk.index];
    if (spoils_half_way && rank_ == 0 && unit == 0 &&
        std::ranges::contains(std::span(words.as<PromptWords>()->id).first(chunk.rows), spoils)) {
      spoiled_calls.push_back(runs_);
      throw std::runtime_error("small family: a prompt call that breaks half way");
    }
    void *sums = buffer(at.lane(), kSums), *joined = buffer(at.lane(), kJoined);
    const Fiber::Crossing to_finish(0, 0, chunk.split.plan(Fiber::Kind::Sum),
                                    {{.src = kSums, .dst = kSent, .row_bytes = 4, .dst_by_sender = sizeof(PromptRows)}},
                                    Fiber::Dst::Free);
    const Fiber::Crossing finished(0, 1, chunk.split.plan(Fiber::Kind::Finished),
                                   {{.src = kJoined, .dst = kJoined, .row_bytes = 4}}, Fiber::Dst::Free);
    const auto join = [&](Fiber::Rows rows) {
      prompt("small_prompt_join", {words.ptr(), sums, buffer(at.lane(), kSent), joined}, rows);
    };
    const auto finish = [&] {
      prompt("small_prompt_finish", {words.ptr(), joined, state_.ptr(), last_.ptr(), staged_.ptr()});
      return false;
    };
    if (unit == 0) {
      const auto* w = words.as<PromptWords>();
      for (const PromptPart& p : w->part)
        if (p.rows != 0 && p.image != UINT32_MAX) image_at(p.request, p.pos + p.rows, p.image);
      prompt("small_prompt_attend", {words.ptr(), kv_.ptr(), state_.ptr(), sums}, {}, true);
      embeddings(*prompt_, "small_prompt_embed", words.ptr(), chunk.rows);
      experts_.chunk(*prompt_, chunk.rows, plan_->chunks.size() == 1, sums);   // the events of the read ahead serve one chunk
      if (cards_ == 1) return join({0, chunk.rows}), finish();
      at.send(to_finish);
      return true;
    }
    if (unit == 1) {
      at.arrive(to_finish);
      join(chunk.split.own(rank_));
      if (!chunk.split.split()) return finish();
      at.send(finished);
      return true;
    }
    at.arrive(finished);
    return finish();
  }
  Staged staged(const mqb::prefill::Chunk&, const mqb::prefill::Part& part) const override {
    return {.rows = staged_.as<uint8_t>() + part.stage * sizeof(Tap)};
  }
  // What a chunk has written, in layers: a chunk whose rows are cut has a unit more than its neighbour may have, and
  // the recurrent layer, in the last one, reads the state the chunk before leaves in its own last.
  std::vector<mqb::prefill::Unit> units(const mqb::prefill::Chunk& chunk) const override {
    std::vector<mqb::prefill::Unit> all(units_of(chunk), {.bytes = 64ull * chunk.rows, .sends = 4ull * chunk.rows, .reads = 1, .leaves = 1});
    all.back().sends = 0, all.back().reads = all.back().leaves = 2;
    return all;
  }
  void end(const mqb::prefill::Plan& plan, std::span<const uint32_t> rows) override {
    std::vector<uint32_t> request(rows.size());
    for (const mqb::prefill::Part& p : plan.parts) request.at(p.run) = p.request;
    for (size_t k = 0; k < rows.size(); ++k) {
      Request& q = requests_.at(request[k]);
      q.pos += rows[k];
      q.step_pos = q.pos;
    }
    plan_ = nullptr;
    experts_.prompt_ends();
  }
  void dropped() override {
    plan_ = nullptr;
    experts_.prompt_ends();
  }
  void lend() { experts_.lend(); }
  bool wants_idle() const override { return experts_.loans().waits(); }
  void idle() override { experts_.loans().settle(); }
  void head(uint32_t request) override {
    Recorded& own = list_of({.list = 0, .n = 1, .requests = {uint8_t(request)}});
    l0::Kernel k = module_->kernel("small_prompt_head");
    k.group_size(16);
    k.arg_ptr(0, own.words->ptr());
    k.arg_ptr(1, logits_.ptr());
    k.arg_ptr(2, last_.as<uint8_t>() + request * sizeof(Last));
    k.arg(3, Shape{.rank = rank_, .cards = cards_});
    prompt_->layer(l0::Launches::kNone);
    prompt_->launch(k, 1);
    for (const size_t from : {offsetof(StepWords, best), offsetof(StepWords, value)})
      prompt_->copy(own.host->as<uint8_t>() + from, own.words->as<uint8_t>() + from, 4);
  }
  // The rows a drafter reads.
  mqb::speculation::Taps& taps() override { return *this; }
  mqb::speculation::TapRows rows() const override { return {.layers = kTapped, .slots = 2, .hidden = kTapHidden}; }
  bool here() const override { return true; }
  const void* step_taps(const ListKey& list) const override {
    const ListRole role = table_.at(list.list).role;
    return role == ListRole::Step || (role == ListRole::Tree && !defers_) ? taps_.ptr() : nullptr;
  }
  uint32_t most_step_rows() const override { return kMaxRows; }
  mqb::speculation::Embedding embedding() const override {
    return {.table = {.data = embedding_.ptr(), .K = kTapHidden, .N = kVocab}};
  }
  mqb::speculation::Head head() const override {   // the embedding's rows, the card's share of them
    const uint32_t share = kVocab / cards_;
    return {.exact = {.data = embedding_.as<uint8_t>() + rank_ * share * 4, .K = kTapHidden, .N = share},
            .first = rank_ * share, .rows = share, .vocab = kVocab, .vocab_used = kVocab};
  }
  // A row of the landing is a word, the one behind the last names the round (send_rows, take_rows).
  const CardSeat::Landing* landing(uint32_t rows) const override {
    return cards_ > 1 && rows <= kMaxRows ? &landing_ : nullptr;
  }
  void* event(uint32_t n) const override { return n == 0 ? event_ : n == 1 ? draft_event_ : nullptr; }
  mqb::speculation::StepHead* step_head() override { return &draft_head_; }
  uint32_t max_len() const override { return ask_.max_len; }
  uint32_t requests() const override { return ask_.requests; }
  Memory memory() const override {
    Memory m = memory_;
    if (int8_by_room_) m.int8.push_back("experts");
    return m;
  }

  const SmallExperts& experts() const { return experts_; }
  // The CPU's side of the experts, a request each, the same of every card of the copy.
  using Hosts = std::vector<std::unique_ptr<mqb::experts::Host>>;
  void hosts(std::shared_ptr<Hosts> of_copy) {
    hosts_ = std::move(of_copy);
    experts_.on_change([this](const std::vector<uint64_t>& rows) {
      for (const auto& h : *hosts_) h->set_rows(rank_, rows);
    });
  }

  // Pages behind the pool's that hold something of its own. The last card gives fewer at once than it is asked for.
  Lends lends() const override { return lending ? Lends{kLends, "the family's own pages"} : Lends{}; }
  uint32_t lend_pages(uint32_t pages) override {
    const uint32_t n = std::min({pages, kLends - lent_, rank_ + 1 == cards_ && cards_ > 1 ? kLendsLast : pages});
    for (size_t at = own_at(lent_); at < own_at(lent_ + n); at += 4)
      if (get<uint32_t>(kv_.as<uint8_t>() + at) != kOwn)
        throw std::logic_error("small family: a page it had not lent was written");
    lent_ += n;
    experts_.pool(lent_ != 0);
    return n;
  }
  void take_back(uint32_t pages) override {
    if (pages > lent_) throw std::logic_error("small family: more pages come back than it lent");
    lent_ -= pages;
    own(lent_, pages);
    experts_.pool(lent_ != 0);
  }

 private:
  struct Request {
    uint32_t pos = 0, step_pos = 0;   // where it stands, and where its last step started
    std::optional<KeepRun> kept{};   // rows that wait to come into the state
    bool stepping = false;
    uint64_t step = 0;   // its last one (steps_)
  };
  struct Recorded {   // a list's memory; the variants of a list share it, a bound list has it for each set of requests
    ListKey key;
    std::unique_ptr<l0::Mem> words, host, partial;
  };

  // Its drafting layer: a list a number of rows and step, any requests through its table.
  class DraftHead final : public mqb::speculation::StepHead {
   public:
    explicit DraftHead(SmallCard& c) : c_(c) {}
    uint32_t depth() const override { return kDraftDepth; }
    std::span<const uint32_t> rows() const override { return kRows; }
    std::shared_ptr<void> record(const mqb::speculation::StepList& list, l0::CmdList& into) override {
      if (c_.drafts_last_) return on_last(list, into);
      l0::Kernel k = c_.module_->kernel("small_draft");
      k.group_size(16);
      k.arg_ptr(0, of(list).card->ptr());
      k.arg_ptr(1, c_.kv_.ptr());
      k.arg_ptr(2, c_.drafted_.ptr());
      k.arg_ptr(3, c_.draft_logits_.ptr());
      k.arg(4, Shape{.rank = c_.rank_, .cards = c_.cards_, .width = width_of(c_.ask_.kv), .rows = list.rows,
                     .reach = list.step});
      k.arg_ptr(5, c_.pages_.ptr());
      into.launch(k, list.rows);
      return nullptr;
    }
    std::vector<ListWords> words(const mqb::speculation::StepList& list) override {
      Words& l = of(list);
      return {{l.card->ptr(), l.host->ptr(), l.card->size()}};
    }
    void set(const mqb::speculation::StepList& list, std::span<const Row> table) override {
      if (table.size() > list.rows) throw std::logic_error("small family: more drafts than their list has rows");
      DraftWords w;
      for (uint32_t i = 0; i < table.size(); ++i) {
        const Request& q = c_.requests_.at(table[i].request);
        if (table[i].pos != q.pos + list.step)
          throw std::logic_error("small family: step " + std::to_string(list.step) + " of a draft at " +
                                 std::to_string(table[i].pos) + ", its request stands at " + std::to_string(q.pos));
        w.row[i] = {1, table[i].request, table[i].pos, table[i].id, q.kept.value_or(KeepRun{})};
      }
      *of(list).host->as<DraftWords>() = w;
    }
    mqb::engine::Candidates found(const mqb::speculation::StepList& list) override {
      auto* w = of(list).host->as<DraftWords>();
      return {.rows = list.rows, .ids = w->best.data(), .values = c_.cards_ == 1 ? nullptr : w->value.data()};
    }
    const float* stat(const mqb::speculation::StepList& list) const override {
      return of(list).host->as<DraftWords>()->stat[0].data();
    }
    const void* logits(const mqb::speculation::StepList&, uint32_t row) const override {
      return c_.draft_logits_.as<uint8_t>() + size_t(row) * (kVocab / c_.cards_) * 4;
    }
    bool layer_here() const override { return !c_.drafts_last_ || c_.rank_ + 1 == c_.cards_; }

   private:
    static constexpr std::array<uint32_t, 2> kRows{1, kDraftRows};
    // The layer on the last card, its rows into every other one and the event behind them; each card's share of the
    // head reads them there.
    std::shared_ptr<void> on_last(const mqb::speculation::StepList& list, l0::CmdList& into) {
      const Shape s{.rank = c_.rank_, .cards = c_.cards_, .width = width_of(c_.ask_.kv), .rows = list.rows,
                    .reach = list.step};
      if (layer_here()) {
        l0::Kernel k = c_.module_->kernel("small_draft_layer");
        k.group_size(16);
        k.arg_ptr(0, of(list).card->ptr());
        k.arg_ptr(1, c_.kv_.ptr());
        k.arg_ptr(2, c_.drafted_.ptr());
        k.arg_ptr(3, c_.hidden_.ptr());
        k.arg(4, s);
        k.arg_ptr(5, c_.pages_.ptr());
        into.launch(k, list.rows);
        for (void* to : c_.draft_out_) into.copy(to, c_.hidden_.ptr(), list.rows * sizeof(DraftHidden));
        into.barrier_signal(c_.draft_event_);
      } else {
        into.wait_event(c_.draft_event_);
      }
      l0::Kernel k = c_.module_->kernel("small_draft_head");
      k.group_size(16);
      k.arg_ptr(0, of(list).card->ptr());
      k.arg_ptr(1, layer_here() ? c_.hidden_.ptr() : c_.draft_in_);
      k.arg_ptr(2, c_.draft_logits_.ptr());
      k.arg(3, s);
      into.launch(k, list.rows);
      return nullptr;
    }
    struct Words {
      std::unique_ptr<l0::Mem> card, host;
    };
    Words& of(const mqb::speculation::StepList& list) const {
      Words& l = words_.at(list.rows == kDraftRows).at(list.step);
      if (!l.card) l.card = std::make_unique<l0::Mem>(c_.ctx_, l0::MemKind::Device, sizeof(DraftWords));
      if (!l.host) l.host = std::make_unique<l0::Mem>(c_.ctx_, l0::MemKind::Host, sizeof(DraftWords));
      return l;
    }
    SmallCard& c_;
    mutable std::array<std::array<Words, kDraftDepth>, 2> words_;
  };

  static constexpr uint32_t kOwn = 0x5A5A5A5Au;
  size_t own_at(uint32_t page) const { return memory_.kv + memory_.weights / kLends * page; }
  void own(uint32_t page, uint32_t n) {
    const std::vector<uint32_t> words((own_at(page + n) - own_at(page)) / 4, kOwn);
    ze_null::write(kv_.as<uint8_t>() + own_at(page), words.data(), words.size() * 4);
  }

  enum Buffer : uint32_t { kSums, kSent, kJoined };   // a lane's, as the crossings name them
  void prompt(const char* entry, std::initializer_list<void*> memory, mqb::fiber::UbersMeerFiber::Rows rows = {},
              bool pages = false) {
    l0::Kernel k = module_->kernel(entry);
    k.group_size(16);
    uint32_t i = 0;
    for (void* m : memory) k.arg_ptr(i++, m);
    if (rows.count) k.arg(i++, rows.first), k.arg(i++, rows.count);
    k.arg(i++, Shape{.rank = rank_, .cards = cards_, .width = width_of(ask_.kv)});
    if (pages) k.arg_ptr(i++, pages_.ptr());
    prompt_->launch(k, 1);
  }
  // The images of states at snapshot points go round: the one taken longest ago is written over once a chunk that
  // takes it is recorded. An image's place in state_ is counted behind the requests' own.
  void image_at(uint32_t request, uint32_t pos, uint32_t place) {
    std::ranges::replace(images_, std::array{request, pos}, kNoImage);
    images_.at(place - ask_.requests) = {request, pos};
  }
  uint32_t image_of(uint32_t request, uint32_t pos) const {
    const auto at = std::ranges::find(images_, std::array{request, pos});
    if (at == images_.end())
      throw std::logic_error("small family: no image of request " + std::to_string(request) + " at " +
                             std::to_string(pos));
    return ask_.requests + uint32_t(at - images_.begin());
  }

  uint32_t units_of(const mqb::prefill::Chunk& chunk) const { return cards_ == 1 ? 1 : chunk.split.split() ? 3 : 2; }
  static constexpr std::array<uint32_t, 2> kTapped{0, 1};
  static constexpr uint32_t kStagedRows = 1024;
  uint32_t heads() const { return kHeads / cards_; }
  size_t logits_row() const { return size_t(kVocab / cards_) * 4; }
  uint32_t slot_of(const ListKey& key, const ListRow& row, const StepRun& run, uint32_t at) const {
    if (!row.bound && row.most != 0) return at;
    for (uint32_t i = 0; i < key.n; ++i)
      if (key.requests[i] == run.request) {
        if (row.bound && run.row0 != i * row.deal[0]) throw std::logic_error("small family: a run off its deal");
        return i;
      }
    throw std::logic_error("small family: a run of a request the list was not recorded for");
  }
  Recorded& list_of(const ListKey& key) {
    ListKey k = key;
    k.variant = 0;
    for (const std::unique_ptr<Recorded>& r : recorded_)
      if (r->key == k) return *r;
    const ListRole role = table_.at(key.list).role;
    const size_t bytes = role == ListRole::Settle || role == ListRole::Keep ? sizeof(KeepWords)
                         : role == ListRole::Best                           ? sizeof(BestWords)
                                                                            : sizeof(StepWords);
    auto r = std::make_unique<Recorded>();
    r->key = k;
    r->words = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Device, bytes);
    r->host = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Host, bytes);
    return *recorded_.emplace_back(std::move(r));
  }
  void launch(l0::CmdList& into, const char* entry, void* words, void* second, void* partial, const Shape& s,
              const ListKey& key) {
    l0::Kernel k = module_->kernel(entry);
    k.group_size(16);
    k.arg_ptr(0, words);
    k.arg_ptr(1, second);
    k.arg_ptr(2, state_.ptr());
    k.arg_ptr(3, rows_.ptr());
    k.arg_ptr(4, partial);
    k.arg(5, s);
    k.arg_ptr(6, pages_.ptr());
    for (uint32_t i = 0; s.bound && i < key.n; ++i)
      k.arg_ptr(7 + i, state_.as<uint8_t>() + key.requests[i] * sizeof(State));
    k.arg_ptr(9, taps_.ptr());
    into.launch(k, s.rows);
  }

  void embeddings(l0::CmdList& into, const char* entry, void* words, uint32_t rows) {
    l0::Kernel k = module_->kernel(entry);
    k.group_size(16);
    k.arg_ptr(0, words);
    k.arg_ptr(1, experts_.x());
    into.launch(k, rows);
  }
  static bool own_list(const ListRow& row) { return !row.bound && row.most == 0; }   // recorded for one request
  mqb::experts::Host* host_of(const ListKey& key) const {
    const ListRow& row = table_.at(key.list);
    const bool step = row.role == ListRole::Step || row.role == ListRole::Tree;
    return hosts_ && step && own_list(row) ? hosts_->at(key.requests[0]).get() : nullptr;
  }

  l0::Context& ctx_;
  const CopyAsk ask_;
  const bool defers_, drafts_last_, int8_by_room_;
  const uint32_t image_count_;
  const uint32_t rank_, cards_;
  const std::vector<ListRow> table_;
  const Memory memory_;
  std::shared_ptr<l0::Module> module_;
  // state_: every request's, then the images of states at snapshot points. rows_: the state behind each row of a
  // request's last step, a request at a time, since others step before a deferred keep is read. logits_: the last
  // step's rows, whichever list it ran in. last_: a request's last prompt row. sums_, sent_, joined_: a prompt chunk's
  // rows by lane, sent_ those of every other card
  l0::Mem kv_, state_, rows_, logits_, pages_, pages_host_, last_, sums_, sent_, joined_;
  // taps_: the last step's rows. staged_: a prompt call's. drafted_: the ids a request's drafting layer has read
  // hidden_: the rows it leaves for the head, where it lies on one card
  l0::Mem taps_, staged_, drafted_, draft_logits_, embedding_, hidden_;
  SmallExperts experts_;
  std::shared_ptr<Hosts> hosts_;   // null: the card reads every expert itself
  DraftHead draft_head_;
  CardSeat::Landing landing_{};
  std::vector<void*> out_, in_, draft_out_;
  void* draft_in_ = nullptr;
  ze_event_handle_t event_ = nullptr;         // card 0 signals it, the others wait for it
  ze_event_handle_t draft_event_ = nullptr;   // the last card signals it behind its drafting layer's rows
  uint32_t lent_ = 0;   // of its own pages, from the first behind the pool on
  uint64_t steps_ = 0, keep_step_ = 0;   // the step the Keep list's table is of
  std::vector<Request> requests_;
  std::vector<std::shared_ptr<const mqb::media_tower::Placed>> media_;   // by request
  l0::CmdList* prompt_ = nullptr;
  const mqb::prefill::Plan* plan_ = nullptr;   // the call's, from begin() to its end
  uint32_t runs_ = 0;                 // ... and its runs
  std::vector<std::unique_ptr<l0::Mem>> prompt_words_;   // by the plan's chunks
  static constexpr std::array<uint32_t, 2> kNoImage{UINT32_MAX, UINT32_MAX};
  std::array<std::array<uint32_t, 2>, kImages> images_{kNoImage, kNoImage, kNoImage, kNoImage};   // request, position
  uint32_t next_image_ = 0;
  std::vector<std::unique_ptr<Recorded>> recorded_;
};

constexpr uint32_t kDrafters[] = {mqb::speculation::kMtp};
constexpr model::PromptPass kPasses[] = {model::PromptPass::L0};
constexpr KvForm kForms[] = {KvForm::Bf16, KvForm::Int8};
}  // namespace

void lends_pages(bool on) { lending = on; }
void spoil_prompts(uint32_t id, bool half_way) {
  spoils = id;
  spoils_half_way = half_way;
  spoiled_calls.clear();
}
std::span<const uint32_t> spoiled() { return spoiled_calls; }

// --- the plug-in -----------------------------------------------------------------------------------------------------

SmallFamily::SmallFamily(Options options) : options_(options) {
  info_ = {.name = options.drafts_last ? "small-last" : options.defers ? "small-defers" : "small",
           .settings = &kSettings.value, .vocab = kVocab, .vocab_used = kVocab,
           .trained_context = kMaxPages * kPage, .requests_a_card = kSettings.value.requests_a_card, .drafters = kDrafters,
           .passes = kPasses, .kv_forms = kForms, .media = true};
  ze_null::kernel("small_attend", attend_rows);
  crossing_kernels();
  expert_kernels();
  ze_null::kernel("small_embed", embed_rows<StepWords>);
  ze_null::kernel("small_prompt_embed", embed_rows<PromptWords>);
  ze_null::kernel("small_finish", finish_rows);
  ze_null::kernel("small_best", best_rows);
  ze_null::kernel("small_prompt_attend", prompt_attend);
  ze_null::kernel("small_prompt_join", prompt_join);
  ze_null::kernel("small_prompt_finish", prompt_finish);
  ze_null::kernel("small_prompt_head", prompt_head);
  ze_null::kernel("small_keep", keep_kernel);
  ze_null::kernel("small_draft", draft_rows);
  ze_null::kernel("small_draft_layer", draft_layer);
  ze_null::kernel("small_draft_head", draft_head);
}
model::CrossingAsk SmallFamily::crossings(const CopyAsk&, uint32_t cards) const {
  if (cards == 1) return {};
  // the rows, and the round behind them; a counter a card
  model::CrossingAsk ask{
      .landings = {{.rows = kMaxRows + 1, .turns = 2, .row_bytes = 4, .counter_bytes = 4 * size_t(cards)}}, .events = 1};
  if (options_.drafts_last) {   // a draft step's hidden rows; the host reads the step before the next one starts
    ask.landings.push_back({.rows = kDraftRows, .row_bytes = sizeof(DraftHidden)});
    ask.events = 2;
  }
  return ask;
}
FamilyCard::Memory SmallFamily::plan(const model::CheckpointFacts&, const CopyAsk& ask, uint32_t,
                                     uint32_t cards) const {
  return sizes(ask, cards);
}
std::vector<std::unique_ptr<FamilyCard>> SmallFamily::cards(std::span<l0::Context* const> ctx,
                                                            const model::CheckpointFacts&, const CopyAsk& ask,
                                                            std::span<const CardSeat> seats) const {
  std::vector<std::unique_ptr<FamilyCard>> out;
  for (size_t r = 0; r < seats.size(); ++r)
    out.push_back(std::make_unique<SmallCard>(*ctx[r], ask, seats[r], options_));
  if (options_.host_experts) {
    std::vector<const mqb::experts::Part*> parts;
    for (const auto& c : out) parts.push_back(&static_cast<SmallCard&>(*c).experts().part());
    const mqb::experts::cpu::Expert& expert = static_cast<SmallCard&>(*out[0]).experts().on_cpu();
    const auto hosts = std::make_shared<SmallCard::Hosts>();
    for (uint32_t q = 0; q < ask.requests; ++q)
      hosts->push_back(std::make_unique<mqb::experts::Host>(std::vector<l0::Context*>(ctx.begin(), ctx.end()), parts, expert,
                                                            mqb::experts::HostMode::Cpu, q ? hosts->front().get() : nullptr));
    for (const auto& c : out) static_cast<SmallCard&>(*c).hosts(hosts);
  }
  for (const auto& c : out) static_cast<SmallCard&>(*c).lend();
  return out;
}

std::unique_ptr<mqb::media_tower::Units> SmallFamily::media(const mqb::media_tower::Ask& ask) const {
  if (ask.kind != options_.files.kind) return nullptr;
  return std::make_unique<SmallUnits>(options_.files, ask.bounds);
}

std::vector<uint32_t> SmallText::best(std::span<const uint32_t> history, uint32_t n) const {
  const Hidden h = hidden_of(history, width_of(kv_));
  std::vector<uint32_t> ids(kVocab);
  for (uint32_t v = 0; v < kVocab; ++v) ids[v] = v;
  std::ranges::stable_sort(ids, [&](uint32_t a, uint32_t b) { return logit(h.x, h.s, a) > logit(h.x, h.s, b); });
  ids.resize(n);
  return ids;
}
std::array<uint32_t, 2> SmallText::taps(std::span<const uint32_t> history) const {
  const Hidden h = hidden_of(history, width_of(kv_));
  return {h.in, h.s};
}
std::vector<uint32_t> SmallText::write(std::vector<uint32_t> history, uint32_t n) const {
  for (uint32_t i = 0; i < n; ++i) history.push_back(best(history)[0]);
  return history;
}

}  // namespace small
