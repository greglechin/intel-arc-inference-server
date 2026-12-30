#include "model/qwen38/card.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

#include "kernels/delta/kernels.h"
#include "model/qwen38/qwen38_pieces.h"
#include "model/qwen38/record.h"
#include "model/qwen38/tp_plan.h"
#include "model/qwen_vision/chunk_rows.h"
#include "mqb/blocks/kernel_set.h"
#include "mqb/blocks/launch.h"
#include "mqb/blocks/launch_list.h"
#include "mqb/blocks/top_logits.h"
#include "mqb/mnemosyne/mqb_copier.h"

namespace model::q38 {

using mqb::blocks::Control;
using model::q38::DecodeScratchDims;
using mqb::mnemosyne::KvCache;

namespace {
constexpr uint32_t kM = DecodeScratchDims::kM, kWide = DecodeScratchDims::kWideM;
constexpr uint32_t kWideRows = DecodeScratchDims::kWideRowsM;
constexpr uint32_t kCount = 0xFFu, kHalf = 0x100u;   // Control::gdn_pend: the rows that wait, and the half they lie in

// The fields of a Control a list of `rows` rows reads its ids from and leaves its best ids and their values in.
uint32_t* ids_in(Control& c, uint32_t rows) { return rows > kWide ? c.deep_cur : rows > kM ? c.wide_cur : c.cur_token; }
uint32_t* ids_out(Control& c, uint32_t rows) { return rows > kWide ? c.deep_out : rows > kM ? c.wide_out : c.out_token; }
uint32_t* values_out(Control& c, uint32_t rows) {
  return rows > kWide ? c.deep_out + kWideRows : rows > kM ? c.deep_out : c.out_value;
}
uint32_t head_rows_of(const Shape& d) { return Qwen35::kVocab / d.cards; }
}  // namespace

// --- what a share holds -----------------------------------------------------------------------------------------------

std::string best_variant(const Shape& d) {
  const uint32_t rows = head_rows_of(d), first = d.rank * rows, used = d.whole->vocab_used;
  return mqb::blocks::TopLogits::variant(rows, d.cards == 1 ? used : std::min(rows, used - first));
}

static mqb::blocks::BestIds best_ids(const Shape& d) { return {best_variant(d), head_rows_of(d), mqb::blocks::kTopLogits}; }

bool holds_coarse(const Shape& d) { return d.cards == 1 && d.pending(); }

Lists lists_for(const Shape& d, uint32_t draft_most, bool coarse) {
  ListsAsk a;
  a.card = d.card;
  a.cards = d.cards;
  a.requests = d.requests;
  a.pages = d.pages;
  a.kv = d.kv;
  a.step_head = d.step_head;
  a.taps = !d.taps.empty();
  a.draft_most = draft_most;
  a.trees = d.trees;
  a.one_form = d.one_form;
  a.coarse = coarse;
  a.built = mqb::blocks::KernelSet::built;
  a.mover = mqb::blocks::RowMover::built();
  const uint32_t scratch = lists_of(a).scratch_rows;
  // the best ids of a step's rows, where every card has the kernel and the attention's scratch holds their parts
  bool best = true;
  Shape at = d;
  for (at.rank = 0; at.rank < at.cards; ++at.rank) best = best && !best_variant(at).empty();
  const size_t part = model::q38::DecodeScratchDims::sizes(0, *d.card, scratch).attn_part;
  if (best)
    a.best = [ids = best_ids(d), part](uint32_t rows) {
      return ids.parts_bytes(rows) + size_t(rows) * ids.width * 8 <= part;
    };
  return lists_of(a);
}

// A second landing, laid out for 32 rows, where a list of the model's has more than 8 or a block drafter's own cross.
std::vector<LandingAsk> landings_of(const Shape& d, const Lists& lists) {
  std::vector<LandingAsk> out;
  if (d.cards == 1) return out;
  for (const mqb::fiber::UbersMeerFiber::Box& b :
       tp_boxes(*d.card, lists.step_rows > kM || !d.taps.empty()))
    out.push_back({.rows = b.rows, .row_bytes = b.landing_bytes / b.rows, .counter_bytes = b.counter_bytes, .own_bytes = b.own_bytes});
  return out;
}

FamilyCard::Memory memory_of(const Shape& d, const Lists& lists, size_t weights) {
  const ModelDesc& c = *d.card;
  FamilyCard::Memory m;
  m.weights = weights;
  if (d.pass == mqb::prefill::PrefillBackend::L0Int8) m.int8.push_back(kInt8Linears);
  const size_t R = d.requests;
  const model::q38::PersistentSizes p = model::q38::PersistentDims::sizes(d.kv_rows(), c, d.kv);
  m.kv = p.kv_k + p.kv_v + R * d.table_pages() * 4;
  m.state = p.control + R * (p.gdn_state + p.conv_ring);
  if (d.pending()) m.state += R * 2 * kernels::delta::gdn_pend_parity_bytes(c.gdn_layers, c.gdn_k_heads, c.gdn_v_heads);
  m.scratch = model::q38::DecodeScratchDims::sizes(d.kv_rows(), c, d.scratch_rows).total() + R * sizeof(RequestWords) +
              sizeof(RowsWords) + sizeof(DraftWords) + mqb::speculation::TappedSteps::bytes(d.step_taps());
  if (d.step_head) {
    const model::q38::MtpSizes h =
        d.cards > 1 ? model::q38::MtpDims::tp_sizes(d.kv_rows(), c, *d.whole, d.kv, d.requests, d.shared_rows)
                    : model::q38::MtpDims::sizes(d.kv_rows(), c, d.kv, d.requests, d.shared_rows);
    m.kv += h.kv_k + h.kv_v;
    m.scratch += h.hctl + h.hh + h.dh + h.logits;
  }
  if (lists.has(Form::OwnTree)) m.scratch += kernels::delta::gdn_tree_scratch_bytes(c.gdn_v_heads);
  if (lists.step_rows > kWideRows) {
    const model::q38::ChainSizes e = model::q38::deep_chain_sizes(c);
    m.scratch += e.gdn_x + e.conv_x;
  }
  m.scratch += Prompt::bytes_of(d);
  return m;
}

Card::Card(l0::Context& ctx, const Shape& shape, Lists lists, Weights weights, const CardSeat& seat)
    : lists_(std::move(lists)),
      s_(ctx, shape, std::move(weights), seat.spare_bytes),
      prompt_(s_),
      taps_(*this),
      landings_(seat.landings.begin(), seat.landings.end()),
      stepped_(shape.requests),
      kernels_(ctx, false) {
  const ModelDesc& d = *s_.shape.card;
  for (uint32_t r = 0; r < s_.shape.requests; ++r) layout_.slots.push_back({s_.shape.max_len, s_.shape.step_head});
  for (const CardSeat::Landing& l : landings_)
    if (l.out.size() != 1) throw std::invalid_argument("Qwen3.8-27B: the cards' crossing is built for two cards");
  l0::CmdList now = l0::CmdList::immediate(ctx);
  const auto device = [&](size_t bytes) { return std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, bytes); };
  if (s_.weights.coarse) {
    coarse_ = device(64);
    now.fill(coarse_->ptr(), 1u, 64);
  }
  if (lists_.has(Form::OwnTree)) tree_states_ = device(kernels::delta::gdn_tree_scratch_bytes(d.gdn_v_heads));
  if (lists_.step_rows > kWideRows) {
    const model::q38::ChainSizes e = model::q38::deep_chain_sizes(d);
    chain_state_ = device(e.gdn_x);
    chain_conv_ = device(e.conv_x);
  }
  if (lists_.has(Form::RowsTree)) {
    KeptPaths::Buffers b;
    b.pend = s_.pending->as<uint8_t>();
    b.pend_each = s_.pending_bytes();
    b.ring = s_.kept.conv_ring.as<uint8_t>();
    b.rings = s_.rings ? s_.rings->as<uint8_t>() : nullptr;
    b.ring_bytes = s_.ring_bytes();
    b.taps = &s_.taps;
    b.kv = s_.kept.kv_lay;
    b.kv_k = s_.kept.kv_k.ptr();
    b.kv_v = s_.kept.kv_v.ptr();
    kept_ = std::make_unique<KeptPaths>(ctx, d, b);
  } else if (s_.shape.step_head) {
    if ((hidden_ = mqb::blocks::RowMover::make(ctx))) {
      hidden_kind_ = hidden_->kind({s_.head->hh.ptr()}, s_.shape.hidden_row(), s_.shape.hidden_row());
      hidden_->tables();
    }
  }
  if (lists_.has(Form::Best)) {
    best_ = best_ids(s_.shape);
    for (const ListRow& r : lists_.rows)
      if (r.role == ListRole::Best)
        best_rows_[r.rows] = std::make_unique<l0::Mem>(ctx, l0::MemKind::Host, size_t(r.rows) * best_->width * 8);
  }
}

const CardSeat::Landing* Card::landing(uint32_t rows) const {
  for (const CardSeat::Landing& l : landings_)
    if (rows <= l.rows) return &l;
  return nullptr;
}

PageTable Card::page_table() { return {s_.table.ptr(), s_.table_host.as<uint32_t>(), s_.shape.table_pages()}; }

FamilyCard::Memory Card::memory() const {
  Memory m = memory_of(s_.shape, lists_, s_.weights.bytes);
  m.scratch += prompt_.bytes() - Prompt::bytes_of(s_.shape);   // the weights' second form, in the memory left over
  m.later = prompt_.image_bytes();
  m.int8.clear();
  if (prompt_.int8_linears()) m.int8.push_back(kInt8Linears);
  return m;
}

mqb::prefill::PromptUnits& Card::prompt_units(const PromptLists& prompt) {
  prompt_.bind(*prompt.compute);
  return prompt_;
}

// --- the lists -------------------------------------------------------------------------------------------------------

std::vector<ListWords> Card::words(const ListKey& key) {
  const auto own = [&](auto RequestWords::*first, size_t bytes) {
    const RequestAt& q = s_.requests.at(key.requests[0]);
    return std::vector<ListWords>{{&(q.card->*first), &(q.words->*first), bytes}};
  };
  switch (form(key).form) {
    case Form::Own:
    case Form::OwnTree: return own(&RequestWords::step, s_.shape.step_head ? 2 * sizeof(Control) : sizeof(Control));
    case Form::Settle: return own(&RequestWords::step, sizeof(Control));
    case Form::OwnPath:
    case Form::Ring: return own(&RequestWords::kept, sizeof(Control));
    case Form::Rows:
    case Form::RowsTree: return {{s_.rows_words(s_.words), s_.rows_words(s_.words_host), sizeof(RowsWords)}};
    case Form::Moved: {
      const mqb::blocks::RowMover::Tables t = mover().tables();
      return {{t.card, t.host, t.bytes}};
    }
    case Form::Hidden:
    case Form::Best: return {};
  }
  std::unreachable();
}

uint32_t Card::record(const ListKey& key, uint32_t, l0::CmdList& into) {
  switch (form(key).form) {
    case Form::Own:
    case Form::OwnTree:
    case Form::Rows:
    case Form::RowsTree:
    case Form::Settle: record_step(*this, key, into); break;
    case Form::Moved: mover().record(into); break;
    case Form::Hidden: into.copy(hidden_at(hidden_row(key.requests[0])), hidden_at(key.variant), s_.shape.hidden_row()); break;
    case Form::OwnPath: record_path(into); break;
    case Form::Ring: record_ring(into); break;
    case Form::Best: {
      const uint32_t M = rows_of(key);
      void* const parts = s_.scratch.attn_part.ptr();   // the ids behind them, then the values
      void* const ids = mqb::blocks::bytes_on(parts, best_->parts_bytes(M));
      const size_t one = size_t(M) * best_->width * 4;
      best_->record(kernels_, mqb::blocks::Launch{into}, s_.scratch.logits.ptr(), parts, ids, mqb::blocks::bytes_on(ids, one), M);
      into.copy(best_rows_.at(M)->ptr(), ids, 2 * one);
      break;
    }
  }
  return UINT32_MAX;
}

// The path kept of the one request's draft tree, moved to the rows a chain has: its delta-net rows beside the state,
// the conv ring, the taps, K and V.
void Card::record_path(l0::CmdList& into) {
  const ModelDesc& d = *s_.shape.card;
  constexpr size_t kWord = 2;   // the kernel counts in ushorts
  constexpr size_t kHeld = KeptPaths::kPendRows;
  const size_t k = size_t(d.gdn_k_heads) * Qwen35::kGdnHeadDim, v = size_t(d.gdn_v_heads) * Qwen35::kGdnHeadDim;
  const size_t layer = kernels::delta::gdn_pend_layer_bytes(d.gdn_k_heads, d.gdn_v_heads) / kWord;
  const size_t half = s_.pending_bytes() / 2 / kWord;
  const RequestAt& q = s_.requests[0];
  auto* const pend = reinterpret_cast<uint16_t*>(q.pending);
  const size_t taps = s_.shape.tap_rows().row_bytes() / kWord;
  const model::q38::KvLayout& L = s_.kept.kv_lay;
  const model::q38::KvLayer kv = L.layer(s_.kept.kv_k.ptr(), s_.kept.kv_v.ptr(), 0);
  const size_t kv_row = L.row_bytes() / kWord;
  struct Job {
    void* rows;
    size_t half, layer, row, width;
    uint32_t by_pos, ring, layers;
  };
  const Job jobs[] = {
      {pend, half, layer, k, k, 0, 0, d.gdn_layers},
      {pend + kHeld * k, half, layer, v, v, 0, 0, d.gdn_layers},
      {pend + kHeld * (k + v), half, layer, d.gdn_v_heads * 4u, d.gdn_v_heads * 4u, 0, 0, d.gdn_layers},
      {q.ring, 0, s_.ring_bytes() / d.gdn_layers / kWord, d.gdn_conv_dim(), d.gdn_conv_dim(), 1,
       model::q38::PersistentDims::kConvRing, d.gdn_layers},
      {s_.taps.at(), 0, 0, taps, taps, 0, 0, 1},
      {kv.k, 0, L.layer_rows() / kWord, kv_row, kv_row, 1, 0, d.fa_layers},
      {kv.v, 0, L.layer_rows() / kWord, kv_row, kv_row, 1, 0, d.fa_layers},
  };
  for (const Job& j : jobs) {
    mqb::blocks::run(kernels_, mqb::blocks::Launch{into},
                     {"drafter_tree_move", "drafter_tree_move", 256, uint32_t((j.width + 255) / 256), j.layers}, &q.card->kept, j.rows,
                     uint64_t(j.half), uint64_t(j.layer), uint64_t(j.row), uint32_t(j.width), j.by_pos, j.ring);
  }
}

void Card::record_ring(l0::CmdList& into) {
  const ModelDesc& d = *s_.shape.card;
  mqb::blocks::run(kernels_, mqb::blocks::Launch{into},
                   {kernels::delta::gdn_ring_commit_variant(d.gdn_conv_dim()), "delta_ring_commit", 256,
                       d.gdn_conv_dim() / 256, 3,
                    d.gdn_layers},
                   &s_.requests[0].card->kept, s_.requests[0].ring, chain_conv_->ptr());
}

// --- a step ----------------------------------------------------------------------------------------------------------

uint32_t Card::set_step(const ListKey& key, std::span<const StepRun> runs) {
  const Form f = form(key).form;
  if (f == Form::Settle) {   // no row: the ones that wait go into the state
    s_.requests.at(runs[0].request).words->step.n_active = 0;
    return 0;
  }
  for (const StepRun& r : runs) {
    if (s_.shape.step_head && r.pos == 0)   // a chat's first step stands behind a prompt of one row at least
      throw std::logic_error("Qwen3.8-27B: the drafting head reads the row before a step's first, and there is none at 0");
    for (const uint32_t id : r.ids)
      if (id >= Qwen35::kVocab)
        throw std::invalid_argument("Qwen3.8-27B: id " + std::to_string(id) + " is outside the vocabulary");
    if (f == Form::Rows && r.ids.size() > kM)
      throw std::logic_error("Qwen3.8-27B: a run of " + std::to_string(r.ids.size()) +
                             " rows in a list of several requests, which takes 8 of each");
  }
  if (f == Form::Rows || f == Form::RowsTree) set_rows(key, runs);
  else set_own(key, runs[0]);
  ++steps_;
  for (const StepRun& r : runs)
    stepped_[r.request] = {.step = steps_, .list = key, .pos = r.pos, .row0 = r.row0,
                           .half = s_.requests[r.request].words->step.gdn_pend & kHalf};
  return 0;
}

void Card::set_own(const ListKey& key, const StepRun& r) {
  const uint32_t M = rows_of(key);
  RequestWords& w = *s_.requests[r.request].words;
  // a run shorter than the list: rows of the pending id behind it, which nothing keeps
  const auto fill = [&](Control& c, uint32_t pos) {
    c.pos = pos;
    c.n_active = M;
    for (uint32_t i = 0; i < M; ++i) ids_in(c, M)[i] = i < r.ids.size() ? r.ids[i] : r.ids[0];
  };
  fill(w.step, r.pos);
  if (s_.shape.step_head) fill(w.head, r.pos - 1);
  if (form(key).form != Form::OwnTree) return;
  mqb::draft_tree::describe(w.step.tree, r.parent);
}

void Card::set_rows(const ListKey& key, std::span<const StepRun> runs) {
  const uint32_t M = rows_of(key);
  const bool tree = form(key).form == Form::RowsTree;
  RowsWords& w = *s_.rows_words(s_.words_host);
  mqb::blocks::RowRuns of;
  uint32_t n = 0;
  for (const StepRun& r : runs) {
    const RequestAt& q = s_.requests[r.request];
    mqb::blocks::RowRun x;
    x.slot = r.request;
    x.pos = r.pos;
    x.rows = uint32_t(r.ids.size());
    x.src = r.request;
    x.pend = q.words->step.gdn_pend;
    x.shift = q.media ? q.media->shift : 0;
    x.dst.assign(x.rows, x.src);
    if (tree) {
      mqb::draft_tree::tree_rows(r.parent, x.rows, w.tree.data() + n);
      x.tree = {w.tree.data() + n, x.rows};
    }
    of.push_back(x);
    n += x.rows;
  }
  const mqb::blocks::RowTable table = mqb::blocks::make_rows(layout_, of, /*deferred=*/true);
  if (tree) mqb::draft_tree::tree_pad(w.tree.data(), n, M);
  // The rows behind the step's: every kernel stops at n_active but the gathers, which read a valid row, and the
  // attention's groups of 8, which read one key of the first run's request.
  mqb::blocks::BatchRow pad = table[0];
  pad.pos = 0;
  w.step.n_active = w.head.n_active = w.gather.n_active = n;
  uint32_t m = 0;
  for (const StepRun& r : runs)
    for (uint32_t j = 0; j < r.ids.size(); ++j, ++m) {
      w.rows.row[m] = w.head_rows.row[m] = table[m];
      w.head_rows.row[m].pos -= 1;
      ids_in(w.step, M)[m] = ids_in(w.head, M)[m] = r.ids[j];
      // the drafting head reads the hidden row before each: the request's, or the step's row before it
      ids_in(w.gather, M)[m] = j == 0 ? hidden_row(r.request) : saved_row() + m - 1;
    }
  for (; m < M; ++m) {
    w.rows.row[m] = w.head_rows.row[m] = pad;
    ids_in(w.step, M)[m] = ids_in(w.head, M)[m] = ids_in(w.gather, M)[m] = 0;
  }
}

StepRows Card::step_rows(const ListKey& key, uint32_t) {
  const ListRow& row = lists_.rows.at(key.list);
  const ListForm& f = form(key);
  const uint32_t M = row.rows;
  if (f.form == Form::Best) {
    auto* const ids = best_rows_.at(M)->as<uint32_t>();
    return {.rows = M, .width = best_->width, .ids = ids, .values = ids + size_t(M) * best_->width,
            .real = 0x7FFFFFFFu,   // the kernel's empty place
            .first = s_.head_first()};
  }
  Control& c = f.form == Form::Rows || f.form == Form::RowsTree ? s_.rows_words(s_.words_host)->step
                                                                : s_.requests.at(key.requests[0]).words->step;
  StepRows a{.rows = M, .ids = ids_out(c, M)};   // ids of the whole vocabulary: a card's argmax adds its first row
  if (s_.shape.cards > 1) a.values = values_out(c, M);
  if (row.logits) {
    a.logits = s_.scratch.logits.ptr();
    a.logits_row = size_t(s_.head_rows()) * 4;
    a.logits_first = s_.head_first();
  }
  return a;
}

void Card::stepped(const ListKey& key, bool ended) {
  if (form(key).form == Form::Settle && ended) s_.requests.at(key.requests[0]).words->step.gdn_pend &= ~kCount;
}

// --- what a request keeps --------------------------------------------------------------------------------------------

void Card::keep(std::span<const Kept> kept, std::vector<ListKey>& run) {
  const auto name = [&](uint32_t list, uint32_t request) {
    ListKey key{.list = list, .n = 1};
    key.requests[0] = uint8_t(request);
    run.push_back(key);
  };
  for (const Kept& k : kept) {
    const RequestAt& q = s_.requests.at(k.request);
    Stepped& s = stepped_[k.request];
    Control& c = q.words->step;
    const Form f = form(k.list).form;
    s.path.clear();
    s.hidden.reset();
    // a list of the request's own that an earlier keep of this step named may still run: it moves nothing then
    q.words->kept.tree.path_n = q.words->kept.ring_commit = 0;
    // the list replayed the rows that waited, and left its own in the other half
    if (q.pending) c.gdn_pend = k.rows == 0 ? s.half : k.rows | (s.half ^ kHalf);
    if (k.rows == 0) continue;
    c.pos = k.pos + k.rows;
    c.n_active = 1;
    c.cur_token[0] = k.next;
    const uint32_t M = rows_of(k.list);
    if (s_.shape.step_head && !(f == Form::Own && M == 1))
      s.hidden = {(f == Form::Own ? hidden_row(k.request) + 1 : saved_row() + k.row0) + k.rows - 1, hidden_row(k.request)};
    // Where no row mover is built, a list of the request's own copies it, one recording a row it may lie in. It rides
    // where the mover's list would: in front of the card's next submission, so behind the step that wrote the row and
    // ahead of the draft that reads it; a later keep of the step takes its place, and it goes with a request that is
    // reset (Card::told, Card::forget).
    if (s.hidden && lists_.hidden != UINT32_MAX) {
      name(lists_.hidden, k.request);
      run.back().variant = s.hidden->first;
    }
    bool chain = true;
    for (uint32_t d = 0; d < k.path.size(); ++d) chain = chain && k.path[d] == d;
    if (f == Form::RowsTree && !chain) s.path.assign(k.path.begin(), k.path.end());
    if (f == Form::OwnTree && !chain) {
      q.words->kept = c;
      std::ranges::copy(k.path, q.words->kept.tree.path);
      q.words->kept.tree.path_n = uint32_t(k.path.size());
      name(lists_.path, k.request);
    }
    if (M > kWide && f == Form::Own && k.rows > kWide) {   // the next step's conv window reads them in the ring
      q.words->kept = c;
      q.words->kept.ring_commit = k.rows;
      name(lists_.ring, k.request);
    }
  }
  if (lists_.moved == UINT32_MAX) return;
  // the moves of every request the step had and that is kept so far
  const uint64_t step = stepped_[kept.front().request].step;
  mover().clear();
  for (uint32_t r = 0; r < stepped_.size(); ++r) {
    const Stepped& s = stepped_[r];
    if (s.step != step) continue;
    if (!s.path.empty())
      kept_->add(r, s.path, s.pos, s.row0, (s.half ^ kHalf) >> 8, [&](uint32_t p) {
        const uint32_t* const pages = s_.table_host.as<uint32_t>() + r * s_.shape.table_pages();
        return pages[p / mqb::mnemosyne::kKvPage] * mqb::mnemosyne::kKvPage + p % mqb::mnemosyne::kKvPage;
      });
    if (s.hidden)
      hidden_->add(r, hidden_kind_, uint64_t(s.hidden->first) * s_.shape.hidden_row(),
                   uint64_t(s.hidden->second) * s_.shape.hidden_row());
  }
  // a keep taken back leaves none: the list may be named already, and then moves nothing
  const bool some = !mover().empty();
  mover().fill();
  if (some) run.push_back({.list = lists_.moved});
}

void Card::path_lists(const ListKey& step, std::span<const StepRun> runs, std::vector<ListKey>& run) const {
  ListKey key{.list = lists_.moved};
  if (form(step).form == Form::OwnTree) {
    key = {.list = lists_.path, .n = 1};
    key.requests[0] = uint8_t(runs[0].request);
  }
  run.push_back(key);
}

void Card::no_path(const ListKey& step, std::span<const StepRun> runs) {
  if (form(step).form == Form::OwnTree) {
    s_.requests.at(runs[0].request).words->kept.tree.path_n = 0;
    return;
  }
  mover().clear();
  mover().fill();
}

bool Card::settled(uint32_t request) const { return (s_.requests.at(request).words->step.gdn_pend & kCount) == 0; }

void Card::placed(uint32_t request, uint32_t pos, uint32_t pending) {
  const RequestAt& q = s_.requests.at(request);
  Control& c = q.words->step;
  c.pos = pos;
  c.n_active = 1;
  c.cur_token[0] = pending;
  c.rope_shift = q.media ? q.media->shift : 0;
  if (pos == 0) c.gdn_pend = 0;   // the state was zeroed: nothing waits beside it
}

void Card::restored(uint32_t request, uint32_t, std::span<const uint8_t>) {
  s_.requests.at(request).words->step.gdn_pend = 0;
}

void Card::media(uint32_t request, std::shared_ptr<const mqb::media_tower::Placed> rows) {
  RequestAt& q = s_.requests.at(request);
  qwen_vision::set_media(q.media, q.words->step, std::move(rows), s_.shape.whole->hidden, s_.shape.media, "Qwen3.8-27B: ");
}

// --- a chat's bytes --------------------------------------------------------------------------------------------------

size_t Card::state_bytes() const {
  return s_.shape.cards * (s_.gdn_bytes() + s_.ring_bytes()) + (s_.shape.step_head ? s_.shape.hidden_row() : 0);
}

size_t Card::kv_row_bytes() const {
  const size_t layers = s_.shape.card->fa_layers;
  return 2 * (s_.shape.cards * s_.kept.kv_lay.pos_bytes() * layers + (s_.head ? s_.head->kv_lay.pos_bytes() : 0));
}

uint64_t Card::kv_key() const { return 1 + uint64_t(s_.shape.kv == KvCache::Int8) + 2 * uint64_t(s_.shape.step_head); }

void Card::state_pieces(uint32_t request, uint32_t pos, bool load, bool snapshot, std::vector<mqb::mnemosyne::CopyPiece>& out) {
  const RequestAt& q = s_.requests.at(request);
  q38::pieces::Card c{.desc = s_.shape.card, .gdn = q.gdn, .ring = q.ring, .hh = q.hidden};
  if (snapshot) {
    uint8_t* const image = prompt_.snapshot(request, pos);
    if (!image)
      throw std::logic_error("Qwen3.8-27B: the last prompt call kept no state of request " + std::to_string(request) +
                             " at " + std::to_string(pos));
    c.gdn = image;
    c.ring = image + s_.gdn_bytes();
    if (c.hh) c.hh = c.ring + s_.ring_bytes();
  }
  out.append_range(q38::pieces::state_pieces({&c, 1}, load, nullptr, s_.shape.rank, s_.shape.cards));
}

std::vector<mqb::speculation::CardRows> Card::kv_tensors() const {
  model::q38::pieces::KvMemory head;
  if (s_.head) head = {s_.head->kv_k.as<uint8_t>(), s_.head->kv_v.as<uint8_t>(), &s_.head->kv_lay};
  return model::q38::pieces::kv_tensors({s_.kept.kv_k.as<uint8_t>(), s_.kept.kv_v.as<uint8_t>(), &s_.kept.kv_lay}, head);
}

void Card::kv_pieces(uint32_t begin, uint32_t end, std::span<const uint32_t> pages, bool load,
                     std::vector<mqb::mnemosyne::CopyPiece>& out) {
  mqb::speculation::kv_pieces({s_.shape.rank, s_.shape.cards}, kv_tensors(), begin, end, pages, load, out);
}

void Card::page_pieces(uint32_t page, uint32_t rows, std::vector<mqb::mnemosyne::CopyPiece>& out) {
  mqb::speculation::page_pieces({s_.shape.rank, s_.shape.cards}, kv_tensors(), page, rows, out);
}

}  // namespace model::q38
