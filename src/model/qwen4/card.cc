#include "model/qwen4/card.h"

#include <algorithm>
#include <format>
#include <stdexcept>
#include <utility>

#include "model/flash_next/ngram/hash.h"
#include "model/qwen4/load_check.h"
#include "model/qwen_vision/chunk_rows.h"
#include "model/qwen4/record.h"
#include "model/qwen4/taps.h"
#include "model/qwen4/units.h"
#include "mqb/draft_tree/rows.h"
#include "mqb/fiber/tp_protocol.h"
#include "mqb/mnemosyne/kv_form.h"

namespace model::qwen4 {
using mqb::blocks::Control;

namespace {
constexpr uint32_t kPendingRows = 0xFFu, kPendingHalf = 0x100u;   // Control::gdn_pend's two fields

// The words of a rotated layer's block across the cut, 64 a routed slot of a row
size_t rotation_bytes(const Qwen4ExpDesc& one) { return size_t(kTpRows64) * one.top_k * 64 * 4; }
}  // namespace

// --- the crossings ------------------------------------------------------------------------------------------------

uint32_t Crossings::at(uint32_t rows) const {
  for (uint32_t i = 0; i < widths.size(); ++i)
    if (rows <= widths[i]) return i;
  throw std::logic_error(std::format("no landing takes a list of {} rows", rows));
}

Crossings crossings_of(const Qwen4ExpDesc& d, uint32_t requests, bool head, uint32_t cards) {
  Crossings c;
  if (cards < 2) return c;
  c.widths = {kVerifyRows, kWideRows};
  for (const uint32_t stage : {kTpRows, kTpRows64})
    if (requests * kVerifyRows > stage / 2) c.widths.push_back(stage);
  c.rotation = d.model_type == qwen4exp().model_type;   // Flash-Next's exports with int3 experts
  if (head) c.head = std::max(kVerifyRows, draft_rows(requests));
  return c;
}

CrossingAsk ask_of(const Qwen4ExpDesc& d, const Crossings& c) {
  CrossingAsk a;
  const auto landing = [&](uint32_t rows, size_t bytes, size_t counters, size_t own) {
    a.landings.push_back({.rows = rows, .row_bytes = (bytes + rows - 1) / rows, .counter_bytes = counters, .own_bytes = own});
  };
  for (const uint32_t rows : c.widths) {
    const Landings w = landings_of(d, rows);
    landing(rows, w.mixers, w.mixers_ctr, 0);
    landing(rows, w.experts, w.experts_ctr, w.slots);
  }
  if (c.rotation) landing(kTpRows64, rotation_bytes(d), 0, 0);
  if (c.head) {
    landing(c.head, size_t(c.head) * d.hidden * 2, 0, 0);
    a.events = 1;
  }
  return a;
}

// --- the share ----------------------------------------------------------------------------------------------------

Card::Request::Request(l0::Context& ctx, const Qwen4ExpDesc& card, const Qwen4ExpDesc& one, uint32_t max_len,
                       uint32_t rows, bool with_head, bool other_half)
    : buffers(ctx, card, Q4Placement::one(card), 0, max_len, true, with_head ? &one : nullptr, rows, l0::MemKind::Device),
      control(ctx, buffers.control.ptr()), ring_control(ctx) {
  if (with_head) {
    head = std::make_unique<Qwen4ExpMtpBuffers>(ctx, one, max_len, rows, l0::MemKind::Device);
    head_control.emplace(ctx, head->hctl.ptr());
    head_ring_control.emplace(ctx);
  }
  if (other_half) draft_control.emplace(ctx);
}

Card::Stage::Stage(l0::Context& ctx, const Qwen4ExpDesc& card, const Qwen4ExpDesc& one, uint32_t max_len, uint32_t n,
                   bool head)
    : rows(n),
      buffers(ctx, card, Q4Placement::one(card), 0, max_len, true, head ? &one : nullptr, n, l0::MemKind::Device),
      control(ctx, buffers.control.ptr()) {}

Card::Card(l0::Context& ctx, std::shared_ptr<Copy> copy, const CardSeat& seat)
    : ctx_(ctx), copy_(std::move(copy)), seat_(seat), events_(seat.events.begin(), seat.events.end()),
      desc_(seat.cards > 1 ? q4_tp_card(copy_->loaded.desc, seat.rank) : copy_->loaded.desc),
      cross_(crossings_of(copy_->loaded.desc, copy_->loaded.desc.seqs, copy_->model.head, seat.cards)) {
  check_built(copy_->model, copy_->loaded, seat.rank);
  check_load(ctx, copy_->loaded, seat.rank);
  // the seat lends its spans for this call: the ends are kept here
  for (const CardSeat::Landing& l : seat.landings) {
    landings_.push_back(l);
    landing_ends_.emplace_back(l.out.begin(), l.out.end());
    landings_.back().out = landing_ends_.back();
    landing_ends_.emplace_back(l.in.begin(), l.in.end());
    landings_.back().in = landing_ends_.back();
  }
  seat_.landings = {};
  seat_.events = {};
  const Model& m = model();
  if (desc_.pool_long) {   // the pool holds the RoPE table of every page it has
    copy_->loaded.parts[rank()].rope = {};
    copy_->loaded.parts[rank()].rope_bytes = 0;
  }
  pool_ = std::make_unique<Qwen4ExpPool>(ctx, desc_, Q4Placement::one(desc_), 0, m.max_len, has_head() ? &one() : nullptr);
  const bool paged = pages_of(desc_.seqs) == Pages::Table;
  if (paged) table_.resize(size_t(desc_.seqs) * pool_->cap_pages);
  l0::CmdList now = l0::CmdList::immediate(ctx);
  // the n-gram table's constants, which its gather reads: of the whole vocabulary, whatever part this card's head has
  std::vector<uint64_t> hash(kPleConsts, 0);
  if (desc_.has_ple()) {
    const auto mult = q4_ple_multipliers(one().vocab, one().ngram, 0, one().ple_seed);
    const std::vector<uint64_t> sizes = q4_ple_primes(one().ple_base, one().ple_heads, 0);
    const std::vector<uint64_t> offsets = q4_ple_offsets(sizes);
    std::ranges::copy(mult, hash.begin());
    std::ranges::copy(sizes, hash.begin() + 3);
    std::ranges::copy(offsets, hash.begin() + 3 + one().ple_heads);
  }
  const auto fresh = [&](Qwen4ExpBuffers& b, uint32_t request) {
    b.pool = pool_.get();
    if (paged) b.pages = pool_->table(request);
    b.zero(now);
    if (desc_.has_ple()) now.copy(b.ple_consts.ptr(), hash.data(), hash.size() * 8);
  };
  for (uint32_t r = 0; r < desc_.seqs; ++r) {
    requests_.push_back(std::make_unique<Request>(ctx, desc_, one(), m.max_len, m.request_rows(), has_head(),
                                                  m.head && !has_head()));
    Request& q = *requests_.back();
    fresh(q.buffers, r);
    if (!copy_->rows.empty()) {
      q.buffers.ple_stage = copy_->rows[r].stage->rows();
      q.buffers.ple_ready = copy_->rows[r].ready->handle();
    }
    if (q.head) {
      q.head->pool = pool_.get();
      q.head->zero(now);
    }
  }
  for (const uint32_t rows : m.lists.stages) {
    stages_.push_back(std::make_unique<Stage>(ctx, desc_, one(), m.max_len, rows, has_head()));
    fresh(stages_.back()->buffers, 0);
  }
  if (part().layers[0].expert_row)
    experts_ = std::make_unique<mqb::experts::Experts>(ctx, part().experts, *q4_settings(desc_).experts,
                                                     [this](const std::vector<uint64_t>& rows) {
                                                       for (const auto& host : copy_->host_experts) host->set_rows(rank(), rows);
                                                     });
  if (const std::string v = mqb::blocks::TopLogits::variant(desc_.vocab, desc_.vocab_used); !v.empty()) {
    best_ = std::make_unique<mqb::blocks::TopLogits>(ctx, v, desc_.vocab);
    const Qwen4ExpBuffers& b = requests_[0]->buffers;
    best_->warm(now, b.logits.ptr(), b.attn_part.ptr(), b.attn_part.size());
  }
  if (has_taps()) step_taps_ = {ctx, m.step_taps()};
  if (const uint32_t rows = m.lists.tree_rows()) {
    const size_t bytes = size_t(rows) * sizeof(mqb::draft_tree::TreeRow);
    tree_.emplace(ctx, l0::MemKind::Device, bytes);
    tree_host_.emplace(ctx, l0::MemKind::Host, bytes);
    tree_states_.emplace(ctx, l0::MemKind::Device, tree_states_bytes(desc_, rows));
    for (uint32_t r = 0; r < desc_.seqs; ++r) bind_paths(r);
  }
}

// Where the rows of request `r`'s kept path lie. The rings a wide form does not write are moved too: its Keep list
// writes the kept rows' slots behind the moves.
void Card::bind_paths(uint32_t r) {
  Request& q = request(r);
  const Qwen4ExpBuffers& b = q.buffers;
  const Qwen4ExpDesc& d = desc_;
  q.paths = mqb::blocks::PathMover::make(ctx_);
  std::vector<void*> kv, scales, tails, wide, conv;
  std::array<std::array<std::vector<void*>, 3>, 2> pending;   // [half][k, v, decay and beta]
  const size_t head = size_t(d.gdn_head) * 2, k = d.gdn_k_heads * head, v = d.gdn_v_heads * head;
  constexpr size_t kHeld = 64;   // the rows a half holds (delta/step.cl's PR)
  const uint32_t block = d.idx_compress;
  const size_t slot = idx_key_slot_bytes(d);
  for (uint32_t l = 0; l < d.layers; ++l) {
    if (d.is_qsa(l)) {
      kv.insert(kv.end(), {b.k_layer(l), b.v_layer(l)});
      if (kv_scale_row_bytes(d) != 0) scales.insert(scales.end(), {b.k_scale_layer(l), b.v_scale_layer(l)});
      tails.push_back(b.tail_layer(l));
      wide.push_back(b.wide_idx_layer(l));
      auto* const keys = static_cast<uint8_t*>(pool_->idx_keys_layer(l));
      q.paths->blocks(keys, slot, block, size_t(static_cast<uint8_t*>(pool_->tree_keys_layer(l)) - keys) / slot);
    } else {
      conv.push_back(b.conv_ring_layer(l));
      for (uint32_t half = 0; half < 2; ++half) {
        auto* const at = static_cast<uint8_t*>(b.gdn_pend_layer(l)) + half * gdn_pend_layer_bytes(d);
        pending[half][0].push_back(at);
        pending[half][1].push_back(at + kHeld * k);
        pending[half][2].push_back(at + kHeld * (k + v));
      }
    }
  }
  q.paths->pool(std::move(kv), qwen4::kv_row_bytes(d));
  if (!scales.empty()) q.paths->pool(std::move(scales), kv_scale_row_bytes(d));
  q.paths->ring(std::move(tails), size_t(d.idx_dim) * 2, kIdxTail, 0);
  q.paths->run(std::move(wide), size_t(d.idx_n()) * 4);
  q.paths->ring(std::move(conv), size_t(d.conv_rows()) * 2, kConvRing, 0);
  for (uint32_t half = 0; half < 2; ++half) {
    q.paths->run(std::move(pending[half][0]), k, half);
    q.paths->run(std::move(pending[half][1]), v, half);
    q.paths->run(std::move(pending[half][2]), size_t(d.gdn_v_heads) * 8, half);
  }
  if (b.holds_ple()) {
    const size_t row = size_t(d.hc_n()) * 2;
    q.paths->ring({b.ple_conv_ring()}, row, kPleRing, 0);
    q.paths->ring({b.ple_ids_ring()}, sizeof(uint32_t), kPleRing, 0);
    q.paths->run({b.ple_gn->ptr()}, row);
  }
  step_taps_.moved_by(*q.paths);
  q.paths->tables();
}

Card::~Card() = default;

bool Card::prompt_grouped() const {
  return pf_groups(one()) == mqb::prefill::Context::Groups::SideBySide;
}
mqb::prefill::PromptUnits& Card::prompt_units(const PromptLists& prompt) {
  if (!units_) units_ = std::make_unique<Units>(*this, prompt);
  return *units_;
}
mqb::speculation::Taps& Card::taps() {
  if (!tapped_) tapped_ = std::make_unique<Tapped>(*this);
  return *tapped_;
}

void Card::claim(uint32_t r) {
  if (!experts_ || !experts_->claim(r)) return;
  l0::CmdList now = l0::CmdList::immediate(ctx_);
  for (const auto& [ptr, bytes] : request(r).buffers.lend_regions()) now.fill(ptr, 0u, bytes);
}

// The pool grows by whole segments of the memory that holds experts between the pool's times.
FamilyCard::Lends Card::lends() const {
  const mqb::mnemosyne::ElasticKv* const e = pool_->elastic.get();
  if (!e) return {};
  return {e->segments() * e->seg_pages(), "the expert cache"};
}
uint32_t Card::lend_pages(uint32_t pages) {
  mqb::mnemosyne::ElasticKv* const e = pool_->elastic.get();
  if (!e) return 0;
  l0::CmdList now = l0::CmdList::immediate(ctx_);
  const uint32_t first = e->pages();
  const uint32_t given = e->lend(pages, [&](uint32_t segment) { if (experts_) experts_->unlend_segment(segment); },
                                 [&](void* at, size_t bytes) { now.fill(at, 0u, bytes); });
  if (given) pool_->write_rope(now, first, given);
  return given;
}
void Card::take_back(uint32_t pages) {
  if (mqb::mnemosyne::ElasticKv* const e = pool_->elastic.get())
    e->take_back(pages, [&](uint32_t segment) { if (experts_) experts_->lend_segment(segment); });
}

// The host's rows of a Best list's candidates: [rows][C] ids, then [rows][C] logits.
uint32_t* Card::best_rows(const ListKey& key) {
  const uint32_t rows = model().lists.form(key).rows;
  std::unique_ptr<l0::Mem>& m = best_rows_[{rows, key.n == 1 ? key.requests[0] : kMostRequests}];
  if (!m) m = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Host, size_t(rows) * best_->c() * 8);
  return m->as<uint32_t>();
}

Card::Stage& Card::stage_of(uint32_t rows) {
  for (const std::unique_ptr<Stage>& s : stages_)
    if (s->rows == rows) return *s;
  throw std::logic_error(std::format("no row stage of {} rows", rows));
}

PageTable Card::page_table() {
  if (table_.empty()) return {};
  return {pool_->page_table.ptr(), table_.data(), pool_->cap_pages};
}

// --- the lists ----------------------------------------------------------------------------------------------------

std::vector<ListWords> Card::words(const ListKey& key) {
  std::vector<ListWords> w;
  const auto steps = [&](Request& q) {
    w.push_back(q.control.range());
    if (q.head_control) w.push_back(q.head_control->range());
  };
  const ListForm& f = model().lists.form(key);
  Request& own = request(key.requests[0]);
  switch (f.form) {
    case Form::First: case Form::Rows: case Form::Wide: steps(own); break;
    case Form::Settle: w.push_back(own.control.range()); break;
    case Form::Shared:
      w.push_back(stage_of(f.stage).control.range());
      for (uint32_t p = 0; p < key.n; ++p) steps(request(key.requests[p]));
      break;
    case Form::HeadRow:
    case Form::Best: break;
    case Form::Path: {
      const mqb::blocks::RowMover::Tables t = own.paths->tables();
      w.push_back({t.card, t.host, t.bytes});
      break;
    }
    case Form::Rings:
      w.push_back(own.ring_control.range());
      if (own.head_ring_control) w.push_back(own.head_ring_control->range());
      break;
  }
  if (f.tree) w.push_back({tree_->ptr(), tree_host_->ptr(), size_t(f.rows) * sizeof(mqb::draft_tree::TreeRow)});
  return w;
}

uint32_t Card::record(const ListKey& key, uint32_t reach, l0::CmdList& into) {
  const Lists& t = model().lists;
  const ListForm& f = t.form(key);
  Request& own = request(key.requests[0]);
  if (f.form == Form::Best) {
    const Qwen4ExpBuffers& b = key.n == 1 ? own.buffers : stage(stage_rows(f.rows));
    best_->record(into, b.logits.ptr(), f.rows, b.attn_part.ptr(), best_rows(key));
    return UINT32_MAX;
  }
  if (f.form == Form::HeadRow) {
    if (own.head) into.copy(own.head->hh_row(0), own.head->hh_row(t.row(key).kept), size_t(desc_.hc_n()) * 2);
    return UINT32_MAX;
  }
  if (f.form == Form::Path) {
    own.paths->record(into);
    return UINT32_MAX;
  }
  return record_step(*this, key, reach, into);
}

// --- a step -------------------------------------------------------------------------------------------------------

void Card::check(const ListKey& key, std::span<const StepRun> runs) const {
  const Lists& t = model().lists;
  const ListForm& f = t.form(key);
  const auto bad = [](const std::string& what) { throw std::invalid_argument("a step of this model: " + what); };
  for (const StepRun& r : runs) {
    if (f.form == Form::Settle) continue;
    uint32_t width = f.rows;
    if (f.form == Form::Shared) {
      const auto place = std::ranges::find(key.requests.begin(), key.requests.begin() + key.n, uint8_t(r.request));
      if (place == key.requests.begin() + key.n) bad(std::format("request {} is not in the list", r.request));
      const uint32_t p = uint32_t(place - key.requests.begin());
      width = t.width(key, p);
      if (r.row0 != t.first(key, p))
        bad(std::format("request {}'s rows start at {}, its place at {}", r.request, r.row0, t.first(key, p)));
    }
    if (r.ids.empty() || r.ids.size() > width)
      bad(std::format("request {} brings {} rows for {}", r.request, r.ids.size(), width));
    if (!f.tree && !mqb::draft_tree::is_chain(r.parent)) bad("a draft tree in a list of chains");
    if (!r.parent.empty() && r.parent.size() != r.ids.size()) bad("a tree names a parent a row");
    if (size_t(r.pos) + width > model().max_len)
      bad(std::format("position {} and {} rows are past the context of {}", r.pos, width, model().max_len));
    if (r.pos == 0 && (f.form == Form::Shared || (model().head && f.form != Form::First)))
      bad("the first position has a list of its own");
    for (const uint32_t id : r.ids)
      if (id >= desc_.vocab * cards()) bad(std::format("id {} is outside the vocabulary", id));
    const Request& q = request(r.request);
    if (!qwen_vision::media_decodable(q.media.get(), r.pos, r.pos + uint32_t(r.ids.size()), desc_.hidden))
      bad("image rows go through the prompt pass");
  }
}

// The head's K/V pass runs one position behind: its row r pairs the hidden row before position pos + r with that id.
void Card::set_head(Request& q, uint32_t pos, uint32_t rows) {
  if (!q.head_control) return;
  Control& h = *q.head_control->host;
  h.pos = pos - 1;
  h.n_active = rows;
  std::ranges::copy(q.ids, h.wide_cur);
  std::copy_n(q.ids.begin(), std::min(rows, kDfRows), h.cur_token);
}

void Card::set_own(const ListKey& key, const StepRun& run) {
  Request& q = request(run.request);
  Control& c = *q.control.host;
  const uint32_t rows = model().lists.form(key).rows, n = uint32_t(run.ids.size());
  q.ids.fill(run.ids.back());   // rows past the run's repeat its last id
  std::ranges::copy(run.ids, q.ids.begin());
  q.parity = c.gdn_pend & kPendingHalf;
  c.pos = run.pos;
  c.n_active = model().lists.form(key).tree ? n : rows;   // a tree's rows alone: the others follow none
  c.cut_rows = 0;
  for (uint32_t r = n; r < rows; ++r) c.cut_rows |= 1u << r;   // no expert is read for them
  c.cut_rows_hi = 0;
  std::copy_n(q.ids.begin(), std::min(rows, kDfRows), c.cur_token);
  std::ranges::copy(q.ids, c.wide_cur);
  set_head(q, run.pos, rows);
}

void Card::set_shared(const ListKey& key, std::span<const StepRun> runs, Out& out) {
  const Lists& t = model().lists;
  const ListForm& f = t.form(key);
  Control& all = *stage_of(f.stage).control.host;
  std::ranges::fill(all.deep_cur, 0u);
  std::ranges::fill(all.wide_cur, 0u);
  std::ranges::fill(all.cur_token, 0u);
  uint64_t live = 0;
  uint32_t end = 0;
  for (uint32_t p = 0; p < key.n; ++p) {
    const uint32_t r = key.requests[p], width = t.width(key, p), first = t.first(key, p);
    Request& q = request(r);
    Control& c = *q.control.host;
    const auto run = std::ranges::find(runs, r, &StepRun::request);
    if (run == runs.end()) {   // it has no rows here and nothing of it is brought up to date
      out.idle.push_back({r, c.n_active, c.gdn_pend, q.head_control ? (*q.head_control)->n_active : 0});
      c.n_active = 0;
      if (q.head_control) (*q.head_control)->n_active = 0;   // nor in the head's layer
      c.gdn_pend &= ~kPendingRows;
      continue;
    }
    q.ids.fill(run->ids.back());
    std::ranges::copy(run->ids, q.ids.begin());
    q.parity = c.gdn_pend & kPendingHalf;
    c.pos = run->pos;
    c.n_active = f.tree ? uint32_t(run->ids.size()) : width;
    std::copy_n(q.ids.begin(), width, c.cur_token);
    std::ranges::copy(q.ids, c.wide_cur);
    set_head(q, run->pos, width);
    for (uint32_t i = 0; i < width; ++i) {
      const uint32_t row = first + i;
      if (i < run->ids.size()) live |= uint64_t(1) << row;
      if (f.rows > kWideRows) all.deep_cur[row] = q.ids[i];
      else all.wide_cur[row] = q.ids[i];
      if (f.rows <= kDfRows) all.cur_token[row] = q.ids[i];
    }
    end = first + width;
  }
  all.n_active = end;
  const uint64_t cut = (end < 64 ? (uint64_t(1) << end) - 1 : ~uint64_t(0)) & ~live;
  all.cut_rows = uint32_t(cut);
  all.cut_rows_hi = uint32_t(cut >> 32);
}

// The table of a list of trees: each run's rows at its place, the others an anchor alone, and what a keep of its path needs.
void Card::set_tree(const ListKey& key, std::span<const StepRun> runs) {
  const uint32_t rows = model().lists.form(key).rows;
  auto* const table = tree_host_->as<mqb::draft_tree::TreeRow>();
  mqb::draft_tree::tree_pad(table, 0, rows);
  for (const StepRun& r : runs) {
    const uint32_t n = uint32_t(r.ids.size());
    mqb::draft_tree::tree_rows(r.parent, n, table + r.row0);
    Request& q = request(r.request);
    q.row0 = r.row0;
    q.pages.assign(r.pages.begin() + r.pos / mqb::mnemosyne::kKvPage, r.pages.begin() + (r.pos + n - 1) / mqb::mnemosyne::kKvPage + 1);
    ++q.steps;
  }
}

uint32_t Card::set_step(const ListKey& key, std::span<const StepRun> runs) {
  check(key, runs);
  if (model().lists.form(key).tree) set_tree(key, runs);
  for (const StepRun& r : runs) claim(r.request);
  const ListForm& f = model().lists.form(key);
  Out out{.key = key, .stepping = {}, .idle = {}};
  if (f.form == Form::Settle) {
    // a step of no rows: the kept ones go into the state, nothing else is computed
    Control& c = *request(key.requests[0]).control.host;
    const std::optional<Words>& h = request(key.requests[0]).head_control;
    out.idle.push_back({key.requests[0], c.n_active, c.gdn_pend & ~kPendingRows, h ? (*h)->n_active : 0});
    c.n_active = 0;
    out_.push_back(std::move(out));
    return 0;
  }
  if (f.form == Form::Shared) set_shared(key, runs, out);
  else set_own(key, runs[0]);
  for (const StepRun& r : runs) out.stepping.push_back(r.request);
  // The parts that exist once act on the first card's call.
  if (rank() == 0 && !copy_->rows.empty()) {
    try {
      for (const StepRun& r : runs)   // the padding's rows too: the gather reads every row the list has
        copy_->begin(r.request, r.pos, request(r.request).ids.data(), request(r.request).control->n_active,
                     f.tree ? r.parent : std::span<const uint8_t>());
    } catch (...) {   // a read of an earlier step ended with an error: this one is not submitted
      out_.push_back(std::move(out));
      stepped(key, false);
      throw;
    }
    for (const Out::Idle& i : out.idle) copy_->rows[i.request].ready->host_signal();
  }
  uint32_t variant = 0;
  if (f.form != Form::Shared && !copy_->host_experts.empty()) {
    mqb::experts::Host& host = *copy_->host_experts[runs[0].request];
    if (rank() == 0) host.before_step(f.rows);
    variant = host.on(f.rows) ? 1 : 0;
  }
  out_.push_back(std::move(out));
  return variant;
}

StepRows Card::step_rows(const ListKey& key, uint32_t run) {
  const Lists& t = model().lists;
  const ListForm& f = t.form(key);
  if (f.form == Form::Best) {
    StepRows a;
    a.rows = f.rows;
    a.width = best_->c();
    a.ids = best_rows(key);
    a.values = a.ids + size_t(f.rows) * a.width;
    a.real = 0x7FFFFFFFu;   // the kernel's empty place
    a.first = rank() * desc_.vocab;
    return a;
  }
  Request& q = request(key.requests[run]);
  Control& c = *q.control.host;
  const bool shared = f.form == Form::Shared, sixteen = f.rows == kWideRows && !shared;
  StepRows a;
  a.rows = shared ? t.width(key, run) : f.rows;
  a.ids = sixteen ? c.wide_out : c.out_token;
  if (cards() > 1) a.values = sixteen ? c.deep_out : c.out_value;
  a.logits_row = size_t(desc_.vocab) * 4;
  a.logits_first = rank() * desc_.vocab;
  a.logits = shared ? static_cast<const uint8_t*>(stage_of(f.stage).buffers.logits.ptr()) + t.first(key, run) * a.logits_row
                    : q.buffers.logits.ptr();
  return a;
}

void Card::fed(const ListKey&, std::span<const StepRun> runs) {
  if (rank() != 0 || copy_->rows.empty()) return;
  // one bound for the step, whatever its requests are; every event is signalled before an error is thrown
  const auto until = Q4PleStage::Clock::now() + Q4PleStage::kLimit;
  std::exception_ptr late;
  for (const StepRun& r : runs) {
    try {
      copy_->end(r.request, until);
    } catch (...) {
      if (!late) late = std::current_exception();
    }
  }
  if (late) std::rethrow_exception(late);
}

void Card::stepped(const ListKey& key, bool ended) {
  const auto at = std::ranges::find_if(out_, [&](const Out& o) {   // whatever variant it ran in
    return o.key.list == key.list && o.key.n == key.n && o.key.requests == key.requests;
  });
  if (at == out_.end()) return;
  for (const Out::Idle& i : at->idle) {
    Control& c = *request(i.request).control.host;
    c.n_active = i.n_active;
    c.gdn_pend = i.pending;
    if (std::optional<Words>& h = request(i.request).head_control) (*h)->n_active = i.head_active;
  }
  for (const uint32_t r : at->stepping) {
    // the list brought the rows kept before it into the states: the next one must not do it again
    request(r).control->gdn_pend &= ~kPendingRows;
    if (!ended && rank() == 0 && !copy_->rows.empty()) copy_->give_up(r);
  }
  if (!ended && rank() == 0 && !copy_->host_experts.empty())
    for (const uint32_t r : at->stepping) copy_->host_experts[r]->reset();
  out_.erase(at);
}

// --- what a request keeps -----------------------------------------------------------------------------------------

void Card::keep(std::span<const Kept> kept, std::vector<ListKey>& run) {
  const Lists& t = model().lists;
  std::optional<Q4PleReader::Together> together;   // the reads of all requests start as one
  if (rank() == 0 && !copy_->rows.empty()) together.emplace(copy_->loaded.ple_reader.get());
  for (const Kept& k : kept) {
    Request& q = request(k.request);
    Control& c = *q.control.host;
    if (k.rows == 0) {
      c.gdn_pend &= ~kPendingRows;
      continue;
    }
    // the step wrote its rows into the half its predecessor's did not lie in; a second keep of the step names the same
    c.gdn_pend = k.rows | (q.parity ^ kPendingHalf);
    c.pos = k.pos + k.rows;
    c.n_active = 1;
    c.cur_token[0] = k.next;
    const auto name = [&](uint32_t list) {
      ListKey key{.list = list, .n = 1};
      key.requests[0] = uint8_t(k.request);
      run.push_back(key);
    };
    const Form form = t.form(k.list).form;
    std::array<uint32_t, kWideRows> stood = q.ids;   // the kept rows' ids where a chain has them
    if (t.form(k.list).tree) {
      if (k.path.size() != k.rows || k.path[0] != 0) throw std::invalid_argument("a kept path names the row at each depth");
      for (uint32_t d = 0; d < k.rows; ++d) stood[d] = q.ids.at(k.path[d]);
      q.paths->keep(q.steps, {k.request, k.pos, q.row0, q.pages, ((q.parity ^ kPendingHalf) & kPendingHalf) >> 8}, k.path);
      if (q.paths->stage()) name(t.path_list);
      if (rank() == 0 && !copy_->rows.empty()) copy_->rows[k.request].stage->note(k.pos, stood.data(), k.rows);
    }
    if (model().head && form != Form::First) name(t.head_row(k.rows));
    uint32_t place = 0;
    while (form == Form::Shared && k.list.requests[place] != k.request) ++place;
    if (t.rings(k.list, place)) {
      Control& w = *q.ring_control.host;
      w.pos = k.pos;
      w.n_active = k.rows;
      std::ranges::copy(stood, w.wide_cur);
      if (q.head_ring_control) {
        (*q.head_ring_control)->pos = k.pos - 1;
        (*q.head_ring_control)->n_active = k.rows;
      }
      name(t.rings_list);
    }
    // The next step's first row is known. Not beside a head that drafts on several cards: reads from the drive beside
    // its crossings had a card read a chunk's flag before the chunk.
    if (rank() == 0 && !copy_->rows.empty() && !(model().head && cards() > 1))
      copy_->rows[k.request].stage->ahead(k.pos + k.rows, &k.next, 0);
  }
}

void Card::path_lists(const ListKey&, std::span<const StepRun> runs, std::vector<ListKey>& run) const {
  for (const StepRun& r : runs) {
    ListKey key{.list = model().lists.path_list, .n = 1};
    key.requests[0] = uint8_t(r.request);
    run.push_back(key);
  }
}

void Card::no_path(const ListKey&, std::span<const StepRun> runs) {
  for (const StepRun& r : runs) request(r.request).paths->none();
}

bool Card::settled(uint32_t r) const { return (request(r).control->gdn_pend & kPendingRows) == 0; }

void Card::placed(uint32_t r, uint32_t pos, uint32_t pending) {
  Request& q = request(r);
  Control& c = *q.control.host;
  c.pos = pos;
  c.n_active = 1;
  c.cur_token[0] = pending;
  c.rope_shift = q.media ? q.media->shift : 0;
  if (q.head_control) {
    (*q.head_control)->pos = pos ? pos - 1 : 0;
    (*q.head_control)->n_active = 1;
  }
  if (pos == 0) {
    c.gdn_pend = 0;
    if (rank() == 0 && !copy_->host_experts.empty()) copy_->host_experts[r]->reset();
    if (experts_) experts_->free(r);   // nobody uses it until its next call: its buffers may hold experts
    if (units_) units_->left(r);       // and the prompt's scratch, where no other prompt goes on
  }
}

void Card::media(uint32_t r, std::shared_ptr<const mqb::media_tower::Placed> rows) {
  Request& q = request(r);
  qwen_vision::set_media(q.media, *q.control.host, std::move(rows), desc_.hidden, desc_.mrope);
}

}  // namespace model::qwen4
