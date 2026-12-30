#include "model/inkling2/card.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

#include "model/inkling2/prompt.h"
#include "model/inkling2/state.h"
#include "mqb/mnemosyne/kv_form.h"
#include "model/inkling2/image_rows.h"

namespace model::inkling2 {
namespace {
using mqb::blocks::Control;

// Control's words of a list of up to kRows rows: the position, the rows, their ids and the ids behind them.
constexpr size_t kOwnWords = offsetof(Control, debug_flag);
static_assert(offsetof(Control, wide_out) == offsetof(Control, wide_cur) + sizeof(Control::wide_cur));
static_assert(sizeof(Control::wide_cur) == kStepRows * kWord);
}  // namespace

Card::Card(l0::Context& ctx, const D& desc, std::shared_ptr<const mqb::loader::Checkpoint> checkpoint, const CopyAsk& ask,
           const CardSeat& seat)
    : deterministic_(ask.deterministic),
      share_(ctx, desc, std::move(checkpoint), shape_of(ask, seat.cards), {seat.rank, seat.cards}),
      lists_(lists_of(ask, seat.cards)), decode_(share_, seat.landings), taps_(share_, decode_, lists_.rows),
      media_(ask.requests),
      best_host_(std::make_unique<l0::Mem>(ctx, l0::MemKind::Host, size_t(kStepRows) * kBest * 8)) {
  if (!share_.shape.trees) return;
  pages_.resize(ask.requests);
  std::vector<void*> rings, keys, scales;
  const View first = share_.view(0);
  for (const Inkling2Visit& v : desc.visits) {
    const Share::Cache c = share_.cache(v, first);
    std::vector<void*>& of = v.window ? rings : keys;
    of.insert(of.end(), {c.k, c.v});
    if (c.ks) scales.insert(scales.end(), {c.ks, c.vs});
  }
  const size_t row = share_.part.kv_n() * kBf16;
  mover_ = mqb::blocks::PathMover::make(ctx);
  mover_->ring(std::move(rings), row, kRing, uint32_t(share_.ring_stride() / row));
  mover_->pool(std::move(keys), share_.shape.kv8 ? row / kBf16 : row);
  if (!scales.empty()) mover_->pool(std::move(scales), share_.part.kv_heads() * kBf16);
  share_.step_taps.moved_by(*mover_);
  (void)mover_->tables();
}
Card::~Card() = default;

// Under deterministic a request's own steps read the full visits' keys in the row step's form, so that its rows are the
// same bits alone and beside other requests'.
bool Card::own_rows(const ListRow& r) const {
  return deterministic_ && lists_.keep_rows != UINT32_MAX && r.role == ListRole::Step && r.most == 0 && r.rows > 1;
}

std::vector<ListWords> Card::words(const ListKey& key) {
  const ListRow& r = row(key);
  Words &c = share_.card_words(), &h = share_.host_words();
  if (r.role == ListRole::Best) {
    const Decode::Best b = decode_.best_words(r.rows);
    return {{b.ids, best_host_->ptr(), b.bytes}};
  }
  if (r.role == ListRole::Keep) {
    if (r.most == 0) return {};
    std::vector<ListWords> w{{&c.keep, &h.keep, sizeof(KeepWords)}};
    if (key.list == lists_.keep_tree) {
      w.push_back({c.keep_tree, h.keep_tree, sizeof(Words::keep_tree)});
      const mqb::blocks::RowMover::Tables t = mover_->tables();
      w.push_back({t.card, t.host, t.bytes});
    }
    return w;
  }
  if (r.most == 0) {
    const uint32_t q = key.requests[0];
    std::vector<ListWords> w{{&c.own[q], &h.own[q], kOwnWords}};
    if (own_rows(r)) w.push_back({c.own_rows[q], h.own_rows[q], r.rows * sizeof(mqb::blocks::BatchRow)});
    return w;
  }
  std::vector<ListWords> w{{c.rows, h.rows, r.rows * sizeof(mqb::blocks::BatchRow)}};
  if (r.role == ListRole::Tree) w.push_back({c.tree, h.tree, r.rows * sizeof(mqb::draft_tree::TreeRow)});
  if (r.rows <= kRows) {
    w.push_back({&c.step, &h.step, kOwnWords});
  } else {
    w.push_back({&c.step, &h.step, offsetof(Control, cur_token)});
    w.push_back({c.step.wide_cur, h.step.wide_cur, sizeof(Control::wide_cur) + sizeof(Control::wide_out)});
  }
  return w;
}

uint32_t Card::record(const ListKey& key, uint32_t reach, l0::CmdList& into) {
  (void)reach;
  const ListRow& r = row(key);
  const Into to{into};
  const Lists::Recipe& how = lists_.recipes[key.list];
  const View view = share_.view(r.most == 0 ? key.requests[0] : 0);
  if (r.role == ListRole::Best) {
    decode_.best(to, r.rows);
  } else if (r.role == ListRole::Keep) {
    if (r.most == 0) decode_.keep(to, view, r.rows, r.kept);
    else decode_.keep_rows(to, how.tree);
    if (how.tree) mover_->record(into);
  } else {
    View v = view;
    if (r.most != 0) v.ctl = &share_.card_words().step;
    decode_.step(to, {.rows = r.rows, .runs = how.runs, .tree = how.tree, .candidates = !r.logits, .deep = how.deep,
                      .own_rows = own_rows(r) ? share_.card_words().own_rows[key.requests[0]] : nullptr}, v);
    if (r.kept) decode_.keep(to, view, r.rows, r.kept);   // one row has one way to be kept
  }
  return UINT32_MAX;
}

PageTable Card::page_table() {
  return {share_.state.page_table->ptr(), share_.pages_host->as<uint32_t>(), share_.pages_a_request()};
}

void Card::write_rows(mqb::blocks::BatchRow* to, const StepRun& run) const {
  for (uint32_t j = 0; j < run.ids.size(); ++j) {
    to[j] = {};
    to[j].pos = run.pos + j;
    to[j].kv_base = run.request * share_.pages_a_request() * mqb::mnemosyne::kKvPage;
    to[j].slot = run.request;
  }
}

uint32_t Card::set_step(const ListKey& key, std::span<const StepRun> runs) {
  const ListRow& r = row(key);
  Words& h = share_.host_words();
  size_t rows = 0;
  for (const StepRun& run : runs) rows += run.ids.size();
  if (rows != r.rows)   // (the table has a list for every number of rows)
    throw std::logic_error("Inkling 2 Mini: a step of " + std::to_string(rows) + " rows in the list of " +
                           std::to_string(r.rows));
  if (r.most == 0) {
    const StepRun& run = runs[0];
    Control& ctl = h.own[run.request];
    ctl.pos = run.pos;
    ctl.n_active = r.rows;
    std::ranges::copy(run.ids, ctl.cur_token);
    if (own_rows(r)) write_rows(h.own_rows[run.request], run);
    return 0;
  }
  uint32_t* const ids = r.rows > kRows ? h.step.wide_cur : h.step.cur_token;
  for (const StepRun& run : runs) {
    write_rows(h.rows + run.row0, run);
    if (r.role == ListRole::Tree) {   // a row stands at its depth; the kernels store it at its place in the run
      mqb::draft_tree::TreeRow* const tree = h.tree + run.row0;
      mqb::draft_tree::tree_rows(run.parent, uint32_t(run.ids.size()), tree);
      for (uint32_t j = 0; j < run.ids.size(); ++j) h.rows[run.row0 + j].pos = run.pos + tree[j].depth;
      pages_[run.request].assign(run.pages.begin() + run.pos / mqb::mnemosyne::kKvPage,
                                 run.pages.begin() + mqb::mnemosyne::kv_pages(run.pos + uint32_t(run.ids.size())));
    }
    std::ranges::copy(run.ids, ids + run.row0);
  }
  h.step.pos = 0;
  h.step.n_active = r.rows;
  ++rows_step_;
  return 0;
}

StepRows Card::step_rows(const ListKey& key, uint32_t run) {
  (void)run;
  const ListRow& r = row(key);
  Words& h = share_.host_words();
  if (r.role == ListRole::Best) {
    auto* ids = best_host_->as<uint32_t>();
    // every card ranks the whole head: card 0's candidates stand, a second share of the same ids would halve them
    return {.rows = r.rows, .width = kBest, .ids = ids, .values = ids + size_t(r.rows) * kBest,
            .takes = share_.part.rank != 0, .real = D::vocab_used};
  }
  // the head is whole on every card: each gives the same ids
  StepRows out{.rows = r.rows};
  out.ids = r.most == 0 ? h.own[key.requests[0]].out_token : r.rows > kRows ? h.step.wide_out : h.step.out_token;
  if (r.logits) {
    out.logits = share_.scratch.logits->ptr();
    out.logits_row = D::head_rows * kF32;
  }
  return out;
}

void Card::shape_logits(std::span<float> row) const {
  for (float& x : row) x = D::logit_cap * std::tanh(x / D::logit_cap);
}

void Card::keep(std::span<const Kept> kept, std::vector<ListKey>& run) {
  for (const Kept& k : kept) {
    const ListRow& r = row(k.list);
    if (r.most == 0) {
      if (r.kept || k.rows == 0) continue;   // kept inside its list, or its state is replaced next
      ListKey key{.list = lists_.keep_of(k.had, k.rows), .n = 1};
      key.requests[0] = uint8_t(k.request);
      run.push_back(key);
      continue;
    }
    // The Keep list reads an image of its own: it rides in front of the next step, whose rows are in the step's words
    // by then.
    KeepWords& w = share_.host_words().keep;
    if (keep_step_ != rows_step_) {
      keep_step_ = rows_step_;
      w.n_active = share_.host_words().step.n_active;
      std::ranges::copy(share_.host_words().rows, w.rows);
      std::ranges::copy(share_.host_words().tree, share_.host_words().keep_tree);
    }
    w.rows[k.row0].pad[0] = k.rows;   // the kernel's BROW_ACC
    const bool tree = r.role == ListRole::Tree;
    if (tree && k.rows != 0) {   // the last kept row's place names the path in the trees' table; its K and V go to a chain's places
      w.rows[k.row0].src = k.path.empty() ? k.rows - 1 : k.path.back();
      mover_->keep(rows_step_, {.request = k.request, .pos = k.pos, .row0 = k.row0, .pages = pages_[k.request]}, k.path);
    } else if (tree) {
      mover_->keep(rows_step_, {.request = k.request}, {});
    }
    if (tree) (void)mover_->stage();   // the list runs for the histories whether a row moves or not
    const ListKey key{.list = tree ? lists_.keep_tree : lists_.keep_rows};
    if (!std::ranges::contains(run, key)) run.push_back(key);
  }
}

void Card::path_lists(const ListKey&, std::span<const StepRun>, std::vector<ListKey>& run) const {
  run.push_back({.list = lists_.keep_tree});
}

void Card::no_path(const ListKey&, std::span<const StepRun>) {
  share_.host_words().keep.n_active = 0;   // a list of no rows commits none; keep() names the step's
  mover_->none();
}

void Card::state_pieces(uint32_t request, uint32_t pos, bool load, bool snapshot,
                        std::vector<mqb::mnemosyne::CopyPiece>& out) {
  const std::byte* image = snapshot && units_ ? units_->snapshot_of(request, pos) : nullptr;
  if (snapshot && !image) throw std::logic_error("Inkling 2 Mini: the last prompt call kept no state of this request at " +
                                            std::to_string(pos));
  inkling2::state_pieces(share_, request, pos, load, image, out);
}
void Card::kv_pieces(uint32_t begin, uint32_t end, std::span<const uint32_t> pages, bool load,
                     std::vector<mqb::mnemosyne::CopyPiece>& out) {
  inkling2::kv_pieces(share_, begin, end, pages, load, out);
}
void Card::page_pieces(uint32_t page, uint32_t rows, std::vector<mqb::mnemosyne::CopyPiece>& out) {
  inkling2::page_pieces(share_, page, rows, out);
}
size_t Card::state_bytes() const { return inkling2::state_bytes(share_); }
size_t Card::kv_row_bytes() const { return inkling2::kv_row_bytes(share_); }
uint64_t Card::kv_key() const { return share_.shape.kv8 ? 8 : 16; }   // the bits of a cached value

void Card::placed(uint32_t request, uint32_t pos, uint32_t pending) {
  Control& ctl = share_.host_words().own[request];
  ctl.pos = pos;
  ctl.n_active = 0;
  ctl.cur_token[0] = pending;
}

void Card::media(uint32_t request, std::shared_ptr<const mqb::media_tower::Placed> rows) {
  if (rows) check_media(*rows, D::hidden);
  media_.at(request) = std::move(rows);
}

mqb::prefill::PromptUnits& Card::prompt_units(const PromptLists& prompt) {
  if (!units_) units_ = std::make_unique<Units>(share_, *prompt.compute, media_);
  return *units_;
}

}  // namespace model::inkling2
