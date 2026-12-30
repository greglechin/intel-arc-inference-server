// A chat on one card: where a request stands, its pages in the copy's pool, and its bytes as the copier takes them.
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

#include "mqb/engine/card/card.h"
#include "mqb/mnemosyne/kv_form.h"

namespace mqb::engine::card {

namespace {
// Each row of a piece on the card.
template <class F>
void rows_of(const mnemosyne::CopyPiece& p, F&& f) {
  for (size_t i = 0; i < p.count; ++i) f(p.dev + i * p.dev_step(), p.row_bytes);
}

// Zeros over the pieces, what lies side by side in an allocation as one fill: a state of many short rows is a few.
void zero(const l0::Context& ctx, l0::CmdList& list, std::span<const mnemosyne::CopyPiece> pieces) {
  std::vector<std::pair<uint8_t*, size_t>> spans;
  for (const mnemosyne::CopyPiece& p : pieces) rows_of(p, [&](uint8_t* at, size_t bytes) { spans.push_back({at, bytes}); });
  std::ranges::sort(spans);
  for (size_t i = 0; i < spans.size();) {
    const auto [at, first] = spans[i];
    const size_t end = l0::bytes_behind(ctx, at);
    size_t bytes = first;
    for (++i; i < spans.size() && spans[i].first == at + bytes && bytes + spans[i].second <= end; ++i)
      bytes += spans[i].second;
    list.fill(at, 0, bytes);
  }
}
}  // namespace

void Card::bind(mnemosyne::MQBMnemosyne& pool, mnemosyne::MQBCopier& copier) {
  (void)copier;   // the conductor names the copies; the card gives pieces and lists
  pool_ = &pool;
}

void Card::on_pages(std::function<void()> work) {
  if (engine_waits_) put_off_.push_back(std::move(work));
  else work();
}

void Card::engine_free() {
  engine_waits_ = false;
  for (const std::function<void()>& work : std::exchange(put_off_, {})) work();
}

mnemosyne::MQBMnemosyne::Card Card::pool_card() {
  mnemosyne::MQBMnemosyne::Card c;
  c.zero = [this](std::span<const mnemosyne::KvPool::Zero> pages) {
    std::vector<mnemosyne::CopyPiece> pieces;
    for (const mnemosyne::KvPool::Zero& z : pages) share_.page_pieces(z.page, z.rows, pieces);
    on_pages([this, pieces = std::move(pieces)] { zero(ctx_, now_, pieces); });
  };
  c.copy = [this](uint32_t from, uint32_t to, uint32_t rows) {
    std::vector<mnemosyne::CopyPiece> a, b;
    share_.page_pieces(from, rows, a);
    share_.page_pieces(to, rows, b);
    if (a.size() != b.size()) throw std::logic_error("mqb card: two pages' rows lie in different pieces");
    on_pages([this, a = std::move(a), b = std::move(b)] {
      for (size_t i = 0; i < a.size(); ++i)
        for (size_t r = 0; r < a[i].count; ++r)
          now_.copy(b[i].dev + r * b[i].dev_step(), a[i].dev + r * a[i].dev_step(), a[i].row_bytes);
    });
  };
  c.table = [this](uint32_t seq, uint32_t index, std::span<const uint32_t> entries) {
    if (!pages_.host) return;
    if (size_t(index) + entries.size() > pages_.entries)
      throw std::logic_error("mqb card: a request's page table holds " + std::to_string(pages_.entries) + " entries");
    std::memcpy(pages_.host + size_t(seq) * pages_.entries + index, entries.data(), entries.size_bytes());
    pages_dirty_ = true;
  };
  return c;
}

void Card::tables_to_card() {
  if (!pages_dirty_ || !pages_.card) return;
  contract_assert(!engine_waits_);   // a call's begin has ended what was held
  now_.copy(pages_.card, pages_.host, size_t(requests()) * pages_.entries * sizeof(uint32_t));
  pages_dirty_ = false;
}

std::span<const uint32_t> Card::pages_from(uint32_t request, uint32_t pos) const {
  if (!pool_) return {};
  const std::vector<uint32_t>& pages = pool_->pages_of(request);
  return std::span<const uint32_t>(pages).subspan(std::min<size_t>(pos / mnemosyne::kKvPage, pages.size()));
}

void Card::set_pending(uint32_t request, uint32_t id) {
  Request& q = reqs_.at(request);
  q.pending = id;
  share_.placed(request, q.pos, id);
}

void Card::prompted(uint32_t request, uint32_t pos, uint32_t pending) {
  Request& q = reqs_.at(request);
  q.pos = pos;
  q.pending = pending;
  q.stepped = q.kept = false;
  share_.placed(request, pos, pending);
}

void Card::reset(uint32_t request) {
  contract_assert(!engine_waits_);   // the conductor has ended what was held
  const uint32_t one[1] = {request};
  forget(one);   // a step it had is dropped
  reqs_.at(request) = {};
  if (pool_) pool_->cut(request, 0);
  std::vector<mnemosyne::CopyPiece> pieces;
  share_.state_pieces(request, 0, /*load=*/true, /*snapshot=*/false, pieces);
  zero(ctx_, now_, pieces);
  share_.placed(request, 0, 0);
}

void Card::media(uint32_t request, std::shared_ptr<const media_tower::Placed> rows) {
  share_.media(request, rows);
  media_.at(request) = std::move(rows);
}

bool Card::take_pages(uint32_t request, uint32_t upto) {
  const uint32_t pos = reqs_.at(request).pos;
  return !pool_ || pool_->take(request, upto, pos - std::min(pos, share_.kv_behind()), pos);
}

void Card::need_pages(uint32_t request, uint32_t ahead, const char* what) {
  const uint32_t pos = reqs_.at(request).pos;
  if (pool_)
    pool_->need(request, std::min(pos + ahead, ask_.max_len), pos - std::min(pos, share_.kv_behind()), pos, what,
                "its rows' K/V");
}

void Card::keep_pages(uint32_t request, uint32_t upto) {
  (void)reqs_.at(request);
  if (pool_) pool_->cut(request, upto);
}

bool Card::share_page(uint32_t request, uint32_t index, uint32_t from) {
  (void)reqs_.at(request);
  return pool_ && pool_->share(request, index, from);
}

void Card::state_pieces(uint32_t request, uint32_t pos, bool load, bool snapshot, std::vector<mnemosyne::CopyPiece>& out) {
  (void)reqs_.at(request);
  share_.state_pieces(request, pos, load, snapshot, out);
}

void Card::kv_pieces(uint32_t request, uint32_t begin, uint32_t end, bool load, std::vector<mnemosyne::CopyPiece>& out) {
  if (begin >= end) return;
  share_.kv_pieces(begin, end, pages_from(request, begin), load, out);
}

void Card::saved(uint32_t request, uint32_t pos, std::span<uint8_t> image) {
  (void)reqs_.at(request);
  share_.saved(request, pos, image);
}

void Card::restoring(uint32_t request, uint32_t pos) {
  const uint32_t one[1] = {request};
  forget(one);   // a step it had is dropped
  reqs_[request].pos = pos;
}

void Card::restored(uint32_t request, uint32_t pos, std::span<const uint8_t> image) {
  share_.restored(request, pos, image);
  share_.placed(request, pos, reqs_.at(request).pending);
}

}  // namespace mqb::engine::card
