// A chat's bytes on a card: its state (model/qwen4/pieces.h says how a run of the image lies on N cards; a share names
// its own card's part of it), and its rows on the pool's pages (mqb/speculation/chat_pieces.h).
#include <algorithm>
#include <cstring>

#include "kernels/experts/kernels.h"
#include "model/qwen4/card.h"
#include "model/qwen4/pieces.h"
#include "model/qwen4/units.h"

namespace model::qwen4 {
using mqb::mnemosyne::CopyPiece;

namespace {
// Of the copy's pieces, this card's: what is zero in the image and on no card is named by card 0.
void own_pieces(std::vector<CopyPiece>&& all, uint32_t rank, std::vector<CopyPiece>& out) {
  for (CopyPiece& p : all)
    if (p.card == rank) out.push_back(p);
}
}  // namespace

SnapBase Card::tensors(uint32_t r) const {
  const Request& q = request(r);
  // asked for every card; the other cards' pieces are not kept, so this card's tensor stands for theirs
  return [this, &q](uint32_t, SnapTensor t) -> uint8_t* {
    const l0::Mem* m = snap_mem(q.buffers, q.head.get(), t);
    return m ? m->as<uint8_t>() : nullptr;
  };
}

void Card::state_pieces(uint32_t r, uint32_t pos, bool load, bool snapshot, std::vector<CopyPiece>& out) {
  const Q4Placement whole = Q4Placement::one(one());
  const std::vector<SnapRun> runs = state_runs(one(), whole, pos, model().head);
  // (no image: the prompt pass stopped at the point, and the request stands there)
  const uint8_t* const image = snapshot ? units_->image_of(r, pos) : nullptr;
  if (image) return own_pieces(image_pieces(runs, cards(), image, 0), rank(), out);
  if (load) {
    claim(r);
    request(r).control->gdn_pend = 0;   // rows kept before go with the state they belong to
  }
  own_pieces(run_pieces(one(), runs, cards(), load, tensors(r)), rank(), out);
}

// The pool's tensors in the image's order: every sparse layer's K and V, their scales, its index keys, then the MTP head's
// the same way. A card's K and V are its heads' rows; an index key stands for idx_compress positions and is the same on
// every card; the head's lie whole on the card that has it, and its next call rewrites the last.
std::vector<mqb::speculation::CardRows> Card::kv_tensors() const {
  using Holds = mqb::speculation::CardRows::Holds;
  std::vector<mqb::speculation::CardRows> out;
  const auto add = [&](void* at, size_t row, Holds holds, uint32_t positions = 1) {
    out.push_back({.base = static_cast<uint8_t*>(at), .row_bytes = row, .holds = holds, .positions = positions,
                   .rewritten = holds == Holds::Alone});
  };
  const uint32_t block = desc_.idx_compress;
  const auto each = [&](auto&& layer) {
    for (uint32_t l = 0; l < desc_.layers; ++l)
      if (desc_.is_qsa(l)) layer(l);
  };
  const size_t row = qwen4::kv_row_bytes(desc_), scale = kv_scale_row_bytes(desc_);
  each([&](uint32_t l) {
    add(pool_->k_layer(l), row, Holds::PageShare);
    add(pool_->v_layer(l), row, Holds::PageShare);
  });
  if (scale)
    each([&](uint32_t l) {
      add(pool_->k_scale_layer(l), scale, Holds::PageShare);
      add(pool_->v_scale_layer(l), scale, Holds::PageShare);
    });
  each([&](uint32_t l) { add(pool_->idx_keys_layer(l), idx_key_slot_bytes(desc_), Holds::Whole, block); });
  if (!has_head()) return out;
  add(pool_->mtp_k(), qwen4::kv_row_bytes(one()), Holds::Alone);
  add(pool_->mtp_v(), qwen4::kv_row_bytes(one()), Holds::Alone);
  if (scale) {
    add(pool_->mtp_k_scale(), kv_scale_row_bytes(one()), Holds::Alone);
    add(pool_->mtp_v_scale(), kv_scale_row_bytes(one()), Holds::Alone);
  }
  add(pool_->mtp_idx_keys.ptr(), idx_key_slot_bytes(one()), Holds::Alone, block);
  return out;
}

void Card::kv_pieces(uint32_t begin, uint32_t end, std::span<const uint32_t> pages, bool load,
                     std::vector<CopyPiece>& out) {
  mqb::speculation::kv_pieces({rank(), cards()}, kv_tensors(), begin, end, pages, load, out);
}

void Card::page_pieces(uint32_t page, uint32_t rows, std::vector<CopyPiece>& out) {
  if (rows != 0) mqb::speculation::page_pieces({rank(), cards()}, kv_tensors(), page, rows, out);
}

void Card::saved(uint32_t, uint32_t pos, std::span<uint8_t> image) {
  if (rank() != 0 || !desc_.has_ple()) return;
  // before a prompt's first position the n-gram ids are the end-of-sequence id, which the gather reads there
  size_t at = 0;
  for (const SnapRun& r : state_runs(one(), Q4Placement::one(one()), pos, model().head)) {
    if (r.zero && r.tensor == SnapTensor::PleIds)
      for (size_t i = 0; i < r.bytes; i += 4) std::memcpy(image.data() + at + i, &desc_.ple_eos, 4);
    at += r.bytes;
  }
}

void Card::restored(uint32_t r, uint32_t pos, std::span<const uint8_t> image) {
  if (rank() != 0 || copy_->rows.empty()) return;
  // the host's copy of the id history, from the image the cards' rings were filled from
  std::vector<CopyPiece> pieces;
  own_pieces(run_pieces(one(), state_runs(one(), Q4Placement::one(one()), pos, model().head), cards(), true, tensors(r)),
             0, pieces);
  ring_after(copy_->rows[r].stage.get(), pieces, image.data(),
                 static_cast<const uint8_t*>(request(r).buffers.ple_ids_ring()), kPleRing)();
}

size_t Card::state_bytes() const { return state_snapshot_bytes(one(), model().head); }
size_t Card::kv_row_bytes() const {
  const uint32_t block = one().idx_compress;   // keys are kept a block of positions
  return kv_snapshot_bytes(one(), 0, block, model().head) / block;
}
uint64_t Card::kv_key() const {
  // the rows' form, the head's rows among them, and the cards: a run's bytes lie card after card
  return uint64_t(1) | uint64_t(one().kv8) << 1 | uint64_t(model().head) << 2 | uint64_t(cards()) << 8;
}

FamilyCard::Memory Card::memory() const {
  namespace gs = mqb::blocks::gpu_state;
  Memory m;
  const Q4DevicePart& p = copy_->loaded.parts[rank()];
  m.weights = p.bytes + p.rope_bytes;
  for (const std::unique_ptr<l0::Mem>* x : {&p.mixer_slab, &p.hc_slab, &p.hc_up_i8})
    if (*x) m.weights += (*x)->size();
  m.host = copy_->loaded.mirror_bytes / cards();
  const auto add = [&](const auto& b) {
    m.kv += b.bytes(gs::Group::Kv);
    m.state += b.bytes(gs::Group::State) + b.bytes(gs::Group::Scratch);
  };
  for (const std::unique_ptr<Request>& q : requests_) {
    add(q->buffers);
    if (q->head) add(*q->head);
  }
  for (const std::unique_ptr<Stage>& s : stages_) add(s->buffers);
  m.kv += pool_->bytes(gs::Group::Kv);
  m.state += pool_->bytes(gs::Group::State) + step_taps_.bytes();
  if (units_) m.scratch = units_->bytes() + (experts_ ? experts_->bytes() : 0);
  if (units_ && units_->int8_mixers()) m.int8.push_back(kInt8Mixers);
  if (p.hc_up_i8) m.int8.push_back(kInt8Residuals);
  if (kernels::experts::pf_moe_i8(one())) m.int8.push_back(kInt8Experts);
  if (rank() == 0) m.later = copy_->images.size() * kImages * state_bytes();   // one memory for the cards
  return m;
}

}  // namespace model::qwen4
