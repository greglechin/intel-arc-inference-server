#include "model/inkling2/state.h"

#include <algorithm>
#include <array>
#include <iterator>

#include "mqb/speculation/chat_pieces.h"

namespace model::inkling2 {
namespace {
using mqb::speculation::CardRows;
using mqb::mnemosyne::CopyPiece;
using L = StateLayout;

mqb::engine::Seat seat(const Share& s) { return {s.part.rank, s.part.cards}; }

// One visit's rows in one tensor of the state: the card's `count` rows from `offset` on in `mem`, the tensor's rows from
// `first` on in the image. `whole`: the same rows on every card.
struct Rows {
  L::Tensor tensor;
  const Buffer* mem;
  size_t offset, row_bytes, count, first;
  bool whole = false;
};
std::vector<Rows> histories(const Share& s, uint32_t request, uint32_t visit) {
  const View view = s.view(request);
  const size_t first = size_t(visit) * kHistory, heads = s.part.kv_n() * kF32, hidden = D::hidden * kF32;
  return {{L::ConvK, &s.state.conv_k, view.conv_kv + first * heads, heads, kHistory, first},
          {L::ConvV, &s.state.conv_v, view.conv_kv + first * heads, heads, kHistory, first},
          {L::ConvAttn, &s.state.conv_attn, view.conv_h + first * hidden, hidden, kHistory, first, true},
          {L::ConvMlp, &s.state.conv_mlp, view.conv_h + first * hidden, hidden, kHistory, first, true}};
}
// A request's ring of a window visit.
std::array<CardRows, 2> rings(const Share& s, uint32_t request, const Inkling2Visit& v) {
  const size_t row = s.part.kv_n() * kBf16, offset = s.view(request).ring + size_t(v.kv_slot) * kRing * row;
  return {{{s.state.ring_k->as<uint8_t>() + offset, row, offset}, {s.state.ring_v->as<uint8_t>() + offset, row, offset}}};
}

// The pool's rows of every full visit's keys, then values, then their scales.
std::vector<CardRows> kv_tensors(const Share& s) {
  const size_t row = s.part.kv_n() * (s.shape.kv8 ? 1 : kBf16), scale = s.part.kv_heads() * kBf16;
  std::vector<CardRows> out;
  const auto add = [&](const Buffer& mem, size_t row_bytes) {
    for (uint32_t slot = 0; slot < s.desc.full_visits; ++slot) {
      const size_t offset = slot * s.kv_rows() * row_bytes;
      out.push_back({mem->as<uint8_t>() + offset, row_bytes, offset});
    }
  };
  add(s.kv.full_k, row), add(s.kv.full_v, row);
  if (s.shape.kv8) add(s.kv.full_k_scale, scale), add(s.kv.full_v_scale, scale);
  return out;
}
}  // namespace

void state_pieces(const Share& s, uint32_t request, uint32_t pos, bool load, const std::byte* image,
                  std::vector<CopyPiece>& out) {
  const L host(s.desc, s.part, s.part.cards), own(s.desc, s.part, 1);
  auto* const kept = reinterpret_cast<uint8_t*>(const_cast<std::byte*>(image));
  const uint32_t have = std::min(pos, kWindowRows);
  std::array<std::vector<CardRows>, 2> ring;
  for (const Inkling2Visit& v : s.desc.visits)
    if (v.window) {
      const auto r = rings(s, request, v);
      for (size_t t = 0; t < 2; ++t) {
        if (!image) {
          ring[t].push_back(r[t]);
          continue;
        }
        const size_t first = size_t(v.kv_slot) * kWindowRows;   // the image's rows, the ones before position 0 first
        out.push_back(mqb::speculation::share_piece(seat(s), {kept + own.begin[t], r[t].row_bytes, own.begin[t]},
                                           first + kWindowRows - have, have, host.begin[t], first + kWindowRows - have));
      }
    }
  if (!image) {
    std::ranges::move(ring[1], std::back_inserter(ring[0]));
    mqb::speculation::ring_pieces(seat(s), ring[0], 0, kRing, kWindowRows, pos, load, out);
  }
  for (uint32_t visit = 0; visit < D::visit_count; ++visit)
    for (const Rows& r : histories(s, request, visit)) {
      if (r.whole && !load && s.part.rank != 0) continue;   // card 0's stand for every card's
      const size_t offset = image ? own.begin[r.tensor] + r.first * r.row_bytes : r.offset;
      const CardRows rows{(image ? kept : (*r.mem)->as<uint8_t>()) + offset, r.row_bytes, offset};
      if (r.whole)
        out.push_back({.card = s.part.rank, .dev = rows.base, .at = host.begin[r.tensor] + r.first * r.row_bytes,
                       .row_bytes = r.count * r.row_bytes});
      else
        out.push_back(mqb::speculation::share_piece(seat(s), rows, 0, r.count, host.begin[r.tensor], r.first));
    }
}

size_t state_bytes(const Share& s) { return L(s.desc, s.part, s.part.cards).bytes(); }

void snapshot_visit(const Share& s, l0::CmdList& list, uint32_t request, uint32_t pos, uint32_t visit,
                    std::byte* image) {
  const L own(s.desc, s.part, 1);
  const Inkling2Visit& v = s.desc.visits[visit];
  if (v.window) {   // positions [pos - 1023, pos), each at ring slot q mod kRing: cut where the ring wraps
    const auto r = rings(s, request, v);
    const uint32_t have = std::min(pos, kWindowRows), from = (pos - have) % kRing, first = std::min(have, kRing - from);
    for (size_t t = 0; t < 2; ++t) {
      std::byte* to = image + own.begin[t] + ((size_t(v.kv_slot) + 1) * kWindowRows - have) * r[t].row_bytes;
      list.copy(to, r[t].base + from * r[t].row_bytes, first * r[t].row_bytes);
      if (first < have) list.copy(to + first * r[t].row_bytes, r[t].base, (have - first) * r[t].row_bytes);
    }
  }
  for (const Rows& r : histories(s, request, visit))
    list.copy(image + own.begin[r.tensor] + r.first * r.row_bytes, at(*r.mem, r.offset), r.count * r.row_bytes);
}

void kv_pieces(const Share& s, uint32_t begin, uint32_t end, std::span<const uint32_t> pages,
               bool load, std::vector<CopyPiece>& out) {
  mqb::speculation::kv_pieces(seat(s), kv_tensors(s), begin, end, pages, load, out);
}

void page_pieces(const Share& s, uint32_t page, uint32_t rows, std::vector<CopyPiece>& out) {
  mqb::speculation::page_pieces(seat(s), kv_tensors(s), page, rows, out);
}

size_t kv_row_bytes(const Share& s) {
  size_t n = 0;
  for (const CardRows& t : kv_tensors(s)) n += t.row_bytes * s.part.cards;
  return n;
}

}  // namespace model::inkling2
