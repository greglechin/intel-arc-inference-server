#pragma once
// Where a Qwen3.8 slot's state lies on its cards and in the host image, as the copier's pieces
// (mqb/mnemosyne/mqb_copier.h), and its K/V tensors in the image's order (mqb/speculation/chat_pieces.h makes their pieces): a
// description, for card r of N. It appends no copy and waits for nothing.
//
// The host image is one card's layout whatever N is, so a chat moves between one card and several. On N cards each
// holds 1 / N of the delta-net heads and of the KV heads, and every row of the image is card 0's part, then card 1's:
// - the state: every delta-net layer's heads, then every conv ring row's q, k and v parts, then with the MTP head its
//   hidden row (the same bytes on every card: saved from card 0, restored to all); a drafter's ring follows it
//   (the drafter's ring_pieces)
// - the K/V rows of a run of positions: of K, then of V, every layer's rows, then the head's layer (whole on each
//   card), then at int8 the scales the same way. The head's rows are marked: its next call rewrites the last.
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "model/qwen38/desc.h"
#include "model/qwen38/qwen35.h"
#include "model/qwen38/buffer_sizes.h"
#include "mqb/mnemosyne/mqb_copier.h"
#include "mqb/speculation/chat_pieces.h"

namespace model::q38::pieces {

// One card's share of a slot.
struct Card {
  const model::ModelDesc* desc = nullptr;   // the card's own: its heads
  uint8_t* gdn = nullptr;         // the delta-net state: a save's live slot, a restore's slot 0
  uint8_t* ring = nullptr;        // the conv ring
  uint8_t* hh = nullptr;          // the MTP head's hidden row (null: no head)
};

inline size_t hid_bytes(const model::ModelDesc& d) { return size_t(d.hidden) * 2; }

// The state without a drafter's ring; `bytes` (out): its size in the image, where the ring starts. `cards` are the
// copy's cards from rank `first` on, of `of` (0: all of them).
inline std::vector<mqb::mnemosyne::CopyPiece> state_pieces(std::span<const Card> cards, bool load, size_t* bytes = nullptr,
                                           uint32_t first = 0, size_t of = 0) {
  const size_t N = of ? of : cards.size();
  const model::ModelDesc& d = *cards[0].desc;
  constexpr size_t kD = model::Qwen35::kGdnHeadDim, kRing = model::q38::PersistentDims::kConvRing;
  const size_t layer = size_t(d.gdn_v_heads) * kD * kD * 4;                                // a layer's heads on a card
  const size_t kq = size_t(d.gdn_k_heads) * kD * 2, v = size_t(d.gdn_v_heads) * kD * 2;   // bytes, bf16
  const size_t row = 2 * kq + v, rows = size_t(d.gdn_layers) * kRing;
  const size_t conv = N * d.gdn_layers * layer, tail = conv + N * rows * row;
  std::vector<mqb::mnemosyne::CopyPiece> out;
  for (uint32_t r = first; r < first + cards.size(); ++r) {
    const Card& c = cards[r - first];
    for (uint32_t l = 0; l < d.gdn_layers; ++l)
      out.push_back({.card = r, .dev = c.gdn + l * layer, .at = (N * l + r) * layer, .row_bytes = layer});
    for (const auto& [off, part] : {std::pair<size_t, size_t>{0, kq}, {kq, kq}, {2 * kq, v}})
      out.push_back({.card = r, .dev = c.ring + off, .at = conv + N * off + r * part, .row_bytes = part, .count = rows,
                     .dev_pitch = row, .host_pitch = N * row});
    if (c.hh && (load || r == 0)) out.push_back({.card = r, .dev = c.hh, .at = tail, .row_bytes = hid_bytes(d)});
  }
  if (bytes) *bytes = tail + (cards[0].hh ? hid_bytes(d) : 0);
  return out;
}

// A K and a V allocation and their layout.
struct KvMemory {
  uint8_t *k = nullptr, *v = nullptr;
  const model::q38::KvLayout* lay = nullptr;
};

// The K/V tensors of `main` and, with the MTP head, of its one layer `head`, which lies whole on every card.
inline std::vector<mqb::speculation::CardRows> kv_tensors(const KvMemory& main, const KvMemory& head) {
  std::vector<mqb::speculation::CardRows> out;
  const auto add = [&out](const KvMemory& m, uint8_t* base, bool scales, const mqb::speculation::CardRows& as) {
    if (!m.lay || (scales && m.lay->scale_row_bytes() == 0)) return;
    for (uint32_t l = 0; l < m.lay->layers; ++l) {
      mqb::speculation::CardRows t = as;
      t.offset = scales ? m.lay->scales_offset(l) : m.lay->rows_offset(l);
      t.base = base + t.offset;
      t.row_bytes = scales ? m.lay->scale_row_bytes() : m.lay->row_bytes();
      out.push_back(t);
    }
  };
  for (const bool values : {false, true})
    for (const bool scales : {false, true}) {
      add(main, values ? main.v : main.k, scales, {});
      add(head, values ? head.v : head.k, scales, {.holds = mqb::speculation::CardRows::Holds::Whole, .rewritten = true});
    }
  return out;
}

}  // namespace model::q38::pieces
