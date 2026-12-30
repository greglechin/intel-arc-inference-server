// The crossings of the Qwen4 engine's prompt pass between the cards sharing a copy, as
// UbersMeerFiber::Exchange records them (mqb/fiber/ubers_meer_fiber.h): which buffers cross at which
// unit, and how many bytes. The launches between them are the walk's (model/qwen4/prompt.cc).
//
// A chunk's units are its crossing points: layer u / 2's mixer, or its MoE block. Every unit ends in a row-parallel
// product whose partial sums cross (kSums). A QSA mixer whose indexer rows the cards split sends each card's
// selection rows (kSelection). A chunk whose gated residuals the cards split sends, before each block, each card's
// rows of x with the operands made of them (kOwnRows) and, before a MoE block, of the route rows (kRouteRows); at
// the n-gram layer the residual rows before a card's first to that card (kHalo) and the convolution's ring, which
// holds a prompt's last rows, from the card that computed them (kConvRing); at an int3 layer's MoE block the rotation's
// words across the cut (kRotation). Behind the last unit, of a chunk whose gated residuals the cards split: a prompt's
// last row as its head reads it, from the card that folds it (kLastRows), every card's residual rows to the card that
// holds the MTP head (kHeadRows), and the rows a drafter taps to the card that takes them (kTaps).
#pragma once
#include <cstdint>
#include <span>

#include "mqb/fiber/ubers_meer_fiber.h"

namespace model::qwen4::cross {

// A chunk's buffers on a card.
enum Buffer : uint32_t {
  kFold0,         // the fold slot of the even units: every card's slice of the partial sums at its own place
  kFold1,         // ... of the odd units
  kXRows,         // the chunk's x rows, and behind them the operands made of them (pf_x_rows)
  kResidual,      // the chunk's residual rows
  kLayerRoutes,   // the layers' route rows
  kRouteLanding,  // the chunk's landing of the other cards' route rows
  kConvLanding,   // the n-gram block's convolution rings of the chunk's prompts, the sender's own copy or landed
  kSelectionRows, // the chunk's selection rows
  kPacked,        // ... as their blocks alone
  kRotStaging,    // an int3 MoE block's rows kept between its two parts, the words it sends among them
  kRotBox,        // the chunk's rotation words from across the cut
  kKept,          // the prompts' last rows as their heads read them, a place a prompt
  kTapRows,       // the call's tapped rows
  kBuffers,
};
enum Group : uint32_t {
  kSums, kSelection, kOwnRows, kHalo, kRotation, kRouteRows, kConvRing, kLastRows, kHeadRows, kTaps, kGroups
};

// Bytes of one buffer as they cross: `count` rows of `bytes` (one, unless pitched), `src_at` bytes into the sender's
// buffer and `dst_at` into the receiver's.
struct Block {
  uint32_t src = 0, dst = 0;
  size_t src_at = 0, dst_at = 0;
  size_t bytes = 0;
  size_t src_pitch = 0, dst_pitch = 0;
  uint32_t count = 1;
};

using S = mqb::fiber::UbersMeerFiber;
// Unit `u`'s crossing of `group` among `cards` cards, with the blocks the recording card sends. Who sends to whom
// follows from the group: every group here goes from each card to every other (the ones whose rows have owners name them:
// owned()). A card keeps the partial sums, the
// selection rows and its x rows it sent until a later crossing of the receiver vouches for the copy; the residual
// rows, the route rows, the ring and the rotation's words it writes again right behind.
inline S::Crossing crossing(Group group, uint32_t u, uint32_t cards, std::span<const Block> blocks) {
  const S::Rows rows{0, blocks.empty() ? 1 : blocks.front().count};
  std::vector<S::Copy> who;
  for (uint32_t from = 0; from < cards; ++from)
    for (uint32_t to = 0; to < cards; ++to) {
      if (from == to) continue;
      who.push_back({from, to, rows, S::Kind::Finished});
    }
  const bool kept = group == kSums || group == kSelection || group == kOwnRows;
  S::Crossing c{u, group, std::move(who), {}, S::Dst::Free, kept ? S::Src::Kept : S::Src::Rewritten};
  for (const Block& b : blocks)
    c.pieces.push_back({b.src, b.dst, b.src_at, b.dst_at, b.bytes, b.src_pitch, b.dst_pitch, 1});
  return c;
}

// Rows of one buffer that some cards computed and others read: `rows` says who sends which rows to whom, row 0 at
// `at` bytes in the sender's and the receiver's buffer alike, `row` bytes each. `kept`: the sender writes over them only
// once the chunk has ended.
inline S::Crossing owned(Group group, uint32_t u, Buffer buffer, size_t at, size_t row, std::vector<S::Copy> rows,
                         bool kept) {
  S::Crossing c{u, group, std::move(rows), {}, S::Dst::Free, kept ? S::Src::Kept : S::Src::Rewritten};
  c.pieces.push_back({buffer, buffer, at, at, row, 0, 0, 1});
  return c;
}

}  // namespace model::qwen4::cross
