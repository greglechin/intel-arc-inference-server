#pragma once
// What crosses between the cards that share a copy while Inkling 2 Mini reads a prompt: which of a lane's buffers, at
// which point of a chunk, how many bytes a row. The copies, their events and waits are UbersMeerFiber::Exchange's.
//
// A chunk stops where rows cross: at a sum (a row-parallel product's parts, which each card adds for the rows it
// reads) and, on a chunk whose rows the cards split, at a gather of the work between the products (each card's own
// rows of the streams the next products read; what only the k and v products read crosses behind the rest and is
// waited for there).
#include <cstdint>
#include <span>

#include "model/inkling2/inkling2.h"
#include "mqb/fiber/ubers_meer_fiber.h"
#include "mqb/fiber/ubers_meer_sums.h"

namespace model::inkling2::cross {

using Fiber = mqb::fiber::UbersMeerFiber;

// A lane's buffers on a card.
enum Buffer : uint32_t {
  kPacked,    // the card's part of a sum as it crosses: bf16 rows, or int8 rows and their scales
  kLanding,   // two landings for the other card's parts, by the crossing's parity
  kInputs,
  kDraftTaps,
  kRoutes,
  kMessages,
  kInt8Scales,
  kProjections,
  kFullTaps,
  kBuffers,
};
enum Group : uint32_t { kSum, kGather, kGatherLate, kGroups };
// A split chunk's sums and gathers, at most: four a visit and the head's rows.
inline constexpr uint32_t kPoints = 4 * Inkling2Desc::visit_count + 1;

// The rows of one buffer in a gather: where the chunk's row 0 lies in it, and a row's bytes.
struct Range {
  uint32_t buffer = 0;
  size_t at = 0;
  size_t row_bytes = 0;
};

// On a chunk whose rows the cards split a card writes the rows it sent again only after the other card, having read
// them, sent its next rows; a whole chunk's next part writes its part again.
inline Fiber::Src kept(const Fiber& rows) { return rows.split() ? Fiber::Src::Kept : Fiber::Src::Rewritten; }

// One sending card's rows of a crossing in a landing: room for either form.
inline size_t landing_room(const mqb::fiber::UbersMeerSums& sums) {
  return size_t(sums.shape().rows) * sums.shape().width * 2;
}
// Where crossing `c`'s rows land: two landings, by the crossing's parity, each with the other cards' rows one behind
// the other in rank order. A landing's rows of an earlier crossing are added by their receiver before the sender,
// which waits for the receiver's rows in between, sends these.
inline size_t landing_at(uint32_t c, const mqb::fiber::UbersMeerSums& sums) {
  return (c % 2) * (sums.shape().cards - 1) * landing_room(sums);
}
// Crossing `c`'s parts of a sum: the rows each other card adds. `prompts`: each request's rows of the chunk.
inline Fiber::Crossing sum(uint32_t c, const Fiber& rows, std::span<const Fiber::Rows> prompts,
                           const mqb::fiber::UbersMeerSums& sums) {
  return Fiber::sum_crossing(c, kSum, rows.plan(Fiber::Kind::Sum, prompts), sums.shape().form, sums.shape().width,
                             {kPacked, kPacked, kLanding, sums.scales_at()}, landing_at(c, sums), landing_room(sums),
                             kept(rows));
}
// Crossing `c`'s gather of `ranges`: each card's own rows into the other cards' same place. No card writes another
// card's rows of these buffers on a split chunk.
inline Fiber::Crossing gather(uint32_t c, Group group, const Fiber& rows, std::span<const Range> ranges) {
  Fiber::Crossing x{c, group, rows.plan(Fiber::Kind::Finished), {}, Fiber::Dst::Free, kept(rows)};
  for (const Range& r : ranges) x.pieces.push_back({r.buffer, r.buffer, r.at, r.at, r.row_bytes, 0, 0, 1});
  return x;
}

}  // namespace model::inkling2::cross
