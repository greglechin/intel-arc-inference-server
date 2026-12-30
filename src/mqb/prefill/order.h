#pragma once
// The order in which the chunks in flight of a prompt walk are recorded, unit by unit: one rule for every model, number
// of lanes and number of cards.
//
// A card's compute list runs what it is given in order. Where a chunk's unit ends in rows that cross to the other cards,
// the chunk's next unit waits for theirs, and the card has work in the meantime only if another chunk's units stand
// between the two and take at least as long as the copy. A model states what is true of its units (Unit); the order
// follows from that.
#include <compare>
#include <cstdint>
#include <span>
#include <vector>

namespace mqb::prefill {

// What a model states of one unit of a chunk. A unit ends where rows cross, where the chunk ends, or where it may be cut:
// behind launches whose results the chunk's next unit finds again.
struct Unit {
  // Its launches on the card that has the most to do: multiply-adds of its products, and bytes the other kernels read
  // and write. They weigh a unit against a crossing, so the large launches are enough.
  uint64_t macs = 0, bytes = 0;
  // The bytes a card sends to the others at its end, of the card that sends the most. 0: nothing crosses.
  uint64_t sends = 0;
  // The bytes its launches exchange with the other cards by themselves: the card computes nothing while they cross.
  uint64_t holds = 0;
  // The state the chunks of a walk hand on (K/V, recurrent state, rings), in a count of the model's own that grows with
  // the layers: the unit reads what the chunk before has left up to `reads`, and leaves the chunk's own up to `leaves`.
  uint32_t reads = 0, leaves = 0;
  // The unit reads experts that are copied to the card ahead of it (mqb/experts/ahead.h): the how manieth such layer of
  // the chunk, from 1. 0: none.
  uint32_t ahead = 0;
  // Scratch that every chunk in flight shares, a bit a buffer of the model's: what the unit writes, and what it leaves
  // there for the chunk's next unit, which keeps none itself. No unit of another chunk that writes one of `keeps` is
  // recorded between the two.
  uint32_t writes = 0, keeps = 0;
  auto operator<=>(const Unit&) const = default;
};

// `n` units alike, each of which reads what the same unit of the chunk before left.
std::vector<Unit> units_alike(uint32_t n, const Unit& one);
// The estimates the order is chosen by, in microseconds: a unit on the card, and the copy at its end.
double work_us(const Unit& unit);
double copy_us(const Unit& unit);

// How far a chunk's units are cut, where a model names a place: only where rows have to cross; also where its launches
// would exchange rows with the other cards by themselves (Unit::holds); everywhere.
enum class Cuts : uint8_t { None, Crossings, All };
inline constexpr uint32_t kCuts = 3;

// A walk's units in the order they are recorded: the chunk each step takes its next unit from.
struct Order {
  Cuts cuts = Cuts::None;
  std::vector<uint32_t> steps{};
  double us = 0, idle_us = 0;   // the estimate it was chosen by: the walk's time, and the card's time without work in it
};

// The rule, from a walk's chunks as their units are at each of the Cuts. The chunks in flight take turns, a unit each. A
// turn is passed over while the chunk's unit may not be recorded:
// - its lane is taken: chunk c waits for the end of chunk c - lanes, and no chunk begins ahead of the one before it
// - the chunk before has not left the state it reads (Unit::reads), up to the unit that lets go of what it keeps
// - it reads experts copied ahead (Unit::ahead) into a buffer that a chunk behind it still reads the layer kAheadBuffers
//   before from: the chunks in flight read a buffer one after the other, and the last of them gives it back. Recorded
//   sooner, the unit would wait for commands behind it on the card's own list. So a walk with such units on several lanes
//   has no more chunks than lanes
// - it writes scratch another chunk keeps, or would keep what that chunk writes before it lets go
// The plain order adds nothing, but where the first chunk begins with a unit that reads no state: there the chunks stand
// a unit further apart, so that two such units do not meet. It is taken at Cuts::None or Crossings, by the estimate.
// Cut everywhere, a chunk begins up to kMostTurns - 1 turns later than it could: chunk after chunk the start with which
// the walk so far ends first. That order is taken where the estimate has it kSure faster than the plain one. The estimate
// is good for that and no more: the work of a prompt of 4,096 ids was within an eighth of the cards' on five models, the
// time a card waits for a crossing off by up to half, and the gaps from one launch to the next are not in it.
// Shapes alone decide, no clock: the same walk has the same order in every process. kMostTurns bounds the search alone: each
// further turn is one more estimate of the walk a chunk, on the host.
inline constexpr uint32_t kMostTurns = 12;
inline constexpr double kSure = 0.02;
Order order(std::span<const std::vector<std::vector<Unit>>, kCuts> forms, uint32_t lanes);

}  // namespace mqb::prefill
