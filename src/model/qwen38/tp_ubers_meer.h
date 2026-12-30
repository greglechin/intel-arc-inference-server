// The crossings of Qwen3.8's prompt pass between the cards sharing a copy, as UbersMeerFiber::Exchange
// records them (mqb/fiber/ubers_meer_fiber.h): which buffers cross at which point, and how many bytes a row.
// The launches between them are prefill::step_tp_unit's.
//
// A chunk's units are its crossing points: layer u / 2's mixer, or its MLP. Each ends in a row-parallel product whose
// halves the cards add (kSum): every row's, or behind the last unit the head's row alone. A chunk whose rows the cards
// split folds and norms each card's rows on that card: the normed rows cross before the unit's first products read
// them (kNormed), and with them the residual rows another card reads (kResidual: a drafter's taps, the head's row).
#pragma once
#include <cstdint>

#include "mqb/fiber/ubers_meer_fiber.h"

namespace model::q38::tp_cross {

// A chunk's buffers on a card.
enum Buffer : uint32_t {
  kOwn,    // this card's half: fp32 rows; where the halves cross as int8 rows, those and their scales behind the cap's rows
  kOwnB,   // the same half rounded to bf16 rows
  kLand,   // the landings of the cap's rows for the other cards' halves: one a card, by the unit's parity
  kResid,  // the chunk's residual rows
};
enum Group : uint32_t { kSum, kNormed, kResidual, kGroups };

struct Crossings {
  using S = mqb::fiber::UbersMeerFiber;
  uint32_t hidden = 0;
  uint32_t cap = 0;          // the rows a chunk's buffers hold
  uint32_t units = 0;
  bool sums_int8 = false;    // the halves cross as int8 rows

  // Unit `u`'s halves of a chunk: every row, or (`head_row`) its last row alone.
  S::Crossing halves(uint32_t u, const S& rows, bool head_row = false) const {
    return S::unit_sums(u, kSum, head_row ? rows.to_others({rows.rows() - 1, 1}) : rows.plan(S::Kind::Sum), rows.cards(),
                        sums_int8 ? S::Form::Int8 : S::Form::Bf16, hidden, cap, kOwnB, kOwn, kLand);
  }
  // Unit `u`'s normed rows of a split chunk, each card's own: bf16 rows in the rounded half's place, int8 rows with
  // a scale a row in the fp32 half's (the unit's products write both again behind them). The rows that land hold
  // the receiver's half of the unit before, which its copy sent before this unit's sender had them.
  S::Crossing normed(uint32_t u, const S& rows, bool bf16, bool int8) const {
    S::Crossing c{u, kNormed, rows.plan(S::Kind::Finished), {}, S::Dst::Free};
    if (bf16) c.pieces.push_back({kOwnB, kOwnB, 0, 0, size_t(hidden) * 2, 0, 0, 1});
    if (int8) {
      c.pieces.push_back({kOwn, kOwn, 0, 0, hidden, 0, 0, 1});
      c.pieces.push_back({kOwn, kOwn, size_t(cap) * hidden, size_t(cap) * hidden, 4, 0, 0, 1});
    }
    return c;
  }
  // Residual rows of unit `u` that cards which did not fold them read: `rows` as the fiber gives them. Behind the
  // embedding no card writes another card's rows of the residual.
  S::Crossing residual(uint32_t u, std::vector<S::Copy> rows) const {
    return {u, kResidual, std::move(rows), {{kResid, kResid, 0, 0, size_t(hidden) * 2, 0, 0, 1}}, S::Dst::Free};
  }
};

}  // namespace model::q38::tp_cross
