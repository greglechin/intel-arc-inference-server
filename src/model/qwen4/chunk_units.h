#pragma once
// The units of a prompt chunk on several cards and what is true of them (mqb/prefill/order.h). A layer is a mixer and its
// experts (or a dense model's MLP), each behind a gated residual; the launches of a unit are model/qwen4/prompt.cc's.
//
//   Residual   the gated residual of the rows this card computes: their x crosses, the experts' route rows behind it. A
//              chunk whose rows are not split computes every row and sends none
//   Block      the mixer or the experts over every row, up to this card's part of their sums, which crosses
//   First      the block up to where the chunk may be cut: a mixer's first products, whose rows stand in the scratch; the
//              experts' rows sorted and their first product, whose rows are kept. A selection split between the cards, and
//              an int3 layer's rotation across the cards' cut, send rows there
//   Rest       the block behind it
//   Whole      the residual and the block of a chunk whose rows are not split
#include <cstdint>
#include <vector>

#include "model/qwen4/qwen4exp.h"
#include "mqb/prefill/order.h"

namespace model::qwen4 {

struct ChunkUnit {
  enum class Part : uint8_t { Whole, Residual, Block, First, Rest };
  uint32_t block = 0;   // layer block / 2's mixer, or its experts
  Part part = Part::Whole;
  bool operator==(const ChunkUnit&) const = default;
};

struct ChunkShape {
  uint32_t pos = 0, rows = 0;
  bool split = false;     // its gated residuals are split by rows between the cards
  mqb::prefill::Cuts cuts = mqb::prefill::Cuts::None;
  uint32_t scratch = 0;   // the rows the call's scratch is laid out for
  // The card has a copy engine; an int3 layer's rotation has the kernels of its two parts; experts lie in host memory
  // and are copied to the card ahead.
  bool overlap = true, rotation = true, ahead = false;
};
std::vector<ChunkUnit> chunk_units(const Qwen4ExpDesc& one, const ChunkShape& chunk);
// The facts of those units, one each.
std::vector<mqb::prefill::Unit> unit_facts(const Qwen4ExpDesc& one, const ChunkShape& chunk);

}  // namespace model::qwen4
