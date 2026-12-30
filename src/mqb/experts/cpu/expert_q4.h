#pragma once
#include <cstdint>

#include "mqb/experts/cpu/expert.h"

// one routed expert of int4 weights in groups of 64 computed on the CPU straight from the blocks the card reads
// (layout 1: per 16-column n-tile and k-group 128 u32 of nibbles - word j of lane l at [j x 16 + l],
// k = 64 g + 8 j + i in bits 4 i - then the 16 lanes' f16 scales), so an expert in host memory needs no second copy. Bit
// for bit the card's: per word the 8 products summed from 0 in k order (each product exact in fp32: a 4-bit code times a
// bf16), the group's 8 word sums added, times the group's scale, added in group order within a K slice; the slices by
// the kernels' pairwise tree; gate and up rounded to bf16, h = bf16(bf16(silu(g)) x u) with the card's exp. out[r] is the
// fp32 down sum the card's down holds for that (row, slot) before its epilogue (the combine weights and rounds it).
namespace mqb::experts::cpu {

// An expert as one card holds it: the widths, and the K slices each column's sum is split into, as in the kernels it is
// computed with on the card (the order of a sum decides its bits). A model names its own; the loops are compiled for it
// (expert_q4_run.h).
struct Q4Form {
  uint32_t hidden = 0, inter = 0;
  uint32_t up_slices = 1, down_slices = 1;   // of gate||up, of the down
  constexpr bool operator==(const Q4Form&) const = default;
};

// One expert alone.
void q4_expert(const Expert& e, const uint32_t* up, const uint32_t* down, const uint16_t* const* x, uint32_t n,
               float* const* out, Pool* pool, Isa isa = best_isa())
  pre(n >= 1 && n <= kMaxRows);

}  // namespace mqb::experts::cpu
