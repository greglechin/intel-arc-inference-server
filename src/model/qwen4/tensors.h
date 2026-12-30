#pragma once
// The weights of Qwen4-35B-A3B and Qwen3.8-Flash-Next as a table (mqb/loader/line.h), on one card and cut in two.
//
// Cards that share a copy cut the delta-net's and the attention's first linears by their heads, their last ones and every
// expert's down by inputs, the experts' and the shared expert's gate||up by outputs in turns of 16, and the output head by
// the vocabulary. The residuals, the router, the indexer, the n-gram layer and the final mixer are whole on every card, the
// drafting head whole on the last; a||b holds both cards' columns, card 0's a and b, then card 1's.
#include <cstdint>
#include <memory>
#include <vector>

#include "model/qwen4/weights.h"
#include "mqb/loader/table.h"

namespace model::qwen4 {

struct TableAsk {
  uint32_t max_len = 0;    // the rotary table's positions
  bool head = false;       // the drafting head, where the copy has it: on the last card
};
// Card `at`'s lines over `part`, which stays where it is until they are loaded. `tier`: which experts lie on the card.
// Reads the names and shapes of `checkpoint`, whose descriptor is `d` with its forms (checkpoint.h).
mqb::loader::Table table_of(Q4DevicePart& part, const Qwen4ExpDesc& d, const TableAsk& ask,
                            const mqb::experts::Tier& tier, mqb::loader::Share at,
                            std::shared_ptr<const mqb::loader::Checkpoint> checkpoint);

// The rotary table of positions first .. first + rows - 1, fp32 [rows][2][rope_dims / 2]: the reference's fp32 steps, each
// value rounded to bf16.
std::vector<float> q4_rope_table(const Qwen4ExpDesc& d, uint32_t rows, uint32_t first = 0);
// The gate a residual multiplies by, for every bf16 input h: bf16(1 / (1 + exp(-h))) with the reference's exp.
std::vector<uint16_t> q4_hc_sig_table();

}  // namespace model::qwen4
