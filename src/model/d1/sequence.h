#pragma once
#include <cstdint>
#include <vector>

// What the decisions (decide.h) ask of the model and read back: one sequence, a state and the questions packed behind it.
// The routes hand it to the prompt pass as a run and its rows back (routes.cc).
namespace model::d1 {

inline constexpr uint32_t kPassRows = 65536;   // a sequence's most tokens (a run's rows, card.h)

struct Sequence {
  std::vector<uint32_t> ids;
  uint32_t state_len = 0;
  std::vector<int32_t> question;      // each token's question, -1 on the state; a question's tokens contiguous
  std::vector<uint32_t> slot_rows;    // rows whose hidden is returned
  std::vector<uint32_t> head_rows;    // rows projected through the head (bf16 logits over the vocabulary)
  std::vector<std::vector<uint32_t>> head_ids;   // each head row's asked ids (only their logits), or none: the vocabulary
  uint32_t state_rows = 0;            // rows [0, state_rows) returned as well (pointer reads)
};

struct Answer {
  std::vector<uint16_t> slot_hidden;    // [slot_rows][2048] bf16
  std::vector<uint16_t> logits;         // [head_rows][vocab] bf16, or each head row's head_ids in order
  std::vector<uint16_t> state_hidden;   // [state_rows][2048] bf16
};

}  // namespace model::d1
