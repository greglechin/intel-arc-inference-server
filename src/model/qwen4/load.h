#pragma once
// A copy's weights brought to its cards: the tables filled (tensors.h, mqb/loader/load.h), the experts' addresses and the
// words they are checked by, and beside them the n-gram table's rows or their reader.
#include <span>
#include <string>

#include "l0/context.h"
#include "model/qwen4/weights.h"

namespace model::qwen4 {

struct LoadAsk {
  Qwen4ExpDesc desc;                  // the checkpoint's (checkpoint_desc), with what the start chose
  Q4Placement placement;
  uint32_t max_len = 0;               // the rotary table's positions
  bool head = false;                  // the drafting head
  mqb::experts::Tier tier{}, tier1{};   // which experts lie on each card; no layers: all of them
  uint32_t prompt_rows = 0;           // a prompt chunk's
  bool rows_on_drive = false;         // the n-gram table's rows stay there
  std::string weights_cache{};
};
// `share`: a loaded copy of the same checkpoint on as many cards. Its n-gram table, reader and embedding serve this one
// too, and its experts in host memory where both copies leave the same ones there. Throws naming the file and the tensor.
Q4LoadedModel load(std::span<l0::Context* const> cards, const std::string& dir, const LoadAsk& ask,
                   const Q4LoadedModel* share = nullptr);

}  // namespace model::qwen4
