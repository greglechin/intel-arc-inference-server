#include "model/qwen38/tp_plan.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "kernels/cards/kernels.h"
#include "kernels/linear/kernels.h"
#include "model/qwen38/desc.h"
#include "mqb/fiber/tp_protocol.h"
#include "model/qwen38/buffer_sizes.h"
#include "mqb/mnemosyne/kv_form.h"

namespace model::q38 {

TpPfDeviceSizes tp_pf_device_sizes(const model::ModelDesc& card, uint32_t chunk_cap, bool mtp) {
  TpPfDeviceSizes s;
  const size_t row = size_t(chunk_cap) * card.hidden;
  s.resid_b = row * 2;                                                  // chunk B's residual, bf16
  s.own = size_t(kTpPrefillChunks) * row * 4;                           // the chunks' own halves, fp32
  s.own_b = size_t(kTpPrefillChunks) * row * 2;                         // the same rounded to bf16: what crosses
  s.land = size_t(kTpPrefillChunks) * kTpPrefillLandSlots * row * 2;    // their landing slots, bf16
  s.head_rows = size_t(mqb::mnemosyne::kMaxPassRuns) * card.hidden * 2; 
  if (mtp) {
    // a pass's parts each start a region with its own h_{pos-1} (prefill_runs)
    s.hid = (size_t(chunk_cap) + mqb::mnemosyne::kMaxPassParts) * card.hidden * 2;
    s.hslab = size_t(2) * card.hidden * kernels::linear::kPfSlabWidth * 2;      // fc's K: [2 x hidden][1024]
  }
  return s;
}

mqb::fiber::tp::Layout tp_layout(const model::ModelDesc& card) { return {card.hidden, 1u, mqb::fiber::tp::kFoldG}; }

std::vector<mqb::fiber::UbersMeerFiber::Box> tp_boxes(const model::ModelDesc& card, bool wide) {
  const auto box = [&](std::string_view name, uint32_t rows, bool own) {
    mqb::fiber::tp::Layout L = tp_layout(card);
    L.mrows = rows;
    // a sender's counters, its tail's arrival counters behind them
    return mqb::fiber::UbersMeerFiber::Box{name, rows, L.total_bytes(), L.counter_bytes() + size_t(L.fold_g) * 4,
                                     own ? size_t(rows) * card.hidden * 4 : 0};
  };
  std::vector<mqb::fiber::UbersMeerFiber::Box> boxes{box("rows of 8", mqb::fiber::tp::kMRows, !wide)};
  if (wide) boxes.push_back(box("rows of 32", kernels::cards::kTpWideMRows, true));
  return boxes;
}

}  // namespace model::q38
