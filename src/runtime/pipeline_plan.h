#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <vector>
#include "model/model_desc.h"

// The loaded weights by where they go, device-free (cli::fits_one_card's sum).
namespace runtime {

// The loaded weights' device bytes by where they go.
struct PpWeights {
  std::vector<size_t> layer;   // per layer: its linears, small blocks
  size_t embed = 0;            // embed_tokens
  size_t head = 0;             // lm_head and the final norm
  size_t mtp = 0;   // the MTP head's weights (its linears, norms, FA block); not in total()
  size_t total() const;
};
// From the descriptor, in the device forms loader::load allocates (int4 layout 0: GPTQ
// words + f16 scales; layout 1: 136-word tiles with inline scales; bf16 a||b padded to
// 128 columns; the small blocks of loader/small_layout.h; lm_head in `lm_head`'s form). Qwen3.8 with its bf16 head sums to
// the measured load, 18,082,777,088 B.
PpWeights pp_weights(const model::ModelDesc& d, model::WeightKind lm_head);

// The capacities to plan against when card 0 also runs the vision tower (`--vision`: Qwen3.8-27B's images): its
// weights and scratch, `vision_bytes`, come off card 0 - the embedding's card, so one card, tp's card 0 and each
// replica copy's card 0 - and the KV and the prompt scratch share what is left.
inline std::array<size_t, 2> less_vision(std::array<size_t, 2> device_bytes, size_t vision_bytes) {
  device_bytes[0] -= std::min(device_bytes[0], vision_bytes);
  return device_bytes;
}

}  // namespace runtime
