#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "mqb/blocks/weights.h"

// The qwen3_5 model as data: what linears exist, how each fused device weight
// is assembled from checkpoint tensors, each one's compiled GEMV shape, and
// every per-layer tensor that is not a GEMV weight. This is the table the
// the lists walk and the loader executes. It knows nothing of Level Zero,
// kernels, I/O or the device; its one shared header is
// `mqb/blocks/delta_block.h` (included by `qwen35.cc`, not here), a code-free set
// of block offsets so the table's destination offsets and the loader's packing
// cannot drift apart.
namespace model {

// What every supported Qwen3.5-family checkpoint shares: the head dims, the vocabulary, the rotary embedding, the per-layer
// linear order and the small tensors' names. Qwen3.8 reads
// these values from their config.json (`head_dim` 256, `linear_key_head_dim` /
// `linear_value_head_dim` 128, `vocab_size` 248320, `partial_rotary_factor` 0.25,
// `rope_theta` 1e7). Every per-model shape - hidden, q/kv heads, GDN heads,
// layer counts, the FFN - is `model::ModelDesc` (model/qwen38/desc.h), chosen by
// the loader from config.json.
struct Qwen35 {
  // lm_head / embed rows. kVocabUsed is Qwen3.8's tokenizer; the per-model value
  // the argmax masks from is ModelDesc::vocab_used.
  static constexpr uint32_t kVocab = 248320, kVocabUsed = 248077;
  static constexpr uint32_t kGdnHeadDim = 128;   // GDN k and v heads alike
  static constexpr uint32_t kFaHeadDim = 256;    // FA q, k and v heads alike
  static constexpr uint32_t kRotaryDim = 64;
  static constexpr double kRopeTheta = 1e7;
  // The loader's RoPE table, fp32 cos/sin [max_len][2][kRotaryDim / 2]: 256 B per
  // position, the one loaded allocation that scales with max_len (plan
  // adds it to the weights; mqb::loader::rope_table makes it).
  static constexpr size_t rope_table_bytes(uint32_t max_len) {
    return size_t(max_len) * 2 * (kRotaryDim / 2) * sizeof(float);
  }

  // The per-token execution order of one layer kind's linears.
  static const std::vector<mqb::blocks::LinearId>& linear_order(mqb::blocks::LayerKind kind);
  // Checkpoint-name helpers ("model.language_model." prefix already stripped
  // by the loader's name mapping): e.g. layer_prefix(5) == "layers.5."
  static std::string layer_prefix(uint32_t layer);
};

}  // namespace model
