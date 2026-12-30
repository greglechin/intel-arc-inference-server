#pragma once
// Qwen3.8-27B's weights on one card, as its lists and its prompt pass read them; tensors.h names the file's tensors behind
// each. `desc` is the card's part of the model: every linear's shape on it.
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "model/qwen38/desc.h"
#include "mqb/blocks/linear.h"
#include "mqb/blocks/slot_matrix.h"
#include "mqb/loader/line.h"

namespace model::q38 {

using mqb::blocks::matrix;
using mqb::loader::Slot;

// `linear`'s layer of the one linear that belongs to no layer, the output head.
inline constexpr uint32_t kTopLevel = 65535;

struct Layer {
  Slot mixer;      // qkv||z of a delta-net layer, q||k||v of an attention layer
  Slot ab;         // a||b of a delta-net layer, zero columns behind it: bf16 as the file has it, or int4
  Slot ab_prompt;  // the prompt pass's bf16 copy of an int4 one
  Slot out;        // out_proj or o_proj
  Slot gate_up, down;
  Slot norms;      // fp32 1 + w [2][hidden]: before the mixer, before the MLP
  Slot block;      // the kind's other weights (mqb/blocks/delta_block.h)
};

// The model's own drafting head, whole on every card: one attention layer over fc(norm(embedding) || norm(hidden)).
struct StepHead {
  Slot fc, qkv, o, gate_up, down;   // bf16
  Slot norms;                       // fp32 1 + w [5][hidden], in Norm's order
  Slot qk_norms;                    // q_norm, k_norm: fp32 1 + w [2][256]
  enum Norm : uint32_t { kEmbedding, kHidden, kInput, kPost, kFinal };
};

struct Weights {
  const ModelDesc* desc = nullptr;
  std::vector<Layer> layers;
  Slot head;         // lm_head as int8 rows with an fp32 scale each; on several cards the card's run of them
  Slot coarse;       // ... and in 2 bits, for the greedy lists that scan it before they rescore; empty: none
  Slot embed;        // bf16 [vocab][hidden]
  Slot final_norm;   // fp32 1 + w [hidden]
  Slot rope;         // fp32 [positions][2][32], cos then sin
  StepHead step_head;   // empty slots: not loaded
  uint32_t max_len = 0;   // the rows of a layer's K/V
  size_t bytes = 0;       // on the card, all of them
  bool mrope = false;     // image rows come: the attention writers rotate by three positions

  mqb::blocks::Matrix linear(uint32_t layer, mqb::blocks::LinearId id) const;
  // The bf16 a||b the prompt pass multiplies by.
  mqb::blocks::Matrix prompt_ab(uint32_t layer) const;
  const void* norm(const Slot& norms, uint32_t row) const { return mqb::blocks::norm_row(norms, desc->hidden, row); }
};

inline mqb::blocks::Matrix Weights::linear(uint32_t layer, mqb::blocks::LinearId id) const {
  if (id == mqb::blocks::LinearId::LmHead) return matrix(head);
  const Layer& l = layers.at(layer);
  const uint32_t slices = desc->shape(id).S;
  switch (id) {
    case mqb::blocks::LinearId::QkvZ:
    case mqb::blocks::LinearId::Qkv: return matrix(l.mixer, slices);
    case mqb::blocks::LinearId::AB: return matrix(l.ab);
    case mqb::blocks::LinearId::OutProj:
    case mqb::blocks::LinearId::OProj: return matrix(l.out, slices);
    case mqb::blocks::LinearId::GateUp: return matrix(l.gate_up, slices);
    case mqb::blocks::LinearId::Down: return matrix(l.down, slices);
    default: throw std::logic_error("Qwen3.8-27B: no such linear");
  }
}

inline mqb::blocks::Matrix Weights::prompt_ab(uint32_t layer) const {
  const Layer& l = layers.at(layer);
  return matrix(l.ab_prompt ? l.ab_prompt : l.ab);
}

}  // namespace model::q38
