#pragma once
// A block drafter's weights on a card and the table that fills them (mqb/loader/line.h), for every checkpoint the forms
// read: DFlash 2 and DSpine in bf16, whose linears are made int8 with a scale an output, or in our GPTQ int4, and the
// packed 4-bit groups of 256 with fractional offsets. The embedding and the output head are the model's and no checkpoint
// ships them; one that does is refused, as is every tensor the lines do not name.
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "mqb/loader/table.h"
#include "mqb/speculation/kinds/dflash/dflash.h"

namespace mqb::speculation::dflash {

using mqb::loader::Slot;

struct LayerWeights {
  Slot qkv, o, gate_up, down;       // gate's outputs, then up's
  Slot attn_kproj, mlp_kproj;       // a convolution's kernel projection, whole on every card
  Slot attn_base, mlp_base;         // ... and its base, fp32 [side][tap][hidden]
  Slot norms;                       // fp32 [before the attention, before the MLP][hidden]
  Slot read, write;                 // DSpine's bridge: hidden -> code, rank -> hidden
};
struct Weights {
  DFlashDesc desc;           // the card's part
  std::vector<LayerWeights> layers;
  Slot fc;                          // the taps side by side -> hidden
  Slot hidden_norm, final_norm;     // fp32 [hidden]
  Slot qk_norm;                     // fp32 [layers][q, k][head_dim]
  Slot sel_proj, pred, succ;        // the selector: hidden -> rank, its two codebooks bf16 [vocab][rank]
  Slot codes, bias;                 // the bridge's gate || predecessor's gate || prev, and the gate's bias
  Slot tg, tsv;                     // DSpine's serial tables, bf16 [vocab][rank] and [vocab][2 rank]
};

enum class Packing : uint8_t { Int8, Int4, Fq4 };   // how the linears lie on a card
struct Holds {                                      // what of the drafter the card takes
  Packing packing = Packing::Int8;
  bool layers = true, selector = true;
};
// Card `at`'s lines over `w`, which stays where it is until they are loaded. `d`: the whole drafter's descriptor.
mqb::loader::Table table_of(Weights& w, const DFlashDesc& d, const Holds& holds, mqb::loader::Share at,
                            std::shared_ptr<const mqb::loader::Checkpoint> checkpoint);

// Whether the checkpoint ships its linears in GPTQ int4, its config held to what the engine computes.
bool gptq(const mqb::loader::Checkpoint& c);
// The mask's row the checkpoint ships itself (mask_embedding.safetensors), fp32 [hidden]; empty: the model's row.
std::vector<float> own_mask(const mqb::loader::Checkpoint& c, const DFlashDesc& d);

}  // namespace mqb::speculation::dflash
