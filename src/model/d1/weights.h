#pragma once
// The d1 models' text weights as their card holds them; tensors.h names where each comes from.
#include <vector>

#include "mqb/loader/line.h"

namespace model::d1 {

struct Linears {
  mqb::loader::Slot mix_in, mix_out, w13, w2;   // the int8 pass's: the codes, the column scales behind them
};
struct LayerWeights {
  Linears linears;
  mqb::loader::Slot conv_taps, qk_norm;         // of the one kind of layer and of the other
  mqb::loader::Slot norm_op, norm_post_op, norm_ffn, norm_post_ffn;
};
struct Weights {
  mqb::loader::Slot embed, final_norm, rope_full, rope_sliding;
  mqb::loader::Slot signs_hidden, signs_inter;   // the int8 pass's: R_K's, by the K rotated
  std::vector<LayerWeights> layers;
};

}  // namespace model::d1
