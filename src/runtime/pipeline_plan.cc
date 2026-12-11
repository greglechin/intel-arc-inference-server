#include "runtime/pipeline_plan.h"

#include "loader/int4_layout.h"
#include "loader/small_layout.h"
#include "model/qwen35.h"

namespace runtime {
namespace {
using model::LinearId;
using model::Qwen35;
using model::WeightKind;

// One linear's device bytes as loader::load_linear allocates them.
size_t linear_bytes(const model::FusedLinear& fl) {
  const model::GemvShape& s = fl.shape;
  switch (fl.kind) {
    case WeightKind::Int4:
      // Layout 0: GPTQ words [K/8][N] + a separate f16 [K/64][N] scale allocation.
      // Layout 1: (N/16) x (K/64) tiles of 136 u32, scales inline.
      return s.layout == 0 ? size_t(s.K / 8) * s.N * 4 + size_t(s.K / 64) * s.N * 2
                           : loader::int4_layout1_bytes(s.K, s.N);
    case WeightKind::Bf16:
      return size_t(s.K) * s.N * 2;   // a||b at its padded 128 columns
    case WeightKind::Int8:
      return size_t(s.K) * s.N + size_t(s.N) * 4;   // int8 rows + fp32 row scales
  }
  return 0;
}

}  // namespace

size_t PpWeights::total() const {
  size_t t = embed + head;
  for (size_t b : layer) t += b;
  return t;
}

PpWeights pp_weights(const model::ModelDesc& d, WeightKind lm_head) {
  PpWeights w;
  const loader::SmallLayout sl = d.small_layout();
  for (const model::LayerDesc& ld : d.layer_descs()) {
    size_t b = 0;
    for (const model::FusedLinear& fl : ld.linears) b += linear_bytes(fl);
    b += sl.norms_block_bytes;
    b += ld.kind == model::LayerKind::FA ? loader::kFaBlockBytes : sl.gdn_block_bytes;
    w.layer.push_back(b);
  }
  w.embed = size_t(Qwen35::kVocab) * d.hidden * 2;
  w.head = linear_bytes(d.lm_head(lm_head)) + sl.final_norm_bytes;
  return w;
}

}  // namespace runtime
