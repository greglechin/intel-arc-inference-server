#include "model/qwen38/qwen35.h"

namespace model {

// Per-token execution order within a layer.
const std::vector<mqb::blocks::LinearId>& Qwen35::linear_order(mqb::blocks::LayerKind kind) {
  static const std::vector<mqb::blocks::LinearId> gdn = {mqb::blocks::LinearId::QkvZ, mqb::blocks::LinearId::AB, mqb::blocks::LinearId::OutProj,
                                            mqb::blocks::LinearId::GateUp, mqb::blocks::LinearId::Down};
  static const std::vector<mqb::blocks::LinearId> fa = {mqb::blocks::LinearId::Qkv, mqb::blocks::LinearId::OProj, mqb::blocks::LinearId::GateUp,
                                           mqb::blocks::LinearId::Down};
  return kind == mqb::blocks::LayerKind::FA ? fa : gdn;
}

std::string Qwen35::layer_prefix(uint32_t layer) {
  return "layers." + std::to_string(layer) + ".";
}

}  // namespace model
