#pragma once
#include <cstddef>
#include <cstdint>

#include "loader/small_layout.h"   // kFaBlockBytes
#include "model/model_desc.h"

// The MTP head on the card, as device-free arithmetic - header-only so runtime/memory_plan.h (b70_plan, no loader
// library) and the loader (loader::load_mtp allocates exactly these bytes) share it.
namespace loader {

// the MTP head's device bytes as loader::load_mtp allocates them (it asserts
// its allocations against this, and the memory planner's tests read it): fc, q||k||v
// and o in bf16 tiles; the five fp32 (1 + w) norms; the FA block (q_norm || k_norm); and
// the FFN's bf16 gate||up and down at mtp_intermediate. 0 for a descriptor with
// no head. Qwen3.8 849,451,008 B.
inline size_t mtp_head_bytes(const model::ModelDesc& d) {
  if (d.mtp_intermediate == 0) return 0;
  const size_t H = d.hidden;
  return (2 * H * H + size_t(d.fa_qkv_n()) * H + size_t(d.fa_value_dim()) * H) * 2 + 5 * H * 4 + kFaBlockBytes +
         3 * size_t(d.mtp_intermediate) * H * 2;
}

}  // namespace loader
