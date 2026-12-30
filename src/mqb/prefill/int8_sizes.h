#pragma once
// The scratch of the int8 prompt pass (int8.h, Int8State) as arithmetic, for a plan made before anything is allocated.
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "kernels/linear/kernels.h"

namespace mqb::prefill {

// A row's K inputs in whole blocks of the rotation.
inline uint32_t int8_padded_k(uint32_t K) { return (K + 1023) / 1024 * 1024; }

// The buffers Int8State makes for its `max_k`: the rows as int8 [chunk_cap][max_k] with a scale each, and a slab of a
// rotated weight.
struct Int8ScratchSizes {
  size_t xq, xs, w8;
  size_t total() const { return xq + xs + w8; }
};
inline Int8ScratchSizes int8_scratch_sizes(uint32_t max_k, uint32_t chunk_cap) {
  if (chunk_cap != 2048 && chunk_cap != 4096 && chunk_cap != 8192 && chunk_cap != 16384)
    throw std::invalid_argument("int8_scratch_sizes: chunk cap " + std::to_string(chunk_cap) +
                                " is not 2048, 4096, 8192 or 16384");
  Int8ScratchSizes s{};
  s.xq = size_t{chunk_cap} * max_k;                             // int8 [chunk_cap][max_k]
  s.xs = size_t{chunk_cap} * 4;                                 // fp32 [chunk_cap]
  s.w8 = size_t{max_k / 4} * kernels::linear::kPfSlabWidth * 4;         // u32 [max_k / 4][1024]
  return s;
}

}  // namespace mqb::prefill
