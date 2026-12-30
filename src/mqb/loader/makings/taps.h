#pragma once
// A depthwise convolution's taps as its kernels read them: fp32 [taps][channels], one tap's channels in one block read, from
// the file's bf16 [channels][taps].
#include <cstddef>
#include <cstdint>
#include <span>

#include "common/bf16.h"

namespace mqb::loader {

inline size_t taps_bytes(uint32_t channels, uint32_t taps) { return size_t(taps) * channels * 4; }

inline void taps_first(const uint16_t* w, uint32_t channels, uint32_t taps, std::span<std::byte> to) {
  auto* const out = reinterpret_cast<float*>(to.data());
  for (uint32_t c = 0; c < channels; ++c)
    for (uint32_t t = 0; t < taps; ++t) out[size_t(t) * channels + c] = common::bf16_to_f32(w[size_t(c) * taps + t]);
}

}  // namespace mqb::loader
