#pragma once
// The small weights of a gated delta net layer on the card, one allocation a layer, for every model that has the mixer:
// where each lies, in bytes. The kernels have the offsets built in (NEGA_OFF, DTBIAS_OFF: src/kernels/CMakeLists.txt).
//
//   conv    the convolution, fp32 [channels][4]
//   decay   -exp(A_log), fp32 [value heads]
//   bias    dt_bias, fp32 [value heads]
//   norm    the output's norm, bf16 [128]: the one norm without 1 + w, multiplied in the bf16 domain
#include <cstddef>
#include <cstdint>

namespace mqb::blocks {

struct DeltaBlock {
  static constexpr size_t kTaps = 4;
  size_t conv = 0, decay = 0, bias = 0, norm = 0, bytes = 0;

  // `channels`: the convolution's, q, k and v heads x 128.
  static constexpr DeltaBlock of(uint32_t channels, uint32_t v_heads) {
    DeltaBlock b;
    b.decay = size_t(channels) * kTaps * 4;
    b.bias = b.decay + size_t(v_heads) * 4;
    b.norm = b.bias + size_t(v_heads) * 4;
    b.bytes = b.norm + 128 * 2;
    return b;
  }
};
static_assert(DeltaBlock::of(10240, 48).decay == 163840 && DeltaBlock::of(10240, 48).bias == 164032 &&
              DeltaBlock::of(10240, 48).norm == 164224 && DeltaBlock::of(10240, 48).bytes == 164480);

}  // namespace mqb::blocks
