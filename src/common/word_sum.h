#pragma once
// FNV-1a over whole words: a sum of a loaded buffer's bytes, for comparing two loads. `h`: the sum of what lies before.
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace common {

inline constexpr uint64_t kWordSumStart = 0xcbf29ce484222325ull;
inline uint64_t word_sum(const void* bytes, size_t n, uint64_t h = kWordSumStart) {
  const auto* p = static_cast<const uint8_t*>(bytes);
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    uint64_t w;
    std::memcpy(&w, p + i, 8);
    h = (h ^ w) * 0x100000001b3ull;
  }
  for (; i < n; ++i) h = (h ^ p[i]) * 0x100000001b3ull;
  return h;
}

}  // namespace common
