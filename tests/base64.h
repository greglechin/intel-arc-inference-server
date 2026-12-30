#pragma once
// Base64 of a file's bytes, for the tests that send one in a data URL.
#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

inline std::string base64(const std::vector<uint8_t>& b) {
  static constexpr char kAbc[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  for (size_t i = 0; i < b.size(); i += 3) {
    const uint32_t v = uint32_t(b[i]) << 16 | (i + 1 < b.size() ? uint32_t(b[i + 1]) << 8 : 0) | (i + 2 < b.size() ? b[i + 2] : 0);
    const size_t kept = std::min<size_t>(b.size() - i, 3) + 1;   // the characters that carry bits; the rest pad
    for (size_t k = 0; k < 4; ++k) out += k < kept ? kAbc[(v >> (18 - 6 * k)) & 63] : '=';
  }
  return out;
}
