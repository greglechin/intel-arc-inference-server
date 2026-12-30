#pragma once
// A row of a list or a chunk as the kernels that take any rows of any requests read it (src/kernels/row_words.h).
#include <cstdint>

namespace mqb::blocks {

struct RowWords {
  static constexpr uint32_t kNone = ~0u, kKept = 1u << 31;   // no row in front; a row the request kept
  uint32_t request = 0, pos = 0;
  uint32_t parent = kNone;
  uint32_t back[3] = {kKept | 2, kKept | 1, kKept | 0};   // the rows one, two and three in front
  uint32_t seen = 0, mask[2] = {};
  uint32_t pages = 0;
  uint32_t unread[6] = {};
};
static_assert(sizeof(RowWords) == 64);

}  // namespace mqb::blocks
