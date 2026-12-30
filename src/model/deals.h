#pragma once
// The deals most lists have, as memory a ListRow::deal points into: one place that takes all the rows, and places of
// the same rows each. A list whose places differ keeps its own table.
#include <array>
#include <cstdint>
#include <span>

#include "model/model_family.h"

namespace model {

// One place of `rows` rows (at most 255): a request's own list.
inline std::span<const uint8_t> one_place(uint32_t rows) {
  static constexpr std::array<uint8_t, 256> kRows = [] {
    std::array<uint8_t, 256> a{};
    for (uint32_t r = 0; r < a.size(); ++r) a[r] = uint8_t(r);
    return a;
  }();
  return {&kRows.at(rows), 1};
}

// `places` places (at most kMostRequests) of `rows` rows each (at most 8).
inline std::span<const uint8_t> even_places(uint32_t places, uint32_t rows) {
  static constexpr std::array<std::array<uint8_t, kMostRequests>, 9> kRows = [] {
    std::array<std::array<uint8_t, kMostRequests>, 9> a{};
    for (uint32_t r = 0; r < a.size(); ++r) a[r].fill(uint8_t(r));
    return a;
  }();
  return std::span<const uint8_t>(kRows.at(rows)).first(places);
}

}  // namespace model
