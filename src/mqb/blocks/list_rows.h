#pragma once
#include <cstdint>

namespace mqb::blocks {

// The widths of a step's lists: a run's verify rows, a long run's (or a drafter's block), the row lists over several
// requests, and the deepest a run is verified at.
struct ListRows {
  static constexpr uint32_t kM = 8, kWideM = 16, kWideRowsM = 32, kDeepM = 64;
};

}  // namespace mqb::blocks
