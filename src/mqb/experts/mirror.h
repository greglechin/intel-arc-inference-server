#pragma once
// A layer's routed experts that do not lie on a card, in host memory the card reads.
#include <array>
#include <cstddef>
#include <cstdint>

namespace mqb::experts {

struct Mirror {   // of one layer, for one card
  struct Part {
    size_t at = 0, stride = 0;   // the n-th expert's block lies at base + at + n * stride
  };
  std::byte* base = nullptr;     // null: every expert lies on the card
  size_t bytes = 0;
  uint32_t experts = 0;          // how many lie here, in rising order of their numbers
  std::array<Part, 2> parts{};   // gate||up, down
};

}  // namespace mqb::experts
