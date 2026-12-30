#pragma once
// The routed experts of a model as this component reads them: how many there are and how many a row takes, and on one
// card each layer's blocks and its mirror in host memory. A model fills it once its weights lie where they stay.
#include <cstddef>
#include <cstdint>
#include <vector>

#include "mqb/experts/mirror.h"

namespace mqb::experts {

struct Shape {
  uint32_t experts = 0;   // a layer's
  uint32_t per_row = 0;   // what a row is routed to
  uint32_t hidden = 0;    // a row's width
  uint32_t inter = 0;     // an expert's inner width on one card
  // How the lists hand rows to the host: the u32 words of a row's route, its experts first, and the fp32 rows of sums
  // a row gets back, its experts' first.
  uint32_t route_words = 32, slots = 0;
};

struct Layer {
  Mirror host;                     // its experts in host memory
  size_t gate_up = 0, down = 0;    // the bytes of an expert's two blocks
};

// One card's layers in order. `table`: where the lists read an expert's address, u64 [layer][2][experts] in card memory:
// the gate||up blocks', then the down blocks'.
struct Part {
  Shape shape;
  std::vector<Layer> layers;
  void* table = nullptr;
  bool in_host() const {
    for (const Layer& l : layers)
      if (l.host.base) return true;
    return false;
  }
};

}  // namespace mqb::experts
