#pragma once
#include <cstdint>

namespace mqb::engine {

// A card's place in its copy: card `rank` of `cards`, the cards that share one copy of the model. One card is {0, 1}.
struct Seat {
  uint32_t rank = 0, cards = 1;
  // An even share of a width, and where this card's share starts. A model's shapes refuse a width that does not
  // divide by `cards`.
  constexpr uint32_t share(uint32_t whole) const { return whole / cards; }
  constexpr uint32_t first(uint32_t whole) const { return rank * (whole / cards); }
};

}  // namespace mqb::engine
