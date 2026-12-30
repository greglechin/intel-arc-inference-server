#pragma once
// Which routed experts of each layer lie on a card and which in pinned host memory: chosen once, before anything is
// loaded, from the room the plan has left. Host arithmetic.
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace mqb::experts {

// The layer's experts on the card lie whole in its arena, slots in id order; the others in the layer's mirror, read in
// place by the kernels through the layer's table row.
struct Tier {
  uint32_t layers = 0, experts = 0;
  std::vector<uint8_t> vram;    // [layer][expert]: 1 = in the layer's arena on the card
  std::string source;           // how the residents were chosen (printed at startup)
  std::vector<uint16_t> rank;   // [layer][i]: the fill's order (the profile's, ties to the lower id); empty for a
                                // placement a test gave
  bool resident(uint32_t l, uint32_t e) const { return vram[size_t(l) * experts + e] != 0; }
  uint32_t n_vram(uint32_t l) const;
  bool all() const;             // every expert resident
  // The pinned mirrors: the non-resident experts' blocks. `bytes(l)`: one expert's of layer l.
  size_t host_bytes(std::function_ref<size_t(uint32_t)> bytes) const;
  // The share of the routes `profile` counts ([layer][expert]; empty: every expert as often) that find their expert on
  // the card.
  double share(std::span<const uint32_t> profile) const;
};
Tier whole(uint32_t layers, uint32_t experts);

// A card's room for routed experts, every layer the same number of them. Layers whose experts only the card computes
// are held whole first where the room takes them all, and the others share the rest.
struct Room {
  size_t bytes = 0;
  size_t each = 0;       // one expert in every layer
  size_t whole = 0;      // of these, one in every layer that is held whole first
  size_t largest = 0;    // one expert of the largest layer
};
// How many experts of a layer the room holds; `whole`: a layer held whole first.
uint32_t held(const Room& r, uint32_t experts, bool whole);
// The two buffers of the read ahead out of the room (mqb/experts/ahead.h): the bytes of one, which holds the most misses
// any layer has in the room that is left. None fits: the room is empty and the buffers hold a whole layer - the plan with
// the tier does not fit then.
size_t take_ahead(Room& r, uint32_t experts);
// One such buffer where the layer with the fewest holds `resident`.
inline size_t ahead_buffer(uint32_t experts, uint32_t resident, size_t largest) { return size_t(experts - resident) * largest; }
// The table the lists read an expert's address from, and the staged rows of the read ahead: u64 [layers][2][experts].
inline size_t table_bytes(uint32_t layers, uint32_t experts) { return size_t(layers) * 2 * experts * 8; }

// What the cards of a copy have left for the routed experts once everything else of its plan is placed.
struct Budget {
  struct Card {
    size_t other = 0;      // what the rest of the plan takes
    Room room;             // the experts', less the read ahead's two buffers
    size_t ahead = 0;      // each of those
    size_t segments = 0;   // the K/V pool's segments out of the room (with_segments)
  };
  uint32_t experts = 0;          // a layer's
  std::vector<uint8_t> first;    // [layer]: 1 = held whole first (Room::whole)
  std::vector<Card> cards;
  size_t read_routed = 0, read_other = 0;   // what a token reads on a card: of the routed experts, of all else
  uint32_t layers() const { return uint32_t(first.size()); }
  // A card of `capacity` bytes whose plan takes `other` without them; `each`, `whole` and `largest` as in Room.
  void add(size_t capacity, size_t other, size_t each, size_t whole, size_t largest);
};
// Whether every card holds every expert.
bool all_held(const Budget& b);

// The fill on card `card`: the same count in every layer but those held whole first, the top ones by `counts`
// ([>= layers][experts], how often the profile routed to each; ties to the lower id), by id without. Both cards of a pair
// take the same order, so the smaller one's set is a prefix of the other's in every layer. `forced` (a test's; empty:
// the fill): "all", "none", "random:<f>:<seed>" (round(f x experts) a layer, seeded a layer), "adversarial" (the fill's
// count, the least routed resident) - throws std::invalid_argument on anything else.
Tier fill(const Budget& b, uint32_t card, const std::vector<uint32_t>* counts, const std::string& forced = "");

// How many segments of the K/V pool, each `segment[card]` bytes, may lie in the experts' room: no more than `want`, and
// on every card the room keeps its floor - the read ahead's two buffers of one layer's every expert (the least a prompt
// chunk streams its experts through), or every expert where they all fit beside the rest of the plan (the segments then
// take only what is left over, or `least` where that is more: experts leave the card for those).
uint32_t most_segments(const Budget& b, std::span<const size_t> segment, uint32_t want, uint32_t least);
// The budget with `n` of them out of every card's room, before the read ahead's buffers are.
Budget with_segments(Budget b, std::span<const size_t> segment, uint32_t n);

// What a token's reads take, in ms: `other` bytes no router chooses and the share `h` of the `routed` ones from card
// memory, the rest from host memory, one after the other (a kernel's host reads add to its card's time). `cpu`: the CPU
// computes a share of a step's misses while the card reads the rest, so they go at the two rates' sum.
inline constexpr double kVramGbps = 457.8;   // 77.6 % of the B70's 590 GB/s
inline constexpr double kHostGbps = 11.2;    // one expert read in place from pinned host memory (PCIe 3.0 x16)
inline constexpr double kCpuGbps = 32.6;     // an expert's bytes over the CPU's time for one row
double token_ms(size_t other, size_t routed, double h, bool cpu);

}  // namespace mqb::experts
