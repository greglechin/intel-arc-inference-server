#pragma once
// What a start says about where a card's routed experts lie: the ones in its arena, and the ones in host memory that
// idle card memory holds as well (mqb/experts/lend.h).
#include <cstddef>
#include <cstdint>
#include <format>
#include <string>
#include <string_view>
#include <vector>

namespace mqb::experts {

struct Held {   // counts of experts (under tp: of the card's halves)
  uint32_t card = 0;
  std::string_view source{};                 // how the residents were chosen (Tier::source)
  size_t resident = 0, all = 0;              // on the card for good, of every layer's
  size_t segments = 0, in_segments = 0;      // the K/V pool's segments, until it borrows them
  size_t lent = 0, kept = 0, tails = 0;      // the idle prompt scratch: all of it, what a prompt leaves in it ...
  uint32_t narrow = 0;                       // ... that reads none ahead, or is walked at so many rows
  size_t requests = 0, in_requests = 0;      // idle requests' own buffers
};

inline std::vector<std::string> lines(const Held& h) {
  const std::string card = std::format("experts, card {:d}: ", h.card);
  std::vector<std::string> out{std::format("{}{}{:d} of {:d} routed experts on it (f {:.3f})", card,
                                           h.source.empty() ? std::string() : std::string(h.source) + "; ", h.resident,
                                           h.all, h.all ? double(h.resident) / double(h.all) : 0.0)};
  if (h.segments)
    out.push_back(std::format("{}the K/V pool's {:d} segments hold {:d} more until the pool borrows them", card,
                              h.segments, h.in_segments));
  if (h.lent)
    out.push_back(std::format("{}the idle prompt scratch holds {:d} more between prompts (f {:.3f} -> {:.3f} while "
                              "decoding; {:d} of them stay through a prompt that reads none ahead, {:d} through one walked "
                              "at {:d} rows)", card, h.lent, double(h.resident) / double(h.all),
                              double(h.resident + h.lent) / double(h.all), h.kept, h.tails, h.narrow));
  if (h.requests)
    out.push_back(std::format("{}each idle request's own buffers hold {:d} more in all ({:d} requests; a request takes its "
                              "own back at its first call)", card, h.in_requests, h.requests));
  return out;
}

}  // namespace mqb::experts
