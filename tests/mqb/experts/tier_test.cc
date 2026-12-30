// The routed experts' placement (src/mqb/experts/tier.h) on shapes of its own: the count a layer the room holds beside
// the read ahead's two buffers, layers held whole first, the fill by a routing profile and without, the test
// placements, two cards of different room, and the K/V pool's segments out of the room. Host arithmetic.
#include <array>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "mqb/experts/lines.h"
#include "mqb/experts/tier.h"

namespace {
using namespace mqb::experts;

constexpr uint32_t kLayers = 6, kExperts = 32;
constexpr size_t kEach = 1000;   // an expert of a layer

// `first`: how many of the layers are held whole first, their experts 600 bytes each.
Budget budget(std::initializer_list<size_t> rooms, uint32_t first = 0) {
  Budget b;
  b.experts = kExperts;
  for (uint32_t l = 0; l < kLayers; ++l) b.first.push_back(l < first);
  const size_t whole = first * size_t(600);
  for (const size_t room : rooms) b.add(room + 500, 500, whole + (kLayers - first) * kEach, whole, kEach);
  return b;
}

void rooms() {
  for (size_t bytes = 0; bytes <= 2 * kLayers * kExperts * kEach; bytes += 777) {
    const Budget b = budget({bytes});
    const Budget::Card& c = b.cards[0];
    CHECK_EQ(c.other, size_t(500));
    const uint32_t n = held(c.room, kExperts, false);
    const auto takes = [](size_t k) { return kLayers * k * kEach + 2 * (kExperts - k) * kEach; };
    if (takes(0) > bytes) {   // not even the two buffers of a whole layer
      CHECK(c.room.bytes == 0 && n == 0 && c.ahead == kExperts * kEach && !all_held(b));
      continue;
    }
    CHECK_EQ(c.ahead, ahead_buffer(kExperts, n, kEach));
    CHECK(c.room.bytes + 2 * c.ahead == bytes && takes(n) <= bytes);
    CHECK(n == kExperts || takes(n + 1) > bytes);   // the largest count
    CHECK_EQ(all_held(b), n == kExperts);
  }
}

void layers_first() {
  const size_t whole = 2 * size_t(600) * kExperts;
  const Budget b = budget({whole + 4 * 10 * kEach + 2 * 22 * kEach}, 2);
  const Tier t = fill(b, 0, nullptr);
  CHECK(t.n_vram(0) == kExperts && t.n_vram(1) == kExperts && t.n_vram(2) == 10 && t.n_vram(5) == 10);
  CHECK_EQ(b.cards[0].ahead, size_t(22) * kEach);
  // a room that does not take them whole: the same count everywhere
  const Tier few = fill(budget({6 * (2 * size_t(600) + 4 * kEach) + 2 * 26 * kEach}, 2), 0, nullptr);
  CHECK(few.n_vram(0) == 6 && few.n_vram(5) == 6);
  // in any room, whatever number of layers is held first: a buffer holds every miss of every layer
  for (uint32_t first = 0; first <= kLayers; ++first)
    for (size_t bytes = 2 * kExperts * kEach; bytes <= 2 * kLayers * kExperts * kEach; bytes += 777) {
      const Budget at = budget({bytes}, first);
      const Budget::Card& c = at.cards[0];
      CHECK_EQ(c.room.bytes + 2 * c.ahead, bytes);
      for (const uint8_t whole : at.first)
        CHECK(c.ahead >= ahead_buffer(kExperts, held(c.room, kExperts, whole), kEach));
    }
}

void fills() {
  const Budget b = budget({kLayers * 12 * kEach + 2 * 20 * kEach});
  std::vector<uint32_t> counts(size_t(kLayers) * kExperts, 7);
  for (uint32_t l = 0; l < kLayers; ++l) counts[size_t(l) * kExperts + 30] = 9;   // expert 30 the most routed
  const Tier t = fill(b, 0, &counts);
  for (uint32_t l = 0; l < kLayers; ++l) {
    CHECK_EQ(t.n_vram(l), 12u);
    CHECK(t.resident(l, 30) && t.resident(l, 0) && t.resident(l, 10) && !t.resident(l, 11));
    CHECK(t.rank[size_t(l) * kExperts] == 30 && t.rank[size_t(l) * kExperts + 1] == 0);
  }
  CHECK(!t.all() && whole(kLayers, kExperts).all());
  CHECK_EQ(t.host_bytes([](uint32_t l) { return l == 0 ? size_t(1) : kEach; }), 20 + 5 * 20 * kEach);
  CHECK(t.share(counts) > t.share({}) && t.share({}) == 12.0 / kExperts);
  const Tier by_id = fill(b, 0, nullptr);
  CHECK(by_id.resident(3, 11) && !by_id.resident(3, 12) && by_id.n_vram(3) == 12);

  const auto forced = [&](const char* how) { return fill(b, 0, &counts, how); };
  CHECK(forced("all").all() && forced("none").share({}) == 0.0 && forced("all").rank.empty());
  CHECK(forced("random:0.5:7").vram == forced("random:0.5:7").vram && forced("random:0.5:7").n_vram(0) == kExperts / 2);
  CHECK(forced("random:0.5:7").vram != forced("random:0.5:8").vram);
  CHECK(!forced("adversarial").resident(0, 30) && forced("adversarial").n_vram(0) == 12);
  bool refused = false;
  try {
    forced("half");
  } catch (const std::invalid_argument& e) {
    refused = std::string(e.what()).contains("all, none, random");
  }
  CHECK(refused);

  // two cards: the smaller one's set is a part of the other's
  const Budget two = budget({kLayers * 12 * kEach + 2 * 20 * kEach, kLayers * 9 * kEach + 2 * 23 * kEach});
  const Tier a = fill(two, 0, &counts), c = fill(two, 1, &counts);
  CHECK(a.vram == t.vram && c.n_vram(0) == 9);
  for (size_t i = 0; i < a.vram.size(); ++i) CHECK(a.vram[i] >= c.vram[i]);
}

void segments() {
  const std::array<size_t, 1> seg{3 * kEach};
  const size_t streamed = 2 * kExperts * kEach, every = kLayers * kExperts * kEach;
  // experts already in host memory: down to the two buffers of a whole layer
  const Budget b = budget({streamed + 10 * kEach});
  CHECK_EQ(most_segments(b, seg, 100, 0), 3u);
  CHECK_EQ(most_segments(b, seg, 2, 0), 2u);
  const Budget less = with_segments(b, seg, 3);
  CHECK(less.cards[0].segments == 9 * kEach && less.cards[0].room.bytes + 2 * less.cards[0].ahead == streamed + kEach);
  // every expert on the card: only what is left over, or `least` with experts leaving
  const Budget all = budget({every + 7 * kEach});
  CHECK(all_held(all) && most_segments(all, seg, 100, 0) == 2 && most_segments(all, seg, 100, 9) == 9);
  CHECK(all_held(with_segments(all, seg, 2)) && !all_held(with_segments(all, seg, 9)));
  CHECK_EQ(most_segments(all, std::array<size_t, 1>{0}, 100, 9), 0u);
}

void times() {
  // resident experts are read at the card's rate, the others over the link, and faster where the CPU takes a share
  CHECK(token_ms(0, size_t(1e9), 1.0, false) == token_ms(size_t(1e9), 0, 0.0, false));
  CHECK(token_ms(0, size_t(1e9), 0.5, false) > token_ms(0, size_t(1e9), 0.5, true));
  CHECK(token_ms(0, size_t(1e9), 0.5, true) > token_ms(0, size_t(1e9), 1.0, true));
}
}  // namespace

// What a start says of a card's experts.
void says() {
  using Lines = std::vector<std::string>;
  CHECK(lines({.card = 1, .source = "id order", .resident = 20, .all = 80}) ==
        Lines{"experts, card 1: id order; 20 of 80 routed experts on it (f 0.250)"});
  CHECK(lines({.resident = 20, .all = 80, .segments = 4, .in_segments = 8, .lent = 20, .kept = 12, .tails = 6,
               .narrow = 4096, .requests = 8, .in_requests = 5}) ==
        (Lines{"experts, card 0: 20 of 80 routed experts on it (f 0.250)",
               "experts, card 0: the K/V pool's 4 segments hold 8 more until the pool borrows them",
               "experts, card 0: the idle prompt scratch holds 20 more between prompts (f 0.250 -> 0.500 while decoding; "
               "12 of them stay through a prompt that reads none ahead, 6 through one walked at 4096 rows)",
               "experts, card 0: each idle request's own buffers hold 5 more in all (8 requests; a request takes its own "
               "back at its first call)"}));
}

int main() {
  rooms();
  layers_first();
  fills();
  segments();
  times();
  says();
  std::printf("experts_tier_test: ok\n");
  return 0;
}
