// The order of the chunks in flight (mqb/prefill/order.h) from units' facts alone, for one to four lanes: every order keeps
// what the facts say, whatever they are; and where the units leave room for it, each crossing has another chunk's work
// beside it that takes as long. A cut everywhere is taken only where it is surely faster. Host only.
#include <array>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "mqb/prefill/order.h"
#include "mqb/prefill/order_rules.h"

namespace {

using mqb::prefill::Cuts;
using mqb::prefill::Order;
using mqb::prefill::Unit;
using mqb::prefill::test::Chunks;

constexpr uint64_t kUs = 60'000'000, kCopied = 8'600;   // a microsecond's multiply-adds, its bytes over the link

// Layers of a short unit and a long one, both of which send rows; the long one keeps scratch between its halves where it
// is cut. `ring`: a long one reads experts copied ahead.
std::vector<Unit> layers(uint32_t n, bool cut, bool ring = false, uint64_t size = 1) {
  std::vector<Unit> all;
  for (uint32_t l = 0; l < n; ++l) {
    const uint32_t before = 3 * l, own = 1u << (l % 2);
    all.push_back({.macs = 300 * size * kUs, .sends = 450 * size * kCopied, .reads = l % 2 ? before + 2 : 0, .leaves = before + 1, .writes = 4});
    const uint32_t ahead = ring ? l + 1 : 0;
    const Unit rest{.macs = 500 * size * kUs, .sends = 450 * size * kCopied, .reads = before + 3, .leaves = before + 3, .ahead = ahead, .writes = own};
    if (!cut) {
      all.push_back(rest);
      all.back().macs *= 2;
      continue;
    }
    all.push_back({.macs = 500 * size * kUs, .reads = before + 3, .leaves = before + 2, .ahead = ahead, .writes = own, .keeps = own});
    all.push_back(rest);
  }
  return all;
}

// A walk's chunks at each of the Cuts.
using Forms = std::array<Chunks, mqb::prefill::kCuts>;
Forms same(const Chunks& chunks) { return {chunks, chunks, chunks}; }
// The same units with twice the work: where these are the plain form, the other one is taken.
Chunks slow(Chunks chunks) {
  for (std::vector<Unit>& units : chunks)
    for (Unit& u : units) u.macs *= 2;
  return chunks;
}

// The plain order over the chunks, over them as the cut where rows cross, and the searched one.
void held(const Chunks& chunks, uint32_t lanes, const char* what) {
  for (const Forms& forms : {same(chunks), Forms{slow(chunks), chunks, chunks}, Forms{slow(chunks), slow(chunks), chunks}}) {
    const Order o = mqb::prefill::order(forms, lanes);
    const std::string why = mqb::prefill::test::problem(forms[size_t(o.cuts)], lanes, o.steps);
    if (!why.empty()) {
      std::fprintf(stderr, "%s, %zu chunks, %u lanes, cuts %u: %s\n", what, chunks.size(), lanes, uint32_t(o.cuts), why.c_str());
      std::exit(1);
    }
    CHECK(o.steps == mqb::prefill::order(forms, lanes).steps);
  }
}

// The share of the crossings, but for the first and last of each chunk, that have no work as long as the copy beside them.
double alone(const Chunks& chunks, const std::vector<uint32_t>& steps) {
  std::vector<size_t> at(chunks.size(), 0);
  std::vector<double> beside(chunks.size(), 0);
  uint32_t bare = 0, crossings = 0;
  for (const uint32_t c : steps) {
    const std::vector<Unit>& units = chunks[c];
    const size_t u = at[c]++;
    if (u > 6 && u + 6 < units.size() && units[u - 1].sends) {
      ++crossings;
      if (beside[c] < mqb::prefill::copy_us(units[u - 1])) ++bare;
    }
    for (size_t o = 0; o < chunks.size(); ++o)
      if (o != c) beside[o] += mqb::prefill::work_us(units[u]);
    beside[c] = 0;
  }
  return crossings ? double(bare) / crossings : 0;
}

void rule() {
  for (const uint32_t lanes : {1u, 2u, 3u, 4u})
    for (const uint32_t n : {1u, 2u, 3u, 4u, 7u})
      for (const bool cut : {false, true})
        for (const bool ring : {false, true}) {
          if (ring && n > lanes) continue;
          held(Chunks(n, layers(24, cut, ring)), lanes, "layers");
          Chunks mixed;   // a short last chunk that is not cut
          for (uint32_t c = 0; c < n; ++c) mixed.push_back(layers(24, cut && c + 1 < n, ring));
          held(mixed, lanes, "mixed layers");
        }
  // one lane: chunk after chunk
  const Order alone_in_lane = mqb::prefill::order(same(Chunks(2, layers(2, true))), 1);
  CHECK(alone_in_lane.steps == (std::vector<uint32_t>{0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1}));
}

void beside() {
  for (const bool ring : {false, true}) {
    const Chunks whole(2, layers(80, false, ring)), cut(2, layers(80, true, ring));
    const Order a = mqb::prefill::order(same(whole), 2), b = mqb::prefill::order(Forms{whole, whole, cut}, 2);
    CHECK(a.cuts == Cuts::None && b.cuts == Cuts::All);
    CHECK(b.us < (1 - mqb::prefill::kSure) * a.us);
    CHECK(alone(whole, a.steps) > 0.4);   // two crossings of four have the short unit alone
    CHECK(alone(cut, b.steps) < 0.05);
    CHECK(b.idle_us < 0.01 * b.us);
  }
  // more chunks in flight have work beside every copy without a cut: there is nothing to win, and none is taken
  for (const uint32_t lanes : {3u, 4u}) {
    const Chunks whole(lanes, layers(80, false)), cut(lanes, layers(80, true));
    const Order o = mqb::prefill::order(Forms{whole, whole, cut}, lanes);
    CHECK(o.cuts == Cuts::None && o.steps == mqb::prefill::order(same(whole), lanes).steps);
    CHECK(alone(whole, o.steps) < 0.05);
    CHECK(o.idle_us < 0.01 * o.us);
  }
  // nor for a chunk that has nobody to wait beside
  const Chunks whole(1, layers(80, false)), cut(1, layers(80, true));
  CHECK(mqb::prefill::order(Forms{whole, whole, cut}, 2).cuts == Cuts::None);
}

// Drawn facts: the rule finds an order and it keeps them.
void drawn() {
  std::mt19937 draw(7);
  for (uint32_t round = 0; round < 400; ++round) {
    const uint32_t lanes = 1 + draw() % 4, n = 1 + draw() % 6;
    const bool ring = n <= lanes && draw() % 2;
    Chunks chunks;
    for (uint32_t c = 0; c < n; ++c) {
      std::vector<Unit> units;
      const uint32_t count = 12 + draw() % 3;
      for (uint32_t u = 0; u < count; ++u) {
        const uint32_t bit = 1u << (draw() % 3);
        Unit unit{.macs = (1 + draw() % 900) * kUs, .sends = draw() % 3 ? (draw() % 900) * kCopied : 0, .reads = u + 1, .leaves = u + 1};
        unit.writes = bit | (draw() % 4 == 0 ? 1u << (draw() % 3) : 0);
        if (u + 1 < count && draw() % 3 == 0 && (u == 0 || units.back().keeps == 0)) unit.keeps = bit;
        if (ring && u % 3 == 2) unit.ahead = u / 3 + 1;
        units.push_back(unit);
      }
      chunks.push_back(std::move(units));
    }
    held(chunks, lanes, "drawn units");
    // and whatever else the facts allow goes on to the end
    for (uint32_t seed = 0; seed < 3; ++seed) CHECK(!mqb::prefill::test::allowed(chunks, lanes, seed).empty());
  }
}

void refusals() {
  const auto refused = [](const Chunks& chunks, uint32_t lanes) {
    try {
      mqb::prefill::order(same(chunks), lanes);
    } catch (const std::logic_error&) {
      return true;
    }
    return false;
  };
  CHECK(refused({{}}, 1));
  CHECK(refused({{Unit{.writes = 1, .keeps = 1}}}, 1));
  CHECK(refused(Chunks(3, layers(4, false, true)), 2));   // they wait for a chunk that has no lane yet
}

}  // namespace

int main() {
  rule();
  beside();
  drawn();
  refusals();
  std::printf("order_test OK\n");
  return 0;
}
