// The check of card memory that is written once (l0/written_once.h) on the driver that is not there: loaded buffers by
// their own sums, experts lent to a prompt's scratch by the host's copy. A byte that changes is found and named, memory a
// prompt has taken back or that was freed is not looked at.
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "check.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "l0/written_once.h"
#include "l0/ze_null.h"
#include "mqb/experts/lend.h"

namespace {
namespace once = l0::written_once;

void poke(l0::Context& card, void* at, size_t off) {
  const uint8_t other = 0xA5;
  l0::CmdList::immediate(card).copy(static_cast<uint8_t*>(at) + off, &other, 1);
}

void loaded(l0::Context& card, l0::Context& second) {
  std::vector<uint8_t> bytes(once::kBlock + 100, 7);
  auto a = std::make_unique<l0::Mem>(card, l0::MemKind::Device, bytes.size());
  l0::Mem b(second, l0::MemKind::Device, bytes.size());
  l0::CmdList::immediate(card).copy(a->ptr(), bytes.data(), bytes.size());
  l0::CmdList::immediate(second).copy(b.ptr(), bytes.data(), bytes.size());
  once::landed(card, "a", a->ptr(), a->size());
  once::landed(second, "b", b.ptr(), b.size());
  const once::Seen first = once::check();
  CHECK(!first.damage && first.compared == 0 && first.first == 2 * bytes.size());
  const once::Seen same = once::check();
  CHECK(!same.damage && same.compared == 2 * bytes.size() && same.first == 0);
  poke(second, b.ptr(), once::kBlock + 50);
  const once::Seen seen = once::check();
  CHECK(seen.damage && seen.damage->card == 1 && seen.damage->name == "b");
  CHECK(seen.damage->offset == once::kBlock && seen.damage->bytes == 100 && seen.damage->of == bytes.size());
  l0::CmdList::immediate(second).copy(b.ptr(), bytes.data(), bytes.size());
  CHECK(!once::check().damage);
  a.reset();
  CHECK_EQ(once::check().compared, bytes.size());
}

void lent(l0::Context& card) {
  using namespace mqb::experts;
  constexpr uint32_t kLayers = 2, kExperts = 4;
  constexpr size_t kUp = 768, kDown = 256;
  l0::Mem host(card, l0::MemKind::Host, kLayers * kExperts * (kUp + kDown));
  for (size_t i = 0; i < host.size(); ++i) host.as<uint8_t>()[i] = uint8_t(i * 31 + i / 256);
  std::vector<uint64_t> rows(kLayers * 2 * kExperts);
  for (uint32_t l = 0; l < kLayers; ++l)
    for (uint32_t e = 0; e < kExperts; ++e) {
      auto* const at = host.as<uint8_t>() + (l * kExperts + e) * (kUp + kDown);
      rows[(l * 2) * kExperts + e] = reinterpret_cast<uint64_t>(at);
      rows[(l * 2 + 1) * kExperts + e] = reinterpret_cast<uint64_t>(at + kUp);
    }
  l0::Mem table(card, l0::MemKind::Device, rows.size() * 8);
  l0::CmdList::immediate(card).copy(table.ptr(), rows.data(), table.size());
  Part part;
  part.shape = {.experts = kExperts, .per_row = 1};
  part.layers.assign(kLayers, Layer{.host = {.base = host.as<std::byte>()}, .gate_up = kUp, .down = kDown});
  part.table = table.ptr();
  Tier tier;
  tier.experts = kExperts;
  tier.vram.assign(kLayers * kExperts, uint8_t(0));
  for (uint32_t i = 0; i < kLayers * kExperts; ++i) tier.rank.push_back(uint16_t(i % kExperts));
  // a narrow walk writes the buffer's first page: what lies behind it stays lent through one
  l0::Mem scratch(card, l0::MemKind::Device, 4096 + 2 * (kUp + kDown), 4096);
  l0::CmdList list = l0::CmdList::immediate_copy(card);
  Lend lend(card, part, tier, {.narrow = 32, .wide = 64},
            tail_regions({{&scratch, 4096, scratch.size(), "scratch"}}, {{scratch.ptr(), scratch.size()}}), list.handle(), {}, 0);
  lend.fill_now();
  const size_t whole = 6 * (kUp + kDown) + table.size();   // four experts in the first page, two behind it
  once::Seen seen = once::check();
  CHECK(!seen.damage);
  CHECK_EQ(seen.compared, whole);

  poke(card, scratch.ptr(), 4096 + 10);
  seen = once::check();
  CHECK(seen.damage && seen.damage->offset == 10 && seen.damage->bytes == 1 && seen.damage->of == kUp);
  CHECK(seen.damage->name == "layer 0's expert 0, its gate and up, lent scratch from byte 4096");
  CHECK(seen.damage->text() == "card 0: layer 0's expert 0, its gate and up, lent scratch from byte 4096, bytes 10 to 11 of 768");

  // a prompt takes the first page: what it writes there is its own
  l0::CmdList::immediate(card).copy(static_cast<uint8_t*>(scratch.ptr()) + 4096, reinterpret_cast<const void*>(rows[0]), kUp);
  CHECK(lend.reclaim(false, 32));
  poke(card, scratch.ptr(), 100);
  seen = once::check();
  CHECK(!seen.damage);
  CHECK_EQ(seen.compared, 2 * (kUp + kDown) + table.size());
  poke(card, table.ptr(), 9);
  seen = once::check();
  CHECK(seen.damage && seen.damage->name == "the experts' addresses");
}
}  // namespace

int main() {
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens
  ze_null::cards(2);
  ze_null::whole(true);
  once::set("1");
  l0::Context first(0), second(first, 1);
  loaded(first, second);
  lent(first);
  once::set("0");
  std::vector<uint8_t> bytes(64);
  once::landed(first, "off", bytes.data(), bytes.size());
  CHECK(!once::check().damage && once::check().compared == 0);
  return 0;
}
