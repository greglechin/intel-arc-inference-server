// The Level Zero driver that is not there (l0/ze_null.h) under one, two and four cards, as a component's test uses it.
// No card.
//   - bytes: a copy of 3 MiB from the host to a card, on to every other card and back is what was sent, whole and in
//     rows with a pitch; a fill covers its range and no byte beside it; what a test writes in a kernel's place crosses
//   - a virtual range: a copy over the seam of two mapped parts lands in both, and the memory mapped elsewhere keeps it
//   - a hand-off card by card with memory words and with events: a card's copy runs only when the card before it has
//     given its signal
//   - a kernel in host code on every card: each sends its rows into the other cards' landings and adds up what it is
//     sent; the adding one polls its landings' counters, whichever card is submitted first, a round after the other
//   - a word and an event that never come: the lists behind it stand, a bounded wait returns false, those cards' bytes
//     stay as they were, and the word or event given by the host lets the lists go on
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <span>
#include <vector>

#include "check.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/error.h"
#include "l0/fence.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/queue.h"
#include "l0/sync_event.h"
#include "l0/virtual_memory.h"
#include "l0/ze_null.h"

namespace {
constexpr uint64_t kMs = 1'000'000;
constexpr size_t kBytes = size_t(3) << 20;   // past what the stand-in keeps of a copy by itself

std::vector<uint8_t> pattern(size_t n, uint32_t seed) {
  std::vector<uint8_t> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = uint8_t((i * 2654435761u + seed * 40503u) >> 13);
  return v;
}
std::vector<uint8_t> bytes(const void* p, size_t n) {
  std::vector<uint8_t> v(n);
  ze_null::read(p, v.data(), n);
  return v;
}

void moves(std::span<l0::Context* const> cards) {
  const uint32_t n = uint32_t(cards.size());
  std::vector<l0::Mem> mem;
  std::vector<l0::CmdList> lists;
  for (l0::Context* c : cards) {
    mem.emplace_back(*c, l0::MemKind::Device, n * kBytes);   // a landing for each card
    lists.push_back(l0::CmdList::immediate_copy(*c));
  }
  const auto landing = [&](uint32_t at, uint32_t from) { return mem[at].as<uint8_t>() + from * kBytes; };
  for (uint32_t r = 0; r < n; ++r) {
    const std::vector<uint8_t> sent = pattern(kBytes, r);
    lists[r].copy(landing(r, r), sent.data(), kBytes);
    for (uint32_t t = 0; t < n; ++t)
      if (t != r) lists[r].copy(landing(t, r), landing(r, r), kBytes);
  }
  for (uint32_t t = 0; t < n; ++t)
    for (uint32_t r = 0; r < n; ++r) CHECK(bytes(landing(t, r), kBytes) == pattern(kBytes, r));
  // back to the host by the engine's own way
  std::vector<uint8_t> back(kBytes);
  lists[n - 1].copy(back.data(), landing(n - 1, 0), kBytes);
  CHECK(back == pattern(kBytes, 0));

  // a fill: its range alone
  lists[0].fill(landing(0, 0) + 4096, 0x5a5a5a5a, kBytes / 2);
  std::vector<uint8_t> want = pattern(kBytes, 0);
  std::fill_n(want.begin() + 4096, kBytes / 2, uint8_t(0x5a));
  CHECK(bytes(landing(0, 0), kBytes) == want);

  // rows of 1000 bytes, 1536 apart on one side and 1024 on the other, written by the test where a kernel would
  if (n == 1) return;
  const std::vector<uint8_t> rows = pattern(1536 * 2000, 7);
  ze_null::write(landing(0, 0), rows.data(), rows.size());
  ze_copy_region_t box{};
  box.width = 1000, box.height = 2000, box.depth = 1;
  ZE_CHECK(zeCommandListAppendMemoryCopyRegion(lists[0].handle(), landing(n - 1, n - 1), &box, 1024, 0, landing(0, 0),
                                               &box, 1536, 0, nullptr, 0, nullptr));
  for (size_t y : {0, 1, 1999})
    CHECK(bytes(landing(n - 1, n - 1) + y * 1024, 1000) ==
          std::vector<uint8_t>(rows.begin() + y * 1536, rows.begin() + y * 1536 + 1000));
}

void ranges(l0::Context& card) {
  l0::ZeVm vm(card);
  const size_t page = vm.page_size(size_t(2) << 20);
  auto* va = static_cast<uint8_t*>(vm.reserve(3 * page));
  void *a = vm.create(page), *b = vm.create(page);
  vm.map(va, page, a);
  vm.map(va + page, page, b);
  l0::CmdList list = l0::CmdList::immediate_copy(card);
  const std::vector<uint8_t> sent = pattern(page, 3);
  list.copy(va + page / 2, sent.data(), page);   // half in each
  CHECK(bytes(va + page / 2, page) == sent);
  // the second part's memory at another address: the bytes are the memory's, not the address's
  vm.unmap(va + page, page);
  vm.map(va + 2 * page, page, b);
  CHECK(bytes(va + 2 * page, page / 2) == std::vector<uint8_t>(sent.begin() + page / 2, sent.end()));
  vm.unmap(va, page);
  vm.unmap(va + 2 * page, page);
  vm.destroy(a);
  vm.destroy(b);
  vm.release(va, 3 * page);
}

// Card r waits for signal r, takes card r - 1's bytes and signals card r + 1; the host gives card 0 its signal.
void hand_off(std::span<l0::Context* const> cards, bool words) {
  const uint32_t n = uint32_t(cards.size());
  const std::vector<const l0::Context*> all(cards.begin(), cards.end());
  std::vector<l0::Mem> mem;
  for (l0::Context* c : cards) mem.emplace_back(*c, l0::MemKind::Device, 256);
  l0::SyncEventPool pool(*cards[0], all, n + 1);
  if (words) pool.arrivals({cards.begin(), cards.end()});
  CHECK_EQ(pool.has_arrivals(), words);
  const std::vector<uint8_t> sent = pattern(256, 11), none(256);

  // `lost`: the card whose signal does not come; n: none
  const auto run = [&](uint32_t lost) {
    for (uint32_t i = 0; i <= n; ++i) pool.host_reset(i);
    pool.next_round();
    for (uint32_t r = 0; r < n; ++r) ze_null::write(mem[r].ptr(), r ? none.data() : sent.data(), 256);
    const auto kind = words ? ze_null::Signal::Word : ze_null::Signal::Event;
    if (lost < n) ze_null::lose(lost, kind, 1);
    std::vector<l0::CmdList> lists;
    for (l0::Context* c : cards) lists.push_back(l0::CmdList::immediate_async(*c));
    // the last card first: every list stands until its signal comes
    for (uint32_t r = n; r-- > 0;) {
      if (words && r > 0) pool.await(lists[r].handle(), r, r);
      else lists[r].wait_event(pool.handle(r));
      if (r > 0) lists[r].copy(mem[r].ptr(), mem[r - 1].ptr(), 256);
      if (words && r + 1 < n) pool.arrive(lists[r].handle(), r + 1, r + 1);
      else lists[r].barrier_signal(pool.handle(r + 1));
    }
    for (l0::CmdList& l : lists) CHECK(!l.host_synchronize(kMs));
    pool.host_signal(0);
    for (uint32_t r = 0; r < n; ++r) {
      const bool runs = r <= lost;
      CHECK_EQ(lists[r].host_synchronize(kMs), runs);
      CHECK(bytes(mem[r].ptr(), 256) == (runs ? sent : none));
    }
    if (lost >= n) {
      CHECK(pool.host_wait(n, kMs));
      return;
    }
    CHECK_EQ(ze_null::to_lose(lost, kind), 0u);
    CHECK(!pool.host_wait(n, kMs));
    // the way out: the host gives what did not come
    if (words) CHECK(pool.release_arrivals(kMs));
    for (uint32_t i = 0; i <= n; ++i) pool.host_signal(i);
    for (l0::CmdList& l : lists) CHECK(l.host_synchronize(kMs));
  };
  run(n);
  for (uint32_t lost = 0; lost + 1 < n; ++lost) run(lost);
  run(n);   // a loss is over once it has happened
}

template <class T>
T get(const void* p) {
  T v;
  ze_null::read(p, &v, sizeof v);
  return v;
}
template <class T>
void put(void* p, T v) {
  ze_null::write(p, &v, sizeof v);
}
// A card's memory: its own number, the round, the sum, then a landing {number, round} for every card.
void crossings(std::span<l0::Context* const> cards) {
  const uint32_t n = uint32_t(cards.size());
  const std::filesystem::path dir = std::filesystem::temp_directory_path() / "ze_null_cards_test";
  std::filesystem::create_directories(dir);
  for (const char* file : {"add_up.bin", "support_scratch_reserve.bin"}) std::ofstream(dir / file) << "add_up";
  // send(own, landing of this card in another card's memory)
  ze_null::kernel("send", [](const ze_null::Launch& l) {
    put(l.ptr(1), get<uint32_t>(l.ptr(0)));
    put(l.ptr(1) + 4, get<uint32_t>(l.ptr(0) + 4));
    return true;
  });
  // add(own, landings, cards, rank)
  ze_null::kernel("add", [](const ze_null::Launch& l) {
    const uint32_t round = get<uint32_t>(l.ptr(0) + 4), of = l.value<uint32_t>(2), rank = l.value<uint32_t>(3);
    uint32_t sum = get<uint32_t>(l.ptr(0));
    for (uint32_t c = 0; c < of; ++c) {
      if (c == rank) continue;
      if (get<uint32_t>(l.ptr(1) + 8 * c + 4) != round) return false;
      sum += get<uint32_t>(l.ptr(1) + 8 * c);
    }
    put(l.ptr(0) + 8, sum);
    return true;
  });
  std::vector<l0::Mem> mem;
  std::vector<l0::CmdList> lists;
  std::vector<std::unique_ptr<l0::Queue>> queues;
  std::vector<std::unique_ptr<l0::Fence>> fences;
  for (l0::Context* c : cards) mem.emplace_back(*c, l0::MemKind::Device, 64);
  for (uint32_t r = 0; r < n; ++r) {
    std::shared_ptr<l0::Module> mod = cards[r]->module((dir / "add_up.bin").string());
    lists.push_back(l0::CmdList::regular(*cards[r]));
    l0::Kernel send = mod->kernel("send"), add = mod->kernel("add");
    send.group_size(16);
    add.group_size(16);
    for (uint32_t t = 0; t < n; ++t) {
      if (t == r) continue;
      send.arg_ptr(0, mem[r].ptr());
      send.arg_ptr(1, mem[t].as<uint8_t>() + 16 + 8 * r);
      lists[r].launch(send, 1);
    }
    add.arg_ptr(0, mem[r].ptr());
    add.arg_ptr(1, mem[r].as<uint8_t>() + 16);
    add.arg<uint32_t>(2, n);
    add.arg<uint32_t>(3, r);
    lists[r].launch(add, 1);
    lists[r].close();
    queues.push_back(std::make_unique<l0::Queue>(*cards[r]));
    fences.push_back(std::make_unique<l0::Fence>(*queues[r]));
  }
  for (uint32_t round = 1; round <= 3; ++round) {
    uint32_t want = 0;
    for (uint32_t r = 0; r < n; ++r) {
      put(mem[r].ptr(), std::array<uint32_t, 3>{r + 10 * round, round, 0});
      want += r + 10 * round;
    }
    for (uint32_t i = 0; i < n; ++i) {
      const uint32_t r = (i + round) % n;   // another card first each round
      queues[r]->execute(lists[r], fences[r].get());
      if (i + 1 < n) CHECK(!fences[r]->wait_for(kMs));   // the last one lets all of them end
    }
    for (uint32_t r = 0; r < n; ++r) {
      CHECK(fences[r]->wait_for(kMs));
      CHECK_EQ(get<uint32_t>(mem[r].as<uint8_t>() + 8), want);
    }
  }
}
}  // namespace

int main() {
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens: a machine's card lock is not asked for
  ze_null::cards(4);
  ze_null::whole(true);
  ze_null::words(true);
  CHECK_EQ(l0::Context::gpu_count(), 4u);
  l0::Context first(0);
  std::vector<std::unique_ptr<l0::Context>> views;
  std::vector<l0::Context*> all{&first};
  for (uint32_t r = 1; r < 4; ++r) all.push_back(views.emplace_back(std::make_unique<l0::Context>(first, r)).get());
  for (uint32_t n : {1u, 2u, 4u}) {
    const std::span<l0::Context* const> cards(all.data(), n);
    moves(cards);
    ranges(*cards.back());
    hand_off(cards, false);
    hand_off(cards, true);
    crossings(cards);
    std::printf("ze_null_cards_test: %u card%s OK\n", n, n == 1 ? "" : "s");
  }
  return 0;
}
