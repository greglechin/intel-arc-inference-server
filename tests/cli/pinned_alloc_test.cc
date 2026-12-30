// The prefix cache's memory (cli/host_adapters.h, PinnedAlloc) with l0::lock_host_memory() on, on the driver that is
// not there: its piece is locked, one given back to the system is unlocked, one taken again is locked again.
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

#include "check.h"
#include "cli/host_adapters.h"
#include "l0/context.h"
#include "l0/memory.h"

namespace {
size_t vm_locked() {
  std::ifstream status("/proc/self/status");
  for (std::string word; status >> word;)
    if (size_t kb = 0; word == "VmLck:" && status >> kb) return kb << 10;
  return 0;
}
}  // namespace

int main() {
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens: a machine's card lock is not asked for
  constexpr size_t kBytes = 16 * PinnedAlloc::kUnit;
  l0::Context card(0);
  l0::lock_host_memory();
  {
    PinnedAlloc a(card, kBytes);
    CHECK_EQ(a.held_bytes(), kBytes);
    CHECK_EQ(vm_locked(), kBytes);

    a.give_back(0);
    while (a.moving()) usleep(1000);
    CHECK_EQ(a.held_bytes(), size_t(0));
    CHECK_EQ(vm_locked(), size_t(0));
    CHECK_EQ(l0::host_lock().locked, size_t(0));

    while (!a.take_back()) usleep(1000);
    CHECK_EQ(a.held_bytes(), kBytes);
    CHECK_EQ(vm_locked(), kBytes);
    auto* const p = static_cast<uint8_t*>(a.alloc(kBytes));
    CHECK(p != nullptr);
    p[0] = p[kBytes - 1] = 1;
    a.free(p, kBytes);
  }
  CHECK_EQ(vm_locked(), size_t(0));
  std::puts("pinned_alloc_test: OK");
  return 0;
}
