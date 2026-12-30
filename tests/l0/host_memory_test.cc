// l0::MemKind::Host and HostLocked, the memory of the prefix cache and of the n-gram table: one allocation of the first
// card's context is read and written by copies on every card, and read by a kernel through a pointer table (indirect
// access, the PLE gather's way). Both cards when two are visible (nothing else on them), else card 0. The locked half
// needs a memlock limit of 8 MiB, the usual default.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>
#include "check.h"
#include "kernels/kernels.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"

namespace {
constexpr size_t kBytes = size_t(4) << 20;

void check(l0::Context& c0, l0::Context* c1, l0::MemKind kind, const char* what) {
  const uint32_t cards = c1 ? 2 : 1;
  l0::Mem host(c0, kind, kBytes), saved(c0, kind, kBytes);
  CHECK_EQ(l0::host_lock().locked, kind == l0::MemKind::HostLocked ? 2 * kBytes : 0);
  auto* w = host.as<uint32_t>();
  for (size_t i = 0; i < kBytes / 4; ++i) w[i] = uint32_t(i * 2654435761u);

  for (uint32_t card = 0; card < cards; ++card) {
    l0::Context& c = card == 0 ? c0 : *c1;
    l0::CmdList imm = l0::CmdList::immediate(c);
    l0::Mem dev(c, l0::MemKind::Device, kBytes);
    std::memset(saved.ptr(), 0, kBytes);
    imm.copy(dev.ptr(), host.ptr(), kBytes);
    imm.copy(saved.ptr(), dev.ptr(), kBytes);
    CHECK_EQ(std::memcmp(saved.ptr(), w, kBytes), 0);

    l0::Module mod(c, kernels::path("support_host_read"));
    l0::Kernel k = mod.kernel("support_host_read");
    l0::Mem table(c, l0::MemKind::Shared, 64);
    l0::Mem out(c, l0::MemKind::Shared, 16 * 4);
    table.as<uint64_t>()[0] = reinterpret_cast<uint64_t>(host.ptr());
    k.arg_ptr(0, table.ptr());
    k.arg_ptr(1, out.ptr());
    k.indirect_host();
    k.group_size(16);
    imm.launch(k, 1);
    for (uint32_t i = 0; i < 16; ++i) CHECK_EQ(out.as<uint32_t>()[i], w[i * 1024]);
    std::printf("card %u: copies and an indirect kernel read of %s OK\n", card, what);
  }
}
}  // namespace

int main() {
  l0::Context c0(0);
  std::unique_ptr<l0::Context> c1;
  if (l0::Context::gpu_count() >= 2) c1 = std::make_unique<l0::Context>(c0, 1);
  check(c0, c1.get(), l0::MemKind::Host, "host memory");
  l0::lock_host_memory();
  check(c0, c1.get(), l0::MemKind::HostLocked, "locked host memory");
  std::puts("host_memory_test OK");
  return 0;
}
