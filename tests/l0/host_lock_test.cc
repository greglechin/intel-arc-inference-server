// l0::MemKind::HostLocked on the driver that is not there (tests/l0/ze_null.h):
//   - not asked for, it is a Host allocation: the driver's own memory, nothing locked
//   - lock_host_memory() raises the memlock limit's soft value to the hard one; from then on the driver is handed the
//     process's own pages, aligned as asked, locked for as long as the allocation lives, and in no child
//   - a driver that does not take them, or a memlock limit without room for them: a Host allocation, counted as not
//     locked
// Small sizes: a container's memlock limit is 8 MiB unless it is given another.
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <optional>
#include <string>

#include "check.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "l0/ze_null.h"

namespace {
constexpr size_t kBytes = size_t(1) << 20, kAlign = size_t(2) << 20;

size_t vm_locked() {
  std::ifstream status("/proc/self/status");
  for (std::string word; status >> word;)
    if (size_t kb = 0; word == "VmLck:" && status >> kb) return kb << 10;
  return 0;
}
// A HostLocked allocation, and that it is what `locked` says: in the driver's record, the kernel's and l0's own.
l0::Mem made(l0::Context& c, bool locked) {
  const size_t vm = vm_locked();
  const l0::HostLock before = l0::host_lock();
  ze_null::clear();
  l0::Mem m(c, l0::MemKind::HostLocked, kBytes, kAlign);
  const std::string line = ze_null::stream(UINT32_MAX);
  CHECK(line.starts_with("alloc host") && line.contains(" " + std::to_string(kBytes)));
  CHECK_EQ(line.contains("of the caller's"), locked);
  CHECK_EQ(reinterpret_cast<uintptr_t>(m.ptr()) % kAlign, uintptr_t(0));
  CHECK_EQ(l0::bytes_behind(c, l0::at(m, 64)), kBytes - 64);
  CHECK_EQ(vm_locked() - vm, locked ? kBytes : 0);
  CHECK_EQ(l0::host_lock().locked - before.locked, locked ? kBytes : 0);
  CHECK_EQ(l0::host_lock().plain - before.plain, locked ? 0 : kBytes);
  return m;
}
void nothing_left() {
  CHECK_EQ(vm_locked(), size_t(0));
  CHECK_EQ(l0::host_lock().locked + l0::host_lock().plain, size_t(0));
}
}  // namespace

int main() {
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens: a machine's card lock is not asked for
  l0::Context card(0);
  { const l0::Mem m = made(card, false); }
  nothing_left();

  rlimit r{};
  CHECK_EQ(getrlimit(RLIMIT_MEMLOCK, &r), 0);
  const rlim_t hard = r.rlim_max;
  r.rlim_cur = 0;
  CHECK_EQ(setrlimit(RLIMIT_MEMLOCK, &r), 0);
  l0::lock_host_memory();
  CHECK_EQ(l0::host_lock().limit, hard == RLIM_INFINITY ? SIZE_MAX : size_t(hard));
  {
    l0::Mem m = made(card, true);
    m.as<uint8_t>()[kBytes - 1] = 7;
    const pid_t child = fork();
    if (child == 0) _exit(msync(m.ptr(), kBytes, MS_ASYNC) == -1 && errno == ENOMEM ? 0 : 1);   // no such range there
    int status = 0;
    waitpid(child, &status, 0);
    CHECK_EQ(status, 0);
    // the lock goes with the allocation: to another object, and away with the last
    std::optional<l0::Mem> other(std::move(m));
    CHECK_EQ(vm_locked(), kBytes);
    CHECK_EQ(int(other->as<uint8_t>()[kBytes - 1]), 7);
    const l0::Mem more = made(card, true);
    other.reset();
    CHECK_EQ(vm_locked(), kBytes);
  }
  nothing_left();

  ze_null::refuse_theirs(true);
  { const l0::Mem m = made(card, false); }
  ze_null::refuse_theirs(false);
  nothing_left();

  // room for one of two
  r.rlim_cur = r.rlim_max = kBytes + kBytes / 2;
  CHECK_EQ(setrlimit(RLIMIT_MEMLOCK, &r), 0);
  l0::lock_host_memory();
  CHECK_EQ(l0::host_lock().limit, kBytes + kBytes / 2);
  void* const past = mmap(nullptr, 2 * kBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  const bool privileged = mlock(past, 2 * kBytes) == 0;   // CAP_IPC_LOCK: no limit holds
  munmap(past, 2 * kBytes);
  if (privileged) {
    std::puts("host_lock_test: this process may lock past its memlock limit; a limit too small is not checked");
  } else {
    const l0::Mem one = made(card, true), two = made(card, false);
  }
  nothing_left();
  std::puts("host_lock_test: OK");
  return 0;
}
