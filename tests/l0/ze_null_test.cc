// The Level Zero driver that is not there (tests/l0/ze_null.h), through the engine's own wrappers: two cards with no
// card in the machine, and the text of what was asked of them.
//   - card memory is named by card and order, and a pointer into it is written as name + offset
//   - a recorded list's commands are written once, when it is closed; each submission names the list and digests the
//     host-readable memory the list reads, so a changed control block shows in the second submission's line
//   - a copy between host-readable ends is carried out, an immediate list's at once
//   - a small copy into card memory comes back from it, and an entry with an answer leaves it at every submission
//   - a list that waits for an event runs when the host signals it, with the memory as it is then
//   - what is submitted to an engine runs behind what waits there, by whichever list it came; the other engine goes on
//   - a call that waits behind an event its own thread would have to signal ends the program with one line that says
//     so; one that another thread signals ends when it does
//   - silent, a submission and an immediate copy run without a line and without an allocation
//   - each card has its own stream: what card 1 was asked is not in card 0's
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <new>
#include <string>
#include <thread>

#include "check.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/fence.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/queue.h"
#include "l0/sync_event.h"
#include "l0/ze_null.h"

namespace {
size_t g_news = 0;
}  // namespace
void* operator new(size_t n) {
  ++g_news;
  if (void* p = std::malloc(n)) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }

namespace {
bool has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }
size_t count(const std::string& text, const std::string& part) {
  size_t n = 0;
  for (size_t at = text.find(part); at != std::string::npos; at = text.find(part, at + 1)) ++n;
  return n;
}
// What `f` says on stderr where it ends the program, tried in a process of its own.
template <class F>
std::string last_words(F&& f) {
  int ends[2];
  CHECK_EQ(pipe(ends), 0);
  const pid_t child = fork();
  if (child == 0) {
    dup2(ends[1], 2);
    prctl(PR_SET_DUMPABLE, 0);   // its end is the wanted one: no core file
    f();
    _exit(0);
  }
  close(ends[1]);
  std::string said;
  char part[512];
  for (ssize_t n; (n = read(ends[0], part, sizeof part)) > 0;) said.append(part, size_t(n));
  close(ends[0]);
  int status = 0;
  waitpid(child, &status, 0);
  CHECK(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT);
  return said;
}

// Work behind a submission that waits for the host.
void order(l0::Context& c) {
  l0::Mem mem(c, l0::MemKind::Device, 64);
  l0::SyncEvent go(c, {&c});
  l0::CmdList gate = l0::CmdList::regular(c);
  gate.wait_event(go.handle());
  gate.close();
  l0::Queue q(c);
  l0::Fence f(q);
  l0::CmdList now = l0::CmdList::immediate(c), later = l0::CmdList::immediate_async(c), copy = l0::CmdList::immediate_copy(c);
  const uint32_t one = 1, two = 2;
  uint32_t back = 0;
  now.copy(mem.ptr(), &one, 4);
  go.host_reset();
  q.execute(gate, &f);
  later.copy(mem.ptr(), &two, 4);   // another list, the same engine: behind the gate
  CHECK(!later.host_synchronize(1000));
  copy.copy(&back, mem.ptr(), 4);   // the copy engine is free
  copy.host_synchronize();
  CHECK_EQ(back, one);

  // the thread that opens the gate asks for something behind it
  const std::string why = "ze_null: deadlock on card 0's compute engine: c0.L";
  const auto stuck = [&](const std::string& said, const std::string& call) {
    if (said.starts_with(why) && has(said, " waits there for the event P") && has(said, call) && count(said, "\n") == 1) return;
    std::fprintf(stderr, "said \"%s\", not a deadlock in %s\n", said.c_str(), call.c_str());
    std::exit(1);
  };
  stuck(last_words([&] { now.copy(&back, mem.ptr(), 4); }), ": copy host <- c0.dev");
  stuck(last_words([&] { later.host_synchronize(); }), "zeCommandListHostSynchronize of c0.I");
  stuck(last_words([&] { q.synchronize(); }), "zeCommandQueueSynchronize of c0.Q");
  stuck(last_words([&] { f.wait_for(30'000'000'000); }), "zeFenceHostSynchronize of c0.Q");
  ze_null::silent(true);
  stuck(last_words([&] { now.copy(&back, mem.ptr(), 4); }), "a command of c0.I");
  ze_null::silent(false);
  go.host_signal();
  f.wait();
  later.host_synchronize();
  now.copy(&back, mem.ptr(), 4);
  CHECK_EQ(back, two);

  // another thread opens it: the call waits for that
  l0::SyncEvent theirs(c, {&c});
  l0::CmdList held = l0::CmdList::regular(c);
  held.wait_event(theirs.handle());
  held.close();
  q.execute(held, &f);
  std::thread other([&] {
    usleep(20'000);   // the call below stands by then
    theirs.host_signal();
  });
  back = 0;
  now.copy(&back, mem.ptr(), 4);
  CHECK_EQ(back, two);
  f.wait();
  other.join();
}
}  // namespace

int main() {
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens: a machine's card lock is not asked for
  setenv("B70_NULL_ANSWERS", "step/3:0.0@0=0.0+0.1;step/3:0.2@3=7;step:0.3=7", 1);
  ze_null::cards(2);
  CHECK_EQ(l0::Context::gpu_count(), 2u);
  l0::Context c0(0);
  l0::Context c1(c0, 1);

  // a binary is any bytes: the driver that is not there compiles nothing
  const std::filesystem::path dir = std::filesystem::temp_directory_path() / "ze_null_test";
  std::filesystem::create_directories(dir);
  std::ofstream(dir / "support_scratch_reserve.bin") << "scratch";
  std::ofstream(dir / "step.bin") << "step";

  l0::Mem rows(c0, l0::MemKind::Device, 4096);
  l0::Mem control(c0, l0::MemKind::Shared, 64);
  l0::Mem peer(c1, l0::MemKind::Device, 4096);
  std::memset(control.ptr(), 0, control.size());

  std::shared_ptr<l0::Module> mod = c0.module((dir / "step.bin").string());
  l0::Kernel k = mod->kernel("step");
  k.arg_ptr(0, control.ptr());
  k.arg_ptr(1, rows.as<uint8_t>() + 128);
  k.arg<uint32_t>(2, 7);
  k.group_size(16);

  l0::CmdList list = l0::CmdList::regular(c0);
  list.launch(k, 3);
  list.close();
  l0::Queue q(c0);
  l0::Fence f(q);
  ze_null::mark("step 0");
  q.execute(list, &f);
  f.wait();
  control.as<uint32_t>()[0] = 1;
  ze_null::mark("step 1");
  q.execute(list, &f);
  f.wait();

  // card 1: a copy from the other card's memory; card 0: one from the host into shared memory, carried out
  l0::CmdList imm1 = l0::CmdList::immediate(c1);
  imm1.copy(peer.ptr(), rows.ptr(), 4096);
  const uint32_t word = 0x01020304;
  l0::CmdList imm0 = l0::CmdList::immediate(c0);
  imm0.copy(control.as<uint32_t>() + 1, &word, sizeof word);
  CHECK_EQ(control.as<uint32_t>()[1], word);

  // the alignment asked for, above a page too
  l0::Mem aligned(c0, l0::MemKind::Host, 100, size_t(2) << 20);
  CHECK_EQ(reinterpret_cast<uintptr_t>(aligned.ptr()) % (size_t(2) << 20), uintptr_t(0));
  // what a small copy leaves in card memory comes back from it
  uint32_t back = 0;
  imm0.copy(rows.as<uint8_t>() + 256, &word, sizeof word);
  imm0.copy(&back, rows.as<uint8_t>() + 256, sizeof back);
  CHECK_EQ(back, word);
  // a table of addresses is written down by the allocations it names, not by where they lie in this process
  const std::array<uint64_t, 5> table = {uint64_t(uintptr_t(rows.ptr())), uint64_t(uintptr_t(rows.ptr())) + 64,
                                         uint64_t(uintptr_t(rows.ptr())) + 128, 0,
                                         uint64_t(uintptr_t(peer.ptr())) + 8};
  imm0.copy(rows.as<uint8_t>() + 512, table.data(), sizeof table);
  // ids of which two side by side look like an address are no table
  const std::array<uint64_t, 5> ids = {table[0], 1, 2, 3, 4};
  imm0.copy(rows.as<uint8_t>() + 1024, ids.data(), sizeof ids);
  // an entry with an answer: word 0 of the launch's first argument grows by its word 1 at each submission
  control.as<uint32_t>()[0] = 5;
  q.execute(list, &f);
  f.wait();
  q.execute(list, &f);
  f.wait();
  CHECK_EQ(control.as<uint32_t>()[0], 5 + 2 * word);
  CHECK_EQ(control.as<uint32_t>()[2], 0u);   // asks for more than 3 groups: the list launches 3
  CHECK_EQ(control.as<uint32_t>()[3], 0u);   // the entry's answer by its number of arguments goes first
  // a list that waits for the host's signal: nothing of it runs before, and it reads what the host wrote until then
  l0::SyncEvent go(c0, {&c0});
  l0::CmdList beside = l0::CmdList::immediate_async(c0);
  l0::CmdList held = l0::CmdList::regular(c0);
  ZE_CHECK(zeCommandListAppendWaitOnEvents(held.handle(), 1, std::array{go.handle()}.data()));
  held.launch(k, 3);
  held.close();
  control.as<uint32_t>()[0] = 1;
  q.execute(held, &f);
  CHECK(!f.wait_for(1000));
  CHECK_EQ(control.as<uint32_t>()[0], 1u);
  CHECK(has(ze_null::stream(0), "[c0.L1] fence has not run"));
  beside.launch(k, 1);   // written, and run, behind the submission that stands
  control.as<uint32_t>()[0] = 9;
  go.host_signal();
  f.wait();
  CHECK_EQ(control.as<uint32_t>()[0], 9 + 2 * word);   // the submission, then the launch behind it
  // its line stands where it was submitted, with what the control block held when it ran
  control.as<uint32_t>()[0] = 9;
  imm0.launch(k, 1);
  const auto digest_behind = [](const std::string& s, size_t at) {
    at = s.find("c0.shared0=", at) + 11;
    return s.substr(at, 16);
  };
  const std::string held_stream = ze_null::stream(0);
  const size_t submitted = held_stream.find("submit c0.Q0 [c0.L1]");
  CHECK(!has(held_stream, "has not run"));
  CHECK(held_stream.find("c0.I2: launch", submitted) != std::string::npos);
  CHECK_EQ(digest_behind(held_stream, submitted), digest_behind(held_stream, held_stream.rfind("c0.I1: launch")));
  // silent: the step still runs, nothing is written and nothing allocated
  const std::string before = ze_null::record();
  ze_null::silent(true);
  const size_t news = g_news;
  q.execute(list, &f);
  f.wait();
  imm0.copy(control.as<uint32_t>(), &word, sizeof word);
  CHECK_EQ(g_news, news);
  ze_null::silent(false);
  CHECK_EQ(control.as<uint32_t>()[0], word);
  CHECK(ze_null::record() == before);

  const std::string s0 = ze_null::stream(0), s1 = ze_null::stream(1);
  CHECK(has(s0, "alloc c0.dev0 4096"));
  CHECK(has(s0, "alloc c0.shared0 64"));
  CHECK(has(s1, "alloc c1.dev0 4096"));
  // a recorded list is written once, the pointers by name, the value as its bytes; the held list launches the same
  CHECK_EQ(count(s0, ":step gs=16,1,1 n=3,1,1 [0=c0.shared0+0 1=c0.dev0+128 2=07000000]"), size_t(2));
  // two submissions of one list, the control block read differently
  CHECK_EQ(count(s0, "submit c0.Q0 [c0.L0] fence reads c0.shared0="), size_t(4));
  const size_t a = s0.find("submit c0.Q0"), b = s0.find("submit c0.Q0", a + 1);
  CHECK(s0.substr(a, s0.find('\n', a) - a) != s0.substr(b, s0.find('\n', b) - b));
  CHECK(s0.find("-- step 0") < a && a < s0.find("-- step 1") && s0.find("-- step 1") < b);
  // each card's own stream
  CHECK(has(s1, "copy c1.dev0+0 <- c0.dev0+0 4096"));
  CHECK(has(s0, "copy c0.dev0+512 <- host 40 #"));
  CHECK(has(s0, " at c0.dev0+0 x3 step 64,c1.dev0+8\n"));
  CHECK_EQ(count(s0, "c1.dev0"), size_t(1));
  CHECK_EQ(count(s0, " at c0.dev0"), size_t(1));
  CHECK(has(s0, "copy c0.shared0+4 <- host 4 #"));
  CHECK(has(ze_null::record(), "== card 1\n"));
  order(c0);
  std::printf("ze_null_test: OK\n");
  return 0;
}
