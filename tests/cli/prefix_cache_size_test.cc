// cli::auto_prefix_cache (b70-serve --prefix-cache-gb auto): the prefix cache is pinned
// SYSTEM RAM, sized min(32 GiB, half the RAM, available - 8 GiB), off below 4 GiB. And --n-gram-location auto, which
// leaves it its room (mqb/serve/host_table.h).
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <string>
#include <utility>
#include <unistd.h>
#include "check.h"
#include "cli/prefix_cache_size.h"
#include "mqb/serve/host_table.h"

namespace {
cli::HostMemory gib(uint64_t total, uint64_t available) {
  return {total * cli::kGiB, available * cli::kGiB, true};
}

// --n-gram-location auto: with more than one card the table goes into host memory where it leaves the experts there, the margin and the prefix cache
// their room.
void table_places() {
  using mqb::serve::PrefixAsk;
  constexpr size_t kMargin = size_t(16) << 30;
  // the tables of Qwen4-35B-A3B and Qwen3.8-Flash-Next, and what lies beside each on two cards
  const model::HostTable qwen4{.bytes = 20'800'000'000, .on_drive = 700'000'000}, next{.bytes = 51'800'000'000, .on_drive = 1'200'000'000};
  constexpr size_t kEmbedding = 1'000'000'000, kExperts = 38'800'000'000;   // Flash-Next's: a start of 16 requests
  const PrefixAsk own{.on = true}, none{};
  const auto place = [&](const model::HostTable& t, size_t beside, const cli::HostMemory& m, const PrefixAsk& p, uint32_t cards = 2) {
    return mqb::serve::table_place(t, cards, beside, m, kMargin, p);
  };
  const auto meminfo = [](uint64_t total, uint64_t available) {
    return cli::parse_meminfo(std::format("MemTotal: {} kB\nMemAvailable: {} kB\n", total << 20, available << 20));
  };
  for (const auto& [total, available] : {std::pair{64u, 60u}, {128u, 120u}}) {
    const mqb::serve::TablePlace p = place(qwen4, kEmbedding, meminfo(total, available), own);
    CHECK(p.in_memory);
    CHECK_EQ(p.line, std::string("n-gram table: in host memory, 20.8 GB (auto)"));
  }
  const mqb::serve::TablePlace one = place(qwen4, kEmbedding, meminfo(128, 120), own, 1);
  CHECK(!one.in_memory);
  CHECK_EQ(one.line, std::string("n-gram table: on the drive (auto: one card reads as fast from it)"));
  CHECK(!place(qwen4, kEmbedding, meminfo(32, 28), own).in_memory);
  CHECK(place(qwen4, kEmbedding, meminfo(32, 28), own).line.contains("of 28 GiB available"));
  // Flash-Next on 128 GB: the more requests, the more experts wait in host memory. A start of 1 request and one of 8 have
  // room for the table, one of 16 has not; on 256 GB it has
  CHECK(place(next, 6'800'000'000, meminfo(128, 114), own).in_memory);
  CHECK(place(next, 22'700'000'000, meminfo(128, 114), own).in_memory);
  const mqb::serve::TablePlace p = place(next, kExperts, meminfo(128, 114), own);
  CHECK(!p.in_memory);
  CHECK_EQ(p.line, std::string("n-gram table: on the drive (auto: in host memory it would leave the prefix cache 21 of 32 GiB)"));
  CHECK(place(next, kExperts, meminfo(128, 114), none).in_memory);   // b70-decode has no prefix cache
  CHECK(place(next, kExperts, meminfo(256, 240), own).in_memory);
  // three quarters of its size are enough, less is not
  CHECK(place(next, kExperts, meminfo(128, 117), own).in_memory);
  CHECK(!place(next, kExperts, meminfo(128, 116), own).in_memory);
  // two copies whose experts lie in host memory each for themselves, the table once
  CHECK(place(qwen4, 2 * kEmbedding, meminfo(64, 60), own).in_memory);
  // a size asked for fits beside the table, or keeps it on the drive
  CHECK(place(next, kExperts, meminfo(128, 114), {.on = true, .is_auto = false, .gib = 21}).in_memory);
  CHECK(place(next, kExperts, meminfo(128, 114), {.on = true, .is_auto = false, .gib = 0}).in_memory);
  const mqb::serve::TablePlace asked = place(next, kExperts, meminfo(128, 114), {.on = true, .is_auto = false, .gib = 22});
  CHECK(!asked.in_memory && asked.line.contains("no room for the prefix cache of 22 GiB"));
  // files that cannot be read a row at a time: host memory where the table fits, whatever the prefix cache gets
  model::HostTable disk = next;
  disk.from_drive = false;
  CHECK(place(disk, kExperts, meminfo(128, 116), own).in_memory);
  CHECK(!place(disk, kExperts, meminfo(64, 60), own).in_memory);
  CHECK(place(disk, kExperts, meminfo(128, 116), own, 1).in_memory);   // on one card too
  CHECK(!place(qwen4, kEmbedding, {}, own).in_memory);   // unknown
}
}  // namespace

int main() {
  table_places();
  // /proc/meminfo's own spelling, kB.
  const cli::HostMemory m = cli::parse_meminfo(
      "MemTotal:       131072000 kB\nMemFree:          1000000 kB\n"
      "MemAvailable:   104857600 kB\nBuffers:           12345 kB\n");
  CHECK(m.known);
  CHECK_EQ(m.total, uint64_t{131072000} * 1024);
  CHECK_EQ(m.available, uint64_t{104857600} * 1024);
  CHECK(!cli::parse_meminfo("MemTotal: 1000 kB\n").known);   // no MemAvailable: unknown

  CHECK_EQ(cli::auto_prefix_cache(gib(128, 100)).gib, 32u);   // the 32 GiB cap
  CHECK_EQ(cli::auto_prefix_cache(gib(48, 40)).gib, 24u);     // half the RAM
  CHECK_EQ(cli::auto_prefix_cache(gib(64, 20)).gib, 12u);     // available - 8
  CHECK_EQ(cli::auto_prefix_cache(gib(32, 11)).gib, 0u);      // 3 GiB to spare: off
  CHECK_EQ(cli::auto_prefix_cache(gib(16, 6)).gib, 0u);       // less than the headroom: off
  CHECK_EQ(cli::auto_prefix_cache(gib(32, 12)).gib, 4u);      // exactly the floor: on
  CHECK_EQ(cli::auto_prefix_cache({}).gib, 0u);               // unknown: off
  CHECK(cli::auto_prefix_cache({}).why.find("unknown") != std::string::npos);
  CHECK(cli::auto_prefix_cache(gib(32, 11)).why.find("off") != std::string::npos);
  // memory short of the usual size: the smaller one, said
  CHECK(cli::auto_prefix_cache(gib(64, 20)).why.find("12 instead of 32 GiB") != std::string::npos);
  CHECK(cli::auto_prefix_cache(gib(128, 100)).why.find("instead") == std::string::npos);
  // an explicit size: the warning names the size that fits
  CHECK(cli::prefix_cache_warning(56, gib(128, 100)).empty());
  CHECK(cli::prefix_cache_warning(56, gib(128, 60)).find("--prefix-cache-gb 52 fits") != std::string::npos);
  CHECK(cli::prefix_cache_warning(4, gib(128, 6)).find("--prefix-cache-gb 0 fits") != std::string::npos);
  CHECK(cli::prefix_cache_warning(0, gib(128, 1)).empty() && cli::prefix_cache_warning(56, {}).empty());

  // /proc and a cgroup's limits: a limit above the group counts, its file pages do not
  {
    namespace fs = std::filesystem;
    const fs::path root = fs::temp_directory_path() / ("host-memory-" + std::to_string(::getpid()));
    const auto put = [&](const std::string& path, const std::string& text) {
      fs::create_directories((root / path).parent_path());
      std::ofstream(root / path) << text;
    };
    const auto read = [&](uint64_t ours = 0) {
      return common::host_memory(ours, (root / "proc").string(), (root / "cg").string());
    };
    const std::string g = std::to_string(uint64_t(1) << 30);
    const auto gb = [](uint64_t n) { return std::to_string(n << 30); };
    put("proc/meminfo", "MemTotal: 134217728 kB\nMemFree: 4096 kB\nMemAvailable: 104857600 kB\n");
    CHECK_EQ(common::host_free((root / "proc").string()), uint64_t(4) << 20);
    put("proc/self/cgroup", "0::/app/one\n");
    CHECK_EQ(read().available, uint64_t(100) << 30);
    put("cg/app/one/memory.max", "max\n");
    put("cg/app/one/memory.current", gb(9) + "\n");
    CHECK_EQ(read().available, uint64_t(100) << 30);
    put("cg/app/memory.max", gb(40) + "\n");
    put("cg/app/memory.current", gb(30) + "\n");
    put("cg/app/memory.stat", "anon " + gb(20) + "\nfile " + gb(10) + "\ninactive_file " + gb(6) + "\nactive_file " + g + "\n");
    CHECK_EQ(read().available, uint64_t(17) << 30);
    CHECK_EQ(read().total, uint64_t(40) << 30);
    CHECK_EQ(read(uint64_t(30) << 30).available, uint64_t(17) << 30);
    CHECK_EQ(read(uint64_t(31) << 30).available, uint64_t(100) << 30);   // the group is not charged with them
    put("proc/vmstat", "nr_free_pages 5\npswpin 10\npswpout 32\n");
    CHECK_EQ(common::host_swap((root / "proc").string()).moved, 42 * uint64_t(sysconf(_SC_PAGESIZE)));
    fs::remove_all(root);
  }
  // short of memory: under 4 GiB, or under 8 while the machine swaps
  {
    common::HostPressure p;
    const auto swap = [](uint64_t mib) { return common::HostSwap{mib << 20}; };
    CHECK(!p.look(gib(128, 7), swap(5000)));   // what was swapped before counts for nothing
    CHECK(p.look(gib(128, 3), swap(5000)));
    CHECK(!p.look(gib(128, 7), swap(5001)));
    CHECK(p.look(gib(128, 7), swap(5100)));
    CHECK(!p.look(gib(128, 9), swap(9000)));
  }
  std::puts("prefix_cache_size_test OK");
  return 0;
}
