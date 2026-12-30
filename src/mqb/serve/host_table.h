#pragma once
// Where a start keeps a model's table of rows (its n-gram table), for --n-gram-location auto: in host memory or on the
// drive. One card reads a prompt as fast from the drive; several read it faster from host memory. That also holds the experts that lie on no card and the prefix
// cache, so the table goes there only where it leaves them their room. One rule for every model with such a table
// (model::ModelFamily::host_table) and for both programs.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <format>
#include <functional>
#include <print>
#include <set>
#include <span>
#include <string>
#include <vector>

#include "cli/prefix_cache_size.h"
#include "common/host_memory.h"
#include "model/model_family.h"
#include "mqb/experts/host_room.h"
#include "mqb/serve/family_copy.h"

namespace mqb::serve {

// The prefix cache that a start takes behind the load: none (b70-decode), its own size (auto_prefix_cache), or `gib`.
struct PrefixAsk {
  bool on = false, is_auto = true;
  uint32_t gib = 0;
};
struct TablePlace {
  bool in_memory = false;
  std::string line;   // where it lies and why, for the start
};

// `cards`: those the program runs on, every copy's. `experts`: the bytes of the model's that every copy keeps in host memory whatever becomes of the table. `margin`: what the load
// keeps free (mqb::experts::host_margin).
inline TablePlace table_place(const model::HostTable& t, uint32_t cards, size_t experts, const common::HostMemory& host, size_t margin,
                              const PrefixAsk& prefix) {
  const auto gib = [](uint64_t bytes) { return double(bytes) / double(cli::kGiB); };
  const auto memory = [&](const std::string& why) {
    return TablePlace{true, std::format("n-gram table: in host memory, {:.1f} GB (auto{})", double(t.bytes) / 1e9, why)};
  };
  const auto drive = [](const std::string& why) { return TablePlace{false, "n-gram table: on the drive (auto: " + why + ")"}; };
  const uint64_t pinned = t.bytes + experts;
  const bool fits = host.known && pinned + margin <= host.available;
  if (!t.from_drive && (fits || !host.known)) return memory(": the drive's files cannot be read a row at a time");
  if (cards == 1 && t.from_drive) return drive("one card reads as fast from it");
  if (!host.known) return drive("the free host memory is not known");
  if (!fits)
    return drive(std::format("in host memory it needs {:.0f} GiB with the experts there and what stays free, of {:.0f} GiB available",
                             gib(pinned + margin), gib(host.available)));
  if (!prefix.on) return memory("");
  const auto left = [&](uint64_t taken) {
    common::HostMemory m = host;
    m.available -= std::min(m.available, taken);
    return m;
  };
  const common::HostMemory with = left(pinned), without = left(t.on_drive + experts);
  if (!prefix.is_auto) {
    if (cli::prefix_cache_warning(prefix.gib, with).empty()) return memory("");
    return drive(std::format("in host memory it would leave no room for the prefix cache of {} GiB", prefix.gib));
  }
  const uint32_t beside = cli::auto_prefix_cache(with).gib, alone = cli::auto_prefix_cache(without).gib;
  if (uint64_t(beside) * 4 >= uint64_t(alone) * 3) return memory("");
  return drive(std::format("in host memory it would leave the prefix cache {} of {} GiB", beside, alone));
}

// Settles `auto` among a start's `options`, which its plans' asks point into: the plans are made with the table on the drive,
// and again (`plan`) where it goes into host memory. Every copy reads the one table; copies of one plan share the
// experts in host memory too.
inline void settle_table(const model::ModelFamily& family, const model::CheckpointFacts& checkpoint,
                         std::vector<model::CopyAsk::Option>& options, std::vector<CopyPlan>& plans, const PrefixAsk& prefix,
                         const std::function<std::vector<CopyPlan>()>& plan) {
  for (model::CopyAsk::Option& o : options) {
    if (o.name != "n-gram-location" || o.value != "auto") continue;
    model::HostTable table;
    std::set<size_t> each;
    uint32_t cards = 0;
    for (const CopyPlan& p : plans) {
      cards += uint32_t(p.spare.size());
      table = family.host_table(checkpoint, p.ask, p.spare);
      each.insert(table.beside);
    }
    o.value = "ssd";
    if (table.bytes == 0) return;   // a checkpoint without one
    size_t experts = 0;
    for (const size_t b : each) experts += b;
    const TablePlace place = table_place(table, cards, experts, common::host_memory(), mqb::experts::host_margin(), prefix);
    std::print(stderr, "{}\n", place.line);
    if (!place.in_memory) return;
    o.value = "ram";
    plans = plan();
    return;
  }
}

}  // namespace mqb::serve
