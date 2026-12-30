#include "l0/written_once.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <format>
#include <map>
#include <mutex>
#include <print>
#include <span>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>

#include "common/word_sum.h"
#include "l0/cmdlist.h"
#include "l0/memory.h"

namespace l0::written_once {
namespace {
constexpr size_t kStage = size_t(64) << 20;   // a turn's bytes on the host

struct When {
  bool on = false;
  uint32_t calls = 0;
};
When when_of(const char* asked) {
  const std::string_view e = asked ? asked : "";
  if (e.empty()) return {};
  if (e == "end") return {.on = true};
  uint32_t n = 0;
  const auto [end, bad] = std::from_chars(e.data(), e.data() + e.size(), n);
  if (bad != std::errc{} || end != e.data() + e.size()) {
    std::println(stderr, "B70_MEMORY_CHECK is \"end\" or a number of prompt calls, not \"{}\"", e);
    std::exit(2);
  }
  return {n != 0, n};
}
// The bytes' sum in four chains side by side, so that the copies to the host bound a check and not the sum.
uint64_t sum_of(const uint8_t* p, size_t n) {
  std::array<uint64_t, 4> h{};
  size_t i = 0;
  for (; i + 32 <= n; i += 32)
    for (size_t k = 0; k < 4; ++k) {
      uint64_t w;
      std::memcpy(&w, p + i + 8 * k, 8);
      h[k] = (h[k] ^ w) * 0x100000001b3ull;
    }
  return common::word_sum(p + i, n - i, common::word_sum(h.data(), sizeof h));
}
struct Known {
  Range range;
  std::vector<uint64_t> sums{};   // [block]; empty: no check has seen it yet
};
}  // namespace

struct Registry {
  std::mutex mu;
  When when = when_of(std::getenv("B70_MEMORY_CHECK"));
  std::map<Context*, std::vector<Known>> known;
  std::vector<Source*> sources;

  // never destroyed: memory may be freed after main's statics
  static Registry& of() {
    static Registry* const r = new Registry;
    return *r;
  }
  Seen card(Context& ctx, std::vector<Known>& all);
  void of_sources() {
    for (const Source* s : sources) known[&s->card_];
  }
};

// One card's ranges, a turn of kStage bytes copied while the host reads the turn before.
Seen Registry::card(Context& ctx, std::vector<Known>& all) {
  std::vector<Known> now;   // the sources', compared with the host's copy
  for (Source* s : sources)
    if (&s->card_ == &ctx) s->now_([&](const Range& r) { now.push_back({r}); });
  struct Block {
    Known* of;
    size_t offset, bytes, at;
    bool first;   // its sum is taken, not compared
  };
  std::vector<Block> blocks;
  const auto cut = [&](std::vector<Known>& ranges) {
    for (Known& k : ranges) {
      const bool first = k.sums.empty() && !k.range.same;
      for (size_t at = 0; at < k.range.bytes; at += kBlock)
        blocks.push_back({&k, at, std::min(kBlock, k.range.bytes - at), 0, first});
      if (first) k.sums.resize((k.range.bytes + kBlock - 1) / kBlock);
    }
  };
  cut(all), cut(now);
  std::array<std::optional<Mem>, 2> stage;
  for (std::optional<Mem>& m : stage) m.emplace(ctx, MemKind::Host, kStage);
  CmdList list = CmdList::immediate_copy(ctx);
  Seen seen;
  std::optional<Damage>& bad = seen.damage;
  const auto look = [&](std::span<const Block> turn, const uint8_t* bytes) {
    for (const Block& b : turn) {
      const uint8_t* const x = bytes + b.at;
      const Range& r = b.of->range;
      (b.first ? seen.first : seen.compared) += b.bytes;
      if (r.same) {
        const uint8_t* const y = static_cast<const uint8_t*>(r.same) + b.offset;
        if (bad || std::memcmp(x, y, b.bytes) == 0) continue;
        size_t from = 0, to = b.bytes;
        while (x[from] == y[from]) ++from;
        while (x[to - 1] == y[to - 1]) --to;
        bad = Damage{ctx.index(), r.name, b.offset + from, to - from, r.bytes};
        continue;
      }
      const uint64_t sum = sum_of(x, b.bytes);
      uint64_t& was = b.of->sums[b.offset / kBlock];
      if (b.first) was = sum;
      else if (!bad && was != sum) bad = Damage{ctx.index(), r.name, b.offset, b.bytes, r.bytes};
    }
  };
  size_t next = 0;
  const auto send = [&](Mem& to) {   // the next turn's copies, and its blocks
    const size_t from = next;
    for (size_t at = 0; next < blocks.size() && at + blocks[next].bytes <= kStage; ++next) {
      Block& b = blocks[next];
      list.copy(to.as<uint8_t>() + at, static_cast<const uint8_t*>(b.of->range.at) + b.offset, b.bytes);
      b.at = at;
      at += (b.bytes + 63) / 64 * 64;
    }
    return std::span<const Block>(blocks).subspan(from, next - from);
  };
  uint32_t turn = 0;
  for (std::span<const Block> before = send(*stage[0]); !before.empty(); ++turn) {
    list.host_synchronize();
    const std::span<const Block> behind = send(*stage[(turn + 1) % 2]);
    look(before, stage[turn % 2]->as<uint8_t>());
    before = behind;
  }
  return seen;
}

std::string Damage::text() const {
  return std::format("card {}: {}, bytes {} to {} of {}", card, name, offset, offset + bytes, of);
}

bool on() { return Registry::of().when.on; }
uint32_t calls() { return Registry::of().when.calls; }
void set(const char* when) { Registry::of().when = when_of(when); }

void landed(Context& card, std::string name, const void* at, size_t bytes) {
  if (!on() || !at || bytes == 0) return;
  Registry& r = Registry::of();
  const std::lock_guard lock(r.mu);
  r.known[&card].push_back({{std::move(name), at, bytes}});
}
void freed(const void* at, size_t bytes) noexcept {
  if (!on()) return;
  Registry& r = Registry::of();
  const std::lock_guard lock(r.mu);
  const auto a = reinterpret_cast<uintptr_t>(at);
  for (auto& [ctx, all] : r.known)
    std::erase_if(all, [&](const Known& k) {
      const auto p = reinterpret_cast<uintptr_t>(k.range.at);
      return p >= a && p < a + bytes;
    });
}

Source::Source(Context& card, std::function<void(const Say&)> now) : card_(card), now_(std::move(now)) {
  Registry& r = Registry::of();
  const std::lock_guard lock(r.mu);
  r.sources.push_back(this);
}
Source::~Source() {
  Registry& r = Registry::of();
  const std::lock_guard lock(r.mu);
  std::erase(r.sources, this);
}

Seen check() {
  Registry& r = Registry::of();
  const std::lock_guard lock(r.mu);
  r.of_sources();
  const size_t n = r.known.size();
  std::vector<Seen> seen(n);
  std::vector<std::exception_ptr> threw(n);
  {
    std::vector<std::jthread> each;
    for (size_t i = 0; auto& [ctx, all] : r.known) {
      each.emplace_back([&, i, ctx] {
        try {
          seen[i] = r.card(*ctx, all);
        } catch (...) {
          threw[i] = std::current_exception();
        }
      });
      ++i;
    }
  }
  for (const std::exception_ptr& e : threw)
    if (e) std::rethrow_exception(e);
  Seen out;
  for (Seen& s : seen) {
    out.compared += s.compared;
    out.first += s.first;
    if (!out.damage) out.damage = std::move(s.damage);
  }
  return out;
}

}  // namespace l0::written_once
