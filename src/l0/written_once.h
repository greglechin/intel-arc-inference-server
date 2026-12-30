#pragma once
// Card memory that is written once and only read afterwards - weights, tables made at the start, experts copied into
// memory another part lends - compared with what was written there. Off, nothing is noted and nothing costs time;
// B70_MEMORY_CHECK turns it on (docs/environment-variables.md).
//
// Who writes such memory says so once, when it has landed, or names it anew at every check where it moves (Source). The
// first check() after that sums it in blocks of kBlock bytes, every later one sums it again and names the first block that
// differs; memory with a second copy on the host is compared with that copy, byte by byte. The bytes come to the host on
// each card's copy engine, all cards at once. Freed memory leaves by itself (l0::Mem).
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>

#include "l0/context.h"

namespace l0::written_once {

inline constexpr size_t kBlock = size_t(4) << 20;

struct Range {
  std::string name{};
  const void* at = nullptr;
  size_t bytes = 0;
  const void* same = nullptr;   // the host's copy of it; null: its own sums of the first check
};
struct Damage {
  uint32_t card = 0;
  std::string name;
  size_t offset = 0, bytes = 0, of = 0;   // [offset, offset + bytes) of a range of `of` bytes holds other bytes
  std::string text() const;
};

// B70_MEMORY_CHECK, read once: "end" for one check when a copy of a model goes, a number n for one behind every n-th prompt
// call as well; unset or 0: off. set(): a test's, the same words.
bool on();
uint32_t calls();   // the prompt calls from one check to the next; 0: none before the end
void set(const char* when);

void landed(Context& card, std::string name, const void* at, size_t bytes);
void freed(const void* at, size_t bytes) noexcept;   // every range inside goes

// Memory whose ranges change from check to check: `now` names those that hold their bytes at this moment.
class Source {
 public:
  using Say = std::function<void(const Range&)>;
  Source(Context& card, std::function<void(const Say&)> now);
  ~Source();
  Source(const Source&) = delete("the registry points at it");
  Source& operator=(const Source&) = delete("the registry points at it");

 private:
  friend struct Registry;
  Context& card_;
  std::function<void(const Say&)> now_;
};

// Asked while no list writes what was named.
struct Seen {
  size_t compared = 0;             // the bytes held against what was written, on every card
  size_t first = 0;                // those seen for the first time, whose sums later checks compare with
  std::optional<Damage> damage{};  // the first
};
Seen check();

}  // namespace l0::written_once
