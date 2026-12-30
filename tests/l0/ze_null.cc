// The Level Zero driver that is not there (ze_null.h): the engine's Level Zero calls, written down.
#include "l0/ze_null.h"

#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <level_zero/ze_api.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/word_sum.h"

namespace {
constexpr uint32_t kHost = UINT32_MAX;
constexpr size_t kDigestWhole = size_t(1) << 20;   // a longer range is digested by its size and its two ends
constexpr size_t kDigestEnd = size_t(64) << 10;
// What card memory keeps: copies and fills up to kKept bytes, in allocations up to kKeptAlloc. The tables and control
// blocks a host reads back are small allocations of their own; weights and K/V rows, many GB in small copies too, are
// not kept. All of it is kept where a test asks (ze_null::whole).
constexpr size_t kKept = size_t(1) << 20;
constexpr size_t kKeptAlloc = size_t(64) << 20;

struct Alloc {
  size_t size = 0;
  std::string name;
  bool host = false;   // the host may read and write it
  uint8_t* kept = nullptr;   // card memory: the bytes copies, fills and answers left there; null: none kept
  bool virt = false;         // an address range: its memory is mapped in parts
  bool theirs = false;       // the caller's memory (zeMemAllocHost): freeing the allocation leaves it
};
struct Device {
  uint32_t card = 0;
};
struct Pool {
  uint32_t id = 0;
};
struct Event {
  std::string name;
  std::atomic<bool> set{false};
  bool by_list = false;   // a list's command signals it
};
struct Module {
  uint32_t card = 0;
  std::string digest;
  std::set<std::string, std::less<>> entries;   // the kernels it lists; empty: it is no compiled binary
};
struct Kernel {
  uint32_t card = 0;
  std::string name;                      // <binary's digest>:<entry>
  std::string entry;
  uint32_t group[3] = {0, 0, 0};
  std::map<uint32_t, std::string> args;
  std::map<uint32_t, uintptr_t> reads;   // argument -> the host-readable allocation it points into
  std::map<uint32_t, uintptr_t> ptrs;    // argument -> the address in one of the driver's allocations
  std::map<uint32_t, std::vector<uint8_t>> values;   // argument -> the bytes of any other
};
// What a command does when its turn comes: it waits for its events, then acts.
struct Op {
  std::vector<Event*> waits;
  std::function<void()> act;
  std::function<bool()> kernel{};   // a host kernel, before `act`; false: it still polls, the list stands here
  const void* word = nullptr;   // waits until the word here is at least `value` (ze_null::words)
  uint32_t value = 0;
};
struct List;
struct Fence;
struct Line;
// A line whose text waits for its command: it stands at its place in the card's stream, the lines behind it with it.
struct Written {
  std::string text;
  bool whole = false;
};
// One submission's line: what its lists read of the host's memory is added when they run.
struct Submission {
  uint32_t card = 0;
  std::shared_ptr<Written> line;
  std::map<std::string, std::string> reads{};   // allocation -> digest
  size_t left = 0;                              // lists that have not run
};
// One submission of a list to a queue, or one command of an immediate list.
struct Work {
  const List* list = nullptr;   // a submitted list, from its op `at` on; else `own`
  size_t at = 0;
  Op own{};
  Fence* fence = nullptr;       // set once it is done
  std::shared_ptr<Submission> submission{};
  Line* line = nullptr;         // whose work it is
};
// An engine of a card and the work that has not run yet, of every queue and immediate list on it, in the order it was
// submitted. Empty but where a command waits for a signal nobody has given: every other one runs as it is issued.
struct Engine {
  std::string name;
  std::deque<Work> todo;
};
// A queue's or an immediate list's place on its engine.
struct Line {
  Engine* engine = nullptr;
  std::string name;
  size_t left = 0;            // its work that has not run
  bool synchronous = false;   // a command returns once it has run
};
struct List {
  uint32_t card = 0;
  std::string name;
  bool immediate = false;
  bool in_order = false;
  uint64_t turn = 0;                         // ze_null::Launch::turn
  std::vector<std::string> lines;            // a recorded list's commands until it is closed
  std::vector<Op> ops;                       // what a submission carries out
  size_t last_wait = 0;                      // the last of them that waits for an event
  std::set<uintptr_t> reads;                 // host-readable allocations its commands read
  Line line;                                 // an immediate list's
};
struct Queue {
  uint32_t card = 0;
  std::string name;
  Line line;
};
struct Fence {
  const Line* line = nullptr;   // its queue's
  bool set = false;
};
// What a launch of an entry leaves behind (B70_NULL_ANSWERS): word `word` of argument `arg` becomes `add` plus the
// words `from` names, as they are when the launch runs.
struct Answer {
  uint32_t arg = 0, word = 0, add = 0;
  uint32_t groups = 0;   // a launch of this many groups in x or fewer leaves nothing
  std::optional<std::pair<uint32_t, uint32_t>> where;   // nor does one whose word here is 0 as it runs
  std::vector<std::pair<uint32_t, uint32_t>> from;
};
struct Phys {
  uint32_t card = 0;
  std::string name;
  std::shared_ptr<uint8_t> kept;   // its bytes where all are kept, else null
  size_t size = 0;
};
// A part of a virtual range with card memory behind it.
struct Part {
  size_t size = 0;
  std::shared_ptr<uint8_t> memory;   // the physical memory's bytes, null: none kept
  size_t offset = 0;
};
// The signals of a card's lists that are still to come before the one that is lost (ze_null::lose); 0: none is.
struct Loss {
  uint32_t left[2] = {0, 0};   // by ze_null::Signal
  uint32_t more[2] = {0, 0};   // lost right behind that one
};

// A thread that has given the cards work, a signal or bytes.
struct Host {
  long id = 0;
  bool signals = false;   // it has signalled an event (zeEventHostSignal)
};

struct State {
  std::map<uint32_t, size_t> plain;   // by card: the bytes asked for without the driver's compression
  std::recursive_mutex mu;   // a host kernel (ze_null::kernel) reads and writes bytes while a list runs
  uint32_t n_cards = 2;
  uint64_t memory = uint64_t(32) << 30;
  std::vector<std::unique_ptr<Device>> devices;
  std::map<uintptr_t, Alloc> allocs;
  std::vector<std::string> host_lines;
  std::vector<std::vector<std::string>> card_lines;
  // counters behind the names: a card's own, and the host's
  std::map<std::string, uint32_t> counts;
  int driver = 0, context = 0;
  // B70_NULL_RECORD: every line also goes to <prefix>.host and <prefix>.c<card> as it is written
  std::string files_prefix;
  std::map<std::pair<uint32_t, uint32_t>, Engine> engines;   // by card and queue group
  std::vector<Engine*> waiting;                         // the engines with work left
  std::vector<Host> hosts;
  std::vector<long> blocked;                            // the threads that stand in a call that has not ended
  bool silent = false;                                  // ze_null::silent
  bool refuses_theirs = false;                          // ze_null::refuse_theirs
  bool whole = false;                                   // ze_null::whole
  bool words = false;                                   // ze_null::words
  std::set<const Phys*> phys;                           // the physical memory there is
  std::map<uintptr_t, Part> parts;                      // the mapped parts of the virtual ranges
  std::map<uint32_t, Loss> losses;                      // by card
  std::map<std::string, ze_null::HostKernel, std::less<>> kernels;   // ze_null::kernel, by entry
  bool in_kernel = false;                               // one runs: what it writes lets others go on once it has ended
  std::string gate;                                     // B70_NULL_GATE
  std::map<std::string, std::vector<Answer>> answers;   // B70_NULL_ANSWERS, by entry
  std::map<uint32_t, std::deque<std::shared_ptr<Written>>> held;   // by card: the first line that waits, and all behind
  std::map<uint32_t, FILE*> files;   // line-buffered and never closed: a line issued while the program ends is kept
};
// Never destroyed: the engine's own objects release their handles while the program ends.
State& st() {
  static State* s = new State;
  return *s;
}

std::string hex(uint64_t v) {
  char b[20];
  std::snprintf(b, sizeof b, "%016llx", static_cast<unsigned long long>(v));
  return b;
}
constexpr uint64_t kFnvStart = 0xcbf29ce484222325ull;
uint64_t fnv(const void* p, size_t n, uint64_t h = kFnvStart) {
  const auto* b = static_cast<const uint8_t*>(p);
  for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 0x100000001b3ull;
  return h;
}

std::vector<std::string>& lines_of(uint32_t card) {
  State& s = st();
  if (card == kHost) return s.host_lines;
  if (s.card_lines.size() <= card) s.card_lines.resize(card + 1);
  return s.card_lines[card];
}
void write(uint32_t card, std::string line) {
  State& s = st();
  if (s.files_prefix.empty()) {
    lines_of(card).push_back(std::move(line));
    return;
  }
  // a program under the stand-in (not a test that reads record()): the lines go to the files only
  FILE*& f = s.files[card];
  if (f == nullptr) {
    f = std::fopen((s.files_prefix + (card == kHost ? ".host" : ".c" + std::to_string(card))).c_str(), "w");
    if (f == nullptr) std::abort();
    std::setvbuf(f, nullptr, _IOLBF, 0);
  }
  std::fputs(line.c_str(), f);
  std::fputc('\n', f);
}

void say(uint32_t card, std::string line) {
  if (const auto h = st().held.find(card); h != st().held.end() && !h->second.empty())
    h->second.push_back(std::make_shared<Written>(std::move(line), true));
  else
    write(card, std::move(line));
}
constexpr const char* kNotRun = " has not run";
// The program ends: the lines still held are written as they stand.
void write_held() {
  const std::lock_guard lock(st().mu);
  for (auto& [card, held] : st().held) {
    for (const auto& l : held) write(card, l->whole ? l->text : l->text + kNotRun);
    held.clear();
  }
}
// `line` at its place now, its end when its command runs (finish()).
std::shared_ptr<Written> say_later(uint32_t card, std::string line) {
  static const int at_exit = std::atexit(write_held);
  (void)at_exit;
  return st().held[card].emplace_back(std::make_shared<Written>(std::move(line), false));
}
void finish(uint32_t card, Written& line, const std::string& end) {
  line.text += end;
  line.whole = true;
  auto& held = st().held[card];
  for (; !held.empty() && held.front()->whole; held.pop_front()) write(card, std::move(held.front()->text));
}

std::string card_tag(uint32_t card) { return card == kHost ? std::string() : "c" + std::to_string(card) + "."; }
// The next name of `kind` on `card`: c0.dev3, host2.
std::string next_name(uint32_t card, const char* kind) {
  const std::string key = card_tag(card) + kind;
  return key + std::to_string(st().counts[key]++);
}

// The allocation `p` points into, or allocs.end().
std::map<uintptr_t, Alloc>::iterator find(const void* p) {
  State& s = st();
  const auto a = reinterpret_cast<uintptr_t>(p);
  auto it = s.allocs.upper_bound(a);
  if (it == s.allocs.begin()) return s.allocs.end();
  --it;
  return a < it->first + it->second.size ? it : s.allocs.end();
}
// A pointer as text: the allocation's name and the offset, or "host" for memory that is not the driver's.
std::string where(const void* p) {
  if (p == nullptr) return "null";
  const auto it = find(p);
  if (it == st().allocs.end()) return "host";
  return it->second.name + "+" + std::to_string(reinterpret_cast<uintptr_t>(p) - it->first);
}
// Addresses among the bytes digested: a row of them at one step into one allocation is one entry.
struct Pointers {
  std::string name;
  uint64_t offset = 0, step = 0, count = 0;
};
// fnv() of host bytes that may hold addresses of the driver's memory (a table of them for a kernel): an aligned word
// that is one counts as its allocation's name and offset, or, with `out`, as zero and is put there. The addresses
// themselves differ from run to run.
// The bytes are such a table when at least half of the words that are not zero are addresses: two ids side by side can
// look like one.
uint64_t fnv_named(const uint8_t* p, size_t n, uint64_t h, std::vector<Pointers>* out) {
  const auto& allocs = st().allocs;
  if (allocs.empty() || reinterpret_cast<uintptr_t>(p) % sizeof(uint64_t) != 0) return fnv(p, n, h);
  const uint64_t low = allocs.begin()->first, high = allocs.rbegin()->first + allocs.rbegin()->second.size;
  const auto named = [&](size_t at, uint64_t& w) {   // the word at `at`, and the allocation it points into
    std::memcpy(&w, p + at, sizeof w);
    return w >= low && w < high ? find(reinterpret_cast<void*>(w)) : st().allocs.end();
  };
  uint64_t w = 0;
  size_t words = 0, addresses = 0, i = 0;
  for (; i + sizeof w <= n; i += sizeof w) {
    addresses += named(i, w) != st().allocs.end();
    words += w != 0;
  }
  if (addresses == 0 || 2 * addresses < words) return fnv(p, n, h);
  for (i = 0; i + sizeof w <= n; i += sizeof w) {
    const auto it = named(i, w);
    if (it == st().allocs.end()) {
      h = fnv(&w, sizeof w, h);
      continue;
    }
    const std::string& name = it->second.name;
    const uint64_t offset = w - it->first, none = 0;
    if (out == nullptr) {
      h = fnv(&offset, sizeof offset, fnv(name.data(), name.size(), h));
      continue;
    }
    h = fnv(&none, sizeof none, h);
    Pointers* last = out->empty() ? nullptr : &out->back();
    if (last && last->name == name && last->count == 1) last->step = offset - last->offset;
    if (last && last->name == name && offset == last->offset + last->count * last->step)
      ++last->count;
    else
      out->push_back({name, offset, 0, 1});
  }
  return fnv(p + i, n - i, h);
}
std::string digest(const void* p, size_t n, std::vector<Pointers>* out = nullptr) {
  const auto* b = static_cast<const uint8_t*>(p);
  if (n <= kDigestWhole) return hex(fnv_named(b, n, kFnvStart, out));
  uint64_t h = fnv_named(b, kDigestEnd, kFnvStart, out);
  h = fnv_named(b + n - kDigestEnd, kDigestEnd, h, out);
  return hex(fnv(&n, sizeof n, h)) + "~";
}
// The digest of a copy's host bytes, and behind it the addresses they hold.
std::string digest_and_pointers(const void* p, size_t n) {
  std::vector<Pointers> at;
  std::string s = "#" + digest(p, n, &at);
  for (const Pointers& a : at) {
    s += (&a == at.data() ? " at " : ",") + a.name + "+" + std::to_string(a.offset);
    if (a.count > 1) s += " x" + std::to_string(a.count) + " step " + std::to_string(int64_t(a.step));
  }
  return s;
}
bool host_readable(const void* p) {
  const auto it = find(p);
  return it == st().allocs.end() || it->second.host;
}

[[noreturn]] void refuse(const std::string& what) {
  std::fprintf(stderr, "ze_null: %s\n", what.c_str());
  std::abort();
}
// Where the stand-in keeps the bytes from `p` on, and how many of the `n` lie there in one piece: the address itself
// for memory the host may touch, else the card memory's kept bytes. Null: none are kept, or `ours` asks for the driver's
// memory and `p` is not (or no longer) in it.
struct Piece {
  uint8_t* at = nullptr;
  size_t size = 0;
};
Piece piece_at(const void* p, size_t n, bool ours) {
  const auto it = find(p);
  auto* a = static_cast<uint8_t*>(const_cast<void*>(p));
  if (it == st().allocs.end()) return {ours ? nullptr : a, n};
  const size_t from = reinterpret_cast<uintptr_t>(p) - it->first;
  if (st().whole && n > it->second.size - from)
    refuse(std::to_string(n) + " bytes at " + where(p) + " go past its end (" + std::to_string(it->second.size) + ")");
  if (it->second.host) return {a, n};
  if (it->second.kept) return {it->second.kept + from, n};
  if (!st().whole || !it->second.virt) return {nullptr, n};
  const auto address = reinterpret_cast<uintptr_t>(p);
  auto part = st().parts.upper_bound(address);
  if (part == st().parts.begin() || address >= std::prev(part)->first + std::prev(part)->second.size)
    refuse(where(p) + " is used with no memory mapped there");
  --part;
  const size_t in = address - part->first;
  uint8_t* kept = part->second.memory.get();
  return {kept ? kept + part->second.offset + in : nullptr, std::min(n, part->second.size - in)};
}
bool carries(size_t size) { return st().whole || size <= kKept; }
// A copy as the stand-in carries it out: whole between host-readable ends, up to kKept bytes where an end is a card's.
void carry(void* dst, const void* src, size_t size, bool ours) {
  if (!carries(size) && !(host_readable(dst) && host_readable(src))) return;
  auto* to = static_cast<uint8_t*>(dst);
  const auto* from = static_cast<const uint8_t*>(src);
  for (size_t done = 0; done < size;) {
    const Piece d = piece_at(to + done, size - done, ours), s = piece_at(from + done, size - done, ours);
    const size_t n = std::min(d.size, s.size);
    if (d.at && s.at) std::memmove(d.at, s.at, n);
    done += n;
  }
}
void carry_region(void* dst, const ze_copy_region_t& dr, uint32_t dst_pitch, uint32_t dst_slice, const void* src,
                  const ze_copy_region_t& sr, uint32_t src_pitch, uint32_t src_slice, bool ours) {
  const uint32_t depth = std::max(dr.depth, 1u);
  if (!carries(size_t(dr.width) * dr.height * depth)) return;
  for (uint32_t z = 0; z < depth; ++z)
    for (uint32_t y = 0; y < dr.height; ++y)
      carry(static_cast<uint8_t*>(dst) + (dr.originZ + z) * size_t(dst_slice) + (dr.originY + y) * size_t(dst_pitch) +
                dr.originX,
            static_cast<const uint8_t*>(src) + (sr.originZ + z) * size_t(src_slice) +
                (sr.originY + y) * size_t(src_pitch) + sr.originX,
            dr.width, ours);
}
void fill(void* dst, const void* pattern, size_t pattern_size, size_t size, bool ours) {
  if (!carries(size) && !host_readable(dst)) return;
  const auto* pat = static_cast<const uint8_t*>(pattern);
  const bool one = std::all_of(pat, pat + pattern_size, [&](uint8_t b) { return b == pat[0]; });
  for (size_t done = 0; done < size;) {
    const Piece d = piece_at(static_cast<uint8_t*>(dst) + done, size - done, ours);
    if (d.at && one) std::memset(d.at, pat[0], d.size);
    else if (d.at)
      for (size_t i = 0; i < d.size; ++i) d.at[i] = pat[(done + i) % pattern_size];
    done += d.size;
  }
}

// B70_NULL_ANSWERS: "<launch>:<arg>.<word>[@<groups>][?<arg>.<word>]=<term>+<term>...;<launch>:...", a term being
// <arg>.<word> or a number, a launch named by its entry, by <entry>/<number of arguments>, or by <binary's
// digest>/<entry>. "@<path>": the text is in that file.
std::map<std::string, std::vector<Answer>> parse_answers(const std::string& text) {
  std::map<std::string, std::vector<Answer>> out;
  for (size_t at = 0; at < text.size();) {
    const size_t end = std::min(text.find(';', at), text.size());
    const std::string one = text.substr(at, end - at);
    at = end + 1;
    const size_t colon = one.find(':'), eq = one.find('=');
    Answer a;
    if (colon == std::string::npos || eq == std::string::npos ||
        std::sscanf(one.c_str() + colon + 1, "%u.%u@%u", &a.arg, &a.word, &a.groups) < 2) {
      std::fprintf(stderr, "ze_null: B70_NULL_ANSWERS is not understood: %s\n", one.c_str());
      std::abort();
    }
    if (const size_t asked = one.find('?', colon); asked < eq) {
      auto& [arg, word] = a.where.emplace();
      if (std::sscanf(one.c_str() + asked + 1, "%u.%u", &arg, &word) != 2) {
        std::fprintf(stderr, "ze_null: B70_NULL_ANSWERS is not understood: %s\n", one.c_str());
        std::abort();
      }
    }
    for (size_t t = eq + 1; t < one.size();) {
      const size_t plus = std::min(one.find('+', t), one.size());
      const std::string term = one.substr(t, plus - t);
      uint32_t arg, word;
      if (std::sscanf(term.c_str(), "%u.%u", &arg, &word) == 2)
        a.from.emplace_back(arg, word);
      else
        a.add += uint32_t(std::stoul(term));
      t = plus + 1;
    }
    out[one.substr(0, colon)].push_back(std::move(a));
  }
  return out;
}
// What a launch of `k` over `groups` leaves behind, as an act; empty where it has no answer.
std::function<void()> answer_act(const Kernel& k, uint32_t groups) {
  const auto& all = st().answers;
  if (all.empty()) return {};
  auto it = all.find(k.name.substr(0, k.name.find(':')) + "/" + k.entry);
  if (it == all.end()) it = all.find(k.entry + "/" + std::to_string(k.args.size()));
  if (it == all.end()) it = all.find(k.entry);
  if (it == all.end()) return {};
  return [answers = it->second, ptrs = k.ptrs, entry = k.entry, groups] {
    const auto word = [&](uint32_t arg, uint32_t w) {
      const auto p = ptrs.find(arg);
      uint8_t* b = p == ptrs.end() ? nullptr : piece_at(reinterpret_cast<void*>(p->second + 4 * size_t(w)), 4, true).at;
      if (b == nullptr) {
        std::fprintf(stderr, "ze_null: %s has no memory at argument %u, word %u\n", entry.c_str(), arg, w);
        std::abort();
      }
      return reinterpret_cast<uint32_t*>(b);
    };
    for (const Answer& a : answers) {
      if (groups <= a.groups || (a.where && *word(a.where->first, a.where->second) == 0)) continue;
      uint32_t v = a.add;
      for (const auto& [arg, w] : a.from) v += *word(arg, w);
      *word(a.arg, a.word) = v;
    }
  };
}
// The host kernel of a launch of `k` as its arguments stand now; empty: the entry has none.
std::function<bool()> host_kernel(const Kernel& k, const ze_group_count_t& n, uint64_t turn) {
  const auto it = st().kernels.find(k.entry);
  if (it == st().kernels.end()) return {};
  ze_null::Launch launch{k.entry, k.card, {n.groupCountX, n.groupCountY, n.groupCountZ}, {}, k.values,
                         k.name.substr(0, k.name.find(':')), turn};
  for (const auto& [i, p] : k.ptrs) launch.ptrs[i] = reinterpret_cast<uint8_t*>(p);
  return [fn = it->second, launch = std::move(launch)] {
    st().in_kernel = true;
    const bool ended = fn(launch);
    st().in_kernel = false;
    return ended;
  };
}
void set_event(ze_event_handle_t e, bool on) {
  if (e) reinterpret_cast<Event*>(e)->set = on;
}
long this_thread() { return syscall(SYS_gettid); }
// The calling thread gives the cards work, a signal or bytes: a list that stands may go on by it.
void acts(bool signals = false) {
  static thread_local size_t at = SIZE_MAX;   // its place among them
  if (at == SIZE_MAX) {
    at = st().hosts.size();
    st().hosts.push_back({this_thread()});
  }
  if (signals) st().hosts[at].signals = true;
}
// Whether the signal a list of `card` gives now is the one that never comes (ze_null::lose).
bool lost(uint32_t card, ze_null::Signal kind) {
  auto& losses = st().losses;
  if (losses.empty()) return false;
  const auto it = losses.find(card);
  if (it == losses.end()) return false;
  uint32_t& left = it->second.left[size_t(kind)];
  if (left == 0 || --left != 0) return false;
  if (uint32_t& more = it->second.more[size_t(kind)]; more != 0) --more, left = 1;
  return true;
}
void give(uint32_t card, Event* e) {
  if (e && !lost(card, ze_null::Signal::Event)) e->set = true;
}
// B70_NULL_STEADY: a call that submits or asks for a card's work goes on once every other thread of the program sleeps
// (or stands here itself). A card that needs no time would else pass a step before a copy, a look-up or a table a side
// thread makes is there, and how many steps go by until then differs from run to run.
void side_threads_first() {
  static const char* file = std::getenv("B70_NULL_STEADY");
  static std::atomic<bool> on{false};
  if (file == nullptr || (!on && access(file, F_OK) != 0)) return;
  on = true;
  static std::mutex mu;
  static std::set<long> here;
  const long me = syscall(SYS_gettid);
  const auto quiet = [me] {
    DIR* d = opendir("/proc/self/task");
    if (d == nullptr) return true;
    bool all = true;
    while (const dirent* e = all ? readdir(d) : nullptr) {
      const long tid = std::atol(e->d_name);
      if (tid == 0 || tid == me) continue;
      {
        const std::lock_guard lock(mu);
        if (here.contains(tid)) continue;
      }
      char text[256];
      const int f = open(("/proc/self/task/" + std::string(e->d_name) + "/stat").c_str(), O_RDONLY | O_CLOEXEC);
      if (f < 0) continue;   // it has ended
      const ssize_t n = read(f, text, sizeof text - 1);
      close(f);
      text[std::max<ssize_t>(n, 0)] = 0;
      const char* state = std::strrchr(text, ')');
      all = state == nullptr || state[1] == 0 || (state[2] != 'R' && state[2] != 'D');
    }
    closedir(d);
    return all;
  };
  {
    const std::lock_guard lock(mu);
    here.insert(me);
  }
  // twice in a row: a thread between two short sleeps looks for what it waits for in between
  int rounds = 0;
  for (int calm = 0; calm < 2 && rounds < 20000; ++rounds) {
    calm = quiet() ? calm + 1 : 0;
    usleep(100);
  }
  if (rounds == 20000) std::fprintf(stderr, "ze_null: a thread beside a submission never sleeps, going on\n");
  const std::lock_guard lock(mu);
  here.erase(me);
}

// B70_NULL_GATE: once the file exists, as many more submissions as the number in it pass, and the next ones stand here
// until it is gone.
void gate() {
  const std::string& g = st().gate;   // set once, at zeInit
  if (g.empty()) return;
  static std::mutex mu;
  static long left = -1;   // -1: the file has not been seen
  for (;;) {
    {
      const std::lock_guard lock(mu);
      FILE* f = std::fopen(g.c_str(), "r");
      if (f == nullptr) {
        left = -1;
        return;
      }
      if (left < 0 && std::fscanf(f, "%ld", &left) != 1) left = 0;
      std::fclose(f);
      if (left > 0) {
        --left;
        return;
      }
      if (FILE* here = std::fopen((g + ".closed").c_str(), "w")) std::fclose(here);
    }
    usleep(1000);
  }
}

// Address space at a multiple of `align`, mapped whole pages: what mmap gives, over-mapped and cut at both ends where
// more than a page is asked for.
void* reserve(size_t size, bool host, size_t align = 0) {
  const auto page = size_t(sysconf(_SC_PAGESIZE));
  size = (std::max<size_t>(size, 1) + page - 1) / page * page;
  const size_t more = align > page ? align : 0;
  void* p = mmap(nullptr, size + more, host ? PROT_READ | PROT_WRITE : PROT_NONE,
                 MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (p == MAP_FAILED) return nullptr;
  if (more == 0) return p;
  auto* raw = static_cast<uint8_t*>(p);
  auto* at = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(raw) + align - 1) / align * align);
  if (at != raw) munmap(raw, size_t(at - raw));
  if (at != raw + more) munmap(at + size, size_t(raw + more - at));
  return at;
}
// `theirs`: the caller's memory to take in place of the driver's own.
ze_result_t alloc(uint32_t card, const char* kind, size_t size, size_t align, bool host, void** out,
                  void* theirs = nullptr) {
  const std::lock_guard lock(st().mu);
  if (theirs && st().refuses_theirs) return ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY;
  void* p = theirs ? theirs : reserve(size, host, align);
  if (p == nullptr) return ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY;
  const bool keeps = !host && (st().whole || size <= kKeptAlloc);
  auto* kept = keeps ? static_cast<uint8_t*>(reserve(size, true)) : nullptr;
  if (keeps && kept == nullptr) return ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY;
  Alloc a{size, next_name(card, kind), host, kept};
  a.theirs = theirs != nullptr;
  say(card, "alloc " + a.name + " " + std::to_string(size) + (theirs ? " of the caller's" : ""));
  st().allocs[reinterpret_cast<uintptr_t>(p)] = std::move(a);
  *out = p;
  return ZE_RESULT_SUCCESS;
}

std::string events(ze_event_handle_t signal, uint32_t n, ze_event_handle_t* wait) {
  std::string s;
  if (signal) s += " sig=" + reinterpret_cast<Event*>(signal)->name;
  for (uint32_t i = 0; i < n; ++i) s += (i ? "," : " wait=") + reinterpret_cast<Event*>(wait[i])->name;
  return s;
}

// Adds the digest of each host-readable allocation of `reads`, as it is now, by name.
void read_now(const std::set<uintptr_t>& reads, std::map<std::string, std::string>& by_name) {
  for (uintptr_t base : reads) {
    const auto it = st().allocs.find(base);
    if (it != st().allocs.end()) by_name[it->second.name] = digest(reinterpret_cast<void*>(base), it->second.size);
  }
}
std::string reads_text(const std::map<std::string, std::string>& by_name) {
  std::string s;
  for (const auto& [name, d] : by_name) s += " " + name + "=" + d;
  return s.empty() ? s : " reads" + s;
}

bool ready(const Op& op) {
  if (!std::ranges::all_of(op.waits, [](const Event* e) { return e->set.load(); })) return false;
  if (op.word == nullptr) return true;
  const uint8_t* at = piece_at(op.word, 4, true).at;
  if (at == nullptr) refuse("a list waits for the word at " + where(op.word) + ", whose bytes are not kept");
  uint32_t v;
  std::memcpy(&v, at, sizeof v);
  return v >= op.value;
}
// Runs the head of `w` as far as its events allow; true when all of it has run.
bool run(Work& w) {
  if (w.list == nullptr) {
    if (!ready(w.own) || (w.own.kernel && !w.own.kernel())) return false;
    if (w.own.act) w.own.act();
  } else {
    // what the list reads of the host's memory is taken where its last wait ends: the host may write until then, and
    // whether the list stood there or found the event signalled makes no difference to the line
    const auto read = [&](size_t at) {
      if (w.submission && at == w.list->last_wait) read_now(w.list->reads, w.submission->reads);
    };
    if (w.list->ops.empty()) read(0);
    for (; w.at < w.list->ops.size(); ++w.at) {
      const Op& op = w.list->ops[w.at];
      if (!ready(op)) return false;
      read(w.at);
      if (op.kernel && !op.kernel()) return false;
      if (op.act) op.act();
    }
    if (w.submission && --w.submission->left == 0)
      finish(w.submission->card, *w.submission->line, reads_text(w.submission->reads));
  }
  if (w.fence) w.fence->set = true;
  return true;
}
// Every engine goes on as far as it can: an event one signals lets another go on.
void go_on() {
  auto& engines = st().waiting;
  for (bool moved = true; moved && !engines.empty();) {
    moved = false;
    for (Engine* e : engines)
      while (!e->todo.empty()) {
        const size_t at = e->todo.front().at;
        const bool done = run(e->todo.front());
        moved |= done || e->todo.front().at != at;
        if (!done) break;
        --e->todo.front().line->left;
        e->todo.pop_front();
      }
    std::erase_if(engines, [](const Engine* e) { return e->todo.empty(); });
  }
}

Engine& engine_of(uint32_t card, uint32_t group) {
  Engine& e = st().engines[{card, group}];
  if (e.name.empty()) e.name = "card " + std::to_string(card) + "'s " + (group == 0 ? "compute" : "copy") + " engine";
  return e;
}
// Whether a thread that may still let `op`, which stands, go on is not blocked itself. Every engine has gone as far as
// it can, so a list goes on only by what a host thread does next. An event no list signals may be given by any thread
// but one that works with the cards and has never signalled one; all else by any thread that works with the cards.
bool someone_else(const Op& op) {
  const bool by_host = std::ranges::any_of(op.waits, [](const Event* e) { return !e->set && !e->by_list; });
  DIR* d = opendir("/proc/self/task");
  if (d == nullptr) return true;
  bool found = false;
  while (const dirent* t = found ? nullptr : readdir(d)) {
    const long id = std::atol(t->d_name);
    if (id == 0 || std::ranges::contains(st().blocked, id)) continue;
    const auto h = std::ranges::find(st().hosts, id, &Host::id);
    found = by_host ? h == st().hosts.end() || h->signals : h != st().hosts.end();
  }
  closedir(d);
  return found;
}
// The end of the program where the call `what` waits for work of `l` that no thread is left to let go on. `bounded`: the
// call itself comes back; then only work behind an event the host alone signals counts, one lost on a card does not.
void end_if_stuck(const Line& l, const std::string& what, bool bounded) {
  go_on();   // the host may have written a word in memory of its own
  if (l.left == 0) return;
  const Work& w = l.engine->todo.front();
  const Op& op = w.list ? w.list->ops[w.at] : w.own;
  const auto stands = std::ranges::find_if(op.waits, [](const Event* e) { return !e->set; });
  if (bounded && (stands == op.waits.end() || (*stands)->by_list)) return;
  if (someone_else(op)) return;
  const std::string& who = w.list ? w.list->name : w.line->name;
  const std::string for_what = stands != op.waits.end() ? "the event " + (*stands)->name
                               : op.word                ? "the word at " + where(op.word)
                                                        : std::string("what its kernel polls for");
  refuse("deadlock on " + l.engine->name + ": " + who + " waits there for " + for_what + ", and the thread that would " +
         "let it go on is blocked behind it in " + what);
}
// The calling thread stands in `what` until the work of `l` that `done` asks for has run. The lock is held once here,
// and let go meanwhile: another thread may do what lets it end.
template <class F>
void stand(const Line& l, const std::string& what, F&& done) {
  if (done()) return;
  st().blocked.push_back(this_thread());
  while (!done()) {
    end_if_stuck(l, what, false);
    st().mu.unlock();
    usleep(20);
    st().mu.lock();
  }
  std::erase(st().blocked, this_thread());
}
// `w` as the next work of its engine, for `l`: run at once where nothing is before it and it waits for nothing. A
// synchronous list's command, `what` in the text, is waited for.
void issue(Line& l, Work w, const std::string& what = {}) {
  acts();
  Engine& e = *l.engine;
  if (e.todo.empty() && run(w)) {
    if (!st().waiting.empty()) go_on();
    return;
  }
  if (e.todo.empty()) st().waiting.push_back(&e);
  w.line = &l;
  ++l.left;
  e.todo.push_back(std::move(w));
  go_on();
  if (l.synchronous && l.left != 0)
    stand(l, what.empty() ? "a command of " + l.name : what, [&] { return l.left == 0; });
}
// A queue goes: what it has left is never run, and what is behind it goes on.
void drop(Line& l) {
  if (l.left == 0) return;
  std::erase_if(l.engine->todo, [&](const Work& w) { return w.line == &l; });
  go_on();
}

// One command of `l`, after `n` events: an immediate list's is written and issued now, a recorded list's when it is
// closed and submitted. `end`: the end of an immediate command's line, what it reads of the host's memory when it runs.
void append(List* l, std::string line, std::function<void()> act = {}, uint32_t n = 0,
            ze_event_handle_t* wait = nullptr, std::function<std::string()> end = {}, const void* word = nullptr,
            uint32_t value = 0, std::function<bool()> kernel = {}) {
  Op op{{}, std::move(act), std::move(kernel), word, value};
  for (uint32_t i = 0; i < n; ++i) op.waits.push_back(reinterpret_cast<Event*>(wait[i]));
  if (l->immediate) {
    line = l->name + ": " + std::move(line);
    const bool behind = !l->line.engine->todo.empty();
    const std::string what = l->line.synchronous && (behind || n || word || op.kernel) ? line : std::string();
    if (!end) {
      say(l->card, std::move(line));
    } else if (!behind && ready(op)) {
      say(l->card, std::move(line) + end());
    } else {
      op.act = [card = l->card, written = say_later(l->card, std::move(line)), end = std::move(end),
                then = std::move(op.act)] {
        finish(card, *written, end());
        if (then) then();
      };
    }
    if (behind || op.act || op.kernel || n || word) issue(l->line, {.own = std::move(op)}, what);
    return;
  }
  l->lines.push_back(std::move(line));
  if (n || word) l->last_wait = l->ops.size();
  if (op.act || op.kernel || n || word) l->ops.push_back(std::move(op));
}
// `act` also sets `e`, the event the command of a list of `card` signals.
void signal_act(uint32_t card, ze_event_handle_t e, std::function<void()>& act) {
  if (!e) return;
  Event* ev = reinterpret_cast<Event*>(e);
  ev->by_list = true;
  act = [card, ev, prev = std::move(act)] {
    if (prev) prev();
    give(card, ev);
  };
}
Device* device_of(ze_device_handle_t h) { return reinterpret_cast<Device*>(h); }
List* list_of(ze_command_list_handle_t h) { return reinterpret_cast<List*>(h); }

template <class T, class H>
ze_result_t destroy(H h) {
  delete reinterpret_cast<T*>(h);
  return ZE_RESULT_SUCCESS;
}

// An append while the driver is silent: an immediate list's command is carried out and its event set, nothing is
// written; a recorded list forgets it. One that has to wait allocates its place in the line.
template <class F>
ze_result_t quiet(ze_command_list_handle_t h, ze_event_handle_t signal, uint32_t n, ze_event_handle_t* wait, F&& act) {
  List* l = list_of(h);
  if (signal) reinterpret_cast<Event*>(signal)->by_list = true;
  if (!l->immediate) return ZE_RESULT_SUCCESS;
  acts();
  bool now = l->line.engine->todo.empty();
  for (uint32_t i = 0; i < n; ++i) now = now && reinterpret_cast<Event*>(wait[i])->set;
  if (now) {
    act();
    give(l->card, reinterpret_cast<Event*>(signal));
    if (!st().waiting.empty()) go_on();
    return ZE_RESULT_SUCCESS;
  }
  Op op;
  for (uint32_t i = 0; i < n; ++i) op.waits.push_back(reinterpret_cast<Event*>(wait[i]));
  op.act = [act, signal, card = l->card] {
    act();
    give(card, reinterpret_cast<Event*>(signal));
  };
  issue(l->line, {.own = std::move(op)});
  return ZE_RESULT_SUCCESS;
}
ze_result_t quiet(ze_command_list_handle_t l, ze_event_handle_t signal, uint32_t n = 0,
                  ze_event_handle_t* wait = nullptr) {
  return quiet(l, signal, n, wait, [] {});
}
// The engine asks for a long wait in pieces of a second (l0/error.h).
constexpr uint64_t kLongWait = 1'000'000'000;
// A host wait for `done`, for as long as asked: another thread's signal may end it. `l`: whose work it waits for, in the
// call `what`; one without a bound that nobody is left to end ends the program, as does a long one behind an event this
// thread itself would have to signal.
template <class F>
ze_result_t host_wait(uint64_t timeout_ns, F&& done, const Line* l = nullptr, const char* what = "") {
  side_threads_first();
  if (l && timeout_ns >= kLongWait) {
    const std::lock_guard lock(st().mu);
    if (!done()) {
      const std::string call = std::string(what) + " of " + l->name;
      if (timeout_ns == UINT64_MAX) {
        stand(*l, call, done);
        return ZE_RESULT_SUCCESS;
      }
      st().blocked.push_back(this_thread());
      end_if_stuck(*l, call, true);
      std::erase(st().blocked, this_thread());
    }
  }
  const auto real_ns = [] {
    timespec t{};
    syscall(SYS_clock_gettime, CLOCK_MONOTONIC, &t);   // not the program's clock, which may stand still
    return uint64_t(t.tv_sec) * 1000000000u + uint64_t(t.tv_nsec);
  };
  const uint64_t start = timeout_ns ? real_ns() : 0;
  for (;;) {
    {
      const std::lock_guard lock(st().mu);
      if (done()) return ZE_RESULT_SUCCESS;
    }
    if (timeout_ns == 0 || real_ns() - start >= timeout_ns) return ZE_RESULT_NOT_READY;
    usleep(20);
  }
}

// compute-runtime's experimental calls (l0/sync_event.cc)
struct WaitOnMemoryDesc {
  uint32_t action, scope;
};
struct WriteToMemoryDesc {
  uint32_t scope;
};
constexpr uint32_t kAtLeast = 1u << 3;   // the one comparison the engine asks for
ze_result_t wait_on_memory(ze_command_list_handle_t list, WaitOnMemoryDesc* d, void* ptr, uint32_t value,
                           ze_event_handle_t signal) {
  const std::lock_guard lock(st().mu);
  if (st().words && d->action != kAtLeast) return ZE_RESULT_ERROR_INVALID_ARGUMENT;
  List* l = list_of(list);
  const void* word = st().words ? ptr : nullptr;
  std::function<void()> act;
  signal_act(l->card, signal, act);
  if (st().silent) {
    if (l->immediate && (act || word || !l->line.engine->todo.empty()))
      issue(l->line, {.own = {{}, std::move(act), {}, word, value}});
    return ZE_RESULT_SUCCESS;
  }
  append(l, "wait-word " + where(ptr) + " action=" + std::to_string(d->action) + " value=" + std::to_string(value) +
                events(signal, 0, nullptr),
         std::move(act), 0, nullptr, {}, word, value);
  return ZE_RESULT_SUCCESS;
}
ze_result_t write_to_memory(ze_command_list_handle_t list, WriteToMemoryDesc*, void* ptr, uint64_t value) {
  const std::lock_guard lock(st().mu);
  List* l = list_of(list);
  const auto act = [card = l->card, ptr, value] {
    if (!lost(card, ze_null::Signal::Word)) carry(ptr, &value, sizeof value, false);
  };
  if (st().silent) return quiet(list, nullptr, 0, nullptr, act);
  append(l, "write-word " + where(ptr) + " value=" + std::to_string(value), act);
  return ZE_RESULT_SUCCESS;
}
}  // namespace

namespace ze_null {
void cards(uint32_t n, uint64_t memory) {
  const std::lock_guard lock(st().mu);
  st().n_cards = n;
  st().memory = memory;
  st().devices.clear();
}
size_t plain(uint32_t card) {
  const std::lock_guard lock(st().mu);
  return st().plain[card];
}
std::string stream(uint32_t card) {
  const std::lock_guard lock(st().mu);
  std::string out;
  for (const std::string& l : lines_of(card)) out += l + "\n";
  for (const auto& l : st().held[card]) out += l->text + (l->whole ? "" : kNotRun) + "\n";
  return out;
}
std::string record() {
  std::string out = "== host\n" + stream(kHost);
  uint32_t n;
  {
    const std::lock_guard lock(st().mu);
    n = uint32_t(std::max<size_t>(st().card_lines.size(), st().n_cards));
  }
  for (uint32_t c = 0; c < n; ++c) out += "== card " + std::to_string(c) + "\n" + stream(c);
  return out;
}
void mark(const std::string& text) {
  const std::lock_guard lock(st().mu);
  say(kHost, "-- " + text);
  for (uint32_t c = 0; c < st().n_cards; ++c) say(c, "-- " + text);
}
void silent(bool on) {
  const std::lock_guard lock(st().mu);
  st().silent = on;
}
void whole(bool on) {
  const std::lock_guard lock(st().mu);
  st().whole = on;
}
void refuse_theirs(bool on) {
  const std::lock_guard lock(st().mu);
  st().refuses_theirs = on;
}
void read(const void* p, void* to, size_t n) {
  const std::lock_guard lock(st().mu);
  for (size_t done = 0; done < n;) {
    const auto* at = static_cast<const uint8_t*>(p) + done;
    const Piece from = piece_at(at, n - done, true);
    if (from.at == nullptr) refuse("the bytes at " + where(at) + " are not kept (ze_null::whole)");
    std::memcpy(static_cast<uint8_t*>(to) + done, from.at, from.size);
    done += from.size;
  }
}
void write(void* p, const void* from, size_t n) {
  const std::lock_guard lock(st().mu);
  acts();
  for (size_t done = 0; done < n;) {
    auto* at = static_cast<uint8_t*>(p) + done;
    const Piece to = piece_at(at, n - done, true);
    if (to.at == nullptr) refuse("the bytes at " + where(at) + " are not kept (ze_null::whole)");
    std::memcpy(to.at, static_cast<const uint8_t*>(from) + done, to.size);
    done += to.size;
  }
  if (!st().in_kernel) go_on();   // a list may wait for a word among them
}
std::string sums() {
  const std::lock_guard lock(st().mu);
  std::vector<std::string> lines;
  const auto add = [&](const std::string& name, const uint8_t* p, size_t n) {
    constexpr size_t kTable = size_t(4) << 20;   // no table of addresses is longer
    std::vector<uint8_t> table;
    if (n <= kTable) {
      std::vector<Pointers> at;
      fnv_named(p, n, kFnvStart, &at);
      if (!at.empty()) {
        table.assign(p, p + n);
        for (size_t i = 0; i + 8 <= n; i += 8) {
          uint64_t w;
          std::memcpy(&w, p + i, 8);
          if (find(reinterpret_cast<void*>(w)) != st().allocs.end()) std::memset(table.data() + i, 0, 8);
        }
        p = table.data();
      }
    }
    if (n == 0 || (p[0] == 0 && std::memcmp(p, p + 1, n - 1) == 0)) return;
    lines.push_back(name.substr(0, name.find('.')) + " " + std::to_string(n) + " " + hex(common::word_sum(p, n)));
  };
  for (const auto& [at, a] : st().allocs)
    if (const auto* p = a.host ? reinterpret_cast<const uint8_t*>(at) : a.kept)
      add(a.name.starts_with("host") ? "host" : a.name, p, a.size);
  for (const Phys* ph : st().phys)
    if (ph->kept) add(ph->name, ph->kept.get(), ph->size);
  std::sort(lines.begin(), lines.end());
  std::string out;
  for (const std::string& l : lines) out += l + "\n";
  return out;
}
void kernel(const std::string& entry, HostKernel fn) {
  const std::lock_guard lock(st().mu);
  st().kernels.insert_or_assign(entry, std::move(fn));
}
void words(bool on) {
  const std::lock_guard lock(st().mu);
  st().words = on;
}
void lose(uint32_t card, Signal kind, uint32_t n, uint32_t times) {
  const std::lock_guard lock(st().mu);
  st().losses[card].left[size_t(kind)] = n;
  st().losses[card].more[size_t(kind)] = n == 0 || times == 0 ? 0 : times - 1;
}
uint32_t to_lose(uint32_t card, Signal kind) {
  const std::lock_guard lock(st().mu);
  return st().losses[card].left[size_t(kind)];
}
void clear() {
  const std::lock_guard lock(st().mu);
  st().host_lines.clear();
  for (auto& l : st().card_lines) l.clear();
  st().held.clear();
}
}  // namespace ze_null

extern "C" {

// --- the driver and its cards -----------------------------------------------------------------------------------

ze_result_t zeInit(ze_init_flags_t) {
  const std::lock_guard lock(st().mu);
  State& s = st();
  if (const char* n = std::getenv("B70_NULL_CARDS"); n && s.devices.empty()) s.n_cards = uint32_t(std::atoi(n));
  if (const char* f = std::getenv("B70_NULL_RECORD"); f && s.files_prefix.empty()) s.files_prefix = f;
  if (const char* g = std::getenv("B70_NULL_GATE")) s.gate = g;
  if (const char* a = std::getenv("B70_NULL_ANSWERS")) {
    std::string text = a;
    if (*a == '@') {
      std::ifstream f(a + 1);
      if (!f) {
        std::fprintf(stderr, "ze_null: cannot read %s\n", a + 1);
        std::abort();
      }
      text.assign(std::istreambuf_iterator<char>(f), {});
    }
    s.answers = parse_answers(text);
  }
  while (s.devices.size() < s.n_cards) {
    s.devices.push_back(std::make_unique<Device>());
    s.devices.back()->card = uint32_t(s.devices.size() - 1);
  }
  return ZE_RESULT_SUCCESS;
}
ze_result_t zeDriverGet(uint32_t* count, ze_driver_handle_t* drivers) {
  if (drivers && *count >= 1) drivers[0] = reinterpret_cast<ze_driver_handle_t>(&st().driver);
  *count = 1;
  return ZE_RESULT_SUCCESS;
}
ze_result_t zeDriverGetProperties(ze_driver_handle_t, ze_driver_properties_t* p) {
  p->driverVersion = 0x01030000u + 0xFFFFu;   // newer than every build the engine asks for
  return ZE_RESULT_SUCCESS;
}
ze_result_t zeDriverGetExtensionFunctionAddress(ze_driver_handle_t, const char* name, void** fn) {
  if (std::strcmp(name, "zexCommandListAppendWaitOnMemory") == 0)
    *fn = reinterpret_cast<void*>(&wait_on_memory);
  else if (std::strcmp(name, "zexCommandListAppendWriteToMemory") == 0)
    *fn = reinterpret_cast<void*>(&write_to_memory);
  else
    return ZE_RESULT_ERROR_UNSUPPORTED_FEATURE;
  return ZE_RESULT_SUCCESS;
}
ze_result_t zeDeviceGet(ze_driver_handle_t, uint32_t* count, ze_device_handle_t* devices) {
  const std::lock_guard lock(st().mu);
  const uint32_t n = uint32_t(st().devices.size());
  if (devices)
    for (uint32_t i = 0; i < std::min(*count, n); ++i)
      devices[i] = reinterpret_cast<ze_device_handle_t>(st().devices[i].get());
  *count = n;
  return ZE_RESULT_SUCCESS;
}
ze_result_t zeDeviceGetProperties(ze_device_handle_t d, ze_device_properties_t* p) {
  // an Arc Pro B70's shape: 32 Xe cores of 8 EUs
  p->type = ZE_DEVICE_TYPE_GPU;
  p->vendorId = 0x8086;
  p->deviceId = 0xE223;
  p->flags = 0;
  p->subdeviceId = 0;
  p->coreClockRate = 0;
  p->maxMemAllocSize = st().memory;
  p->maxHardwareContexts = 1;
  p->maxCommandQueuePriority = 0;
  p->numThreadsPerEU = 8;
  p->physicalEUSimdWidth = 16;
  p->numEUsPerSubslice = 8;
  p->numSubslicesPerSlice = 32;
  p->numSlices = 1;
  p->timerResolution = 1000000;
  p->timestampValidBits = 64;
  p->kernelTimestampValidBits = 32;
  std::snprintf(p->name, sizeof p->name, "a card that is not there (%u)", device_of(d)->card);
  for (auto* x = static_cast<ze_base_properties_t*>(p->pNext); x != nullptr;
       x = static_cast<ze_base_properties_t*>(x->pNext))
    if (x->stype == ZE_STRUCTURE_TYPE_DEVICE_IP_VERSION_EXT)
      reinterpret_cast<ze_device_ip_version_ext_t*>(x)->ipVersion = 0;
  return ZE_RESULT_SUCCESS;
}
ze_result_t zeDeviceGetComputeProperties(ze_device_handle_t, ze_device_compute_properties_t* p) {
  p->maxTotalGroupSize = 1024;
  p->maxGroupSizeX = p->maxGroupSizeY = p->maxGroupSizeZ = 1024;
  p->maxGroupCountX = p->maxGroupCountY = p->maxGroupCountZ = UINT32_MAX;
  p->maxSharedLocalMemory = 65536;
  p->numSubGroupSizes = 2;
  p->subGroupSizes[0] = 16;
  p->subGroupSizes[1] = 32;
  return ZE_RESULT_SUCCESS;
}
ze_result_t zeDeviceGetMemoryProperties(ze_device_handle_t, uint32_t* count, ze_device_memory_properties_t* p) {
  if (p && *count >= 1) {
    p[0].flags = 0;
    p[0].maxClockRate = 0;
    p[0].maxBusWidth = 0;
    p[0].totalSize = st().memory;
    std::snprintf(p[0].name, sizeof p[0].name, "card memory");
  }
  *count = 1;
  return ZE_RESULT_SUCCESS;
}
// Group 0 computes and copies, group 1 is the copy-only engine.
ze_result_t zeDeviceGetCommandQueueGroupProperties(ze_device_handle_t, uint32_t* count,
                                                   ze_command_queue_group_properties_t* p) {
  if (p && *count >= 2) {
    p[0].flags = ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE | ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY;
    p[1].flags = ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY;
    for (int i = 0; i < 2; ++i) {
      p[i].maxMemoryFillPatternSize = 4;
      p[i].numQueues = 1;
    }
  }
  *count = 2;
  return ZE_RESULT_SUCCESS;
}
ze_result_t zeDeviceGetStatus(ze_device_handle_t) { return ZE_RESULT_SUCCESS; }
ze_result_t zeDevicePciGetPropertiesExt(ze_device_handle_t, ze_pci_ext_properties_t*) {
  return ZE_RESULT_ERROR_UNSUPPORTED_FEATURE;
}
ze_result_t zeDeviceCanAccessPeer(ze_device_handle_t, ze_device_handle_t, ze_bool_t* value) {
  *value = 1;
  return ZE_RESULT_SUCCESS;
}
ze_result_t zeContextCreate(ze_driver_handle_t, const ze_context_desc_t*, ze_context_handle_t* c) {
  *c = reinterpret_cast<ze_context_handle_t>(&st().context);
  return ZE_RESULT_SUCCESS;
}
ze_result_t zeContextDestroy(ze_context_handle_t) { return ZE_RESULT_SUCCESS; }
ze_result_t zeContextMakeMemoryResident(ze_context_handle_t, ze_device_handle_t, void*, size_t) {
  return ZE_RESULT_SUCCESS;
}

// --- memory -----------------------------------------------------------------------------------------------------

ze_result_t zeMemAllocDevice(ze_context_handle_t, const ze_device_mem_alloc_desc_t* asked, size_t size, size_t align,
                             ze_device_handle_t d, void** p) {
  for (auto* x = static_cast<const ze_base_desc_t*>(asked->pNext); x != nullptr; x = static_cast<const ze_base_desc_t*>(x->pNext))
    if (x->stype == ZE_STRUCTURE_TYPE_MEMORY_COMPRESSION_HINTS_EXT_DESC &&
        reinterpret_cast<const ze_memory_compression_hints_ext_desc_t*>(x)->flags == ZE_MEMORY_COMPRESSION_HINTS_EXT_FLAG_UNCOMPRESSED) {
      const std::lock_guard lock(st().mu);
      st().plain[device_of(d)->card] += size;
    }
  return alloc(device_of(d)->card, "dev", size, align, false, p);
}
// With compute-runtime's ZEX_HOST_MEM_ALLOC_FLAG_USE_HOST_PTR (zex_memory.h) the memory at *p, which stays the
// caller's.
ze_result_t zeMemAllocHost(ze_context_handle_t, const ze_host_mem_alloc_desc_t* asked, size_t size, size_t align,
                           void** p) {
  return alloc(kHost, "host", size, align, true, p, asked->flags & ZE_BIT(30) ? *p : nullptr);
}
ze_result_t zeMemAllocShared(ze_context_handle_t, const ze_device_mem_alloc_desc_t*, const ze_host_mem_alloc_desc_t*,
                             size_t size, size_t align, ze_device_handle_t d, void** p) {
  return alloc(d ? device_of(d)->card : kHost, "shared", size, align, true, p);
}
ze_result_t zeMemFree(ze_context_handle_t, void* p) {
  const std::lock_guard lock(st().mu);
  const auto it = st().allocs.find(reinterpret_cast<uintptr_t>(p));
  if (it == st().allocs.end()) return ZE_RESULT_ERROR_INVALID_ARGUMENT;
  if (!it->second.theirs) munmap(p, std::max<size_t>(it->second.size, 1));
  if (it->second.kept) munmap(it->second.kept, std::max<size_t>(it->second.size, 1));
  st().allocs.erase(it);
  return ZE_RESULT_SUCCESS;
}
ze_result_t zeMemGetAddressRange(ze_context_handle_t, const void* p, void** base, size_t* size) {
  const std::lock_guard lock(st().mu);
  const auto it = find(p);
  if (it == st().allocs.end()) return ZE_RESULT_ERROR_INVALID_ARGUMENT;
  if (base) *base = reinterpret_cast<void*>(it->first);
  if (size) *size = it->second.size;
  return ZE_RESULT_SUCCESS;
}
ze_result_t zeVirtualMemQueryPageSize(ze_context_handle_t, ze_device_handle_t, size_t size, size_t* page) {
  *page = size < (size_t(2) << 20) ? size_t(64) << 10 : size_t(2) << 20;   // the driver's two page sizes
  return ZE_RESULT_SUCCESS;
}
ze_result_t zeVirtualMemReserve(ze_context_handle_t, const void*, size_t size, void** p) {
  // a range that starts on the larger page size above
  const size_t page = size_t(2) << 20;
  const std::lock_guard lock(st().mu);
  void* at = reserve(size, false, page);
  if (at == nullptr) return ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY;
  Alloc a{size, next_name(kHost, "virt"), false, nullptr, true};
  say(kHost, "reserve " + a.name + " " + std::to_string(size));
  st().allocs[reinterpret_cast<uintptr_t>(at)] = std::move(a);
  *p = at;
  return ZE_RESULT_SUCCESS;
}
ze_result_t zeVirtualMemFree(ze_context_handle_t, const void* p, size_t) {
  const std::lock_guard lock(st().mu);
  // the address range stays reserved: no name is given twice
  st().allocs.erase(reinterpret_cast<uintptr_t>(p));
  return ZE_RESULT_SUCCESS;
}
ze_result_t zePhysicalMemCreate(ze_context_handle_t, ze_device_handle_t d, ze_physical_mem_desc_t* desc,
                                ze_physical_mem_handle_t* out) {
  const std::lock_guard lock(st().mu);
  auto* ph = new Phys{device_of(d)->card, next_name(device_of(d)->card, "phys"), {}};
  if (st().whole) {
    auto* bytes = static_cast<uint8_t*>(reserve(desc->size, true));
    if (bytes == nullptr) return ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY;
    ph->kept = {bytes, [size = desc->size](uint8_t* b) { munmap(b, size); }};
  }
  ph->size = desc->size;
  st().phys.insert(ph);
  say(ph->card, "alloc " + ph->name + " " + std::to_string(desc->size));
  *out = reinterpret_cast<ze_physical_mem_handle_t>(ph);
  return ZE_RESULT_SUCCESS;
}
ze_result_t zePhysicalMemDestroy(ze_context_handle_t, ze_physical_mem_handle_t h) {
  {
    const std::lock_guard lock(st().mu);
    st().phys.erase(reinterpret_cast<const Phys*>(h));
  }
  return destroy<Phys>(h);
}
ze_result_t zeVirtualMemMap(ze_context_handle_t, const void* p, size_t size, ze_physical_mem_handle_t h, size_t offset,
                            ze_memory_access_attribute_t) {
  const std::lock_guard lock(st().mu);
  const Phys* ph = reinterpret_cast<Phys*>(h);
  say(ph->card, "map " + where(p) + " " + std::to_string(size) + " " + ph->name + "+" + std::to_string(offset));
  st().parts[reinterpret_cast<uintptr_t>(p)] = {size, ph->kept, offset};
  return ZE_RESULT_SUCCESS;
}
ze_result_t zeVirtualMemUnmap(ze_context_handle_t, const void* p, size_t size) {
  const std::lock_guard lock(st().mu);
  say(kHost, "unmap " + where(p) + " " + std::to_string(size));
  auto& parts = st().parts;
  const auto from = reinterpret_cast<uintptr_t>(p);
  parts.erase(parts.lower_bound(from), parts.lower_bound(from + size));
  return ZE_RESULT_SUCCESS;
}

// --- binaries and kernels ---------------------------------------------------------------------------------------

ze_result_t zeModuleCreate(ze_context_handle_t, ze_device_handle_t d, const ze_module_desc_t* desc,
                           ze_module_handle_t* out, ze_module_build_log_handle_t* log) {
  if (log) *log = nullptr;
  auto* m = new Module{device_of(d)->card, hex(fnv(desc->pInputModule, desc->inputSize)), {}};
  // a compiled binary's description lists its kernels, one "  - name: <entry>" each
  const std::string_view text(reinterpret_cast<const char*>(desc->pInputModule), desc->inputSize), item = "\n  - name:";
  for (size_t at = text.find(item); at != text.npos; at = text.find(item, at)) {
    at = text.find_first_not_of(' ', at + item.size());
    if (at == text.npos) break;
    m->entries.emplace(text.substr(at, text.find('\n', at) - at));
  }
  *out = reinterpret_cast<ze_module_handle_t>(m);
  return ZE_RESULT_SUCCESS;
}
ze_result_t zeModuleDestroy(ze_module_handle_t h) { return destroy<Module>(h); }
ze_result_t zeModuleGetKernelNames(ze_module_handle_t h, uint32_t* count, const char** names) {
  const auto& entries = reinterpret_cast<Module*>(h)->entries;
  if (names) {
    auto it = entries.begin();
    for (uint32_t i = 0; i < *count && it != entries.end(); ++i, ++it) names[i] = it->c_str();
  }
  *count = uint32_t(entries.size());
  return ZE_RESULT_SUCCESS;
}
ze_result_t zeModuleBuildLogDestroy(ze_module_build_log_handle_t) { return ZE_RESULT_SUCCESS; }
ze_result_t zeModuleBuildLogGetString(ze_module_build_log_handle_t, size_t* size, char*) {
  *size = 0;
  return ZE_RESULT_SUCCESS;
}
ze_result_t zeKernelCreate(ze_module_handle_t m, const ze_kernel_desc_t* desc, ze_kernel_handle_t* out) {
  const Module* mod = reinterpret_cast<Module*>(m);
  if (!mod->entries.empty() && !mod->entries.contains(desc->pKernelName)) return ZE_RESULT_ERROR_INVALID_KERNEL_NAME;
  auto* k = new Kernel;
  k->card = mod->card;
  k->name = mod->digest + ":" + desc->pKernelName;
  k->entry = desc->pKernelName;
  *out = reinterpret_cast<ze_kernel_handle_t>(k);
  return ZE_RESULT_SUCCESS;
}
ze_result_t zeKernelDestroy(ze_kernel_handle_t h) { return destroy<Kernel>(h); }
ze_result_t zeKernelGetName(ze_kernel_handle_t h, size_t* size, char* name) {
  const std::string& entry = reinterpret_cast<Kernel*>(h)->entry;
  if (name) std::snprintf(name, *size, "%s", entry.c_str());
  *size = entry.size() + 1;
  return ZE_RESULT_SUCCESS;
}
ze_result_t zeKernelGetProperties(ze_kernel_handle_t, ze_kernel_properties_t* p) {
  const ze_structure_type_t stype = p->stype;
  void* next = p->pNext;
  *p = {};
  p->stype = stype;
  p->pNext = next;
  p->requiredGroupSizeX = ze_null::kGroup;
  p->requiredGroupSizeY = p->requiredGroupSizeZ = 1;
  return ZE_RESULT_SUCCESS;
}
ze_result_t zeKernelSetArgumentValue(ze_kernel_handle_t h, uint32_t index, size_t size, const void* value) {
  const std::lock_guard lock(st().mu);
  if (st().silent) return ZE_RESULT_SUCCESS;
  Kernel* k = reinterpret_cast<Kernel*>(h);
  k->reads.erase(index);
  k->values.erase(index);
  k->ptrs.erase(index);
  if (value == nullptr) {
    k->args[index] = "null";
    return ZE_RESULT_SUCCESS;
  }
  if (size == sizeof(void*)) {
    void* p;
    std::memcpy(&p, value, sizeof p);
    if (const auto it = find(p); it != st().allocs.end()) {
      k->args[index] = where(p);
      k->ptrs[index] = reinterpret_cast<uintptr_t>(p);
      if (it->second.host) k->reads[index] = it->first;
      return ZE_RESULT_SUCCESS;
    }
  }
  k->values[index].assign(static_cast<const uint8_t*>(value), static_cast<const uint8_t*>(value) + size);
  std::string s;
  if (size <= 16) {
    char b[3];
    for (size_t i = 0; i < size; ++i) {
      std::snprintf(b, sizeof b, "%02x", static_cast<const uint8_t*>(value)[i]);
      s += b;
    }
  } else {
    s = digest_and_pointers(value, size);
  }
  k->args[index] = std::move(s);
  return ZE_RESULT_SUCCESS;
}
ze_result_t zeKernelSetGroupSize(ze_kernel_handle_t h, uint32_t x, uint32_t y, uint32_t z) {
  const std::lock_guard lock(st().mu);
  Kernel* k = reinterpret_cast<Kernel*>(h);
  k->group[0] = x;
  k->group[1] = y;
  k->group[2] = z;
  return ZE_RESULT_SUCCESS;
}
ze_result_t zeKernelSetIndirectAccess(ze_kernel_handle_t h, ze_kernel_indirect_access_flags_t flags) {
  const std::lock_guard lock(st().mu);
  reinterpret_cast<Kernel*>(h)->name += " indirect=" + std::to_string(flags);
  return ZE_RESULT_SUCCESS;
}

// --- lists ------------------------------------------------------------------------------------------------------

ze_result_t zeCommandListCreate(ze_context_handle_t, ze_device_handle_t d, const ze_command_list_desc_t* desc,
                                ze_command_list_handle_t* out) {
  const std::lock_guard lock(st().mu);
  auto* l = new List;
  l->card = device_of(d)->card;
  l->name = next_name(l->card, "L");
  l->in_order = desc->flags & ZE_COMMAND_LIST_FLAG_IN_ORDER;
  say(l->card, "list " + l->name + " group=" + std::to_string(desc->commandQueueGroupOrdinal) + " flags=" +
                   std::to_string(desc->flags));
  *out = reinterpret_cast<ze_command_list_handle_t>(l);
  return ZE_RESULT_SUCCESS;
}
ze_result_t zeCommandListCreateImmediate(ze_context_handle_t, ze_device_handle_t d, const ze_command_queue_desc_t* desc,
                                         ze_command_list_handle_t* out) {
  const std::lock_guard lock(st().mu);
  auto* l = new List;
  l->card = device_of(d)->card;
  l->immediate = true;
  l->name = next_name(l->card, "I");
  l->in_order = desc->flags & ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
  l->line = {&engine_of(l->card, desc->ordinal), l->name, 0, desc->mode == ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS};
  say(l->card, "immediate " + l->name + " group=" + std::to_string(desc->ordinal) + " index=" +
                   std::to_string(desc->index) + " flags=" + std::to_string(desc->flags) + " mode=" +
                   std::to_string(desc->mode));
  *out = reinterpret_cast<ze_command_list_handle_t>(l);
  return ZE_RESULT_SUCCESS;
}
ze_result_t zeCommandListDestroy(ze_command_list_handle_t h) {
  const std::lock_guard lock(st().mu);
  const Line& l = list_of(h)->line;   // a recorded list's has nothing left
  stand(l, "zeCommandListDestroy of " + l.name, [&] { return l.left == 0; });   // the driver waits, without a bound
  return destroy<List>(h);
}
ze_result_t zeCommandListClose(ze_command_list_handle_t h) {
  const std::lock_guard lock(st().mu);
  List* l = list_of(h);
  say(l->card, l->name + " {");
  for (std::string& line : l->lines) say(l->card, "  " + std::move(line));
  say(l->card, "}");
  l->lines.clear();
  return ZE_RESULT_SUCCESS;
}
ze_result_t zeCommandListHostSynchronize(ze_command_list_handle_t h, uint64_t timeout) {
  const Line* l = &list_of(h)->line;
  return host_wait(timeout, [l] { return l->left == 0; }, l, "zeCommandListHostSynchronize");
}

ze_result_t zeCommandListAppendLaunchKernel(ze_command_list_handle_t h, ze_kernel_handle_t kh, const ze_group_count_t* n,
                                            ze_event_handle_t signal, uint32_t n_wait, ze_event_handle_t* wait) {
  const std::lock_guard lock(st().mu);
  List* l = list_of(h);
  const Kernel* k = reinterpret_cast<Kernel*>(kh);
  if (l->in_order) ++l->turn;
  std::function<bool()> kernel = host_kernel(*k, *n, l->turn);
  if (st().silent && !(kernel && l->immediate)) return quiet(h, signal, n_wait, wait);
  if (st().silent) {
    Op op{{}, {}, std::move(kernel), nullptr, 0};
    for (uint32_t i = 0; i < n_wait; ++i) op.waits.push_back(reinterpret_cast<Event*>(wait[i]));
    signal_act(l->card, signal, op.act);
    issue(l->line, {.own = std::move(op)});
    return ZE_RESULT_SUCCESS;
  }
  std::string line = "launch " + k->name + " gs=" + std::to_string(k->group[0]) + "," + std::to_string(k->group[1]) +
                     "," + std::to_string(k->group[2]) + " n=" + std::to_string(n->groupCountX) + "," +
                     std::to_string(n->groupCountY) + "," + std::to_string(n->groupCountZ) + " [";
  bool first = true;
  for (const auto& [i, a] : k->args) {
    line += (first ? "" : " ") + std::to_string(i) + "=" + a;
    first = false;
  }
  line += "]" + events(signal, n_wait, wait);
  std::set<uintptr_t> reads;
  for (const auto& [i, base] : k->reads) reads.insert(base);
  std::function<std::string()> end;
  if (!l->immediate) {
    l->reads.insert(reads.begin(), reads.end());
  } else if (!reads.empty()) {
    end = [reads = std::move(reads)] {
      std::map<std::string, std::string> by_name;
      read_now(reads, by_name);
      return reads_text(by_name);
    };
  }
  std::function<void()> act = answer_act(*k, n->groupCountX);
  signal_act(list_of(h)->card, signal, act);
  append(l, std::move(line), std::move(act), n_wait, wait, std::move(end), nullptr, 0, std::move(kernel));
  return ZE_RESULT_SUCCESS;
}
ze_result_t zeCommandListAppendMemoryCopy(ze_command_list_handle_t h, void* dst, const void* src, size_t size,
                                          ze_event_handle_t signal, uint32_t n_wait, ze_event_handle_t* wait) {
  const std::lock_guard lock(st().mu);
  if (st().silent) return quiet(h, signal, n_wait, wait, [=] { carry(dst, src, size, false); });
  List* l = list_of(h);
  const auto s = find(src), d = find(dst);
  const bool src_ours = s != st().allocs.end(), dst_ours = d != st().allocs.end();
  std::string line = "copy " + where(dst) + " <- " + where(src) + " " + std::to_string(size);
  std::function<std::string()> end;
  // memory that is not the driver's is read when the copy is appended: its digest stands in for its name
  if (!src_ours)
    line += " " + digest_and_pointers(src, size) + events(signal, n_wait, wait);
  else if (s->second.host && l->immediate)
    end = [src, size, after = events(signal, n_wait, wait)] { return " " + digest_and_pointers(src, size) + after; };
  else
    line += events(signal, n_wait, wait);
  if (src_ours && s->second.host && !l->immediate) l->reads.insert(s->first);
  std::function<void()> act;
  // a recorded list only between the driver's own allocations
  if (l->immediate || (src_ours && dst_ours))
    act = [dst, src, size, ours = !l->immediate] { carry(dst, src, size, ours); };
  signal_act(list_of(h)->card, signal, act);
  append(l, std::move(line), std::move(act), n_wait, wait, std::move(end));
  return ZE_RESULT_SUCCESS;
}
ze_result_t zeCommandListAppendMemoryCopyRegion(ze_command_list_handle_t h, void* dst, const ze_copy_region_t* dr,
                                                uint32_t dst_pitch, uint32_t dst_slice, const void* src,
                                                const ze_copy_region_t* sr, uint32_t src_pitch, uint32_t src_slice,
                                                ze_event_handle_t signal, uint32_t n_wait, ze_event_handle_t* wait) {
  const std::lock_guard lock(st().mu);
  if (st().silent)
    return quiet(h, signal, n_wait, wait, [=, dr = *dr, sr = *sr] {
      carry_region(dst, dr, dst_pitch, dst_slice, src, sr, src_pitch, src_slice, false);
    });
  List* l = list_of(h);
  const auto region = [](const ze_copy_region_t* r, uint32_t pitch, uint32_t slice) {
    return "(" + std::to_string(r->originX) + "," + std::to_string(r->originY) + "," + std::to_string(r->originZ) + " " +
           std::to_string(r->width) + "x" + std::to_string(r->height) + "x" + std::to_string(r->depth) + " pitch " +
           std::to_string(pitch) + "," + std::to_string(slice) + ")";
  };
  std::function<void()> act;
  if (l->immediate || (find(src) != st().allocs.end() && find(dst) != st().allocs.end()))
    act = [=, ours = !l->immediate, dr = *dr, sr = *sr] {
      carry_region(dst, dr, dst_pitch, dst_slice, src, sr, src_pitch, src_slice, ours);
    };
  signal_act(list_of(h)->card, signal, act);
  append(l, "copy-region " + where(dst) + region(dr, dst_pitch, dst_slice) + " <- " + where(src) +
                region(sr, src_pitch, src_slice) + events(signal, n_wait, wait),
         std::move(act), n_wait, wait);
  return ZE_RESULT_SUCCESS;
}
ze_result_t zeCommandListAppendMemoryFill(ze_command_list_handle_t h, void* ptr, const void* pattern, size_t pattern_size,
                                          size_t size, ze_event_handle_t signal, uint32_t n_wait,
                                          ze_event_handle_t* wait) {
  const std::lock_guard lock(st().mu);
  if (st().silent) {
    std::array<uint8_t, 128> pat{};
    std::memcpy(pat.data(), pattern, std::min(pattern_size, pat.size()));
    return quiet(h, signal, n_wait, wait, [=] { fill(ptr, pat.data(), pattern_size, size, false); });
  }
  List* l = list_of(h);
  std::string pat(static_cast<const char*>(pattern), pattern_size);
  std::function<void()> act;
  if (l->immediate || find(ptr) != st().allocs.end())
    act = [ptr, pat, size, ours = !l->immediate] { fill(ptr, pat.data(), pat.size(), size, ours); };
  signal_act(list_of(h)->card, signal, act);
  append(l, "fill " + where(ptr) + " " + std::to_string(size) + " pattern=" + hex(fnv(pattern, pattern_size)) +
                events(signal, n_wait, wait),
         std::move(act), n_wait, wait);
  return ZE_RESULT_SUCCESS;
}
ze_result_t zeCommandListAppendBarrier(ze_command_list_handle_t h, ze_event_handle_t signal, uint32_t n_wait,
                                       ze_event_handle_t* wait) {
  const std::lock_guard lock(st().mu);
  ++list_of(h)->turn;
  if (st().silent) return quiet(h, signal, n_wait, wait);
  std::function<void()> act;
  signal_act(list_of(h)->card, signal, act);
  append(list_of(h), "barrier" + events(signal, n_wait, wait), std::move(act), n_wait, wait);
  return ZE_RESULT_SUCCESS;
}
ze_result_t zeCommandListAppendWaitOnEvents(ze_command_list_handle_t h, uint32_t n, ze_event_handle_t* e) {
  const std::lock_guard lock(st().mu);
  if (st().silent) return quiet(h, nullptr, n, e);
  append(list_of(h), "wait" + events(nullptr, n, e), {}, n, e);
  return ZE_RESULT_SUCCESS;
}
ze_result_t zeCommandListAppendEventReset(ze_command_list_handle_t h, ze_event_handle_t e) {
  const std::lock_guard lock(st().mu);
  if (st().silent) return quiet(h, nullptr, 0, nullptr, [e] { set_event(e, false); });
  Event* ev = reinterpret_cast<Event*>(e);
  append(list_of(h), "reset " + ev->name, [ev] { ev->set = false; });
  return ZE_RESULT_SUCCESS;
}
ze_result_t zeCommandListAppendWriteGlobalTimestamp(ze_command_list_handle_t h, uint64_t* dst, ze_event_handle_t signal,
                                                    uint32_t n_wait, ze_event_handle_t* wait) {
  const std::lock_guard lock(st().mu);
  if (st().silent) return quiet(h, signal, n_wait, wait);
  std::function<void()> act;
  signal_act(list_of(h)->card, signal, act);
  append(list_of(h), "timestamp " + where(dst) + events(signal, n_wait, wait), std::move(act), n_wait, wait);
  return ZE_RESULT_SUCCESS;
}

// --- queues, fences, events -------------------------------------------------------------------------------------

ze_result_t zeCommandQueueCreate(ze_context_handle_t, ze_device_handle_t d, const ze_command_queue_desc_t* desc,
                                 ze_command_queue_handle_t* out) {
  const std::lock_guard lock(st().mu);
  auto* q = new Queue{device_of(d)->card, next_name(device_of(d)->card, "Q"), {}};
  q->line = {&engine_of(q->card, desc->ordinal), q->name};
  say(q->card, "queue " + q->name + " group=" + std::to_string(desc->ordinal) + " index=" + std::to_string(desc->index) +
                   " flags=" + std::to_string(desc->flags) + " mode=" + std::to_string(desc->mode));
  *out = reinterpret_cast<ze_command_queue_handle_t>(q);
  return ZE_RESULT_SUCCESS;
}
ze_result_t zeCommandQueueDestroy(ze_command_queue_handle_t h) {
  const std::lock_guard lock(st().mu);
  drop(reinterpret_cast<Queue*>(h)->line);
  return destroy<Queue>(h);
}
ze_result_t zeCommandQueueExecuteCommandLists(ze_command_queue_handle_t h, uint32_t n, ze_command_list_handle_t* lists,
                                              ze_fence_handle_t fence) {
  side_threads_first();
  gate();
  const std::lock_guard lock(st().mu);
  Queue* q = reinterpret_cast<Queue*>(h);
  std::shared_ptr<Submission> submission;
  if (!st().silent) {
    std::string line = "submit " + q->name + " [";
    for (uint32_t i = 0; i < n; ++i) line += (i ? " " : "") + list_of(lists[i])->name;
    line += std::string("]") + (fence ? " fence" : "");
    if (n == 0)
      say(q->card, std::move(line));
    else
      submission = std::make_shared<Submission>(q->card, say_later(q->card, std::move(line)));
    if (submission) submission->left = n;
  }
  for (uint32_t i = 0; i < n; ++i)
    issue(q->line, {.list = list_of(lists[i]),
                    .fence = i + 1 == n ? reinterpret_cast<Fence*>(fence) : nullptr,
                    .submission = submission});
  return ZE_RESULT_SUCCESS;
}
ze_result_t zeCommandQueueSynchronize(ze_command_queue_handle_t h, uint64_t timeout) {
  const Line* l = &reinterpret_cast<Queue*>(h)->line;
  return host_wait(timeout, [l] { return l->left == 0; }, l, "zeCommandQueueSynchronize");
}
ze_result_t zeFenceCreate(ze_command_queue_handle_t q, const ze_fence_desc_t*, ze_fence_handle_t* out) {
  *out = reinterpret_cast<ze_fence_handle_t>(new Fence{&reinterpret_cast<Queue*>(q)->line});
  return ZE_RESULT_SUCCESS;
}
ze_result_t zeFenceDestroy(ze_fence_handle_t h) { return destroy<Fence>(h); }
ze_result_t zeFenceHostSynchronize(ze_fence_handle_t h, uint64_t timeout) {
  const Fence* f = reinterpret_cast<Fence*>(h);
  return host_wait(timeout, [f] { return f->set; }, f->line, "zeFenceHostSynchronize");
}
ze_result_t zeFenceReset(ze_fence_handle_t h) {
  const std::lock_guard lock(st().mu);
  reinterpret_cast<Fence*>(h)->set = false;
  return ZE_RESULT_SUCCESS;
}

ze_result_t zeEventPoolCreate(ze_context_handle_t, const ze_event_pool_desc_t*, uint32_t, ze_device_handle_t*,
                              ze_event_pool_handle_t* out) {
  const std::lock_guard lock(st().mu);
  *out = reinterpret_cast<ze_event_pool_handle_t>(new Pool{st().counts["P"]++});
  return ZE_RESULT_SUCCESS;
}
ze_result_t zeEventPoolDestroy(ze_event_pool_handle_t h) { return destroy<Pool>(h); }
ze_result_t zeEventCreate(ze_event_pool_handle_t pool, const ze_event_desc_t* desc, ze_event_handle_t* out) {
  auto* e = new Event;
  e->name = "P" + std::to_string(reinterpret_cast<Pool*>(pool)->id) + ".e" + std::to_string(desc->index);
  *out = reinterpret_cast<ze_event_handle_t>(e);
  return ZE_RESULT_SUCCESS;
}
ze_result_t zeEventDestroy(ze_event_handle_t h) { return destroy<Event>(h); }
ze_result_t zeEventHostReset(ze_event_handle_t h) {
  reinterpret_cast<Event*>(h)->set = false;
  return ZE_RESULT_SUCCESS;
}
ze_result_t zeEventHostSignal(ze_event_handle_t h) {
  const std::lock_guard lock(st().mu);
  Event* e = reinterpret_cast<Event*>(h);
  acts(true);
  e->set = true;
  go_on();
  return ZE_RESULT_SUCCESS;
}
ze_result_t zeEventHostSynchronize(ze_event_handle_t h, uint64_t timeout) {
  return host_wait(timeout, [h] { return reinterpret_cast<Event*>(h)->set.load(); });
}
ze_result_t zeEventQueryStatus(ze_event_handle_t h) {
  side_threads_first();
  return reinterpret_cast<Event*>(h)->set ? ZE_RESULT_SUCCESS : ZE_RESULT_NOT_READY;
}
ze_result_t zeEventQueryKernelTimestamp(ze_event_handle_t h, ze_kernel_timestamp_result_t* out) {
  *out = {};
  if (!reinterpret_cast<Event*>(h)->set) return ZE_RESULT_NOT_READY;
  out->global.kernelEnd = out->context.kernelEnd = 1;   // every launch takes one tick
  return ZE_RESULT_SUCCESS;
}

#ifdef ZE_NULL_PRELOAD
// --- the clock (B70_NULL_CLOCK=still) ---------------------------------------------------------------------------
// The program's monotonic clock stands still: every time it measures is zero and no choice rests on how fast this
// machine was. A wait with a deadline sleeps its real length and then finds that no time has passed, so it ends only
// when what it waits for comes.
namespace {
int real_time(clockid_t c, timespec* t) { return int(syscall(SYS_clock_gettime, c, t)); }
bool still(clockid_t c, timespec* at) {
  static const bool on = [] {
    const char* v = std::getenv("B70_NULL_CLOCK");
    return v != nullptr && std::strcmp(v, "still") == 0;
  }();
  static const timespec start = [] {
    timespec t{};
    real_time(CLOCK_MONOTONIC, &t);
    return t;
  }();
  if (!on || c != CLOCK_MONOTONIC) return false;
  *at = start;
  return true;
}
}  // namespace
// A thread that yields until it is given work sleeps instead: the others go first (B70_NULL_STEADY), and with the
// clock still it would never stop yielding.
int sched_yield() noexcept { return usleep(50); }
int clock_gettime(clockid_t c, timespec* t) noexcept { return still(c, t) ? 0 : real_time(c, t); }
int pthread_cond_clockwait(pthread_cond_t* cv, pthread_mutex_t* mu, clockid_t c, const timespec* until) {
  timespec end = *until;
  if (timespec from; still(c, &from)) {   // the deadline moved by the time that has really passed
    timespec now{};
    real_time(c, &now);
    end.tv_sec += now.tv_sec - from.tv_sec;
    end.tv_nsec += now.tv_nsec - from.tv_nsec;
    if (end.tv_nsec < 0) end.tv_nsec += 1000000000, --end.tv_sec;
    if (end.tv_nsec >= 1000000000) end.tv_nsec -= 1000000000, ++end.tv_sec;
  }
  using Fn = int (*)(pthread_cond_t*, pthread_mutex_t*, clockid_t, const timespec*);
  static const Fn next = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "pthread_cond_clockwait"));
  return next(cv, mu, c, &end);
}
#endif

}  // extern "C"
