#pragma once
// A Level Zero driver that is not there: tests/l0/ze_null.cc defines every Level Zero function the engine calls, so a
// test that links it (the object library ze_null) in place of the loader's runs the engine's own code with no card
// and gets back, as text, what the engine asked the cards to do.
//
// What it keeps, one stream of lines a card and one for the host:
//   - every allocation, named by kind, card and order (c0.dev3, c1.shared0, host2, c0.virt0), with its size
//   - every kernel launch: the binary (a digest of its bytes), the entry, the group size, the group counts and every
//     argument; an argument or a copy's end that points into an allocation is written as its name and offset
//   - copies, fills, barriers, event signals, waits and resets, in the order appended, on immediate lists as they are
//     appended and on recorded lists when the list is closed
//   - a digest of the host bytes a copy or a large argument brings, and behind it the addresses of allocations among
//     them, by name and offset ("at c0.dev3+0 x256 step 4096"): a table of addresses reads the same in every run
//   - every submission: the queue, the lists in order, the fence, and a digest of each host-readable allocation the
//     lists read (a launch's argument, a copy's source) as it is when the list runs, behind its last wait for an event
//
// What it does: a copy or fill whose ends are all host-readable is carried out; one that touches card memory is kept
// beside it, up to 1 MiB a copy in allocations up to 64 MiB, so a small table or a control block the engine sends to a
// card and reads back is what it sent. The host may not touch card memory itself. Nothing computes: what a kernel would
// have written is what was there, zero at first, but for the entries given an answer (below) or a host kernel. A
// command runs when it is issued, or its list submitted, but for one that waits for an event nobody has signalled: it
// and everything submitted to the same engine behind it run once the event is there. Its line stands where it was
// issued, with the host memory it read when it ran: the text does not say whether it had to wait, which is the threads'
// timing. A host wait ends when what it waits for has run. A wait on a memory word (compute-runtime's) is only written
// down unless words() is on. A kernel's required group size is not known without the driver's compiler: every kernel answers
// kGroup.
//
// Order: a card has two engines, one that computes (queue group 0) and one that copies (group 1), and each runs what
// comes to it in the order it was submitted, whichever queue or immediate list it came by. Level Zero promises no order
// between two lists without an event; the cards keep this one, and a list that waits stops its engine for all behind it.
// A synchronous list's command returns once it has run, and so do a wait without a bound and the end of an immediate
// list. Where such a call stands behind a wait that only its own thread could end, the program ends at once with one
// line: the engine, the list that waits there and for which event, and the call. A long bounded wait (a second or more)
// does so too behind an event the host alone signals. While another thread could end the wait the call stands: for an
// event the host signals, any thread but those that give the cards work and never signalled one; for a word or an event a
// list signals, any that gives the cards work.
//
// A stream's lines depend only on the calls made for that card, in their order: two threads that drive two cards
// write two streams.
//
// A program can run on it unchanged: the shared library ze_null_preload holds the same functions, so
//   LD_PRELOAD=<build>/tests/libze_null_preload.so B70_NULL_RECORD=<prefix> [B70_NULL_CARDS=2] b70-decode ...
// runs the program with no card and writes <prefix>.host and <prefix>.c<card>, each line as it is issued. On a machine
// with a card lock leave B70_REQUIRE_GPU_LOCK set: the library lifts it, and without the library no card is opened.
// Beside it:
//   B70_NULL_ANSWERS="head_argmax_stage2:0.0=0.0+0.1;..."   a launch of this entry sets word 0 of its argument 0 to the sum
//       of words 0 and 1 of argument 0 (a term may be a number): what the host goes on with, as a position that grows.
//       "<entry>/8:..." only a launch with 8 arguments, "<binary's digest>/<entry>:..." only this binary's;
//       "3.0@2=..." only where the launch has more than 2 groups in x; "3.0?0.35=...", behind the groups where both stand,
//       only where word 35 of argument 0 is not 0 as the launch runs, as a kernel that returns at once for a place its
//       table leaves empty. "@<path>": the text is in that file
//   B70_NULL_GATE=<path>   once the file exists, as many more submissions as the number in it pass and the next one
//       stands still until the file is gone, with <path>.closed made beside it: a script stops a server in a known
//       step, waits for that file, hands the server requests in a known order and lets it go on
//   B70_NULL_STEADY=<path>   from the moment the file exists, a submission and a question for a card's work wait until
//       every other thread of the program sleeps: what side threads prepare is there at the same step in every run
//   B70_NULL_CLOCK=still   (the shared library only) the program's monotonic clock does not move: every time it
//       measures is zero
#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace ze_null {
inline constexpr uint32_t kGroup = 16;   // every kernel's required group size

// The cards the driver shows from the next zeInit on (default 2), each with `memory` bytes.
void cards(uint32_t n, uint64_t memory = uint64_t(32) << 30);
// Everything written down so far: the host's stream, then each card's.
std::string record();
// One card's stream (`card` < the cards shown), or the host's (card = UINT32_MAX).
std::string stream(uint32_t card);
// The bytes of card memory asked for without the driver's compression until now, freed ones too.
size_t plain(uint32_t card);
// A line of the test's own in every stream: the session's steps ("-- verify 8 rows").
void mark(const std::string& text);
// On: nothing is written down and no append, submission, wait, event or argument call allocates; an immediate list's
// copies and a submission's acts are still carried out and events set. A list recorded or an argument set meanwhile is
// lost: record before it.
void silent(bool on);
// The bytes copies and fills move, for a test of what a component sends where (where a kernel would write,
// the test does, or a kernel of its own in host code: kernel()).
// whole(true), before the memory is made: card memory keeps every byte, of any size, the parts mapped into virtual
// ranges too; a copy past an allocation's end or to an address with nothing mapped ends the test with its place. Off
// (the default): what the first lines of this file say.
void whole(bool on);
// On: zeMemAllocHost takes no memory of the caller's. Off (the default): it does, and the allocation's line ends in
// "of the caller's".
void refuse_theirs(bool on);
// `n` bytes of a card's, a host's or a mapped range's memory at the address the engine uses, as they are now; work that
// still waits has not written them. The test ends where the bytes are not kept.
void read(const void* p, void* to, size_t n);
void write(void* p, const void* from, size_t n);   // in a kernel's place; a list that waits for a word there goes on
// Under whole(true): a line for every allocation that holds a byte that is not zero, "<card> <size> <sum>" ("host" for
// the host's), sorted, so the order of the allocations is free. The sum is common::word_sum; a table of addresses counts
// as zeros where the addresses stand, and none is written for one that holds nothing else.
std::string sums();

// A kernel's entry in host code, set before a list that launches it is recorded: a launch of it calls `fn` when it
// runs, each time its list is submitted, with the arguments it was recorded with. It reaches memory by read() and
// write() and makes no Level Zero call. False: it still polls for something (a landing's counter); its list stands at
// the launch, nothing may have been written, and it is asked again whenever something has changed.
struct Launch {
  std::string entry;
  uint32_t card = 0;
  std::array<uint32_t, 3> groups{};
  std::map<uint32_t, uint8_t*> ptrs;                  // argument -> address
  std::map<uint32_t, std::vector<uint8_t>> values;    // argument -> bytes, of those that are no address
  std::string binary;                                 // a digest of the binary it is of, as the record names it
  // Its turn on its list: a launch of a later turn begins once those before it are done. An in-order list gives every
  // launch a turn of its own, any other one those between two barriers the same.
  uint64_t turn = 0;
  uint8_t* ptr(uint32_t arg) const {   // null: the argument is none
    const auto it = ptrs.find(arg);
    return it == ptrs.end() ? nullptr : it->second;
  }
  template <class T>
  T value(uint32_t arg) const {
    T v{};
    std::memcpy(&v, values.at(arg).data(), sizeof v);
    return v;
  }
};
using HostKernel = std::function<bool(const Launch&)>;
void kernel(const std::string& entry, HostKernel fn);

// Waits that never end. On: a list's wait for a memory word stands until the word is there, written by a list, a copy
// or write(). Off (the default): it is only written down.
void words(bool on);
enum class Signal { Event, Word };
// The n-th signal of this kind (1: the next) that a list of `card` gives from now on when it runs does not come, nor do those
// behind it, `times` in all: what waits for it stands, and a host's bounded wait ends without it. The host's own signals
// always come. 0: none.
void lose(uint32_t card, Signal kind, uint32_t n, uint32_t times = 1);
uint32_t to_lose(uint32_t card, Signal kind);   // how many are still to come up to that one; 0: it is lost
// Forgets every line; names and counters stay.
void clear();
}  // namespace ze_null
