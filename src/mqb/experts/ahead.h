#pragma once
// The experts in host memory read ahead of a prompt's chunk. A chunk's products would read them over the link; instead a
// layer's mirror blocks - the ones the table still reads from the mirror, in mirror order - are copied into one of two
// device buffers, each as large as the card's largest mirror, on a copy-engine list while the layers before compute.
// Layer l uses buffer l & 1: its copy waits for the experts' products of layer l - 2 to release that buffer, and the
// layer's own products wait for the copy and read through a staged row, the table's row with every copied block pointing
// into the buffer. The table is the loans' at the prompt's level (mqb/experts/lend.h, Lend::at): an expert lent to the
// scratch is read from its copy there and not copied again. The same bytes are read from the card instead of host
// memory: bitwise. Two cards' chunks in flight share each layer's copy (the last chunk releases the buffer).
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

#include "l0/context.h"
#include "l0/memory.h"
#include "l0/sync_event.h"
#include "mqb/blocks/gpu_state.h"
#include "mqb/blocks/recorder.h"
#include "mqb/experts/part.h"
#include "mqb/experts/settings.h"

namespace mqb::experts {

struct Run {
  const void* src;   // a run of mirror blocks
  size_t off;        // its place in the buffer
  size_t bytes;
};
// A piece of a deferred layer copy: after `wait` (or none), `done` signalled by the layer's last piece (or none).
struct Piece {
  void* dst;
  const void* src;
  size_t bytes;
  ze_event_handle_t wait, done;
};
// A chunk's view of the read ahead.
struct View {
  void* stage[2] = {nullptr, nullptr};
  const uint8_t* rows = nullptr;             // device u64 [layer][2][experts]: the staged rows
  const std::vector<Run>* segs = nullptr;    // host [layer]: its copies (none: reads in place)
  ze_command_list_handle_t list = nullptr;   // the copy-engine list the copies run on
  const l0::SyncEventPool* ev = nullptr;     // staged(l) = ev[2 l], released(l) = ev[2 l + 1]
  bool issue_first = true;                   // this walk copies the first two layers (of several chunks: the first)
  bool issue_rest = true;                    // this walk releases each buffer and copies the layers after (the last)
  // Long chunks whose crossings between the cards run on the same copy engine: the layers after the first two are copied
  // on the crossings' list, a piece after each crossing or at a block's start, instead of on `list` beside it - the
  // engine time-slices the two lists, and a crossing queued beside a layer's whole copy would wait for it.
  std::deque<Piece>* defer = nullptr;
  size_t piece = 0;   // the bytes a deferred copy's pieces take (Settings::copy_piece_mb)
};
// A chunk's walk over the layers [first, end) it reads ahead, with what its view says. `crossings` records a copy on the
// list of the cards' crossings, in its order: the deferred pieces go there.
class Reader {
 public:
  using Crossings = std::function<void(const std::function<void(ze_command_list_handle_t)>&)>;
  Reader(const View& view, uint32_t first, uint32_t end, uint32_t experts, Crossings crossings)
      : v_(view), first_(first), end_(end), experts_(experts), crossings_(std::move(crossings)) {}
  void begin();   // in front of the first layer: the first two layers' copies
  // Layer l's products wait for its copy and read through the row it gives; null: nothing of the layer is copied.
  const void* arrived(uint32_t l, blocks::Recorder& to);
  // Behind layer l's products its buffer is free: the layer two on is copied into it.
  void release(uint32_t l, blocks::Recorder& to);
  // The next deferred pieces onto the crossings' list. Fed at each block's start they run beside the block and land before
  // its crossing; fed after each crossing they would run into the short launches after an expert layer's crossing and hold
  // the next rows behind them, the copy engine idle through the experts.
  void feed() { feed(nullptr); }

 private:
  bool copied(uint32_t l) const { return !v_.segs[l - first_].empty(); }
  ze_event_handle_t ready(uint32_t l) const { return v_.ev->handle(2 * (l - first_)); }
  void copy(uint32_t l, ze_event_handle_t wait);
  void feed(ze_event_handle_t until);
  View v_;
  uint32_t first_, end_, experts_;
  Crossings crossings_;
};
// The buffers, rows, events and list of one card. The events are reset by reset() while every list that signals or
// waits on them is idle.
struct Ahead {
  Ahead(l0::Context& ctx, const Part& part, size_t piece_bytes);
  ~Ahead();
  Ahead(const Ahead&) = delete("owns card memory and Level Zero objects; pass it by reference");
  Ahead& operator=(const Ahead&) = delete("owns card memory and Level Zero objects; pass it by reference");
  View view(bool issue_first, bool issue_rest, bool deferred = false);
  void reset();
  void read_all();   // every layer's copies into its buffer on the list, no events (the caller waits)
  // the staged rows and copies over each table the loans' levels hold (Lend::at); level 0 until then
  void plan_levels(const std::array<std::vector<uint64_t>, 5>& at);
  // before a prompt, every list idle: the staged rows of the loans' level `level` onto the device
  void use_level(uint32_t level);
  const size_t piece;                        // the bytes a deferred copy's pieces take
  std::unique_ptr<l0::Mem> stage[kAheadBuffers], rows;   // the stages: none when every expert is resident
  size_t buffer = 0;                         // each stage's bytes: the card's largest mirror
  std::unique_ptr<l0::SyncEventPool> ev;
  std::deque<Piece> defer;   // the deferred pieces not yet on the crossing list (View::defer)
  ze_command_list_handle_t list = nullptr;
  l0::Context& ctx;
  std::vector<const void*> mirror;    // each layer's mirror (null: none)
  std::vector<size_t> mirror_bytes;
  std::vector<size_t> gu, dn;         // each layer's gate||up and down block bytes (a layer of another form's differ)
  uint32_t E = 0;
  std::array<std::vector<uint64_t>, 5> rows_at;                 // host: the staged rows over each level's table
  std::array<std::vector<std::vector<Run>>, 5> segs_at;   // each level's copies, a layer each
  uint32_t level = 0;                                           // the level whose rows the device holds
  void plan(uint32_t level, std::vector<uint64_t> table);
};

// What the read ahead takes on a card, as the plan counts it.
struct AheadSizes {
  [[=blocks::gpu_state::scratch]] size_t stage = 0;
  [[=blocks::gpu_state::scratch]] size_t rows = 0;
};
enum class NoTensor : uint32_t {};   // no snapshot reads them
static_assert(blocks::gpu_state::sizes_problem<AheadSizes, NoTensor>().empty(), blocks::gpu_state::sizes_problem<AheadSizes, NoTensor>());
static_assert(blocks::gpu_state::buffers_problem<l0::Mem, Ahead, AheadSizes>().empty(),
              blocks::gpu_state::buffers_problem<l0::Mem, Ahead, AheadSizes>());

}  // namespace mqb::experts
