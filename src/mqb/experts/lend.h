#pragma once
// Idle card memory lent to the experts that lie in host memory. A prompt's scratch and the read ahead's buffers sit idle
// while requests write, so behind each prompt the next-ranked missed experts of every layer (the tier's rank: its order
// past the residents, layers in turn so the count stays even) are copied from their host mirrors into it on a
// copy-engine list, and as each batch of that copy lands - checked before each decode step, never waited for - the table
// rows point at its copies (lend). Before the next prompt the rows are put back (reclaim, after any copy still running):
// the prompt overwrites the scratch and reads those experts from host memory again. A short prompt that reads nothing
// ahead overwrites neither the read ahead's buffers nor what else is marked `keep`: the experts lent there stay
// (placed first, so they hold the highest-ranked of the lent ones), and the next fill copies only the others. The fill
// runs in batches of kBatchBytes, two on the list at a time (lend() appends the next as each lands), so a prompt that
// arrives during a fill waits for two batches, not for the whole copy (~1 GB, ~0.1 s on the link), and the link never
// idles between decode steps while a fill runs. Its first two go on the list at the first decode step, not at the
// prompt's end: the copies of the prompt's snapshot, which that step waits for, are on the same copy engine and would
// run behind them. The same bytes either way: bitwise.
// A scratch wider than its narrow walks also lends its tails (the bytes past what a walk of Walks::narrow rows writes,
// `tail` regions) and its far tails (past what one of Walks::wide rows writes, `far`), placed first: a prompt of narrow
// chunks leaves both, one of wide chunks the far tails, only the widest walk takes them all back.
// The buffers of requests nobody uses and the segments the K/V pool has not grown into hold experts too, each group
// lent and taken back on its own.
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "l0/context.h"
#include "l0/memory.h"
#include "l0/sync_event.h"
#include "l0/written_once.h"
#include "mqb/experts/part.h"
#include "mqb/experts/tier.h"
#include "mqb/mnemosyne/mqb_mnemosyne.h"

namespace mqb::experts {

// A fill's batch: ~8 ms on the link, of which a prompt arriving during a fill waits for two at most.
inline constexpr size_t kBatchBytes = size_t(96) << 20;

// The rows of the prompt walks that leave a part of a wide scratch alone.
struct Walks {
  uint32_t narrow = 0, wide = 0;
};

struct Lend {
  struct Region {
    void* ptr;
    size_t bytes;
    bool keep = false;   // no prompt without the read ahead writes it
    bool tail = false;   // only a walk wider than Walks::narrow rows writes it
    bool far = false;    // only a walk wider than Walks::wide rows writes it
    const char* buffer = "a buffer lent whole";   // its name, and where in it the region starts
    size_t from = 0;
  };
  // `regions`: the idle buffers, the far tails first, then the tails, then the kept ones; `tier`: the card's (rank
  // empty: nothing lent); `list`: the copy-engine list. `segments`: the K/V pool's segments (mnemosyne::ElasticKv's
  // runs, each in its arena), placed before the regions - the next-ranked experts after the residents, segment 0 the
  // highest - their rows in every level (a prompt reads them in place, as residents'); the last `borrowed` of them
  // are the pool's now and hold nothing until lend_segment.
  Lend(l0::Context& ctx, const Part& part, const Tier& tier, Walks walks, const std::vector<Region>& regions,
       ze_command_list_handle_t list, const std::vector<std::vector<std::pair<void*, size_t>>>& segments,
       uint32_t borrowed);
  ~Lend();   // a segment's copy still in flight is waited for (it writes the arena)
  Lend(const Lend&) = delete("its copy ops point at its list and events");
  Lend& operator=(const Lend&) = delete("its copy ops point at its list and events");
  void fill();      // after a prompt: the next lend() starts it
  void fill_now();  // at load: every copy, waited for, the rows in
  // before a decode step, when ready(): each landed batch's rows in and the next batch appended (the fill's, and a
  // segment's coming back: its rows once its last batch has landed). True when the table's rows changed (rows() to the
  // CPU's copy; with `replan` the levels changed too: the read ahead plans them again, Ahead::plan_levels).
  bool lend();
  bool ready() const;   // a fill has not started, or its or a segment's oldest batch has landed: lend() has work
  // before a prompt: `staged` it may use the read ahead (else the kept regions' experts stay); `walk` its rows (up to
  // Walks::narrow the tails' and far tails' experts stay, up to Walks::wide the far tails'); true when the table's rows
  // changed
  bool reclaim(bool staged, uint32_t walk);
  // Whether reclaim(false, walk) leaves every expert on the card: a prompt then has nothing to read ahead, and the
  // buffers of the read ahead keep the experts they hold.
  bool holds_all(uint32_t walk) const;
  uint32_t most_left(bool staged, uint32_t walk) const;   // the highest level a prompt of that kind leaves the table at
  const std::vector<uint64_t>& rows() const;   // the rows the table holds now
  // Several requests: an idle request's own buffers lent too - add_request places the next-ranked missed experts past
  // every expert already placed (the scratch's, earlier requests') into `regions` and returns the group;
  // lend_request(g) copies them in (waited for) and points the table at them while the request is idle;
  // reclaim_request(g) points the table back before the request uses its buffers (the caller zeroes them). The table
  // and rows() are the level's table with every lent group's rows laid over it.
  uint32_t add_request(const std::vector<Region>& regions);
  void lend_request(uint32_t g);
  void reclaim_request(uint32_t g);
  // The K/V pool borrows segment j: every row into it back to its host mirror, in every level (the caller re-plans
  // the read ahead: Ahead::plan_levels); a copy of it still coming back is waited for or dropped first.
  // lend_segment(j) when it comes back (mapped into its arena again): its experts' copy starts on the list beside
  // decode (SegmentReturns), nothing waited for; lend() moves the rows to them once it has landed.
  void unlend_segment(uint32_t j);
  void lend_segment(uint32_t j);
  bool segments_copying() const { return ret_ && ret_->busy(); }
  bool replan = false;   // a segment's rows moved, in every level: the read ahead plans again (the caller clears it)
  struct Copy {
    void* dst;
    const void* src;
    size_t bytes;
    uint8_t cls;   // the lowest of its expert's blocks' regions: 3 far tails, 2 tails, 1 kept, 0 else
    size_t row;    // the table entry that points at it once lent
  };
  l0::Context& ctx;
  void* table = nullptr;
  // the table at each level: [0] orig, [1] the far tails' experts lent, [2] and the tails', [3] and the kept regions',
  // [4] every lent one - level L holds the copies of class >= 4 - L
  std::array<std::vector<uint64_t>, 5> at;
  std::vector<Copy> copies;
  std::unique_ptr<l0::SyncEventPool> ev;   // [b]: batch slot b landed
  ze_command_list_handle_t list = nullptr;
  uint32_t level_ = 0;      // the table's level (while filling: the level the fill began from)
  bool filling_ = false;
  size_t next_ = 0;         // the running fill's next copy (copies [0, next_) appended)
  size_t pub_ = 0;          // the running fill's copies [0, pub_) landed: their rows in the table
  uint32_t head_ = 0, inflight_ = 0;   // the oldest batch's slot, the batches on the list
  std::array<size_t, 2> end_{};        // [slot]: the copy past its batch's last
  void append_batch();
  void set_level(uint32_t level);
  struct Group {
    std::vector<Copy> copies;
    std::vector<std::pair<size_t, uint64_t>> rows;   // table entry -> its copy
    bool lent = false;
  };
  std::vector<Group> reqs_;
  std::vector<Group> segs_;       // the K/V pool's segments (`lent`: in the arena, holding their experts)
  // the segments' copies in: the list and two events of their own (SegmentReturns)
  struct SegOps final : mnemosyne::CopyOps {
    ze_command_list_handle_t list = nullptr;
    l0::SyncEventPool* ev = nullptr;
    void copy(void* dst, const void* src, size_t bytes) override;
    void fence(uint32_t slot) override;
    bool landed(uint32_t slot) override;
    void wait(uint32_t slot) override;
  } seg_ops_;
  std::unique_ptr<l0::SyncEventPool> seg_ev_;
  std::unique_ptr<mnemosyne::SegmentReturns> ret_;
  std::vector<std::chrono::steady_clock::time_point> seg_t0_;   // [segment]: when its copy in began
  // The table, and every expert copied in that it points at, against the host's (l0/written_once.h).
  std::vector<Region> regions_;
  std::unique_ptr<l0::written_once::Source> held_;
  void name_held(const l0::written_once::Source::Say& say) const;
  bool land(const std::vector<uint32_t>& done);   // those segments' rows at their copies; true when any moved
  std::vector<uint64_t> host_;    // the load's table: each row's home (its mirror, or its resident slot)
  Group place(const std::vector<Region>& regions);   // the next-ranked experts no region holds yet, into `regions`
  void set_rows(const Group& g, bool in);              // g's rows in every level: at its copies, or at home
  std::vector<uint8_t> placed_;   // [layer][expert]: copied into some region (the scratch's or a group's)
  const Tier* tier_ = nullptr;
  bool in_kept_ = false;          // every expert without a slot has its copy in the kept regions, all of class 3
  Walks walks_;
  uint32_t layers_ = 0, E_ = 0;
  std::vector<size_t> gu_, dn_;   // [layer]: its blocks' bytes
  std::vector<uint64_t> cur_;     // the table as written: at[level_], a fill's landed copies, the lent groups' rows
  void write_table();
};

// A scratch wider than its narrow walks lends what they do not write: `bufs` each buffer a walk writes, with the bytes a
// narrow and a wide walk write there (its size where the scratch is not wider). The regions: first the far tails (each
// buffer past the wide walk's bytes), then the tails (past the narrow walk's, up to the far tail), then `base` - the
// regions lent on a narrow scratch - each cut to the narrow walk's bytes where it is one of `bufs`.
struct WalkBytes {
  const l0::Mem* m;
  size_t narrow, wide;
  const char* name = "";
};
std::vector<Lend::Region> tail_regions(const std::vector<WalkBytes>& bufs, std::vector<Lend::Region> base);

}  // namespace mqb::experts
