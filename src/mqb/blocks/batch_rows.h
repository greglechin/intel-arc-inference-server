#pragma once
// the row table - a decode step's rows as (slot, position, GDN state index) - and the host arithmetic around it: the
// rules a table must keep and the slots' KV bases. Device-free and header-only.
//
// **The device layout.** BatchRowTable is 1 KB of shared memory (32 rows) the host writes before a replay; the kernels'
// BATCH_ROWS builds (delta/step.cl, attention/step.cl, attention/step_walk.cl, attention/cache_int8.cl) read row m's words at m * kBatchRowWords with the
// indices of src/kernels/CMakeLists.txt's BROW_DEFINES (kernels::batch_row, src/kernels/kernels.h - the host
// mirror, static_asserted against this struct there). The row count is the list's Control::n_active, as for every
// kernel of the list.
//
//   pos      the row's position in its sequence (RoPE, the causal bound, the conv ring's slot)
//   kv_base  the slot's first position in the KV allocation: the row's K / V row is kv_base + pos (
//            with the page table, that position's page in the table - the paged builds look the row up there)
//   src      the GDN state index read at the slot's FIRST row (index 0 = PersistentBuffers::gdn_state, i >= 1 the
//            pool's slot i - 1); later rows of the slot carry the state in registers
//   dst      the GDN state index the state after THIS row is written to
//   slot     the slot (its conv ring; rows of one slot are contiguous - a run)
//   pend     the DEFERRED row build: the slot's Control::gdn_pend before the step (its committed rows the
//            run replays first, and their parity); dst is then unused - no per-row state is written
//   In a list of draft trees (mqb/draft_tree/rows.h: one table row a list row beside this one) pos is the row's logical
//   position, its anchor's + its depth, and kv_base the slot's + its place among its request's rows less its depth, so that
//   kv_base + pos is where its K and V are stored. After the acceptance src holds, on a run's first row, the place of the
//   last row kept (mark_kept): a commit list that reads the kept path from the tree's table starts there.
//   shift    the M-RoPE builds' (the _MR binaries) rotary position offset: the row is roped at pos + shift - the slot's
//            request's mqb::media_tower::Placed::shift, the same for every row of a run (0: every other build ignores it)
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <inplace_vector>
#include <span>
#include <stdckdint.h>
#include <stdexcept>
#include <vector>

#include "mqb/draft_tree/rows.h"
#include "mqb/blocks/list_rows.h"
#include "mqb/mnemosyne/kv_form.h"
#include "mqb/serve/memory_plan.h"

namespace mqb::blocks {

struct BatchRow {
  uint32_t pos = 0, kv_base = 0, src = 0, dst = 0, slot = 0;
  uint32_t pend = 0;   // the slot's pending delta-net rows, count | parity << 8 (the deferred row build)
  uint32_t pad[1] = {0};
  int32_t shift = 0;   // the row's rotary position is pos + shift on every axis (BROW_SHIFT; 0 for text)
};
inline constexpr uint32_t kBatchRowWords = 8;
static_assert(sizeof(BatchRow) == kBatchRowWords * 4, "a row is eight words");
struct BatchRowTable {
  BatchRow row[blocks::ListRows::kWideRowsM];
};
static_assert(sizeof(BatchRowTable) == 1024, "the table is 32 rows of 32 B");
// A step's rows on the host (make_rows): at most the table's.
using RowTable = std::inplace_vector<BatchRow, blocks::ListRows::kWideRowsM>;

// One slot of a layout: its positions and whether it carries the MTP head's state (the engine's MTP
// setting holds for every slot of a served layout; the planner's arithmetic below takes it per slot).
struct SlotSpec {
  uint32_t max_len = 0;
  bool mtp = true;
};

// The slots' KV ranges: slot s at the positions after slots 0..s-1 - with several slots each range whole KV pages
//: the engine's regions of the pool's page table, and batch_memory's layouts.
struct BatchLayout {
  std::vector<SlotSpec> slots;
  uint32_t kv_len(uint32_t slot) const {   // the positions slot `slot`'s range takes
    return slots.size() > 1 ? mnemosyne::kv_pages(slots[slot].max_len) * mnemosyne::kKvPage : slots[slot].max_len;
  }
  uint32_t total() const {
    uint32_t t = 0;
    for (uint32_t s = 0; s < slots.size(); ++s)
      if (ckd_add(&t, t, kv_len(s))) throw std::invalid_argument("BatchLayout: the slots' positions overflow 32 bits");
    return t;
  }
  uint32_t kv_base(uint32_t slot) const
    pre(slot < slots.size()) {
    uint32_t b = 0;
    for (uint32_t s = 0; s < slot; ++s) b += kv_len(s);
    return b;
  }
};

// One slot's rows in a step: `rows` consecutive positions from `pos`, the state read from `src` at the first and
// the state after row j written to dst[j].
struct RowRun {
  uint32_t slot = 0, pos = 0, rows = 1, src = 0;
  std::inplace_vector<uint32_t, blocks::ListRows::kWideM> dst;
  uint32_t pend = 0;   // the slot's pending rows word (BatchRow::pend), the deferred row build
  int32_t shift = 0;   // its request's rotary shift (BatchRow::shift)
  std::span<const mqb::draft_tree::TreeRow> tree{};   // a list of draft trees: its rows' table, a chain's too
};
using RowRuns = std::inplace_vector<RowRun, blocks::ListRows::kWideRowsM>;   // a step's runs: one row each at least

// The rules a table keeps - the kernels assume them and check none; a table that breaks one is its builder's bug (a
// contract violation):
//   1..kWideRowsM rows, a run at most kM; a slot < the layout's, a row's position < its slot's max_len,
//   kv_base the slot's;
//   a slot's rows contiguous (one run per slot), at consecutive positions, with one src;
//   every dst distinct, and no dst another run's src (every work-group walks the runs in order, so a later run would
//   read a state an earlier run of the same step had overwritten; its OWN src it may write - the tile is read first).
//   `deferred` (the DEFERRED row build): no row writes a dst - every dst is its run's src, unchecked.
//   `tree`: a list of draft trees - its rows' positions are their depths', a run at most kWideM.
inline void check_rows(std::span<const BatchRow> rows, const BatchLayout& lay, bool deferred = false, bool tree = false)
  pre(!rows.empty() && rows.size() <= blocks::ListRows::kWideRowsM) {
  std::inplace_vector<uint32_t, blocks::ListRows::kWideRowsM> seen, srcs;   // per run: its slot, its src
  uint32_t run = 0;
  for (size_t m = 0; m < rows.size(); ++m) {
    const BatchRow& r = rows[m];
    contract_assert(r.slot < lay.slots.size());
    contract_assert(r.pos < lay.slots[r.slot].max_len);
    const bool first = m == 0 || rows[m - 1].slot != r.slot;
    run = first ? 1 : run + 1;
    // a tree's row is stored at its place in the run, at or past its position
    contract_assert(tree ? r.kv_base + r.pos == lay.kv_base(r.slot) + rows[m + 1 - run].pos + run - 1 && r.kv_base >= lay.kv_base(r.slot)
                         : r.kv_base == lay.kv_base(r.slot));
    contract_assert(run <= (tree ? blocks::ListRows::kWideM : blocks::ListRows::kM));   // the wide lists' delta-net chunks hold whole runs (delta/step.cl)
    if (first) {
      contract_assert(!std::ranges::contains(seen, r.slot));   // a slot is one run
      seen.push_back(r.slot);
      srcs.push_back(r.src);
    } else {
      contract_assert(tree ? r.pos > rows[m + 1 - run].pos : r.pos == rows[m - 1].pos + 1);
      contract_assert(r.src == rows[m - 1].src);
    }
  }
  // GCC 16.2 drops a contract_assert that is a loop's whole body: the pairwise rules are folded into flags first.
  // TODO(gcc17): GCC 16.2 drops a lone contract_assert in a loop body; recheck and go back to the plain form
  bool one_src = true, one_dst = true, own_src = true;
  for (size_t i = 0; i < srcs.size(); ++i)
    for (size_t j = i + 1; j < srcs.size(); ++j) one_src = one_src && srcs[i] != srcs[j];
  for (size_t m = 0; m < rows.size() && !deferred; ++m) {
    for (size_t n = m + 1; n < rows.size(); ++n) one_dst = one_dst && rows[m].dst != rows[n].dst;
    for (size_t n = 0; n < rows.size(); ++n)
      own_src = own_src && (rows[n].slot == rows[m].slot || rows[m].dst != rows[n].src);
  }
  contract_assert(one_src);   // no two runs read one src
  contract_assert(one_dst);   // no two rows write one dst
  contract_assert(own_src);   // no row writes another run's src
}

// The runs as a table, checked (check_rows).
inline RowTable make_rows(const BatchLayout& lay, const RowRuns& runs, bool deferred = false) {
  RowTable t;
  bool tree = false;
  for (const RowRun& run : runs) {
    tree = tree || !run.tree.empty();
    contract_assert(run.rows != 0 && run.dst.size() == run.rows);
    for (uint32_t j = 0; j < run.rows; ++j) {
      contract_assert(t.size() < t.capacity());   // a step carries 1..kWideRowsM rows
      BatchRow r;
      const uint32_t depth = run.tree.empty() ? j : run.tree[j].depth;
      r.pos = run.pos + depth;
      r.kv_base = (run.slot < lay.slots.size() ? lay.kv_base(run.slot) : 0) + j - depth;
      r.src = run.src;
      r.dst = run.dst[j];
      r.slot = run.slot;
      r.pend = run.pend;
      r.shift = run.shift;
      t.push_back(r);
    }
  }
  check_rows(t, lay, deferred, tree);
  return t;
}

// After the acceptance of a list of trees: the kept path of the run that starts at row `row0`, for a commit list.
inline void mark_kept(BatchRowTable& t, uint32_t row0, std::span<const uint8_t> path) pre(!path.empty()) {
  t.row[row0].src = path.back();
}

}  // namespace mqb::blocks
