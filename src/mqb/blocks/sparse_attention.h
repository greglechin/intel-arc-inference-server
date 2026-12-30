#pragma once
// Attention over chosen keys, once for every model: each row scores every key group of its request by a small index of
// its own, takes the best ones, and reads the cache at those alone. For a step, a list of rows, rows of several requests
// and a prompt chunk, on one card or a card among several. The order: the writer of the cache and the index's prep beside
// it, the scores, the selection, the read in partial sums and their fold with the gate.
//
// What a model exchanges is the selection: how many positions share a key (1: every token has its own), how many a row
// takes, the index's heads and widths, and the binaries. The block hands the chosen list on as it is: its layout is the
// selection's and the read's own, which a model builds as a pair.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

#include "mqb/blocks/args.h"
#include "mqb/blocks/attention.h"
#include "mqb/blocks/launch.h"

namespace mqb::blocks {

struct SparseShape {
  uint32_t heads = 0, width = 0;   // the index's query heads, and a head's width
  uint32_t group = 4;              // the positions behind one key
  uint32_t most = 0;               // the groups a row takes
  size_t list_bytes = 0;           // a row of the lists
  size_t q_bytes = 0;              // a row of the index's queries, with what a model keeps behind them; 0: fp32 heads x width
  size_t query_bytes() const { return q_bytes ? q_bytes : size_t(heads) * width * 4; }
  uint32_t groups(uint32_t positions) const { return positions / group; }
};

// Where a request's index lies: the keys of whole groups, and the raw rows of the group that is still open (null where
// every position is a group of its own).
struct SparseKeys {
  const void* keys = nullptr;
  void* open = nullptr;
};

// The card memory of the rows' selection.
struct SparseRoom {
  void* q = nullptr;           // the index's queries
  void *scores = nullptr;      // fp32 [rows][stride]
  uint32_t stride = 0;         // the groups a row's scores have room for
  void* best = nullptr;        // each slice's best, for a selection in two launches
  void *list = nullptr, *diag = nullptr;   // each row's chosen groups, and how close the last choice was
};

// The launches of a selection. A prompt's binaries take several rows a work-group, a step's one.
struct SparseSelection {
  Binding prep{}, score{};
  Binding cand{}, pick{};     // the best of each slice, then the best of those; cand without a binary: pick reads the scores
};

// What stands behind a launch's own arguments: every further request's words, tables and rows (runs of several requests),
// a tree's rows. Called with the arguments so far and what the launch touches.
enum class SparsePart { Prep, Score, Select, Read, Fold };
using SparseMore = std::function<void(SparsePart, ArgList&)>;

struct SparseAttention {
  SparseSelection select{};
  Binding read{}, fold{};

  // The index's queries, the open group's raw rows and the key of each group these rows complete. `rows`: what the
  // model's products leave for it, in the layout its binary reads; `weights`, `rope`: the prep's norms and rotary table
  // (null: no rotation).
  template <class Kernel, class Launch>
  void prep(Kernel&& kernel, Launch&& launch, const void* words, const void* rows, const void* weights, const void* rope,
            const SparseKeys& k, const SparseRoom& to, const SparseMore& more) const {
    ArgList a;
    a.ptr(words).ptr(rows).ptr(weights).ptr(rope).ptr(to.q).ptr(k.open).ptr(k.keys);
    if (more) more(SparsePart::Prep, a);
    run_list(kernel, launch, select.prep, a.all());
  }

  // A score a group, `q` the first of the rows' queries; then each row's chosen groups.
  template <class Kernel, class Launch>
  void score(Kernel&& kernel, Launch&& launch, const void* words, const SparseKeys& k, const SparseRoom& r,
             const SparseMore& more) const {
    ArgList a;
    a.ptr(words).ptr(r.q).ptr(k.keys).ptr(r.scores).num(r.stride);
    if (more) more(SparsePart::Score, a);
    run_list(kernel, launch, select.score, a.all());
  }
  template <class Kernel, class Launch>
  void choose(Kernel&& kernel, Launch&& launch, const void* words, const SparseRoom& r, const SparseMore& more) const {
    candidates(kernel, launch, words, r, more);
    chosen(kernel, launch, words, r, more);
  }
  // Its two launches apart, for several requests' that run side by side: the best of each slice, where the pick reads
  // those, and the pick.
  template <class Kernel, class Launch>
  void candidates(Kernel&& kernel, Launch&& launch, const void* words, const SparseRoom& r, const SparseMore& more) const {
    if (select.cand.binary.empty()) return;
    ArgList a;
    a.ptr(words).ptr(r.scores).num(r.stride).ptr(r.best);
    if (more) more(SparsePart::Select, a);
    run_list(kernel, launch, select.cand, a.all());
  }
  template <class Kernel, class Launch>
  void chosen(Kernel&& kernel, Launch&& launch, const void* words, const SparseRoom& r, const SparseMore& more) const {
    ArgList a;
    a.ptr(words).ptr(r.scores).num(r.stride);
    if (!select.cand.binary.empty()) a.ptr(r.best);
    a.ptr(r.list).ptr(r.diag);
    if (more) more(SparsePart::Select, a);
    run_list(kernel, launch, select.pick, a.all());
  }

  // Both over a prompt chunk's rows, from `pos` on. Their scores take rows x groups: where `room_rows`, the rows the room
  // holds at its stride, are fewer than the chunk's, they go in turns of whole work-groups of `step` rows. A row's list does
  // not depend on its turn. The grids are set here. `words(pos, rows)`: the words of a turn's rows; `scored(launch)`:
  // records a turn's scores, beside what a model lets run with them.
  template <class Kernel, class Launch, class Words, class Scored>
  void chunk(Kernel&& kernel, Launch&& launch, const SparseShape& shape, uint32_t pos, uint32_t rows, uint32_t room_rows,
             uint32_t step, const SparseKeys& k, const SparseRoom& r, const SparseMore& more, Words&& words,
             Scored&& scored) const {
    const auto behind = [](void* p, size_t bytes) -> void* { return p ? static_cast<uint8_t*>(p) + bytes : nullptr; };
    const uint32_t turn = rows <= room_rows ? rows : std::max(1u, room_rows / step * step);
    for (uint32_t a = 0; a < rows; a += turn) {
      const uint32_t n = std::min(turn, rows - a), first = pos + a;
      SparseAttention t = *this;
      t.select.score.x = (shape.groups(first + n) + t.select.score.lanes - 1) / t.select.score.lanes;
      t.select.score.y = (n + step - 1) / step;
      t.select.cand.y = t.select.pick.y = n;
      SparseRoom at = r;
      at.q = behind(r.q, a * shape.query_bytes());
      at.list = behind(r.list, a * shape.list_bytes);
      at.diag = behind(r.diag, size_t(a) * 8);
      const void* const w = words(first, n);
      scored([&] { t.score(kernel, launch, w, k, at, more); });
      t.choose(kernel, launch, w, at, more);
    }
  }

  // A step's rows over their lists, in partial sums, and the sums' fold with `gate` (null: the fold's binary has none).
  template <class Kernel, class Launch>
  void attend(Kernel&& kernel, Launch&& launch, const void* words, const void* q, const void* gate, const CacheRows& c,
              const void* list, void* parts, void* out, const SparseMore& more) const {
    sums(kernel, launch, words, q, c, list, parts, more);
    folded(kernel, launch, words, gate, list, parts, out, more);
  }
  // Its two launches apart, as choose()'s.
  template <class Kernel, class Launch>
  void sums(Kernel&& kernel, Launch&& launch, const void* words, const void* q, const CacheRows& c, const void* list,
            void* parts, const SparseMore& more) const {
    ArgList a;
    a.ptr(words).ptr(q).ptr(c.k).ptr(c.v).ptr(list).ptr(parts);
    if (c.scaled()) a.ptr(c.k_scales).ptr(c.v_scales);
    if (more) more(SparsePart::Read, a);
    run_list(kernel, launch, read, a.all());
  }
  template <class Kernel, class Launch>
  void folded(Kernel&& kernel, Launch&& launch, const void* words, const void* gate, const void* list, const void* parts,
              void* out, const SparseMore& more) const {
    ArgList f;
    f.ptr(words).ptr(parts).ptr(gate).ptr(list).ptr(out);
    if (more) more(SparsePart::Fold, f);
    run_list(kernel, launch, fold, f.all());
  }

  // A chunk's rows [first, first + read.x), each over its own list, in one launch without a gate: `pitch` the rows a
  // head's output has room for.
  template <class Kernel, class Launch>
  void walk(Kernel&& kernel, Launch&& launch, const void* q, const void* q_scales, const CacheRows& c, const void* lists,
            void* out, uint32_t first, uint32_t pitch, const SparseMore& more) const {
    ArgList a;
    a.ptr(q).ptr(c.k).ptr(c.v).ptr(lists).ptr(out).num(first).num(pitch);
    if (c.scaled()) a.ptr(c.k_scales).ptr(c.v_scales);
    if (q_scales) a.ptr(q_scales);
    if (more) more(SparsePart::Read, a);
    run_list(kernel, launch, read, a.all());
  }
};

}  // namespace mqb::blocks
