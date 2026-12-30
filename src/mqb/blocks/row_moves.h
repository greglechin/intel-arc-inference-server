#pragma once
// A draft tree's kept path, moved to the rows a chain of the same ids has (src/mqb/draft_tree/path.h): one command list a
// card that moves rows of a model's caches (the drafter_tree_move_rows kernel), for as many requests as a step has.
//
// RowMover names kinds of rows: buffers of one row size whose rows move together. A move is a pair of byte offsets, the
// same in every buffer of its kind. The host collects a round's moves (add), writes them into the list's tables (fill)
// and submits the list; a round whose kept paths are chains has none. The tables are host memory the list copies in
// itself, so it may be submitted before they are written, behind a gate the host opens after fill.
// It runs before anything that reads the moved rows - the next verify, a snapshot, a flush of the pending rows, the
// drafter's projection - and after it every cache is as after a chain.
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"

namespace mqb::blocks {

class RowMover {
 public:
  static constexpr uint32_t kMost = 32;   // moves a kind and round: a list's rows
  static bool built();                    // the build has the kernel
  // A mover where the build has the kernel; none where it has not: what would move rows with one takes no draft trees,
  // or copies them.
  static std::unique_ptr<RowMover> make(l0::Context& ctx);
  // Rows of `row_bytes`, at offsets that are multiples of `step` bytes; returns the kind.
  uint32_t kind(std::vector<void*> buffers, size_t row_bytes, size_t step);
  void record();   // after the last kind
  // The same without the mover's own list, for a list another part records and submits: the tables (made after the last
  // kind), which that list copies from `host` to `card` before the launches, and the launches alone.
  struct Tables {
    void* card = nullptr;
    void* host = nullptr;
    size_t bytes = 0;
  };
  Tables tables();
  void record(l0::CmdList& into);
  // `slot`: the request the row belongs to. Moves of one kind run in the order they came.
  void add(uint32_t slot, uint32_t kind, uint64_t from, uint64_t to);
  void clear() { moves_.clear(); }
  bool empty() const { return moves_.empty(); }
  // The collected moves into the list's tables, and forgotten; `none`: the list moves nothing and they stay collected. Not
  // while an earlier submission of the list still runs.
  void fill(bool none = false);
  l0::CmdList& list() { return list_; }

 private:
  friend class PathMover;   // made by its own make(), which asks the same
  explicit RowMover(l0::Context& ctx);
  struct Kind {
    std::vector<void*> buffers;
    uint32_t width, unit;   // ushorts: a row's, and the step its table counts in
  };
  struct Move {
    uint32_t slot, kind, from, to;
  };
  static constexpr size_t kTable = 1 + 2 * size_t(kMost) + 15;   // words a kind: its count, its pairs, to whole 64 bytes
  l0::Context& ctx_;
  l0::Module module_;
  l0::Kernel kernel_;
  std::vector<Kind> kinds_;
  std::vector<Move> moves_;
  std::unique_ptr<l0::Mem> host_, device_;   // every kind's table
  l0::CmdList list_;
};

}  // namespace mqb::blocks
