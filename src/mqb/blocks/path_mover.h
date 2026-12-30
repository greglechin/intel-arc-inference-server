#pragma once
// PathMover: the rows a step of draft trees keeps, moved to the places a chain of the same ids has (RowMover,
// row_moves.h), as a model's Keep list does it. A model names its caches by how they hold a row: by position in a ring a
// request, by position in the page pool, or by the row of the step's list. It tells what each request keeps of a step;
// the moves follow from the path (mqb/draft_tree/path.h).
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "mqb/blocks/row_moves.h"

namespace mqb::blocks {

class PathMover {
 public:
  // None where the build has no row mover's kernel (RowMover::built): a model then takes no draft trees.
  static std::unique_ptr<PathMover> make(l0::Context& ctx) {
    return RowMover::built() ? std::unique_ptr<PathMover>(new PathMover(ctx)) : nullptr;
  }

  // Buffers of one row size, `row_bytes` a row.
  // Request q's row of position p is row q * stride + p % rows.
  void ring(std::vector<void*> buffers, size_t row_bytes, uint32_t rows, uint32_t stride);
  // The row of position p lies in the page the request holds for it.
  void pool(std::vector<void*> buffers, size_t row_bytes);
  // The rows of a step by their list row.
  void step(std::vector<void*> buffers, size_t row_bytes);
  // The rows of a request's run by their place in it, in buffers of its own. `half`: they are one of two halves that a
  // step's rows go to in turn (Run::half); kAny: every step's.
  void run(std::vector<void*> buffers, size_t row_bytes, uint32_t half = kAny);
  // A slot for each whole block of `positions` positions, in the page the request holds for them. A step's rows leave the
  // slot of the block they complete behind the pool's, at slot `fresh` + the list row; a kept one's goes into its page.
  void blocks(void* slots, size_t slot_bytes, uint32_t positions, uint64_t fresh);
  static constexpr uint32_t kAny = UINT32_MAX;

  // The tables a list copies in before the moves, once every buffer is named, and the moves' launches.
  RowMover::Tables tables() { return mover_.tables(); }
  void record(l0::CmdList& into) { mover_.record(into); }

  // A request's run of a step: its first row lay at position `pos`, on row `row0` of the list; `pages`: its pool pages
  // from the one of `pos` on.
  struct Run {
    uint32_t request = 0, pos = 0, row0 = 0;
    std::span<const uint32_t> pages{};
    uint32_t half = 0;
  };
  // What the request keeps of its run in step number `step`: path[d] the row at depth d, path[0] = 0; empty: a chain, or
  // nothing. A second keep of the same step takes the first one's place; an earlier step's are forgotten, and a keep of
  // an earlier step than the last one named does nothing.
  void keep(uint64_t step, const Run& run, std::span<const uint8_t> path);
  // The moves of the step's keeps into the tables, before the list is submitted. False: none moves a row.
  bool stage();
  // No keep yet: the tables move no row until the next stage().
  void none();

 private:
  enum class By : uint8_t { Ring, Pool, Row, Place, Block };
  struct Kind {
    By by;
    uint32_t kind;
    size_t row_bytes;
    uint32_t rows = 0, stride = 0;   // Block: the positions of one
    uint32_t half = kAny;
    uint64_t fresh = 0;
  };
  struct Kept {
    uint32_t request, pos, row0, half;
    std::vector<uint32_t> pages;
    std::vector<std::pair<uint32_t, uint32_t>> moves;   // a row's place among the run's, and its new one
  };
  static uint64_t row(const Kind& kind, const Kept& kept, uint32_t place);
  explicit PathMover(l0::Context& ctx) : mover_(ctx) {}

  RowMover mover_;
  std::vector<Kind> kinds_;
  std::vector<Kept> kept_;
  uint64_t step_ = 0;
};

}  // namespace mqb::blocks
