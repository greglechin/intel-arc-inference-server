#include "mqb/blocks/path_mover.h"

#include <algorithm>

#include "mqb/draft_tree/path.h"
#include "mqb/mnemosyne/kv_form.h"

namespace mqb::blocks {

void PathMover::ring(std::vector<void*> buffers, size_t row_bytes, uint32_t rows, uint32_t stride) {
  kinds_.push_back({By::Ring, mover_.kind(std::move(buffers), row_bytes, row_bytes), row_bytes, rows, stride});
}
void PathMover::pool(std::vector<void*> buffers, size_t row_bytes) {
  kinds_.push_back({By::Pool, mover_.kind(std::move(buffers), row_bytes, row_bytes), row_bytes});
}
void PathMover::step(std::vector<void*> buffers, size_t row_bytes) {
  kinds_.push_back({By::Row, mover_.kind(std::move(buffers), row_bytes, row_bytes), row_bytes});
}
void PathMover::run(std::vector<void*> buffers, size_t row_bytes, uint32_t half) {
  kinds_.push_back({By::Place, mover_.kind(std::move(buffers), row_bytes, row_bytes), row_bytes, 0, 0, half});
}
void PathMover::blocks(void* slots, size_t slot_bytes, uint32_t positions, uint64_t fresh) {
  kinds_.push_back({By::Block, mover_.kind({slots}, slot_bytes, slot_bytes), slot_bytes, positions, 0, kAny, fresh});
}

void PathMover::keep(uint64_t step, const Run& run, std::span<const uint8_t> path) {
  if (step < step_) return;
  if (step != step_) kept_.clear();
  step_ = step;
  std::erase_if(kept_, [&](const Kept& k) { return k.request == run.request; });
  Kept k{run.request, run.pos, run.row0, run.half, {run.pages.begin(), run.pages.end()}, {}};
  mqb::draft_tree::path_moves(path, [&](uint32_t from, uint32_t to) { k.moves.push_back({from, to}); });
  if (!k.moves.empty()) kept_.push_back(std::move(k));
}

uint64_t PathMover::row(const Kind& kind, const Kept& kept, uint32_t place) {
  const uint32_t p = kept.pos + place;
  switch (kind.by) {
    case By::Ring: return uint64_t(kept.request) * kind.stride + p % kind.rows;
    case By::Pool: return uint64_t(kept.pages.at(p / mnemosyne::kKvPage - kept.pos / mnemosyne::kKvPage)) * mnemosyne::kKvPage + p % mnemosyne::kKvPage;
    case By::Row: return kept.row0 + place;
    case By::Place: return place;
    case By::Block:
      return uint64_t(kept.pages.at(p / mnemosyne::kKvPage - kept.pos / mnemosyne::kKvPage)) * (mnemosyne::kKvPage / kind.rows) + p % mnemosyne::kKvPage / kind.rows;
  }
  return 0;
}

bool PathMover::stage() {
  mover_.clear();
  for (const Kept& k : kept_)
    for (const auto& [from, to] : k.moves)
      for (const Kind& kind : kinds_) {
        if (kind.half != kAny && kind.half != k.half) continue;
        if (kind.by == By::Block && (k.pos + to + 1) % kind.rows != 0) continue;   // it completes no block
        const uint64_t at = kind.by == By::Block ? kind.fresh + k.row0 + from : row(kind, k, from);
        mover_.add(k.request, kind.kind, at * kind.row_bytes, row(kind, k, to) * kind.row_bytes);
      }
  mover_.fill();
  return !kept_.empty();
}

void PathMover::none() {
  kept_.clear();
  mover_.clear();
  mover_.fill();
}

}  // namespace mqb::blocks
