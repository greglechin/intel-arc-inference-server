#include "mqb/speculation/tapped_rows.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "mqb/draft_tree/path.h"

namespace mqb::speculation {

// --- a step's --------------------------------------------------------------------------------------------------------

TappedSteps::TappedSteps(l0::Context& ctx, const Facts& facts) : facts_(facts) {
  if (const size_t n = bytes(facts)) mem_ = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, n);
}

void TappedSteps::moved_by(blocks::RowMover& mover) {
  constexpr size_t kStep = 64;   // a row is whole 64 bytes
  if (mem_) kind_ = mover.kind({mem_->ptr()}, facts_.rows.row_bytes(), kStep);
}

void TappedSteps::move(blocks::RowMover& mover, uint32_t request, std::span<const uint8_t> path, uint32_t row0) const {
  if (!mem_) return;
  draft_tree::path_moves(path, [&](uint32_t from, uint32_t to) {
    mover.add(request, kind_, facts_.rows.at(row0 + from), facts_.rows.at(row0 + to));
  });
}

// --- a prompt call's ---------------------------------------------------------------------------------------------------

uint32_t TappedPrompts::memories(const Facts& f) {
  return f.cut.joined || f.every_row ? std::max(f.cut.lanes, 1u) : 1;
}

uint32_t TappedPrompts::most_rows(const Facts& f) {
  constexpr uint32_t kAny = std::numeric_limits<uint32_t>::max();
  if (f.every_row) return f.room.rows;
  const uint64_t window = f.window, runs = f.room.requests, lanes = std::max(f.cut.lanes, 1u);
  uint64_t most = uint64_t(f.room.rows) * (f.cut.joined ? 1 : lanes);   // every row of the chunks that share a memory
  // Every staged row lies in the window before a snapshot point among these chunks, or before what its run goes on to
  const uint32_t images = !f.room.image ? 0 : f.room.images;
  if (images != kAny) most = std::min(most, (runs + (f.cut.joined ? std::max<uint64_t>(images / lanes, 1) : images)) * window);
  // ... and in the window before its run's first point, or among the rows that the cut lets follow that point
  const uint64_t behind = !f.room.image ? 0 : f.cut.joined ? runs * f.room.image_tail : f.cut.image_back;
  return uint32_t(std::min(most, runs * window + behind));
}

size_t TappedPrompts::bytes(const Facts& f) {
  return f.rows.slots == 0 ? 0 : memories(f) * (size_t(most_rows(f)) + f.past) * f.rows.row_bytes();
}

std::vector<uint32_t> TappedPrompts::places(const Facts& f, const prefill::Plan& plan) {
  std::vector<uint32_t> at(plan.parts.size(), kNone);
  const uint32_t most = most_rows(f);
  uint32_t staged = 0;
  for (const prefill::Chunk& chunk : plan.chunks) {
    if (f.cut.joined || f.every_row || chunk.index == 0) staged = 0;
    for (const prefill::Part& p : chunk.parts) {
      if (p.tap0 >= p.rows) continue;
      const uint32_t row = f.every_row ? p.row0 + p.tap0 : staged;
      staged = row + p.rows - p.tap0;
      at[size_t(&p - plan.parts.data())] = row;
    }
    if (staged > most)
      throw std::logic_error("speculation: a prompt call stages " + std::to_string(staged) + " rows for a drafter, " +
                             std::to_string(most) + " are planned");
  }
  return at;
}

TappedPrompts::TappedPrompts(l0::Context& ctx, Facts facts) : facts_(std::move(facts)) {
  const size_t all = bytes(facts_), n = memories(facts_);
  if (all == 0) return;
  for (size_t i = 0; i < n; ++i) mem_.push_back(std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, all / n));
}

size_t TappedPrompts::bytes() const {
  size_t n = 0;
  for (const auto& m : mem_) n += m->size();
  return n;
}

void TappedPrompts::begin(const prefill::Plan& plan) {
  if (mem_.empty()) return;
  parts_ = plan.parts.data();
  row_ = places(facts_, plan);
}

uint8_t* TappedPrompts::at(const prefill::Chunk& chunk, const prefill::Part& part) const {
  const uint32_t r = row(part);
  return r == kNone ? nullptr : static_cast<uint8_t*>(memory(chunk.index)) + facts_.rows.at(r);
}

prefill::PromptUnits::Staged TappedPrompts::staged(const prefill::Chunk& chunk, const prefill::Part& part, void* scratch,
                                                  size_t scratch_bytes) const {
  uint8_t* const rows = at(chunk, part);
  if (!rows) return {};
  return {rows, scratch, scratch_bytes};
}

}  // namespace mqb::speculation
