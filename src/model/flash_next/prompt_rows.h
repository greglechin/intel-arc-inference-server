#pragma once
// The n-gram rows of a prompt call, read from the drive while the cards read the prompt. Every part of a chunk has its
// rows in host memory that every card reads, and an event its gather waits for on the device: the host signals it once
// the rows are there. Chunks take their memory in turn, `lanes` in flight and as many read ahead of them. One a copy.
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "l0/context.h"
#include "l0/memory.h"
#include "l0/sync_event.h"
#include "model/flash_next/ple_stage.h"
#include "model/qwen4/prompt.h"
#include "mqb/prefill/call.h"
#include "mqb/prefill/cut.h"

namespace model::flash_next {

class PromptRows {
 public:
  // `rows`, `parts`: the most of a chunk.
  PromptRows(std::vector<l0::Context*> cards, const Qwen4ExpDesc& d, uint32_t lanes, uint32_t rows, uint32_t parts);
  // A call: `stages[r]` is request r's history of ids; plan and runs stay until end() or drop().
  void begin(const mqb::prefill::Plan& plan, std::span<const mqb::prefill::Run> runs,
             std::span<qwen4::Q4PleStage* const> stages);
  // A prompt that waits: the rows of its ids [from, from + rows) go into the reader's cache beside everything else, no
  // more than a `share`-th of half the cache; letting go the return ends what has not begun. Any thread.
  std::shared_ptr<void> expect(qwen4::Q4PleReader& reader, std::span<const uint32_t> prompt, uint32_t from, uint32_t rows,
                               uint32_t share) const;
  // Before chunk `chunk` of the plan is recorded, its rows' reads under way: those of the chunks up to `upto` start.
  // Every chunk before `ended` has ended on every card; throws the error a read of theirs ended with.
  void chunk(uint32_t chunk, uint32_t upto, uint32_t ended);
  // Where the rows of part `part` of that chunk lie, and their event.
  qwen4::Q4PleRows at(uint32_t chunk, uint32_t part) const;
  // The ids each run's next call reads, into the reader's cache while the cards run this one.
  void ahead();
  // Every chunk before `ended` has ended: as in chunk().
  void ended(uint32_t ended);
  // The call is over: `rows[k]` ids of run k were read, which the histories take.
  void end(std::span<const uint32_t> rows);
  void drop() noexcept;

 private:
  uint32_t slot(uint32_t chunk) const { return chunk % uint32_t(slots_.size()); }
  std::vector<l0::Context*> cards_;
  const Qwen4ExpDesc& desc_;
  std::shared_ptr<const qwen4::Q4PleIds> names_;
  uint32_t rows_, parts_;
  std::vector<std::unique_ptr<l0::Mem>> slots_;   // [2 x lanes][rows][16][dim], made at the first call
  std::unique_ptr<l0::SyncEventPool> landed_;     // [2 x lanes][parts]
  const mqb::prefill::Plan* plan_ = nullptr;
  std::span<const mqb::prefill::Run> runs_;
  std::vector<qwen4::Q4PleStage*> stages_;
  std::vector<uint32_t> base_;                    // each run's first position of the call
  std::optional<qwen4::Q4PleChunks> reads_;
  std::vector<std::vector<size_t>> numbers_;      // [chunk][part]: its number in reads_
  uint32_t checked_ = 0;                          // the chunks before it ended without an error
};

}  // namespace model::flash_next
