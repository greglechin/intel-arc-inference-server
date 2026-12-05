#pragma once
#include <array>
#include <cstdint>
#include <memory>
#include <span>

#include "l0/context.h"
#include "l0/memory.h"
#include "runtime/buffer_sizes.h"
#include "runtime/prompt_media.h"
#include "runtime/qwen4exp/qwen4exp_media.h"

// A request's images (runtime::PromptMedia) as one prompt chunk of runtime::Engine's models (Qwen3.8-27B, Ornith 1.5)
// reads them - qwen4exp_media.h's staging and rules, the positions' (t, h, w) table from the group start (a multiple of
// kMediaBlock) before the chunk. Device-free beside the host allocations.
namespace runtime::prefill {

using qwen4exp::MediaRuns;

// One chunk's (or one pass run's) images, in host memory the device reads: the walk passes `pos3` to the prep as its
// last argument and copies `rows` over the embedding gather's rows.
struct ChunkMedia {
  // u32 [pos % kMediaBlock + C][3]: (t, h, w) of tokens pos - pos % kMediaBlock .. pos + C - 1
  const uint32_t* pos3 = nullptr;
  const uint16_t* rows = nullptr;   // bf16 [C][hidden] with the chunk's row r at r, valid in `runs`; null: no rows
  std::span<const std::array<uint32_t, 2>> runs;   // the chunk rows the media's rows replace: {first, count}, ascending
};

// The host buffers one chunk in flight stages its media in: the positions of up to kMaxPassRuns runs back to back and,
// made on the first request with rows, the bf16 rows of a chunk at the chunk cap. Outside the device plan (host
// memory); a chunk's staging is rewritten once the list that read it has finished, as the chunk's ids are.
class MediaStage {
 public:
  MediaStage(l0::Context& ctx, uint32_t cap, uint32_t hidden)
      : ctx_(ctx),
        cap_(cap),
        hidden_(hidden),
        pos3_(ctx, l0::MemKind::Host, size_t(cap + qwen4exp::kMediaBlock * (kMaxPassRuns + 1)) * 3 * 4) {}

  // A pass (or a lone chunk) starts: the runs are staged from the first.
  void begin() {
    pos_off_ = 0;
    nruns_ = 0;
  }
  // The run of C tokens at `pos`, as rows [row0, row0 + C) of the pass; `m` null: a text request (index positions).
  ChunkMedia stage(const PromptMedia* m, uint32_t pos, uint32_t C, uint32_t row0 = 0) {
    const bool rows = m && !m->rows.empty();
    if (rows && !rows_) rows_ = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Host, size_t(cap_) * hidden_ * 2);
    uint32_t* pos3 = pos3_.as<uint32_t>() + size_t(pos_off_) * 3;
    uint16_t* stage = rows ? rows_->as<uint16_t>() : nullptr;
    qwen4exp::MediaRuns& runs = runs_.at(nruns_++);
    qwen4exp::fill_chunk_media(m, pos, C, hidden_, pos3, stage, row0, runs);
    pos_off_ += pos % qwen4exp::kMediaBlock + C;
    return {pos3, stage ? stage + size_t(row0) * hidden_ : nullptr, runs};
  }

 private:
  l0::Context& ctx_;
  uint32_t cap_, hidden_;
  l0::Mem pos3_;
  std::unique_ptr<l0::Mem> rows_;
  std::array<qwen4exp::MediaRuns, kMaxPassRuns> runs_;
  uint32_t pos_off_ = 0, nruns_ = 0;
};

}  // namespace runtime::prefill
