#pragma once
// What a step makes of its rows' logits, once for every model: each row's best id, its best ids for a sampler, the
// greedy step's short way over a low-precision copy of the head, and how sure a draft is. A block holds launches: a
// model gives the names of its binaries (their row length and their real ids are built in), its buffers and the list.
//
// `kernel(binary, entry)` gives an l0::Kernel&, `launch(kernel, x, y)` appends it to the list.
#include <cstddef>
#include <cstdint>
#include <string>

#include "kernels/cards/kernels.h"
#include "kernels/drafter/kernels.h"
#include "kernels/head/kernels.h"
#include "kernels/linear/kernels.h"
#include "l0/kernel.h"

namespace mqb::blocks {

inline constexpr uint32_t kPickLanes = 256;   // the work-group of every kernel here but the head's products

inline void* bytes_on(void* p, size_t bytes) { return static_cast<std::byte*>(p) + bytes; }

// A row's best id: the largest logit, at equal ones the lower id (kernels/head/argmax.cl). The first stage leaves the best of
// every 1,024 columns, the second folds a row's and writes the rows' ids into a mqb::blocks::Control.
struct BestId {
  static constexpr uint32_t kChunk = 1024;
  std::string first{}, second{};   // the stages' binaries
  uint32_t columns = 0;            // of a row
  // The rows are a card's share of the head: the binaries give ids of the whole vocabulary, and leave each one's logit
  // beside it for the join of the cards.
  bool share = false;

  // Over a head of `columns` on this card, `used` of them real ids; `share`: card `rank`'s part of the vocabulary. `last`:
  // the rows whose ids the second stage writes.
  static BestId of(uint32_t rows, uint32_t last, uint32_t columns, uint32_t used, bool share, uint32_t rank) {
    if (!share) return {kernels::head::argmax_stage1_variant(rows, used), kernels::head::argmax_stage2_variant(last),
        columns};
    const auto binary = [&](uint32_t m) { return kernels::cards::tp_argmax_variant(m, columns, used, rank * columns); };
    return {binary(rows), binary(last), columns, true};
  }

  uint32_t groups() const { return (columns + kChunk - 1) / kChunk; }
  size_t part_row() const { return size_t(groups()) * 8; }   // the first stage's bytes a row

  template <class Kernel, class Launch>
  void parts(Kernel&& kernel, Launch&& launch, const void* logits, void* parts, uint32_t rows) const {
    l0::Kernel& k = kernel(first, share ? "cards_step_argmax_stage1" : "head_argmax_stage1");
    k.group_size(kPickLanes);
    k.arg_ptr(0, logits);
    k.arg_ptr(1, parts);
    launch(k, groups(), rows);
  }
  template <class Kernel, class Launch>
  void pick(Kernel&& kernel, Launch&& launch, void* control, const void* parts) const {
    l0::Kernel& k = kernel(second, share ? "cards_step_argmax_stage2" : "head_argmax_stage2");
    k.group_size(kPickLanes);
    k.arg_ptr(0, control);
    k.arg_ptr(1, parts);
    launch(k, 1u, 1u);
  }
};

// The best `width` ids of every row with their logits, best first (kernels/drafter/candidate.cl): u32 and fp32
// [rows][width]. `parts`: scratch of parts_bytes().
struct BestIds {
  static constexpr uint32_t kChunk = 4096;
  std::string binary{};
  uint32_t columns = 0, width = 0;

  uint32_t groups() const { return (columns + kChunk - 1) / kChunk; }
  size_t parts_bytes(uint32_t rows) const { return size_t(rows) * groups() * width * 8; }

  template <class Kernel, class Launch>
  void record(Kernel&& kernel, Launch&& launch, const void* logits, void* parts, void* ids, void* values,
              uint32_t rows) const {
    l0::Kernel& chunks = kernel(binary, "drafter_candidate_stage1");
    chunks.group_size(kPickLanes);
    chunks.arg_ptr(0, logits);
    chunks.arg_ptr(1, parts);
    launch(chunks, groups(), rows);
    l0::Kernel& fold = kernel(binary, "drafter_candidate_values");
    fold.group_size(kPickLanes);
    fold.arg_ptr(0, parts);
    fold.arg_ptr(1, ids);
    fold.arg_ptr(2, values);
    launch(fold, rows, 1u);
  }
};

// A step's best ids without the whole int8 head: its 2-bit copy over the rows, each row's best 64 ids of that, those
// columns of the head gathered (kernels/head/candidates.cl) and scored by the head's own kernel, so each score is the whole
// head's bits, and the best of them where BestId::pick reads a row's parts. The whole head's pick whenever it is among
// the 64. Up to 8 rows.
struct CandidateHead {
  static constexpr uint32_t kRows = 8, kWidth = kernels::head::kHeadCandC, kColumns = kernels::head::kHeadCandNc;
  uint32_t K = 0, N = 0;                             // the head's inputs and outputs
  const void *head = nullptr, *scales = nullptr;     // int8, a scale an output
  const void* coarse = nullptr;                      // its 2-bit copy
  std::string select{};                              // the binary that finds a row's best ids (BestIds' chunks)
  // A word on the card that says whether the step is greedy: the binaries skip themselves where it is not
  // (kernels/head/gate.h). Null: the list is a greedy step's only, and its binaries read no word.
  const void* gate = nullptr;

  // Where the scratch holds what one launch leaves the next, in bytes.
  size_t ids_at() const { return BestIds{{}, N, kWidth}.parts_bytes(kRows); }
  size_t columns_at() const { return ids_at() + size_t(kRows) * kWidth * 4; }
  size_t scales_at() const { return columns_at() + size_t(kColumns) * K; }
  size_t scores_at() const { return scales_at() + size_t(kColumns) * 4; }
  size_t scratch_bytes() const { return scores_at() + size_t(kRows) * kColumns * 4; }

  // `x`: the rows, bf16. `logits`: room for the coarse head's, fp32 [rows][N].
  template <class Kernel, class Launch>
  void record(Kernel&& kernel, Launch&& launch, const void* x, void* logits, void* scratch, void* parts,
              uint32_t rows) const {
    void *const ids = bytes_on(scratch, ids_at()), *const columns = bytes_on(scratch, columns_at());
    void *const column_scales = bytes_on(scratch, scales_at()), *const scores = bytes_on(scratch, scores_at());
    const auto run = [&](const std::string& binary, const char* entry, uint32_t lanes, uint32_t gx, uint32_t gy,
                         auto... args) {
      l0::Kernel& k = kernel(binary, entry);
      k.group_size(lanes);
      uint32_t i = 0;
      (k.arg_ptr(i++, args), ...);
      if (gate) k.arg_ptr(i, gate);
      launch(k, gx, gy);
    };
    const auto gated = [&](const std::string& binary) { return gate ? kernels::linear::gated_variant(binary, 2) : binary; };
    const auto product = [&](uint32_t outputs, uint32_t layout, const void* weights, const void* table, void* out) {
      const kernels::linear::SmallMTuning& t = *kernels::linear::small_m_tuning(K, outputs, 1, layout);
      run(gated(kernels::linear::gemm_sm_variant(rows, t)), kernels::linear::gemm_sm_entry(rows, t),
          kernels::linear::gemm_sm_wg_size(rows, t),
          outputs / kernels::linear::gemm_sm_cols(rows, t), kernels::linear::gemm_sm_grid_y(t), weights, table, x, out);
    };
    product(N, 3, coarse, coarse, logits);
    run(gated(select), "drafter_candidate_select1", kPickLanes, (N + BestIds::kChunk - 1) / BestIds::kChunk, rows, logits,
        scratch);
    run(gated(select), "drafter_candidate_stage2", kPickLanes, rows, 1, scratch, ids);
    const std::string cand = kernels::head::head_cand_variant(K);   // reads the word only in a build with one
    run(cand, "head_candidates_gather", kPickLanes, rows * kWidth * (K / 16) / kPickLanes, 1, head, scales, ids, columns,
        column_scales);
    product(kColumns, 2, columns, column_scales, scores);
    run(cand, "head_candidates_argmax", kPickLanes, rows, 1, scores, ids, parts);
  }
};

// How sure a draft step is of its id (kernels/drafter/mtp_confidence.cl): the largest logit of one row and the normaliser of its
// softmax, as two words of the mqb::blocks::Control. `parts`: BestId's, free once its second stage has read them.
struct DraftOdds {
  std::string binary{};
  uint32_t columns = 0;

  static DraftOdds of(uint32_t columns, uint32_t used) { return {kernels::drafter::draft_prob_variant(columns, used),
      columns}; }

  template <class Kernel, class Launch>
  void record(Kernel&& kernel, Launch&& launch, const void* logits, void* parts, void* control) const {
    chunks(kernel, launch, logits, parts);
    fold(kernel, launch, parts, control);
  }
  // Its two launches apart, for several rows' that run side by side.
  template <class Kernel, class Launch>
  void chunks(Kernel&& kernel, Launch&& launch, const void* logits, void* parts) const {
    l0::Kernel& chunks = kernel(binary, "drafter_mtp_confidence_stage1");
    chunks.group_size(kPickLanes);
    chunks.arg_ptr(0, logits);
    chunks.arg_ptr(1, parts);
    launch(chunks, (columns + BestId::kChunk - 1) / BestId::kChunk, 1u);
  }
  template <class Kernel, class Launch>
  void fold(Kernel&& kernel, Launch&& launch, const void* parts, void* control) const {
    l0::Kernel& fold = kernel(binary, "drafter_mtp_confidence_stage2");
    fold.group_size(kPickLanes);
    fold.arg_ptr(0, control);
    fold.arg_ptr(1, parts);
    launch(fold, 1u, 1u);
  }
};

}  // namespace mqb::blocks
