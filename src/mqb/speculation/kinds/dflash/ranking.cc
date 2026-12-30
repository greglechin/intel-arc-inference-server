// The ways a card finds the 16 best ids of the block drafter's rows, by the packing of the model's head (block.h).
#include <algorithm>
#include <stdexcept>
#include <string>

#include "kernels/cards/kernels.h"
#include "kernels/drafter/kernels.h"
#include "kernels/linear/kernels.h"
#include "mqb/fiber/tp_protocol.h"
#include "mqb/speculation/kinds/dflash/block.h"

namespace mqb::speculation::dflash {
namespace {

namespace tp = fiber::tp;

class Int8Ranking final : public Ranking {
 public:
  explicit Int8Ranking(Int8Head h) : h_(std::move(h)) {}

  const void* rank(Launcher& launch, l0::CmdList& into, const Scratch& t, uint32_t rows, uint32_t index) override {
    void* const x = h_.sent_x ? at(h_.sent_x, index * h_.x_stride) : t.x->ptr();
    void* const picks = h_.sent_x ? at(h_.sent_picks, index * h_.picks_stride) : t.picks->ptr();
    if (h_.coarse) pick(launch, into, t, rows);
    if (h_.sent_x && h_.coarse) {   // the walk's card goes on
      into.copy(x, t.x->ptr(), size_t(rows) * h_.hidden * 2);
      into.copy(picks, t.picks->ptr(), size_t(rows - 1) * h_.candidates * 4);
      into.barrier_signal(static_cast<ze_event_handle_t>(h_.events[index]));
      return nullptr;
    }
    if (h_.sent_x) into.wait_event(static_cast<ze_event_handle_t>(h_.events[index]));
    // the raw logits where the soft cap is the walk's, or where the merge scales them
    exact(launch, into, h_.rerank, h_.candidates, rows, x, picks, t.top->ptr());
    launch(into, h_.rerank, "drafter_rerank_top", h_.candidates, {rows - 1}, picks, t.top->ptr(), h_.mult, h_.cap,
           t.cand->ptr(), t.unary->ptr());
    return x;
  }
  void base(Launcher& launch, l0::CmdList& into, const Scratch& t, uint32_t rows) override {
    exact(launch, into, h_.rerank_base, kernels::drafter::kTopK, rows, t.raw->ptr(), t.cand->ptr(), t.base->ptr());
  }
  // Both cards' ranked lists into the whole head's 16 best of each row, the same on both: this card's cross in one row
  // of a sum, zeros in the other's place. The logits' memory and the parts' are read by nobody any more.
  void join(Launcher& launch, l0::CmdList& into, const Scratch& t, uint32_t rows) override {
    if (!h_.merges) return;
    const model::CardSeat::Landing& l = *h_.taps->landing(1);
    tp::require_landing(l.rows, 1);
    void *const part = t.logits->ptr(), *const sum = t.top->ptr();
    const uint32_t groups = h_.hidden / kernels::drafter::kWg;
    const std::string v = kernels::drafter::merge_variant(h_.hidden, rows - 1, h_.rank);
    launch(into, v, "drafter_dspark_topk_tp", kernels::drafter::kWg, {groups}, t.cand->ptr(), t.unary->ptr(), part);
    launch(into, kernels::cards::merge_cross_variant(h_.hidden, h_.rank), "cards_step_mail", kernels::drafter::kWg,
        {groups}, part, l.out[0], l.in[0], l.take_ctr, l.state,
           tp::spin_rounds(tp::Wait::Word, l.limit), sum);
    launch(into, v, "drafter_dspark_topk_merge", rows > kernels::drafter::kM ? rows : 16u, {1}, sum, h_.merged_mult,
        t.cand->ptr(),
           t.unary->ptr());
  }

 private:
  // The 2-bit pass over this card's rows of the head: each draft row's best ids, in any order. Past 8 rows it reads the
  // sums of its input rows, computed first.
  void pick(Launcher& launch, l0::CmdList& into, const Scratch& t, uint32_t rows) {
    const uint32_t K = h_.hidden, N = h_.rows, R = rows - 1;
    const void* const x = at(t.x->ptr(), size_t(K) * 2);
    const kernels::linear::SmallMTuning& f = *kernels::linear::small_m_tuning(K, N, 1, 3);
    const std::string v = kernels::linear::gemm_sm_variant(R, f);
    const void* table = h_.coarse;
    if (kernels::linear::gemm_sm_rowsum(R, f)) {
      table = t.rowsum->ptr();
      launch(into, v, "linear_rows_rowsum", 16, {K / 64, (R + 7) / 8}, x, table);
    }
    launch(into, v, kernels::linear::gemm_sm_entry(R, f), kernels::linear::gemm_sm_wg_size(R, f),
           {N / kernels::linear::gemm_sm_cols(R, f), kernels::linear::gemm_sm_grid_y(f)}, h_.coarse, table, x,
               t.logits->ptr());
    launch(into, h_.pick, "drafter_candidate_select1", kernels::drafter::kWg, {(N +
        kernels::drafter::kTopkChunk - 1) / kernels::drafter::kTopkChunk, R},
           t.logits->ptr(), t.top->ptr());
    launch(into, h_.pick, "drafter_candidate_select2", kernels::drafter::kWg, {R}, t.top->ptr(), t.picks->ptr());
  }
  void exact(Launcher& launch, l0::CmdList& into, const std::string& binary, uint32_t candidates, uint32_t rows,
             const void* x, const void* ids, void* logits) {
    launch(into, binary, "drafter_rerank", kernels::drafter::kRerankCands * 16,
        {candidates / kernels::drafter::kRerankCands, rows - 1}, h_.exact,
           h_.scales, at(x, size_t(h_.hidden) * 2), ids, logits);
  }

  const Int8Head h_;
};

// Card 1's ids to card 0, a box each 15 rows behind the other: two turns of 15 rows of 16 ids and values.
constexpr uint32_t kBoxRows = 15, kChunk = 4096;
constexpr size_t kBoxRow = size_t(2) * kWidth * 4, kBox = 2 * kBoxRows * kBoxRow;

class Packed4Ranking final : public Ranking {
 public:
  explicit Packed4Ranking(Packed4Head h) : h_(std::move(h)) {}

  const void* rank(Launcher& launch, l0::CmdList& into, const Scratch& t, uint32_t rows, uint32_t) override {
    const uint32_t R = rows - 1;
    launch(into, h_.exact, R, at(t.x->ptr(), size_t(h_.hidden) * 2), t.logits->ptr());
    launch(into, h_.first.binary, h_.first.entry, kernels::drafter::kWg, {packed4_top_chunks(h_.exact.w.N), R},
        t.logits->ptr(),
           t.top->ptr());
    launch(into, h_.second, "drafter_topk_stage2", kernels::drafter::kWg, {R}, t.top->ptr(), h_.mult, h_.cap, t.cand->ptr(),
           t.unary->ptr());
    if (h_.walks) return t.x->ptr();
    cross(launch, into, t, R);
    return nullptr;
  }
  void base(Launcher&, l0::CmdList&, const Scratch&, uint32_t) override {
    throw std::logic_error("dflash: base logits over a packed 4-bit head");
  }
  void join(Launcher& launch, l0::CmdList& into, const Scratch& t, uint32_t rows) override {
    if (!h_.cross.binary.empty()) cross(launch, into, t, rows - 1);
  }

 private:
  void cross(Launcher& launch, l0::CmdList& into, const Scratch& t, uint32_t draft_rows) {
    const model::CardSeat::Landing& l = h_.landing;
    for (uint32_t r = 0, box = 0; r < draft_rows; r += kBoxRows, ++box) {
      const Launcher::Grid grid{std::min(kBoxRows, draft_rows - r)};
      void *const ids = at(t.cand->ptr(), size_t(r) * kWidth * 4), *const values = at(t.unary->ptr(), size_t(r) * kWidth * 4);
      const size_t counter = size_t(box) * kBoxRows * 4;
      if (h_.walks)
        launch(into, h_.cross.binary, h_.cross.entry, 16, grid, ids, values, at(l.in[0], box * kBox),
               at(l.take_ctr, counter), l.state, tp::spin_rounds(tp::Wait::Word, l.limit));
      else
        launch(into, h_.cross.binary, h_.cross.entry, 16, grid, ids, values, at(l.out[0], box * kBox),
               at(l.send_ctr, counter));
    }
  }

  const Packed4Head h_;
};

}  // namespace

std::unique_ptr<Ranking> int8_ranking(Int8Head head) { return std::make_unique<Int8Ranking>(std::move(head)); }
std::unique_ptr<Ranking> packed4_ranking(Packed4Head head) { return std::make_unique<Packed4Ranking>(std::move(head)); }
model::LandingAsk ids_landing(uint32_t draft_rows) {
  const uint32_t rows = blocks::round_up(draft_rows, kBoxRows);
  return {.rows = rows, .turns = 2, .row_bytes = kBoxRow, .counter_bytes = size_t(rows) * 4};
}
uint32_t packed4_top_chunks(uint32_t vocab) { return (vocab + kChunk - 1) / kChunk; }

}  // namespace mqb::speculation::dflash
