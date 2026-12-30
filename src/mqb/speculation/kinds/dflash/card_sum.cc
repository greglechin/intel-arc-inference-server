// The ways the block drafter's cards add up the parts of a linear cut by its inputs (block.h).
#include "kernels/cards/kernels.h"
#include "kernels/drafter/kernels.h"
#include "mqb/fiber/tp_protocol.h"
#include "mqb/speculation/kinds/dflash/block.h"

namespace mqb::speculation::dflash {
namespace {

namespace tp = fiber::tp;

class Folded final : public CardSum {
 public:
  Folded(Taps& taps, uint32_t rank, void* own) : taps_(taps), rank_(rank), own_(own) {}
  void record(Launcher& launch, l0::CmdList& into, uint32_t rows, void* sums, uint32_t slices) override {
    const model::CardSeat::Landing& l = *taps_.landing(rows);
    tp::require_landing(l.rows, rows);
    const std::string v = kernels::cards::tp_draft_sum_variant(slices, rank_, rows);
    // past the narrow landing's rows a work-group sends its columns of every row under one flag
    launch(into, v, "cards_step_send", kernels::drafter::kWg, {tp::kFoldG, rows > kernels::drafter::kM ? 1u : rows},
        sums, l.out[0], l.send_ctr, own_);
    launch(into, v, "cards_step_sum", kernels::drafter::kWg, {tp::kFoldG, rows}, own_, l.in[0], sums, l.take_ctr, l.state,
           tp::spin_rounds(tp::flag_wait(rows), l.limit));
  }

 private:
  Taps& taps_;
  const uint32_t rank_;
  void* const own_;
};

// A crossing of 16 rows: two turns of them as bf16 pairs, and a counter a 256 columns of a row.
constexpr uint32_t kRows = 16;
constexpr size_t mail_bytes(uint32_t hidden) { return size_t(2) * kRows * (hidden / 2) * 4; }
constexpr size_t counters(uint32_t hidden) { return size_t(hidden / kernels::drafter::kWg) * kRows * 4; }

class Mailed final : public CardSum {
 public:
  Mailed(const model::CardSeat::Landing& l, uint32_t hidden, uint32_t rank, Kernel kernel, bool by_row)
      : l_(l), H_(hidden), rank_(rank), kernel_(std::move(kernel)), by_row_(by_row) {}
  void record(Launcher& launch, l0::CmdList& into, uint32_t rows, void* sums, uint32_t) override {
    for (uint32_t h = 0; h < rows / kRows; ++h)
      launch(into, kernel_.binary, kernel_.entry, by_row_ ? H_ / 8 : 128u, {by_row_ ? 1u : H_ / kernels::drafter::kWg,
          kRows},
             at(sums, size_t(h) * kRows * H_ * 4), at(l_.out[0], h * mail_bytes(H_)), at(l_.in[0], h * mail_bytes(H_)),
             at(l_.send_ctr, h * counters(H_)), l_.state, tp::spin_rounds(tp::Wait::Word, l_.limit), rank_);
  }

 private:
  const model::CardSeat::Landing l_;
  const uint32_t H_, rank_;
  const Kernel kernel_;
  const bool by_row_;
};

}  // namespace

std::unique_ptr<CardSum> folded_sum(Taps& taps, uint32_t rank, void* own) {
  return std::make_unique<Folded>(taps, rank, own);
}
std::unique_ptr<CardSum> mailed_sum(const model::CardSeat::Landing& landing, uint32_t hidden, uint32_t rank,
                                    Kernel kernel, bool by_row) {
  return std::make_unique<Mailed>(landing, hidden, rank, std::move(kernel), by_row);
}
model::LandingAsk mail_landing(uint32_t rows, uint32_t hidden) {
  return {.rows = rows, .turns = 2, .row_bytes = size_t(hidden) / 2 * 4,
          .counter_bytes = rows / kRows * counters(hidden)};
}

}  // namespace mqb::speculation::dflash
