#pragma once
// d1-Omni-2B's or d1-2B's share on its card, bf16: a chunk's runs - each a request's state and the questions behind it -
// through LFM3's 24 layers at once (no K/V rows, no state kept: d1 answers at rows of its prompt). The full layers see by
// sets (a state row sees every row, every row the state, a question's row its own question), the sliding ones a window of
// 256. What a run hands back is the final-normed hidden of the rows asked and the tied head's logits, over the whole
// vocabulary or only at the ids a row asks (an option's softmax reads nothing else; the vocabulary's logsumexp cancels
// in it).
//
// Several runs lie one after another in the rows: the kernels that read across rows take their SEGS builds and stop at
// each row's run (seg [C][4]: its first row, its end, the end of its state, spare), so each run's rows are the bytes it
// has alone; one run keeps the plain builds.
//
// A file's rows (d1-Omni-2B's audio, Placed::files) are written over the embedding right after the gather; every later
// launch reads them as it reads any row, under both passes.
//
// The int8 pass: every layer linear int8 x int8 from our AutoRound export of the model (int8_export.h:
// urakozz/d1-Omni-2B-W8A8-AutoRound or urakozz/d1-2B-W8A8-AutoRound, d1-w8a8.safetensors: the int8 of W R_K per
// output channel, VNNI-4, one slab over all its padded columns), the linear's bf16 input rotated by R_K and quantised
// a row (linear_prompt_int8_quant), y = acc x row scale x column scale (linear_prompt_int8); the norm before in_proj, q||k||v||gate and
// gate||up writes their rows rotated and quantised itself, the sandwich and that norm in one launch
// (residual_prompt_sandwich_norm_quant), and so does the conv before out_proj (residual_short_conv_quant). The attention, the norms,
// the conv taps and the head stay bf16.
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "l0/context.h"
#include "l0/memory.h"
#include "model/d1/lfm3.h"
#include "model/d1/weights.h"
#include "model/reader_card.h"
#include "mqb/media_tower/media.h"
#include "mqb/prefill/context.h"
#include "mqb/prefill/kernels.h"
#include "mqb/prefill/units.h"

namespace model::d1 {

inline constexpr uint32_t kRunRows = 65536;    // a run's most rows, and a chunk's (the norms' compiled row stride)

// The rows of a full layer each row of a run sees past the state: [first, end) of its set. `sets`: mqb::prefill::Run::sets.
std::vector<uint32_t> set_spans(std::span<const int32_t> sets, uint32_t rows);

class Card final : public ReaderCard, private mqb::prefill::PromptUnits {
 public:
  // `rows`: a run's and a chunk's most; the scratch is made for them.
  Card(l0::Context& ctx, const std::string& snapshot, bool int8_pass, uint32_t rows, uint32_t requests);
  ~Card() override;
  // What it takes, before anything is loaded: memory()'s sums, byte for byte.
  static Memory plan(const model::Lfm3Desc& d, bool int8_pass, uint32_t rows);
  static constexpr std::string_view kInt8Linears = "linears";   // FamilyInfo::int8_products
  static std::vector<std::string_view> int8_of(bool int8_pass) {
    return int8_pass ? std::vector{kInt8Linears} : std::vector<std::string_view>{};
  }

  mqb::prefill::PromptUnits& prompt_units(const PromptLists& prompt) override;
  void media(uint32_t request, std::shared_ptr<const mqb::media_tower::Placed> rows) override { files_.at(request) = std::move(rows); }
  Memory memory() const override {
    return {.weights = weight_bytes_, .scratch = scratch_bytes_, .int8 = int8_of(w8a8_)};
  }

 private:
  struct Lin;
  struct Layer;
  struct Head;
  mqb::prefill::Room room(mqb::prefill::Pass pass) const override;
  void begin(const mqb::prefill::Plan& plan, std::span<const mqb::prefill::Run> runs) override;
  bool unit(const mqb::prefill::Chunk& chunk, uint32_t unit, At& at) override;
  ReadOut read(const mqb::prefill::Chunk& chunk, const mqb::prefill::Part& part, const mqb::prefill::Reads& reads) override;
  void end(const mqb::prefill::Plan& plan, std::span<const uint32_t> rows) override;
  void dropped() override;
  void head(uint32_t request) override;

  void linear(const Lin& w, const l0::Mem* x, uint32_t C, l0::Mem& out, bool silu, bool b16 = false);
  const void* signs(uint32_t Kq) const;
  template <class T>
  T* stage(size_t n);   // host memory until the call has ended

  l0::Context& ctx_;
  model::Lfm3Desc d_;
  const bool w8a8_;
  const uint32_t rows_;
  std::optional<mqb::prefill::Context> cx_;   // over the card's prompt list
  mqb::prefill::KernelCache kc_;
  Weights w_;
  std::vector<Layer> layers_;   // the linears of w_ as their launches read them
  std::unique_ptr<l0::Mem> ctrl_;
  size_t weight_bytes_ = 0, scratch_bytes_ = 0;
  // a chunk's rows. sk_: the int8 pass's split-K slices; seg_: the row table of several runs; head_idx_: a batch's head
  // rows, then the ids it asks, each once; head_w_: their embedding rows
  std::unique_ptr<l0::Mem> ids_, resid_, x_, part_, y_, h_, aq_, k_, v_, gate_, span_, sumsq_r_, xq_, xs_, sk_, seg_,
      head_x_, logits_, head_idx_, head_w_;
  std::vector<std::shared_ptr<const mqb::media_tower::Placed>> files_;   // by request
  // the call's: its runs, its host memory, and the heads whose logits end() rounds
  std::span<const mqb::prefill::Run> runs_{};
  std::vector<std::unique_ptr<l0::Mem>> host_;
  std::vector<std::unique_ptr<Head>> heads_;
};

}  // namespace model::d1
