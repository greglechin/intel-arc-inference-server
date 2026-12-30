#include "model/inkling2/expert_forms.h"

#include <string>

#include "kernels/experts/kernels.h"

namespace model::inkling2 {
namespace {
using mqb::blocks::args;
using mqb::blocks::Binding;
using mqb::blocks::ExpertChunk;
using mqb::blocks::ExpertPart;
using mqb::blocks::ExpertProduct;
using mqb::blocks::ExpertRows;
using mqb::blocks::ExpertStep;
using mqb::blocks::ExpertWidths;
using mqb::blocks::Recorder;
}  // namespace

FpExperts::Bytes FpExperts::bytes(const ExpertWidths& w) const {
  const size_t tile = common::expert_fp_tile_words(fp_) * 4;
  return {size_t(2 * w.inter / 16) * (w.hidden / 64) * tile, size_t(w.hidden / 16) * (w.inter / 64) * tile};
}

Binding FpExperts::bind(ExpertPart part, const ExpertStep& s) const {
  const ExpertWidths& w = s.widths;
  const uint32_t m = s.rows.rows;
  const std::string v = w.split ? kernels::experts::tp_fp4(m, fp_) : s.rows.several ? kernels::experts::fp4_rows(m, fp_) : kernels::experts::fp4(m, fp_);
  if (s.rows.order == ExpertRows::Order::Planned) switch (part) {
      case ExpertPart::Plan: return {v, "experts_step_fp4_union_plan", w.experts};
      case ExpertPart::Up: return {v, "experts_step_fp4_union_gate_up", 256, w.inter / 32, m * w.chosen};
      case ExpertPart::Down: return {v, "experts_step_fp4_union_down", 64, w.hidden / 64, m * w.chosen};
      case ExpertPart::Finish: return {v, "experts_step_fp4_union_finish", 128, w.hidden / 128, w.split ? 1 : m};   // a card's part: its rows in one
    }
  if (part == ExpertPart::Up) return {v, "experts_step_fp4_gate_up", 256, w.chosen * w.inter / 32, m};
  return {v, "experts_step_fp4_down", 128, w.hidden / 16, m};
}

// A prompt chunk: the first product over the gathered rows, its activation a launch of its own, or, over the NVFP4
// layers' s4 copy, over the chunk's int8 rows in place with the activation in its epilogue.
static std::string glue(const ExpertChunk& c) { return std::string(c.widths.split ? kernels::experts::kTpPromptFp4 : kernels::experts::kPromptFp4); }

void FpExperts::rows(const ExpertChunk& c, Recorder& to) const {
  if (!c.int8) to.run({glue(c), "experts_prompt_fp4_gather", 64, c.sorted()}, args(c.in, c.table.header, c.table.rows, c.gathered));
}
bool FpExperts::products(const ExpertChunk& c, Recorder& to) const {
  const ExpertWidths& w = c.widths;
  const uint32_t items = c.items();
  const auto product = [&](bool up, const void* weights) {
    return ExpertProduct{.binary = w.split ? kernels::experts::tp_prompt_fp4_gemm(fp_, up) : kernels::experts::prompt_fp4_gemm(fp_, up),
                         .lanes = kernels::experts::kPromptFp4Group, .outputs = up ? 2 * w.inter : w.hidden, .columns = 128, .weights = weights};
  };
  const bool first = c.part != mqb::blocks::ExpertChunk::Part::Second;
  if (first && c.int8) {
    ExpertProduct{.binary = std::string(kernels::experts::kTpPromptGateUpS4), .lanes = 16 * kernels::experts::kTpPromptGateUpS4WgN / 32 * kernels::experts::kTpPromptGateUpS4Wgr,
                  .outputs = 2 * w.inter, .columns = kernels::experts::kTpPromptGateUpS4WgN, .weights = c.weights.up8}
        .first_int8(to, c.table, c.in8, c.inner, {}, 2, 4 * items);
  } else if (first) {   // the first product's rows pass through the outputs' room
    product(true, c.weights.up).record(to, c.table.items, c.gathered, c.out, items);
    const uint32_t lanes = w.split ? kernels::experts::kTpSwigluGroup : 96;
    to.run({glue(c), "experts_prompt_fp4_swiglu", lanes, w.inter / (4 * lanes), c.sorted()}, args(c.out, c.table.header, c.inner));
  }
  if (c.part == mqb::blocks::ExpertChunk::Part::First) return true;
  product(false, c.weights.down).record(to, c.table.items, c.inner, c.out, items);
  return false;
}

const mqb::blocks::ExpertFormat& expert_form(common::ExpertFpFormat fp) {
  static const FpExperts nv(common::ExpertFpFormat::Nvfp4), mx(common::ExpertFpFormat::Mxfp8);
  return fp == common::ExpertFpFormat::Nvfp4 ? nv : mx;
}

}  // namespace model::inkling2
