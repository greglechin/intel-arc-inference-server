#include "kernels/cards/kernels.h"
#include "kernels/experts/kernels.h"
#include "kernels/kernels.h"
#include "kernels/lists.h"
#include "kernels/shapes.h"
#include "model/qwen4/expert_forms.h"

#include <array>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>

#include "model/flash_next/cpu_expert.h"
#include "model/qwen4/layout.h"

namespace model::qwen4 {
namespace {
using mqb::blocks::ArgList;
using mqb::blocks::args;
using mqb::blocks::Binding;
using mqb::blocks::ExpertChunk;
using mqb::blocks::ExpertPart;
using mqb::blocks::ExpertProduct;
using mqb::blocks::ExpertRows;
using mqb::blocks::ExpertStep;
using mqb::blocks::ExpertWeights;
using mqb::blocks::ExpertWidths;
using mqb::blocks::Int8Rows;
using mqb::blocks::Recorder;
using Order = ExpertRows::Order;
using Part = ExpertChunk::Part;

// Tiles of 16 columns and 64 inputs, `words` u32 each (model/qwen4/layout.h).
mqb::blocks::ExpertFormat::Bytes tiles(const ExpertWidths& w, uint32_t words) {
  const auto block = [&](uint32_t K, uint32_t N) { return size_t(N / 16) * (K / 64) * words * 4; };
  return {block(w.hidden, 2 * w.inter), block(w.inter, w.hidden)};
}
kernels::experts::ExpertDims dims(const ExpertWidths& w) { return {w.experts, w.hidden, w.inter}; }
// A chunk's first product reads its rows in place through the sort's row table, with no gather: at these widths, from
// kQ4AixMinRows rows. Flash-Next's half (640 columns) keeps the gather, faster there.
bool in_place(const ExpertChunk& c) {
  return !c.int8 && c.rows >= kernels::experts::pf_moe::kQ4AixMinRows && dims(c.widths) !=
      kernels::experts::kExpertsFlashHalf &&
         kernels::experts::pf_moe_i8_built(dims(c.widths));
}
}  // namespace

bool first_gathers(const ExpertChunk& c) { return !c.int8 && !in_place(c); }

// --- int4 ------------------------------------------------------------------------------------------------------------
Int4Experts::Bytes Int4Experts::bytes(const ExpertWidths& w) const {
  return tiles(w, kQ4TileU32);
}

const mqb::experts::cpu::Expert* Int4Experts::on_cpu(const ExpertWidths& w) const {
  return flash_next::cpu_expert(w.hidden, w.inter);
}

// Several requests' rows on one card, and on two from 32 rows on, sum each row's experts in the order the plain step
// does, in kRowsMoeChunks pieces; so do the planned lists of Flash-Next.
Binding Int4Experts::bind(ExpertPart part, const ExpertStep& s) const {
  const ExpertRows& r = s.rows;
  const ExpertWidths& w = s.widths;
  const uint32_t M = r.rows;
  const bool planned = r.order == Order::Planned, once = r.order == Order::Once;
  const bool scalar = planned && r.several && (!w.split || kernels::tp_deep_rows(M));
  std::string v;
  if (scalar) v = w.split ? kernels::experts::tp_rows_moe_variant(M, r.table, sh_) : kernels::experts::rows_moe_variant(M, r.table, sh_);
  else if (planned) v = w.split ? kernels::experts::tp_wide_moe_variant(M, r.table, r.cpu, sh_) : kernels::experts::wide_moe_variant(M, r.table, r.cpu, sh_);
  else if (part == ExpertPart::Finish) v = kernels::experts::tp_moe_mail_variant(r.table, M, false, false, sh_);
  else if (w.split) v = kernels::experts::tp_moe_mail_variant(r.table, M, once, r.cpu, sh_);
  else v = kernels::experts::moe_table_variant(M, s.weights.shared_format != nullptr, r.table, once, r.cpu, sh_);
  const uint32_t chunks = !planned ? 1 : scalar || kernels::experts::wide_moe_scalar(sh_) ? kernels::experts::kRowsMoeChunks : 1;
  switch (part) {
    case ExpertPart::Plan:
      return {.binary = v, .entry = "experts_step_table_plan", .lanes = kernels::experts::wide_moe_plan_wg(M, w.chosen), .host = r.table};
    case ExpertPart::Up:
      return {.binary = v, .entry = "experts_step_table_gate_up", .lanes = w.split ?
          kernels::experts::tp_moe_gate_up_wg() : kernels::experts::moe_table_gate_up_wg(sh_),
              .x = w.split ?
                  kernels::experts::tp_moe_gate_up_groups(sh_) : kernels::experts::moe_table_gate_up_groups(sh_), .y =
                      M * chunks, .host = r.table};
    case ExpertPart::Down:
      if (planned)
        return {.binary = v, .entry = "experts_step_table_down", .lanes = kernels::experts::moe_down_union_wg(sh_), .x = w.hidden / 16,
                .y = (M * w.chosen + w.slots()) / w.slots() * chunks, .host = r.table};
      return {.binary = v, .entry = "experts_step_table_down",
              .lanes = once ? kernels::experts::moe_down_union_wg(sh_) : w.split ?
                  kernels::experts::tp_moe_down_wg(sh_) : kernels::experts::moe_table_down_wg(sh_),
              .x = w.hidden / 16, .y = M, .host = r.table};
    case ExpertPart::Finish: break;
  }
  const uint32_t lanes = planned ? kernels::experts::kWideMoeFinishWg : kernels::cards::kTpFinishWg;
  return {.binary = v, .entry = w.split ? "experts_step_table_finish_mail" : "experts_step_table_finish", .lanes = lanes, .x = w.hidden / lanes, .y = M};
}

// A prompt chunk. bf16 rows: gathered in the sort's order, or read in place; the products over the work items with the
// matrices read where they lie. int8 rows: quantised a token and 64 columns, read in place, the rows between the products
// int8 from the first one's epilogue. In two parts the first product is the first part, the second product the second.
ExpertProduct Int4Experts::product(const ExpertChunk& c, std::string binary, uint32_t outputs, uint32_t columns,
                                   const void* weights, const void* shared) const {
  return {.binary = form(std::move(binary)), .outputs = outputs, .columns = columns, .weights = weights, .shared = shared,
          .host = c.weights.table != nullptr};
}
void Int4Experts::quantise(const ExpertChunk& c, const std::string& binary, const void* x, const Int8Rows& q, Recorder& to) const {
  to.run({.binary = binary, .entry = "experts_prompt_int8_quant", .x = (c.rows + kernels::experts::kPfMoeI8QuantRows - 1) / kernels::experts::kPfMoeI8QuantRows},
         args(x, q.rows, q.scales).num(c.rows));
}
void Int4Experts::gather(const ExpertChunk& c, const std::string& binary, const void* x, Recorder& to) const {
  to.run({.binary = binary, .entry = "experts_prompt_table_gather_routed", .x = c.sorted()}, args(x, c.table.header, c.table.rows, c.gathered));
}
void Int4Experts::rows(const ExpertChunk& c, Recorder& to) const {
  if (c.int8) {
    if (!c.in8_made) quantise(c, form(kernels::experts::pf_moe_i8_gu_variant(dims(c.widths), c.weights.table)), c.in, c.in8, to);
  } else if (!in_place(c)) {   // the shared expert reads its rows from `in` itself: the routed ones alone
    gather(c, kernels::experts::pf_moe_shape_variant(sh_), c.in, to);
  }
}
bool Int4Experts::products(const ExpertChunk& c, Recorder& to) const {
  const ExpertWidths& w = c.widths;
  const ExpertWeights& W = c.weights;
  const mqb::blocks::ExpertTable& t = c.table;
  const uint32_t items = c.items(), inner = 2 * w.inter;
  const bool table = W.table != nullptr, first = c.part != Part::Second;
  const auto second = [&](const void* weights, const void* shared) {
    return product(c, w.split ? kernels::experts::tp_pf_moe_dn_variant(table,
        sh_) : kernels::experts::pf_moe_q4gemm_variant(w.inter, w.hidden, false, table),
                   w.hidden, kernels::experts::pf_moe::kQ4WgN, weights, shared);
  };
  if (c.int8) {
    // The shared expert's rows stay bf16 where its second product is a launch of its own.
    const kernels::experts::ExpertDims e = dims(w);
    const bool bf16 = kernels::experts::pf_moe_i8_shared_bf16(e), apart = c.shared_apart || bf16;
    if (first)
      product(c, kernels::fp32_form(kernels::experts::pf_moe_i8_gu_variant(e, table), c.inner_f32), inner, kernels::experts::pf_moe_i8_gu_cols(w.experts, inner),
              W.first(), W.shared_up)
          .first_int8(to, t, c.in8, c.inner, c.inner8, apart ? 1 : 0, items, {c.activation});
    to.stage(Recorder::Stage::Products);
    if (c.part == Part::First) return true;
    product(c, kernels::experts::pf_moe_i8_dn_variant(e, table), w.hidden, kernels::experts::kPfMoeI8DnCols, W.second(w), apart ? nullptr : W.shared_down)
        .second_int8(to, t.items, c.inner8, c.out, c.listed / kernels::experts::kPfMoeI8Wgm);
    if (bf16 && !c.shared_apart) {   // over its items only: no weights
      to.stage(Recorder::Stage::Products);
      second(nullptr, W.shared_down).record(to, t.items, c.inner, c.out, items);
    }
    return false;
  }
  if (first && in_place(c))
    product(c, w.split ? kernels::experts::tp_pf_moe_gu_aix_variant(table, sh_) : kernels::experts::pf_moe_gu_aix_variant(table, sh_), inner,
            w.split ? kernels::experts::tp_pf_moe_gu_aix_cols(sh_) : kernels::experts::pf_moe_gu_aix_cols(sh_), W.first(), W.shared_up)
        .record(to, t.items, c.in, c.inner, items, {t.rows, c.activation});
  else if (first)
    product(c, w.split ? kernels::experts::tp_pf_moe_gu_variant(table, sh_) : kernels::experts::pf_moe_gu_variant(table, sh_), inner,
            w.split ? kernels::experts::kTpPfGuWgN : kernels::experts::pf_moe::kQ4WgN, W.first(), W.shared_up)
        .record(to, t.items, c.gathered, c.inner, items, {c.in, t.header, c.activation});
  to.stage(Recorder::Stage::Products);
  if (c.part == Part::First) {
    if (c.inner_kept) to.copy(c.inner_kept, c.inner, size_t(c.sorted()) * w.inter * 2);
    return true;
  }
  second(W.second(w), c.shared_apart ? nullptr : W.shared_down).record(to, t.items, c.inner, c.out, items);
  return false;
}

// --- int3 ------------------------------------------------------------------------------------------------------------
Int3Experts::Bytes Int3Experts::bytes(const ExpertWidths& w) const {
  return tiles(w, kQ4Tile3U32);
}
Binding Int3Experts::bind(ExpertPart part, const ExpertStep& s) const {
  Binding b = Int4Experts::bind(part, s);
  if (part != ExpertPart::Finish || s.rows.order == Order::Planned) b.binary += "_X3";
  return b;
}
void Int3Experts::more_up(const ExpertStep& s, ArgList& a) const { a.ptr(s.room.turned); }
void Int3Experts::before_up(const ExpertStep& s, Recorder& to) const {
  to.run({kernels::experts::rot_x_variant(sh_), "experts_rotate_int3_x", 16, s.widths.hidden / kernels::experts::kRotBlock, s.rows.rows}, args(s.in, s.room.turned));
}
// The routed experts' rows in place; the block that lies across the cut is finished through the cards' boxes.
void Int3Experts::before_down(const ExpertStep& s, Recorder& to) const {
  const mqb::blocks::ExpertMail& m = *s.inner;
  ArgList a = args(s.room.inner, m.out, m.in, m.state);
  to.run({kernels::experts::rot_h_variant(s.rows.rows, true, sh_), "experts_rotate_int3_h", 16, kernels::experts::kRotTpGroups, s.widths.chosen, s.rows.rows},
         a.num(m.spins).num(m.rank).num(0));
}

// A prompt chunk's routed rows are turned in front of both products; the shared expert reads its rows as they are. The
// first turn is the form's own, or folded into the gather or the quantiser of fp32 rows where one is built. The second
// waits for the other card's words: whole, they go straight into its box. In two parts the first writes this card's words
// to `words_sent` and nothing else, a sub-group a row, for the copy engine; the second finds the other's in the box.
void Int3Experts::rows(const ExpertChunk& c, Recorder& to) const {
  const bool table = c.weights.table != nullptr;
  const auto turn = [&] {
    to.run({.binary = kernels::experts::rot_x_variant(sh_), .entry = "experts_rotate_int3_x", .x = c.widths.hidden / kernels::experts::kRotBlock, .y = c.rows}, args(c.in, c.turned));
  };
  if (c.int8) {
    const kernels::experts::ExpertDims e = dims(c.widths);
    if (!c.in8_made) quantise(c, kernels::experts::pf_moe_i8_gu_variant(e, table), c.in, c.in8, to);
    if (c.turned8_made) return;
    turn();
    quantise(c, kernels::experts::pf_moe_i8_gu_variant(e, table, true), c.turned, c.turned8, to);
    return;
  }
  const std::string folded = kernels::experts::pf_moe_shape_variant(sh_) + "_ROT";
  if (std::filesystem::exists(kernels::path(folded))) return gather(c, folded, c.in, to);
  turn();
  gather(c, kernels::experts::pf_moe_shape_variant(sh_), c.turned, to);
}
bool Int3Experts::products(const ExpertChunk& c, Recorder& to) const {
  const ExpertWidths& w = c.widths;
  const ExpertWeights& W = c.weights;
  const mqb::blocks::ExpertTable& t = c.table;
  const uint32_t items = c.items(), inner = 2 * w.inter, sorted = c.sorted();
  const bool table = W.table != nullptr, first = c.part != Part::Second;
  const kernels::experts::ExpertDims e = dims(w);
  const std::string i8 = kernels::experts::pf_moe_i8_gu_variant(e, table, true);
  if (first && c.int8)   // every row's output bf16 or fp32: the turn's operand
    product(c, kernels::fp32_form(i8, c.inner_f32), inner, kernels::experts::pf_moe_i8_gu_cols(w.experts, inner), W.first(), W.shared_up)
        .first_int8(to, t, c.in8, c.inner, c.inner8, 2, items, {c.activation, c.turned8.rows, c.turned8.scales});
  else if (first)
    product(c, kernels::experts::tp_pf_moe_gu_variant(table, sh_, true), inner, kernels::experts::kTpPfGuWgN, W.first(), W.shared_up)
        .record(to, t.items, c.gathered, c.inner, items, {c.in, t.header, c.activation});
  to.stage(Recorder::Stage::Products);

  if (c.part == Part::First && c.inner_kept) to.copy(c.inner_kept, c.inner, size_t(sorted) * w.inter * 2);
  const bool whole = c.part == Part::Whole, f32 = c.int8 && c.inner_f32;
  ArgList a = args(c.inner, t.header);
  if (f32) a.ptr(c.inner8.rows).ptr(c.inner8.scales);
  a.ptr(whole ? c.words->out : first ? c.words_sent : nullptr).ptr(c.words->in).ptr(c.words->state);
  a.num(first && !whole ? 0 : c.words->spins).num(c.words->rank).num(0);
  to.run({.binary = (f32 ? kernels::experts::tp_pf_rot_h_quant_variant(sh_) : kernels::experts::tp_pf_rot_h_variant(sh_)) + (whole ? "" : "_PARTS"),
          .entry = f32 ? "experts_rotate_int3_h_quant" : "experts_rotate_int3_h", .x = first && !whole ? 1 : kernels::experts::kRotTpGroups, .y = sorted}, a);
  if (c.part == Part::First) return true;
  if (c.int8) {
    if (!f32)
      to.run({.binary = i8, .entry = "experts_prompt_int8_hquant", .x = (sorted + 3) / 4}, args(c.inner, c.inner8.rows, c.inner8.scales).num(sorted));
    product(c, kernels::experts::pf_moe_i8_dn_variant(e, table, true), w.hidden, kernels::experts::kPfMoeI8DnCols, W.second(w), W.shared_down)
        .second_int8(to, t.items, c.inner8, c.out, c.listed / kernels::experts::kPfMoeI8Wgm);
    return false;
  }
  to.stage(Recorder::Stage::Products);
  product(c, kernels::experts::tp_pf_moe_dn_variant(table, sh_, true), w.hidden, kernels::experts::pf_moe::kQ4WgN,
      W.second(w), W.shared_down)
      .record(to, t.items, c.inner, c.out, items);
  return false;
}

// --- int8 ------------------------------------------------------------------------------------------------------------
Int8Experts::Bytes Int8Experts::bytes(const ExpertWidths& w) const {
  return tiles(w, kQ4Tile8U32);
}
Binding Int8Experts::bind(ExpertPart part, const ExpertStep& s) const {
  Binding b = Int4Experts::bind(part, s);
  b.binary = form(b.binary);
  return b;
}

Bf16Expert::Bytes Bf16Expert::bytes(const ExpertWidths& w) const {
  return {q4_bf16_bytes(w.hidden, 2 * w.inter), q4_bf16_bytes(w.inter, w.hidden)};
}

// ---------------------------------------------------------------------------------------------------------------------
const mqb::blocks::ExpertFormat& expert_format(const Qwen4ExpDesc& d, uint32_t layer) {
  struct Forms {
    const kernels::ShapeSet* sh;
    Int4Experts int4;
    Int3Experts int3;
    Int8Experts int8;
    explicit Forms(const kernels::ShapeSet& s) : sh(&s), int4(s), int3(s), int8(s) {}
  };
  static const std::array kAll{Forms(kernels::kFlashNext), Forms(kernels::kFlashNextMr), Forms(kernels::kQwen4Moe), Forms(kernels::kQwen4MoeMr)};
  for (const Forms& f : kAll)
    if (f.sh->experts == d.experts && f.sh->hidden == d.hidden && f.sh->mrope == d.mrope) {
      if (d.forms.int8()) return f.int8;
      if (d.forms.int3(layer)) return f.int3;
      return f.int4;
    }
  throw std::logic_error(d.name + " has no experts");
}
const mqb::blocks::ExpertFormat& bf16_expert() {
  static const Bf16Expert form;
  return form;
}

ExpertWidths expert_widths(const Qwen4ExpDesc& card, bool split) {
  return {.experts = card.experts, .chosen = card.top_k, .hidden = card.hidden, .inter = card.moe_inter, .shared = true,
          .split = split};
}

static mqb::blocks::ExpertFormat::Bytes shared_bytes(const Qwen4ExpDesc& d) {
  ExpertWidths w = expert_widths(d, false);
  w.inter = d.shared_inter;
  return (d.forms.shared == Q4Form::Bf16 ? bf16_expert() : expert_format(d, kQ4MtpLayer)).bytes(w);
}
size_t q4_gate_up_block_bytes(const Qwen4ExpDesc& d, uint32_t layer) {
  return d.dense() ? 0 : expert_format(d, layer).bytes(expert_widths(d, false)).up;
}
size_t q4_down_block_bytes(const Qwen4ExpDesc& d, uint32_t layer) {
  return d.dense() ? 0 : expert_format(d, layer).bytes(expert_widths(d, false)).down;
}
size_t q4_shared_gate_up_bytes(const Qwen4ExpDesc& d) { return shared_bytes(d).up; }
size_t q4_shared_down_bytes(const Qwen4ExpDesc& d) { return shared_bytes(d).down; }

}  // namespace model::qwen4
