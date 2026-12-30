#include "kernels/kernels.h"
#include "model/qwen38/desc.h"

#include <stdexcept>

#include "common/json_reflect.h"
#include "kernels/shape_suffix.h"

namespace model {

namespace {

static_assert(mqb::blocks::kLinearCount == 8, "LinearId grew: add the row below and re-check the shape table");

// a||b's device width: the source 2 x v-heads (96 on Qwen3.8) is
// zero-padded to the bf16 GEMV's 128-column tile, which is also delta_step's
// AB_STRIDE (b at column v-heads). One width for every model with <= 64 v-heads,
// and for both of a||b's forms (bf16, or a checkpoint's int4 - make_ab_rows).
constexpr uint32_t kAbPaddedN = 128;

// One GEMV row's tuned configuration: the split-K count S and the int4 layout.
struct RowTuning {
  uint32_t S, layout;
};
// The six int4 rows' tuning (the bf16 rows have none: a||b and lm_head are S1 L0).
struct TableTuning {
  RowTuning qkvz, out_proj, gate_up, down, qkv, o_proj;
};

// Qwen3.8's (layout, S), the fastest cells of the B70's GEMV at each shape:
//
//   out/o_proj L0 S4, q||k||v L0 S2,
//   qkv||z L1 S1, gate||up L0 S8, down L0 S4.
constexpr TableTuning kQwen38Tuning = {{1, 1}, {4, 0}, {8, 0}, {4, 0}, {2, 0}, {4, 0}};

// The linear table, indexed by LinearId ordinal, from the descriptor's shapes
// (hidden, heads, intermediate) and a tuning. Qwen3.8's shapes are read from
// the checkpoint headers (docs/03-models.md); every K / N below is the
// descriptor's derived width, so Qwen3.8's rows are the numbers in the comments.
//
// The two bf16 rows (AB, LmHead) have no layout choice - one tiled layout
// (common::repack_bf16_tiled) - so they carry layout 0 as a filler.
// Fuse maps onto the loader's column maps: Concat -> common::cols_concat,
// Interleave16 -> common::cols_interleave16 (gate||up in 16-column blocks).
// Part names are layer-relative engine names; a consumer joins them with
// Qwen35::layer_prefix(). LmHead is a top-level tensor and appears in no
// layer's list; the capture binds it from this row directly.
std::array<mqb::blocks::FusedLinear, mqb::blocks::kLinearCount> make_table(const ModelDesc& d, const TableTuning& t) {
  const uint32_t H = d.hidden;
  if (d.gdn_ab_n() > kAbPaddedN)
    throw std::logic_error(d.name + ": a||b (" + std::to_string(d.gdn_ab_n()) +
                           " columns) exceeds the bf16 GEMV's " + std::to_string(kAbPaddedN));
  return {{
      // GDN: in_proj_qkv (conv dim = q k-heads x 128 | k k-heads x 128 | v v-heads x 128;
      // Qwen3.8 10240) || in_proj_z (v-heads x 128; 6144). Qwen3.8 5120 x 16384.
      {mqb::blocks::LinearId::QkvZ, {H, d.gdn_qkvz_n(), t.qkvz.S, t.qkvz.layout}, mqb::blocks::WeightKind::Int4,
       mqb::blocks::Fuse::Concat, {"linear_attn.in_proj_qkv", "linear_attn.in_proj_z"}, 0},
      // GDN decay/beta, bf16 (kept out of the quantisation by the checkpoint's
      // dynamic rules). Source N is 2 x v-heads (Qwen3.8 48+48 = 96), zero-padded
      // to the kernel's 128.
      {mqb::blocks::LinearId::AB, {H, kAbPaddedN, 1, 0}, mqb::blocks::WeightKind::Bf16, mqb::blocks::Fuse::Concat,
       {"linear_attn.in_proj_a", "linear_attn.in_proj_b"}, d.gdn_ab_n()},
      // K = v-heads x 128 (Qwen3.8 6144 = 48 x 128).
      {mqb::blocks::LinearId::OutProj, {d.gdn_value_dim(), H, t.out_proj.S, t.out_proj.layout},
       mqb::blocks::WeightKind::Int4, mqb::blocks::Fuse::Single, {"linear_attn.out_proj"}, 0},
      // gate || up interleaved so the lane holding gate[n] finds up[n] at +16.
      // Qwen3.8 5120 x 34816.
      {mqb::blocks::LinearId::GateUp, {H, 2 * d.intermediate, t.gate_up.S, t.gate_up.layout},
       mqb::blocks::WeightKind::Int4, mqb::blocks::Fuse::Interleave16, {"mlp.gate_proj", "mlp.up_proj"}, 0},
      // Qwen3.8 17408 x 5120.
      {mqb::blocks::LinearId::Down, {d.intermediate, H, t.down.S, t.down.layout}, mqb::blocks::WeightKind::Int4,
       mqb::blocks::Fuse::Single, {"mlp.down_proj"}, 0},
      // FA: q_proj is 2 x q-heads x 256 (q || gate per head; Qwen3.8 12288 = 24 x
      // 512), k/v kv-heads x 256 each (1024). Qwen3.8 5120 x 14336.
      {mqb::blocks::LinearId::Qkv, {H, d.fa_qkv_n(), t.qkv.S, t.qkv.layout}, mqb::blocks::WeightKind::Int4, mqb::blocks::Fuse::Concat,
       {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"}, 0},
      // K = q-heads x 256 (Qwen3.8 6144 = 24 x 256).
      {mqb::blocks::LinearId::OProj, {d.fa_value_dim(), H, t.o_proj.S, t.o_proj.layout}, mqb::blocks::WeightKind::Int4,
       mqb::blocks::Fuse::Single, {"self_attn.o_proj"}, 0},
      // Top level. The bf16 row: 2.543 GB read in full every token on Qwen3.8.
      // This is the row `linear(LinearId::LmHead)` returns and the one the
      // shipped bf16 checkpoint needs; `lm_int4` below is its counterpart for a
      // checkpoint that packed this tensor.
      {mqb::blocks::LinearId::LmHead, {H, Qwen35::kVocab, 1, 0}, mqb::blocks::WeightKind::Bf16, mqb::blocks::Fuse::Single,
       {"lm_head"}, 0},
  }};
}

// **`lm_head` is the ONE linear whose kind is a property of the checkpoint,
// not of the model.** Most exports leave it bf16 (2.543 GB read per token on
// Qwen3.8-27B); one may pack it int4 g64 sym (0.675 GB). The loader picks by
// which tensors the checkpoint ships , never by
// a config label (docs/02-formats.md, docs/13-loader.md).
//
// The int4 row is `{K hidden, N 248320, S 1, layout 1}`: layout 1 because it is
// the only int4 repack the loader implements and the fastest at large
// N; S = 1 because N/64 = 3880 work-groups
// already saturate the device, and because S = 1 lets the capture bind the
// output straight at `logits` (linear/step_int4.cl writes `out[(s*M + m)*N + n]`).
// Deliberately NOT a ninth table entry: `LinearId::LmHead` must stay one ordinal.
//
// the int8 `lm_head` - quantised from the bf16 tensor at load, 1.272 GB
// on Qwen3.8. S = 1 for the same reason (linear_step_int8 writes [M][N] straight at
// `logits`); `layout` is a filler, the int8 tiling is fixed (mqb/loader/forms/int8_rows.h).
void make_lm_head_rows(ModelDesc& d) {
  d.lm_int4 = {mqb::blocks::LinearId::LmHead, {d.hidden, Qwen35::kVocab, 1, 1}, mqb::blocks::WeightKind::Int4,
               mqb::blocks::Fuse::Single,     {"lm_head"},                    0};
  d.lm_int8 = {mqb::blocks::LinearId::LmHead, {d.hidden, Qwen35::kVocab, 1, 0}, mqb::blocks::WeightKind::Int8,
               mqb::blocks::Fuse::Single,     {"lm_head"},                    0};
}

// a||b's int4 row, for a checkpoint that quantised in_proj_a / in_proj_b
// (Qwen3.8's exports keep them bf16). The bf16 row's
// contract kept whole: K hidden, the 2 x v-heads real columns zero-padded to kAbPaddedN, so
// ab_out, delta_step's AB_STRIDE and the prefill's linear_prompt_rows_bf16 (which reads a bf16 copy made at
// the load) see what they always saw. linear/step_int4.cl at S = 1 - its output
// IS ab_out, [M][128] fp32, no partials for a fold to sum - and layout 1, qkv||z's (the
// other int4 GEMV of the GDN mixer). 128 columns are 8 sub-groups at S 1,
// and an S > 1 form would need delta_step to sum the slices.
void make_ab_rows(ModelDesc& d) {
  d.ab_int4 = {mqb::blocks::LinearId::AB, {d.hidden, kAbPaddedN, 1, 1}, mqb::blocks::WeightKind::Int4, mqb::blocks::Fuse::Concat,
               {"linear_attn.in_proj_a", "linear_attn.in_proj_b"}, d.gdn_ab_n()};
}

[[noreturn]] void bad(const ModelDesc& d, const std::string& what) {
  throw std::runtime_error("config.json: " + what + " - " + d.name + " (model/qwen38/desc.h) is not written for it");
}

// config.json's keys held to the descriptor by common::json::expect, in the order the checks run: a member without an
// initializer is required, the rest may be absent (their initializer is the class default the engine is written for).
struct WrapperKeys {   // the ConditionalGeneration wrapper around the text model
  std::string model_type;
  bool tie_word_embeddings = false;
};
struct TextType {
  std::string model_type;
};
struct TextKeys {
  uint32_t num_hidden_layers, full_attention_interval = 4, hidden_size, intermediate_size, vocab_size,
      num_attention_heads, num_key_value_heads, head_dim, linear_num_key_heads, linear_num_value_heads,
      linear_key_head_dim, linear_value_head_dim, linear_conv_kernel_dim;
  bool attn_output_gate, tie_word_embeddings = false, attention_bias = false;
  std::string hidden_act = "silu";
};

// layer_types, when listed: `layers` entries, full attention exactly where ModelDesc::is_fa.
void check_layer_types(const ModelDesc& d, const common::json::Value& t) {
  const common::json::Value* lt = t.find("layer_types");
  if (!lt) return;
  if (!lt->is_array() || lt->arr().size() != d.layers)
    bad(d, "'layer_types' is not a list of num_hidden_layers (" + std::to_string(d.layers) + ") entries");
  for (uint32_t l = 0; l < d.layers; ++l) {
    const common::json::Value& v = lt->arr()[l];
    const char* want = ModelDesc::is_fa(l) ? "full_attention" : "linear_attention";
    if (!v.is_string() || v.str() != want)
      bad(d, "'layer_types'[" + std::to_string(l) + "] is " + (v.is_string() ? "'" + v.str() + "'" : "not a string") +
                 ", the descriptor has '" + want + "' (full attention at 3, 7, ..., 63)");
  }
}

void finish(ModelDesc& d, const TableTuning& t) {
  d.table = make_table(d, t);
  make_lm_head_rows(d);
  make_ab_rows(d);
}

// Qwen3.8's widths.
void set_qwen38_shapes(ModelDesc& d) {
  d.hidden = 5120;
  d.fa_q_heads = 24;
  d.fa_kv_heads = 4;
  d.gdn_k_heads = 16;
  d.gdn_v_heads = 48;
  d.tied_embeddings = false;
  d.mtp_intermediate = 17408;
}

ModelDesc make_qwen38() {
  ModelDesc d;
  d.name = "qwen3.8";
  d.architecture = "Qwen3_5ForConditionalGeneration";
  d.layers = 64;
  d.fa_layers = 16;   // l % 4 == 3
  d.gdn_layers = 48;
  set_qwen38_shapes(d);
  d.intermediate = 17408;
  d.vocab_used = Qwen35::kVocabUsed;
  d.gdn_intra_i8 = true;
  finish(d, kQwen38Tuning);
  return d;
}

// Qwen3.8's per-card descriptor under TP (desc.h, tp_card_desc). The column-parallel rows keep the
// one-card S and layout - each card's column is the one-card column, K for K - and the row-parallel rows halve K.
ModelDesc make_tp_card(const ModelDesc& one) {
  if (one.architecture != "Qwen3_5ForConditionalGeneration")
    throw std::runtime_error(one.name + ": tensor parallel is built for Qwen3.8 only");
  ModelDesc d;
  d.name = one.name + "-tp2";
  d.architecture = one.architecture;
  d.layers = one.layers;
  d.fa_layers = one.fa_layers;
  d.gdn_layers = one.gdn_layers;
  set_qwen38_shapes(d);
  d.fa_q_heads /= kTpSize;
  d.fa_kv_heads /= kTpSize;
  d.gdn_k_heads /= kTpSize;
  d.gdn_v_heads /= kTpSize;
  d.mtp_intermediate = 0;   // no MTP head under TP
  d.intermediate = one.intermediate / kTpSize;
  d.vocab_used = one.vocab_used;   // the global count; each card's argmax masks its own half
  d.gdn_intra_i8 = one.gdn_intra_i8;
  finish(d, kQwen38Tuning);
  const uint32_t vocab_card = Qwen35::kVocab / kTpSize;   // 124160: whole 64-column tiles
  d.table[size_t(mqb::blocks::LinearId::LmHead)].shape.N = vocab_card;
  d.lm_int4.shape.N = vocab_card;
  d.lm_int8.shape.N = vocab_card;
  return d;
}

}  // namespace

const ModelDesc& tp_card_desc(const ModelDesc& one) {
  if (&one != &qwen38()) make_tp_card(one);   // throws, naming the model
  static const ModelDesc d = make_tp_card(qwen38());
  return d;
}

const mqb::blocks::FusedLinear& ModelDesc::linear(mqb::blocks::LinearId id) const {
  const size_t i = static_cast<size_t>(id);
  if (i >= mqb::blocks::kLinearCount)   // kCount, or an out-of-range cast from a dispatch
    throw std::out_of_range("ModelDesc::linear: LinearId ordinal " + std::to_string(i) +
                            " is out of range (table has " + std::to_string(mqb::blocks::kLinearCount) + ")");
  return table[i];
}

const mqb::blocks::FusedLinear& ModelDesc::lm_head(mqb::blocks::WeightKind kind) const {
  if (kind == mqb::blocks::WeightKind::Int8) return lm_int8;
  return kind == mqb::blocks::WeightKind::Int4 ? lm_int4 : linear(mqb::blocks::LinearId::LmHead);
}

const mqb::blocks::FusedLinear& ModelDesc::ab(mqb::blocks::WeightKind kind) const {
  if (kind == mqb::blocks::WeightKind::Int8)
    throw std::invalid_argument(name + ": a||b has no int8 form (bf16, or a checkpoint's int4)");
  return kind == mqb::blocks::WeightKind::Int4 ? ab_int4 : linear(mqb::blocks::LinearId::AB);
}

// Built per call rather than cached: layer_descs() returns by value, and the
// only per-layer state is index/kind.
std::vector<mqb::blocks::LayerDesc> ModelDesc::layer_descs() const {
  std::vector<mqb::blocks::LayerDesc> out;
  out.reserve(layers);
  for (uint32_t i = 0; i < layers; ++i) {
    const mqb::blocks::LayerKind kind = is_fa(i) ? mqb::blocks::LayerKind::FA : mqb::blocks::LayerKind::GDN;
    std::vector<mqb::blocks::FusedLinear> lin;
    for (mqb::blocks::LinearId id : Qwen35::linear_order(kind)) lin.push_back(linear(id));
    out.push_back({i, kind, std::move(lin)});
  }
  return out;
}

std::string ModelDesc::intermediate_suffix() const {
  return intermediate == 17408 ? std::string() : "_I" + std::to_string(intermediate);
}
std::string ModelDesc::hidden_suffix() const { return kernels::hidden_suffix(hidden); }
std::string ModelDesc::gdn_suffix() const { return kernels::gdn_suffix(gdn_k_heads, gdn_v_heads); }
std::string ModelDesc::fa_suffix() const { return kernels::fa_suffix(fa_q_heads, fa_kv_heads); }

const ModelDesc& qwen38() {
  static const ModelDesc d = make_qwen38();
  return d;
}

uint32_t ModelDesc::ffn_fold_s() const { return shape(mqb::blocks::LinearId::Down).S; }

void check_qwen38_config(const ModelDesc& d, const common::json::Value& c) {
  if (!c.is_object()) bad(d, "not a JSON object");
  const auto fail = [&](const std::string& what) { bad(d, what); };
  const common::json::Value* text = c.find("text_config");
  if (text && !text->is_object()) bad(d, "'text_config' is not an object");
  const common::json::Value& t = text ? *text : c;
  if (&t != &c)   // the checkpoints: a ConditionalGeneration wrapper around the text model
    common::json::expect(c, WrapperKeys{.model_type = "qwen3_5", .tie_word_embeddings = d.tied_embeddings}, fail);
  if (&t == &c || t.find("model_type")) common::json::expect(t, TextType{"qwen3_5_text"}, fail);
  common::json::expect(
      t,
      TextKeys{.num_hidden_layers = d.layers, .hidden_size = d.hidden, .intermediate_size = d.intermediate,
               .vocab_size = Qwen35::kVocab, .num_attention_heads = d.fa_q_heads,
               .num_key_value_heads = d.fa_kv_heads, .head_dim = Qwen35::kFaHeadDim,
               .linear_num_key_heads = d.gdn_k_heads, .linear_num_value_heads = d.gdn_v_heads,
               .linear_key_head_dim = Qwen35::kGdnHeadDim, .linear_value_head_dim = Qwen35::kGdnHeadDim,
               .linear_conv_kernel_dim = uint32_t(mqb::blocks::DeltaBlock::kTaps), .attn_output_gate = true,
               .tie_word_embeddings = d.tied_embeddings},
      fail);
  check_layer_types(d, t);
  // rope_parameters (transformers 5) or the top-level keys: the default RoPE at Qwen35::kRopeTheta over the first
  // Qwen35::kRotaryDim of head_dim.
  double theta = 0, partial = 0;
  if (const common::json::Value* rp = t.find("rope_parameters"); rp && rp->is_object()) {
    if (const common::json::Value* ty = rp->find("rope_type"); ty && (!ty->is_string() || ty->str() != "default"))
      bad(d, "'rope_parameters.rope_type' is " +
                 (ty->is_string() ? "'" + ty->str() + "'" : std::string("not a string")) +
                 ", only 'default' is implemented");
    if (const common::json::Value* v = rp->find("rope_theta"); v && v->is_number()) theta = v->num();
    if (const common::json::Value* v = rp->find("partial_rotary_factor"); v && v->is_number()) partial = v->num();
  }
  if (theta == 0)
    if (const common::json::Value* v = t.find("rope_theta"); v && v->is_number()) theta = v->num();
  if (partial == 0)
    if (const common::json::Value* v = t.find("partial_rotary_factor"); v && v->is_number()) partial = v->num();
  if (theta != Qwen35::kRopeTheta) bad(d, "'rope_theta' is " + std::to_string(theta) + ", not 1e7");
  if (partial != double(Qwen35::kRotaryDim) / Qwen35::kFaHeadDim)
    bad(d, "'partial_rotary_factor' is " + std::to_string(partial) + ", not 0.25 (RoPE on the first " +
               std::to_string(Qwen35::kRotaryDim) + " of head_dim's " + std::to_string(Qwen35::kFaHeadDim) + ")");
}

}  // namespace model
