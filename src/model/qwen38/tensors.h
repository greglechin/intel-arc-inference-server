#pragma once
// Qwen3.8-27B's weights as a table (mqb/loader/line.h). Our exports ship the linears as GPTQ int4 with a scale for 64
// inputs, and a||b, the output head, the embedding, the drafting head and the small weights in bf16.
//
// The RMS norms are kept as fp32 1 + w, the factor the reference multiplies by in fp32; the delta-net's own output norm
// multiplies by its plain bf16 w. The decay enters each step as exp(-exp(A_log) x softplus(...)), so its -exp(A_log) is
// made here.
#include <array>
#include <memory>
#include <string>

#include "model/qwen38/weights.h"
#include "mqb/blocks/delta_block.h"
#include "mqb/loader/filled.h"
#include "mqb/loader/makings/rope.h"
#include "mqb/loader/table.h"

namespace model::q38 {

// What a table's sizes follow from; the lines cut the whole model for their card.
struct Held {
  const ModelDesc* d = nullptr;   // the whole model
  uint32_t max_len = 0;
  bool coarse = false;
  bool ab_int4 = false;
};

namespace tensors {
using mqb::loader::Cut, mqb::loader::Encoding, mqb::loader::Form, mqb::loader::Fuse, mqb::loader::Making, mqb::loader::Share,
    mqb::loader::Split, mqb::loader::Way;
using LayerLine = mqb::loader::Line<Layer, Held>;
using HeadLine = mqb::loader::Line<StepHead, Held>;
using ModelLine = mqb::loader::Line<Weights, Held>;
using Sizes = mqb::loader::Dims;

inline constexpr Way kInt4[] = {{.in = Encoding::Gptq, .out = Form::Columns}};
inline constexpr Way kInt4Tiles[] = {{.in = Encoding::Gptq, .out = Form::Tiles}};
inline constexpr Way kAb[] = {{.in = Encoding::Plain, .out = Form::Bf16Tiles}, {.in = Encoding::Gptq, .out = Form::Tiles}};
inline constexpr Way kBf16OfInt4[] = {{.in = Encoding::Gptq, .out = Form::Bf16Tiles, .making = Making::Bf16OfInt4}};
inline constexpr Way kBf16[] = {{.in = Encoding::Plain, .out = Form::Bf16Tiles}};
inline constexpr Way kInt8[] = {{.in = Encoding::Plain, .out = Form::Int8Rows, .making = Making::Int8Row}};
inline constexpr Way kRaw[] = {{.in = Encoding::Plain, .out = Form::Raw}};
inline constexpr Way kWiden[] = {{.in = Encoding::Plain, .out = Form::F32, .making = Making::Widen}};
inline constexpr Way kGain[] = {{.in = Encoding::Plain, .out = Form::F32, .making = Making::OnePlusW}};
inline constexpr Way kNegExp[] = {{.in = Encoding::Plain, .out = Form::F32, .making = Making::NegExp}};

inline constexpr uint32_t kAbColumns = 128;   // a||b's with the zero ones: a tile of the bf16 kernel
inline constexpr uint32_t conv(const ModelDesc& d) { return d.gdn_conv_dim(); }

inline constexpr auto kNorm = [](const Held& s) { return Sizes{.K = s.d->hidden, .N = {1}}; };
inline constexpr auto kAbSizes = [](const Held& s) {
  return Sizes{.K = s.d->hidden, .N = {s.d->gdn_v_heads, s.d->gdn_v_heads}, .pad_to = kAbColumns};
};
inline constexpr auto kVHeads = [](const Held& s) { return Sizes{.K = 1, .N = {s.d->gdn_v_heads}}; };
inline constexpr auto kQkv = [](const Held& s) {
  return Sizes{.K = s.d->hidden, .N = {s.d->fa_q_proj_n(), s.d->fa_kv_n(), s.d->fa_kv_n()}};
};

// One tensor holds q's, k's and v's channels one behind the other, the convolution's as in_proj_qkv, which has z's
// beside it.
inline Cut qkv_runs(const Held& s, Share at, uint32_t) {
  return run_of_each(at, {s.d->gdn_k_heads * Qwen35::kGdnHeadDim, s.d->gdn_k_heads * Qwen35::kGdnHeadDim, s.d->gdn_v_heads * Qwen35::kGdnHeadDim});
}
inline Cut qkvz_runs(const Held& s, Share at, uint32_t) {
  return run_of_each(at, {s.d->gdn_k_heads * Qwen35::kGdnHeadDim, s.d->gdn_k_heads * Qwen35::kGdnHeadDim, s.d->gdn_v_heads * Qwen35::kGdnHeadDim}, s.d->gdn_value_dim());
}

// A delta-net layer's own lines, an attention layer's, and those of both.
inline constexpr std::array kGdn = std::to_array<LayerLine>({
    {.to = &Layer::mixer, .from = "layers.{l}.linear_attn.in_proj_qkv|in_proj_z", .ways = kInt4Tiles,
     .dims = [](const Held& s) { return Sizes{.K = s.d->hidden, .N = {conv(*s.d), s.d->gdn_value_dim()}}; }, .cut = qkvz_runs},
    {.to = &Layer::ab, .from = "layers.{l}.linear_attn.in_proj_a|in_proj_b", .ways = kAb, .split = Split::Outputs, .dims = kAbSizes},
    {.to = &Layer::ab_prompt, .from = "layers.{l}.linear_attn.in_proj_a|in_proj_b", .ways = kBf16OfInt4, .split = Split::Outputs,
     .dims = kAbSizes, .when = [](const Held& s) { return s.ab_int4; }},
    {.to = &Layer::out, .from = "layers.{l}.linear_attn.out_proj", .ways = kInt4, .split = Split::Inputs,
     .dims = [](const Held& s) { return Sizes{.K = s.d->gdn_value_dim(), .N = {s.d->hidden}}; }},
    // mqb::blocks::DeltaBlock's order
    {.to = &Layer::block, .from = "layers.{l}.linear_attn.conv1d", .ways = kWiden,
     .dims = [](const Held& s) { return Sizes{.K = uint32_t(mqb::blocks::DeltaBlock::kTaps), .N = {conv(*s.d)}}; }, .cut = qkv_runs},
    {.to = &Layer::block, .behind = true, .from = "layers.{l}.linear_attn.A_log", .ways = kNegExp, .split = Split::Outputs,
     .dims = kVHeads},
    {.to = &Layer::block, .behind = true, .from = "layers.{l}.linear_attn.dt_bias", .ways = kWiden, .split = Split::Outputs,
     .dims = kVHeads},
    {.to = &Layer::block, .behind = true, .from = "layers.{l}.linear_attn.norm", .ways = kRaw,
     .dims = [](const Held&) { return Sizes{.K = Qwen35::kGdnHeadDim, .N = {1}}; }},
});
inline constexpr std::array kAttention = std::to_array<LayerLine>({
    {.to = &Layer::mixer, .from = "layers.{l}.self_attn.q_proj|k_proj|v_proj", .ways = kInt4, .split = Split::Outputs, .dims = kQkv},
    {.to = &Layer::out, .from = "layers.{l}.self_attn.o_proj", .ways = kInt4, .split = Split::Inputs,
     .dims = [](const Held& s) { return Sizes{.K = s.d->fa_value_dim(), .N = {s.d->hidden}}; }},
    {.to = &Layer::block, .from = "layers.{l}.self_attn.q_norm|k_norm", .ways = kGain,
     .dims = [](const Held&) { return Sizes{.K = Qwen35::kFaHeadDim, .N = {1, 1}}; }},
});
inline constexpr std::array kLayer = std::to_array<LayerLine>({
    {.to = &Layer::gate_up, .from = "layers.{l}.mlp.gate_proj|up_proj", .ways = kInt4, .split = Split::Outputs, .fuse = Fuse::Turns16,
     .dims = [](const Held& s) { return Sizes{.K = s.d->hidden, .N = {s.d->intermediate, s.d->intermediate}}; }},
    {.to = &Layer::down, .from = "layers.{l}.mlp.down_proj", .ways = kInt4, .split = Split::Inputs,
     .dims = [](const Held& s) { return Sizes{.K = s.d->intermediate, .N = {s.d->hidden}}; }},
    {.to = &Layer::norms, .from = "layers.{l}.input_layernorm|post_attention_layernorm", .ways = kGain,
     .dims = [](const Held& s) { return Sizes{.K = s.d->hidden, .N = {1, 1}}; }},
});

inline constexpr std::array kStepHead = std::to_array<HeadLine>({
    {.to = &StepHead::fc, .from = "mtp.fc", .ways = kBf16,
     .dims = [](const Held& s) { return Sizes{.K = 2 * s.d->hidden, .N = {s.d->hidden}}; }},
    {.to = &StepHead::qkv, .from = "mtp.layers.0.self_attn.q_proj|k_proj|v_proj", .ways = kBf16, .dims = kQkv},
    {.to = &StepHead::o, .from = "mtp.layers.0.self_attn.o_proj", .ways = kBf16,
     .dims = [](const Held& s) { return Sizes{.K = s.d->fa_value_dim(), .N = {s.d->hidden}}; }},
    {.to = &StepHead::gate_up, .from = "mtp.layers.0.mlp.gate_proj|up_proj", .ways = kBf16, .fuse = Fuse::Turns16,
     .dims = [](const Held& s) { return Sizes{.K = s.d->hidden, .N = {s.d->mtp_intermediate, s.d->mtp_intermediate}}; }},
    {.to = &StepHead::down, .from = "mtp.layers.0.mlp.down_proj", .ways = kBf16,
     .dims = [](const Held& s) { return Sizes{.K = s.d->mtp_intermediate, .N = {s.d->hidden}}; }},
    // StepHead::Norm's order
    {.to = &StepHead::norms, .from = "mtp.pre_fc_norm_embedding|pre_fc_norm_hidden", .ways = kGain,
     .dims = [](const Held& s) { return Sizes{.K = s.d->hidden, .N = {1, 1}}; }},
    {.to = &StepHead::norms, .behind = true, .from = "mtp.layers.0.input_layernorm|post_attention_layernorm", .ways = kGain,
     .dims = [](const Held& s) { return Sizes{.K = s.d->hidden, .N = {1, 1}}; }},
    {.to = &StepHead::norms, .behind = true, .from = "mtp.norm", .ways = kGain, .dims = kNorm},
    {.to = &StepHead::qk_norms, .from = "mtp.layers.0.self_attn.q_norm|k_norm", .ways = kGain,
     .dims = [](const Held&) { return Sizes{.K = Qwen35::kFaHeadDim, .N = {1, 1}}; }},
});

inline constexpr std::array kModel = std::to_array<ModelLine>({
    {.to = &Weights::embed, .from = "embed_tokens", .ways = kRaw,
     .dims = [](const Held& s) { return Sizes{.K = s.d->hidden, .N = {Qwen35::kVocab}}; }},
    {.to = &Weights::head, .from = "lm_head", .ways = kInt8, .split = Split::Outputs,
     .dims = [](const Held& s) { return Sizes{.K = s.d->hidden, .N = {Qwen35::kVocab}}; }},
    {.to = &Weights::coarse, .ways = kRaw, .of = &Weights::head, .when = [](const Held& s) { return s.coarse; }},
    {.to = &Weights::final_norm, .from = "norm", .ways = kGain, .dims = kNorm},
    {.to = &Weights::rope, .bytes_of = [](const Held& s) { return Qwen35::rope_table_bytes(s.max_len); },
     .made = [](const Held&, const mqb::loader::Named&, std::span<std::byte> to) {
       mqb::loader::rope_table(to, Qwen35::kRotaryDim, Qwen35::kRopeTheta, mqb::loader::Angles::F64);
     }},
});
inline constexpr model::Check kStepHeadFilled = mqb::loader::filled(kStepHead, "src/model/qwen38/tensors.h");
static_assert(kStepHeadFilled.ok, kStepHeadFilled.error);
inline constexpr model::Check kModelFilled = mqb::loader::filled(kModel, "src/model/qwen38/tensors.h");
static_assert(kModelFilled.ok, kModelFilled.error);
}  // namespace tensors

// Card `at`'s lines over `w`, which stays where it is until they are loaded. `checkpoint` null: their sizes alone.
inline mqb::loader::Table table_of(Weights& w, const ModelDesc& whole, uint32_t max_len, bool step_head, bool coarse,
                                   mqb::loader::Share at, std::shared_ptr<const mqb::loader::Checkpoint> checkpoint) {
  constexpr std::string_view kText = "model.language_model.";
  Held held{.d = &whole, .max_len = max_len, .coarse = coarse};
  held.ab_int4 =
      checkpoint && checkpoint->files().tensors().contains(std::string(kText) + "layers.0.linear_attn.in_proj_a.qweight");
  mqb::loader::Table t(std::move(checkpoint), at);
  t.rename([&](std::string_view name) { return std::string(name.starts_with(kText) ? name.substr(kText.size()) : name); });
  t.skip("model.visual.*", "the image tower");
  if (!step_head) t.skip("mtp.*", "the drafting head, which nothing here drafts with");
  w.layers.resize(whole.layers);
  for (uint32_t l = 0; l < whole.layers; ++l) {
    if (ModelDesc::is_fa(l)) t.add(w.layers[l], tensors::kAttention, held, l);
    else t.add(w.layers[l], tensors::kGdn, held, l);
    t.add(w.layers[l], tensors::kLayer, held, l);
  }
  if (step_head) t.add(w.step_head, tensors::kStepHead, held);
  t.add(w, tensors::kModel, held);
  t.close();
  return t;
}

}  // namespace model::q38
