#pragma once
// Muse Glimmer 1.5's weights on a card, a line a buffer (mqb/loader/line.h). The release packs every linear as fractional
// 4-bit codes in groups of 256 inputs (common/fq4.h), and the kernels make each weight's trained bf16 value of them:
// 4.125 bits a weight. The embedding stays in the release's rows for the gather. The norms are fp32: a layer's four
// zero-centred gains bf16(1 + w) [4][hidden] (input, post-attention, pre-MLP, post-MLP), the last one's plain w.
#include <array>
#include <memory>
#include <string>

#include "model/muse15/share.h"
#include "mqb/loader/filled.h"
#include "mqb/loader/makings/rope.h"
#include "mqb/loader/table.h"

namespace model::muse {

namespace tensors {
using mqb::loader::Encoding, mqb::loader::Form, mqb::loader::Making, mqb::loader::Split, mqb::loader::Way;
using LayerLine = mqb::loader::Line<Layer, Dims>;
using ModelLine = mqb::loader::Line<Weights, Dims>;
using Sizes = mqb::loader::Dims;

inline constexpr Way kFq4[] = {{.in = Encoding::Fq4, .out = Form::Fq4Columns}};
inline constexpr Way kFq4Rows[] = {{.in = Encoding::Fq4, .out = Form::Fq4Rows}};
inline constexpr Way kGain[] = {{.in = Encoding::Plain, .out = Form::F32, .making = Making::OnePlusWBf16}};
inline constexpr Way kPlain[] = {{.in = Encoding::Plain, .out = Form::F32, .making = Making::Widen}};

inline constexpr std::array kLayer = std::to_array<LayerLine>({
    {.to = &Layer::qkvg, .from = "layers.{l}.self_attn.q_proj|k_proj|v_proj|gate_proj", .ways = kFq4, .split = Split::Outputs,
     .dims = [](const Dims& s) { return Sizes{.K = s.d.hidden, .N = {s.d.q_n(), s.d.kv_n(), s.d.kv_n(), s.d.q_n()}}; }},
    {.to = &Layer::o, .from = "layers.{l}.self_attn.o_proj", .ways = kFq4, .split = Split::Inputs,
     .dims = [](const Dims& s) { return Sizes{.K = s.d.q_n(), .N = {s.d.hidden}}; }},
    {.to = &Layer::gate_up, .from = "layers.{l}.mlp.gate_proj|up_proj", .ways = kFq4, .split = Split::Outputs,
     .dims = [](const Dims& s) { return Sizes{.K = s.d.hidden, .N = {s.d.inter, s.d.inter}}; }},
    {.to = &Layer::down, .from = "layers.{l}.mlp.down_proj", .ways = kFq4, .split = Split::Inputs,
     .dims = [](const Dims& s) { return Sizes{.K = s.d.inter, .N = {s.d.hidden}}; }},
    {.to = &Layer::norms,
     .from = "layers.{l}.input_layernorm|post_attention_layernorm|pre_feedforward_layernorm|post_feedforward_layernorm",
     .ways = kGain, .dims = [](const Dims& s) { return Sizes{.K = s.d.hidden, .N = {1, 1, 1, 1}}; }},
});
inline constexpr std::array kModel = std::to_array<ModelLine>({
    {.to = &Weights::emb, .from = "embed_tokens", .ways = kFq4Rows,
     .dims = [](const Dims& s) { return Sizes{.K = s.d.hidden, .N = {s.d.vocab}}; }},
    {.to = &Weights::head, .from = "lm_head", .ways = kFq4, .split = Split::Outputs,
     .dims = [](const Dims& s) { return Sizes{.K = s.d.hidden, .N = {s.d.vocab}}; }},
    {.to = &Weights::final_norm, .from = "norm", .ways = kPlain,
     .dims = [](const Dims& s) { return Sizes{.K = s.d.hidden, .N = {1}}; }},
    // the sliding layers' rotary table, which the release's recipe rotates by in fp32
    {.to = &Weights::rope, .bytes_of = [](const Dims& s) { return mqb::loader::rope_bytes(s.max_len, s.d.head_dim); },
     .made = [](const Dims& s, const mqb::loader::Named&, std::span<std::byte> to) {
       mqb::loader::rope_table(to, s.d.head_dim, s.d.rope_theta, mqb::loader::Angles::F32);
     }},
});
inline constexpr model::Check kLayerFilled = mqb::loader::filled(kLayer, "src/model/muse15/tensors.h");
static_assert(kLayerFilled.ok, kLayerFilled.error);
inline constexpr model::Check kModelFilled = mqb::loader::filled(kModel, "src/model/muse15/tensors.h");
static_assert(kModelFilled.ok, kModelFilled.error);
}  // namespace tensors

// Card `s.at`'s lines over `w`, which stays where it is until they are loaded. `checkpoint` null: their sizes alone.
inline mqb::loader::Table table_of(Weights& w, const Dims& s, std::shared_ptr<const mqb::loader::Checkpoint> checkpoint) {
  mqb::loader::Table t(std::move(checkpoint), {s.at.rank, s.at.cards});
  t.rename([](std::string_view name) {
    constexpr std::string_view kText = "model.language_model.";
    return std::string(name.starts_with(kText) ? name.substr(kText.size()) : name);
  });
  t.skip("model.vision_*", "the image tower");
  w.layers.resize(s.d.layers);
  for (uint32_t l = 0; l < s.d.layers; ++l) t.add(w.layers[l], tensors::kLayer, s, l);
  t.add(w, tensors::kModel, s);
  t.close();
  return t;
}

}  // namespace model::muse
