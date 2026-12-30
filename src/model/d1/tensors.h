#pragma once
// The d1 models' text weights on their card, a line a buffer (mqb/loader/line.h): every linear bf16 turned, q || k || v ||
// gate as one product and an MLP's gate and up in turns of 16 outputs; the norms' plain w and the convolutions' taps fp32.
// The int8 pass has its linears from our export (int8_export.h), as that file holds them, in a table of their own over the
// export's folder; the embedding, the norms, the taps and the rotary tables are the checkpoint's under both.
#include <algorithm>
#include <array>
#include <cstring>
#include <format>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "model/d1/card.h"
#include "model/d1/lfm3.h"
#include "mqb/loader/filled.h"
#include "mqb/loader/makings/taps.h"
#include "mqb/loader/table.h"
#include "mqb/prefill/int8_signs.h"

namespace model::d1 {

// What the lines' sizes follow from. `layer`: of a layer's lines.
struct Sizes {
  Lfm3Desc d;
  bool int8 = false;
  uint32_t layer = 0;
  Lfm3Layer kind() const { return d.kinds[layer]; }
};
constexpr uint32_t up1024(uint32_t n) { return (n + 1023) / 1024 * 1024; }
constexpr uint32_t up256(uint32_t n) { return (n + 255) / 256 * 256; }

namespace tensors {
using mqb::loader::Dims, mqb::loader::Encoding, mqb::loader::Form, mqb::loader::Making, mqb::loader::Named, mqb::loader::Way;
template <class G>
using Line = mqb::loader::Line<G, Sizes>;

inline constexpr Way kTurned[] = {{.in = Encoding::Plain, .out = Form::Bf16Turned}};
inline constexpr Way kRows[] = {{.in = Encoding::Plain, .out = Form::Raw}};
inline constexpr Way kWidened[] = {{.in = Encoding::Plain, .out = Form::F32, .making = Making::Widen}};
inline constexpr Way kCodes[] = {{.in = Encoding::Plain, .out = Form::Raw, .dtype = "I8"}};
inline constexpr Way kScales[] = {{.in = Encoding::Plain, .out = Form::Raw, .dtype = "F32"}};
inline constexpr auto kConv = [](const Sizes& s) { return s.kind() == Lfm3Layer::Conv; };
inline constexpr auto kAttends = [](const Sizes& s) { return s.kind() != Lfm3Layer::Conv; };
inline constexpr auto kInt8 = [](const Sizes& s) { return s.int8; };

// ---- the checkpoint's ---------------------------------------------------------------------------------------------------
template <class G>
consteval Line<G> norm(mqb::loader::Slot G::* to, std::string_view from) {
  return {.to = to, .from = from, .ways = kWidened, .dims = [](const Sizes& s) { return Dims{.K = s.d.hidden, .N = {1}}; }};
}
template <bool sliding>
consteval Line<Weights> rope(mqb::loader::Slot Weights::* to) {
  return {.to = to, .bytes_of = [](const Sizes& s) { return size_t(kRunRows) * s.d.head_dim * 4; },
          .made = [](const Sizes& s, const Named&, std::span<std::byte> out) {
            const std::vector<float> t = lfm3_rope_table(s.d, sliding, kRunRows);
            std::memcpy(out.data(), t.data(), out.size());
          }};
}
template <uint32_t Lfm3Desc::* K>
consteval Line<Weights> signs(mqb::loader::Slot Weights::* to) {
  return {.to = to, .bytes_of = [](const Sizes& s) { return size_t(up1024(s.d.*K)) * 4; },
          .made = [](const Sizes& s, const Named&, std::span<std::byte> out) {
            std::memcpy(out.data(), mqb::prefill::int8_signs(up1024(s.d.*K)).data(), out.size());
          },
          .when = kInt8};
}
inline constexpr std::array kModel = std::to_array<Line<Weights>>({
    {.to = &Weights::embed, .from = "embed_tokens", .ways = kRows,
     .dims = [](const Sizes& s) { return Dims{.K = s.d.hidden, .N = {s.d.vocab}}; }},
    norm(&Weights::final_norm, "embedding_norm"),
    rope<false>(&Weights::rope_full),
    rope<true>(&Weights::rope_sliding),
    signs<&Lfm3Desc::hidden>(&Weights::signs_hidden),
    signs<&Lfm3Desc::inter>(&Weights::signs_inter),
});
using L = LayerWeights;
inline constexpr std::array kLayer = std::to_array<Line<L>>({
    {.to = &L::conv_taps, .from = "layers.{l}.conv.conv.weight",
     .bytes_of = [](const Sizes& s) { return mqb::loader::taps_bytes(s.d.hidden, s.d.conv_taps); },
     .made = [](const Sizes& s, const Named& c, std::span<std::byte> to) {
       const std::string name = std::format("layers.{}.conv.conv.weight", s.layer);
       mqb::loader::taps_first(reinterpret_cast<const uint16_t*>(c.tensor(name, "BF16", uint64_t(s.d.hidden) * s.d.conv_taps)),
                               s.d.hidden, s.d.conv_taps, to);
     },
     .when = kConv},
    {.to = &L::qk_norm, .from = "layers.{l}.self_attn.q_norm|k_norm", .ways = kWidened,
     .dims = [](const Sizes& s) { return Dims{.K = s.d.head_dim, .N = {1, 1}}; }, .when = kAttends},
    norm(&L::norm_op, "layers.{l}.operator_norm"),
    norm(&L::norm_post_op, "layers.{l}.post_operator_norm"),
    norm(&L::norm_ffn, "layers.{l}.ffn_norm"),
    norm(&L::norm_post_ffn, "layers.{l}.post_ffn_norm"),
});
inline constexpr std::array kBf16 = std::to_array<Line<Linears>>({
    {.to = &Linears::mix_in, .from = "layers.{l}.conv.in_proj", .ways = kTurned,
     .dims = [](const Sizes& s) { return Dims{.K = s.d.hidden, .N = {3 * s.d.hidden}, .pad_to = up256(3 * s.d.hidden)}; }, .when = kConv},
    {.to = &Linears::mix_in, .from = "layers.{l}.self_attn.q_proj|k_proj|v_proj|gate_proj", .ways = kTurned,
     .dims = [](const Sizes& s) {
       return Dims{.K = s.d.hidden, .N = {s.d.q_n(), s.d.kv_n(), s.d.kv_n(), s.d.q_heads}, .pad_to = up256(s.d.qkvg_n())};
     },
     .when = kAttends},
    {.to = &Linears::mix_out, .from = "layers.{l}.conv.out_proj", .ways = kTurned,
     .dims = [](const Sizes& s) { return Dims{.K = s.d.hidden, .N = {s.d.hidden}, .pad_to = up256(s.d.hidden)}; }, .when = kConv},
    {.to = &Linears::mix_out, .from = "layers.{l}.self_attn.o_proj", .ways = kTurned,
     .dims = [](const Sizes& s) { return Dims{.K = s.d.q_n(), .N = {s.d.hidden}, .pad_to = up256(s.d.hidden)}; }, .when = kAttends},
    {.to = &Linears::w13, .from = "layers.{l}.feed_forward.w1|w3", .ways = kTurned, .fuse = mqb::loader::Fuse::Turns16,
     .dims = [](const Sizes& s) { return Dims{.K = s.d.hidden, .N = {s.d.inter, s.d.inter}, .pad_to = up256(2 * s.d.inter)}; }},
    {.to = &Linears::w2, .from = "layers.{l}.feed_forward.w2", .ways = kTurned,
     .dims = [](const Sizes& s) { return Dims{.K = s.d.inter, .N = {s.d.hidden}, .pad_to = up256(s.d.hidden)}; }},
});

// ---- the export's: the words [Kq / 4][Np][4], the scales behind them ----------------------------------------------------
constexpr Dims codes(uint32_t K, uint32_t N) { return {.K = up1024(N) * 4, .N = {up1024(K) / 4}}; }
constexpr Dims scales(uint32_t N) { return {.K = up1024(N), .N = {1}}; }
inline constexpr std::array kInt8Linears = std::to_array<Line<Linears>>({
    {.to = &Linears::mix_in, .from = "layers.{l}.conv.in_proj.w8", .ways = kCodes,
     .dims = [](const Sizes& s) { return codes(s.d.hidden, 3 * s.d.hidden); }, .when = kConv},
    {.to = &Linears::mix_in, .behind = true, .from = "layers.{l}.conv.in_proj.ws", .ways = kScales,
     .dims = [](const Sizes& s) { return scales(3 * s.d.hidden); }, .when = kConv},
    {.to = &Linears::mix_in, .from = "layers.{l}.self_attn.qkvg.w8", .ways = kCodes,
     .dims = [](const Sizes& s) { return codes(s.d.hidden, s.d.qkvg_n()); }, .when = kAttends},
    {.to = &Linears::mix_in, .behind = true, .from = "layers.{l}.self_attn.qkvg.ws", .ways = kScales,
     .dims = [](const Sizes& s) { return scales(s.d.qkvg_n()); }, .when = kAttends},
    {.to = &Linears::mix_out, .from = "layers.{l}.conv.out_proj.w8", .ways = kCodes,
     .dims = [](const Sizes& s) { return codes(s.d.hidden, s.d.hidden); }, .when = kConv},
    {.to = &Linears::mix_out, .behind = true, .from = "layers.{l}.conv.out_proj.ws", .ways = kScales,
     .dims = [](const Sizes& s) { return scales(s.d.hidden); }, .when = kConv},
    {.to = &Linears::mix_out, .from = "layers.{l}.self_attn.o_proj.w8", .ways = kCodes,
     .dims = [](const Sizes& s) { return codes(s.d.q_n(), s.d.hidden); }, .when = kAttends},
    {.to = &Linears::mix_out, .behind = true, .from = "layers.{l}.self_attn.o_proj.ws", .ways = kScales,
     .dims = [](const Sizes& s) { return scales(s.d.hidden); }, .when = kAttends},
    {.to = &Linears::w13, .from = "layers.{l}.feed_forward.w13.w8", .ways = kCodes,
     .dims = [](const Sizes& s) { return codes(s.d.hidden, 2 * s.d.inter); }},
    {.to = &Linears::w13, .behind = true, .from = "layers.{l}.feed_forward.w13.ws", .ways = kScales,
     .dims = [](const Sizes& s) { return scales(2 * s.d.inter); }},
    {.to = &Linears::w2, .from = "layers.{l}.feed_forward.w2.w8", .ways = kCodes,
     .dims = [](const Sizes& s) { return codes(s.d.inter, s.d.hidden); }},
    {.to = &Linears::w2, .behind = true, .from = "layers.{l}.feed_forward.w2.ws", .ways = kScales,
     .dims = [](const Sizes& s) { return scales(s.d.hidden); }},
});
inline constexpr model::Check kModelFilled = mqb::loader::filled(kModel, "src/model/d1/tensors.h");
static_assert(kModelFilled.ok, kModelFilled.error);
inline constexpr model::Check kLayerFilled = mqb::loader::filled(kLayer, "src/model/d1/tensors.h");
static_assert(kLayerFilled.ok, kLayerFilled.error);
inline constexpr model::Check kBf16Filled = mqb::loader::filled(kBf16, "src/model/d1/tensors.h");
static_assert(kBf16Filled.ok, kBf16Filled.error);
inline constexpr model::Check kInt8Filled = mqb::loader::filled(kInt8Linears, "src/model/d1/tensors.h");
static_assert(kInt8Filled.ok, kInt8Filled.error);
}  // namespace tensors

// The checkpoint's lines over `w`; `checkpoint` null: their sizes alone. Under the int8 pass the linears are int8_table_of's.
inline mqb::loader::Table table_of(Weights& w, Sizes s, std::shared_ptr<const mqb::loader::Checkpoint> checkpoint) {
  mqb::loader::Table t(std::move(checkpoint), {});
  t.rename([](std::string_view name) {
    constexpr std::string_view kText = "model.language_model.";
    return std::string(name.starts_with(kText) ? name.substr(kText.size()) : name);
  });
  t.skip("model.*", "the towers, their projectors and the sound the model writes");
  if (s.int8) {
    t.skip("layers.*_proj.weight", "the int8 pass reads the export's");
    t.skip("layers.*.feed_forward.w*", "the int8 pass reads the export's");
  }
  w.layers.resize(s.d.layers);
  t.add(w, tensors::kModel, s);
  for (s.layer = 0; s.layer < s.d.layers; ++s.layer) {
    t.add(w.layers[s.layer], tensors::kLayer, s, s.layer);
    if (!s.int8) t.add(w.layers[s.layer].linears, tensors::kBf16, s, s.layer);
  }
  t.close();
  return t;
}
inline mqb::loader::Table int8_table_of(Weights& w, Sizes s, std::shared_ptr<const mqb::loader::Checkpoint> folder) {
  mqb::loader::Table t(std::move(folder), {});
  t.rename([](std::string_view name) { return std::string(name.substr(name.find(':') + 1)); });   // the file's stem
  w.layers.resize(s.d.layers);
  for (s.layer = 0; s.layer < s.d.layers; ++s.layer) t.add(w.layers[s.layer].linears, tensors::kInt8Linears, s, s.layer);
  t.close();
  return t;
}

}  // namespace model::d1
