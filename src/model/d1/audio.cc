#include "kernels/attention/kernels.h"
#include "kernels/media/kernels.h"
#include "kernels/residual/kernels.h"
#include "kernels/shapes.h"
#include "model/d1/audio.h"

#include <array>
#include <format>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "common/json.h"
#include "mqb/loader/filled.h"
#include "mqb/loader/makings/rope.h"
#include "mqb/loader/makings/taps.h"
#include "mqb/media_tower/audio/units.h"
#include "mqb/media_tower/config.h"

namespace model::d1 {
namespace {

namespace loader = mqb::loader;
using mqb::media_tower::Config;
using mqb::media_tower::kAsStored, mqb::media_tower::kTurned, mqb::media_tower::kWidened, mqb::media_tower::pad_n,
    mqb::media_tower::turned, mqb::media_tower::vector_of;
using snd::Desc, snd::Layer, snd::Weights;
template <class G>
using Line = loader::Line<G, Desc>;

constexpr const char *kConfig = "audio_encoder_config", *kEncoder = "model.audio_encoder.", *kProjector = "model.audio_projector.";

const uint16_t* tensor(const loader::Named& c, const std::string& name, size_t elements) {
  return reinterpret_cast<const uint16_t*>(c.tensor(name, "BF16", elements));
}

// ---- the lines ------------------------------------------------------------------------------------------------------

template <class G>
consteval Line<G> width(loader::Slot G::* to, std::string_view from, std::span<const loader::Way> ways) {
  return {.to = to, .from = from, .ways = ways, .dims = [](const Desc& d) { return vector_of(d.tower.width); }};
}
template <class G>
consteval Line<G> channels(loader::Slot G::* to, std::string_view from, std::span<const loader::Way> ways) {
  return {.to = to, .from = from, .ways = ways, .dims = [](const Desc& d) { return vector_of(d.tower.channels); }};
}
template <class G>
consteval Line<G> row(loader::Slot G::* to, std::string_view from) {
  return {.to = to, .from = from, .ways = kAsStored, .dims = [](const Desc& d) { return vector_of(d.out); }};
}
constexpr auto kNine = [](const Desc& d) { return loader::taps_bytes(d.tower.channels, 9); };   // 3 x 3
template <const char* name>
void nine(const Desc& d, const loader::Named& c, std::span<std::byte> to) {
  loader::taps_first(tensor(c, name, size_t(9) * d.tower.channels), d.tower.channels, 9, to);
}
constexpr char kConvIn[] = "audio_encoder.downsample.conv_in.weight", kConvMid[] = "audio_encoder.downsample.conv_mid.weight",
               kConvEnd[] = "audio_encoder.downsample.conv_end.weight", kLinOut[] = "audio_encoder.downsample.lin_out.weight";
constexpr auto kChannelsSquare = [](const Desc& d) { return turned(d.tower.channels, {d.tower.channels}); };
using W = Weights;
constexpr std::array kModel = std::to_array<Line<W>>({
    {.to = &W::conv_in, .from = kConvIn, .bytes_of = kNine, .made = nine<kConvIn>},
    channels(&W::conv_in_bias, "audio_encoder.downsample.conv_in.bias", kWidened),
    {.to = &W::conv_mid, .from = kConvMid, .bytes_of = kNine, .made = nine<kConvMid>},
    channels(&W::conv_mid_bias, "audio_encoder.downsample.conv_mid.bias", kWidened),
    {.to = &W::conv_end, .from = kConvEnd, .bytes_of = kNine, .made = nine<kConvEnd>},
    channels(&W::conv_end_bias, "audio_encoder.downsample.conv_end.bias", kWidened),
    {.to = &W::lin_mid, .from = "audio_encoder.downsample.lin_mid", .ways = kTurned, .dims = kChannelsSquare},
    channels(&W::lin_mid_bias, "audio_encoder.downsample.lin_mid.bias", kAsStored),
    {.to = &W::lin_end, .from = "audio_encoder.downsample.lin_end", .ways = kTurned, .dims = kChannelsSquare},
    channels(&W::lin_end_bias, "audio_encoder.downsample.lin_end.bias", kAsStored),
    {.to = &W::lin_out, .from = kLinOut,
     .dims = [](const Desc& d) { return loader::Dims{.K = d.row_values(), .N = {pad_n(d.tower.width)}}; },
     .bytes_of = [](const Desc& d) { return size_t(d.row_values()) * pad_n(d.tower.width) * 2; },
     .made = [](const Desc& d, const loader::Named& c, std::span<std::byte> to) {
       snd::inputs_by_band(tensor(c, kLinOut, size_t(d.tower.width) * d.row_values()), d.tower.width, d.tower.channels, d.tower.bands / 8, to);
     }},
    width(&W::lin_out_bias, "audio_encoder.downsample.lin_out.bias", kAsStored),
    width(&W::final_norm, "audio_encoder.lfm.embedding_norm", kWidened),
    {.to = &W::rope, .bytes_of = [](const Desc& d) { return loader::rope_bytes(kernels::window_audio::kRows,
        d.tower.head); },
     .made = [](const Desc& d, const loader::Named&, std::span<std::byte> to) {
       loader::rope_table(to, d.tower.head, d.tower.theta, loader::Angles::F32Bf16);
     }},
    width(&W::norm, "audio_projector.layer_norm", kAsStored),
    width(&W::norm_bias, "audio_projector.layer_norm.bias", kAsStored),
    {.to = &W::project1, .from = "audio_projector.linear_1", .ways = kTurned,
     .dims = [](const Desc& d) { return turned(d.tower.width, {d.out}); }},
    row(&W::project1_bias, "audio_projector.linear_1.bias"),
    {.to = &W::project2, .from = "audio_projector.linear_2", .ways = kTurned,
     .dims = [](const Desc& d) { return turned(d.out, {d.out}); }},
    row(&W::project2_bias, "audio_projector.linear_2.bias"),
});
// A layer's mixer is a short convolution or attention; `when` asks which.
constexpr auto kConv = [](const Desc& d) { return !d.attends[d.layer]; };
constexpr auto kAttends = [](const Desc& d) { return bool(d.attends[d.layer]); };
constexpr std::array kLayer = std::to_array<Line<Layer>>({
    {.to = &Layer::mix_in, .from = "audio_encoder.lfm.layers.{l}.conv.in_proj", .ways = kTurned,
     .dims = [](const Desc& d) { return turned(d.tower.width, {3 * d.tower.width}); }, .when = kConv},
    {.to = &Layer::taps, .from = "audio_encoder.lfm.layers.{l}.conv.conv.weight",
     .bytes_of = [](const Desc& d) { return loader::taps_bytes(d.tower.width, d.tower.taps); },
     .made = [](const Desc& d, const loader::Named& c, std::span<std::byte> to) {
       const std::string name = std::format("audio_encoder.lfm.layers.{}.conv.conv.weight", d.layer);
       loader::taps_first(tensor(c, name, size_t(d.tower.width) * d.tower.taps), d.tower.width, d.tower.taps, to);
     }, .when = kConv},
    {.to = &Layer::mix_out, .from = "audio_encoder.lfm.layers.{l}.conv.out_proj", .ways = kTurned,
     .dims = [](const Desc& d) { return turned(d.tower.width, {d.tower.width}); }, .when = kConv},
    {.to = &Layer::mix_in, .from = "audio_encoder.lfm.layers.{l}.self_attn.q_proj|k_proj|v_proj", .ways = kTurned,
     .dims = [](const Desc& d) { return turned(d.tower.width, {d.q_n(), d.kv_n(), d.kv_n()}); }, .when = kAttends},
    {.to = &Layer::qk_norm, .from = "audio_encoder.lfm.layers.{l}.self_attn.q_layernorm|k_layernorm", .ways = kWidened,
     .dims = [](const Desc& d) { return loader::Dims{.K = d.tower.head, .N = {1, 1}}; }, .when = kAttends},
    {.to = &Layer::mix_out, .from = "audio_encoder.lfm.layers.{l}.self_attn.out_proj", .ways = kTurned,
     .dims = [](const Desc& d) { return turned(d.q_n(), {d.tower.width}); }, .when = kAttends},
    {.to = &Layer::gate_up, .from = "audio_encoder.lfm.layers.{l}.feed_forward.w1|w3", .ways = kTurned,
     .fuse = loader::Fuse::Turns16, .dims = [](const Desc& d) { return turned(d.tower.width, {d.tower.mlp, d.tower.mlp}); }},
    {.to = &Layer::down, .from = "audio_encoder.lfm.layers.{l}.feed_forward.w2", .ways = kTurned,
     .dims = [](const Desc& d) { return turned(d.tower.mlp, {d.tower.width}); }},
    width(&Layer::norm, "audio_encoder.lfm.layers.{l}.operator_norm", kWidened),
    width(&Layer::norm_mlp, "audio_encoder.lfm.layers.{l}.ffn_norm", kWidened),
});
constexpr model::Check kModelFilled = loader::filled(kModel, "src/model/d1/audio.cc");
static_assert(kModelFilled.ok, kModelFilled.error);
constexpr model::Check kLayerFilled = loader::filled(kLayer, "src/model/d1/audio.cc");
static_assert(kLayerFilled.ok, kLayerFilled.error);

loader::Table table_of(Weights& w, const Desc& desc, std::shared_ptr<const loader::Checkpoint> checkpoint) {
  loader::Table t = mqb::media_tower::table_over(std::move(checkpoint), {kEncoder, kProjector});
  w.layers.resize(desc.tower.layers);
  t.add(w, kModel, desc);
  Desc d = desc;
  for (d.layer = 0; d.layer < d.tower.layers; ++d.layer) t.add(w.layers[d.layer], kLayer, d, d.layer);
  t.close();
  return t;
}

const snd::Kernels& kernels_of() {
  static const snd::Kernels k{
      .conv_in = {kernels::media::audio_conv_variant(false), "media_audio_conv"},
      .conv_deep = {kernels::media::audio_conv_variant(true), "media_audio_conv"},
      .short_conv = {kernels::residual::audio_short_conv_variant(), "residual_short_conv"},
      .short_conv_columns = kernels::window_text::kConvWg,
      .attn_prep = {kernels::residual::audio_prep_variant(), "residual_step_window_prep"},
      .attention = {kernels::attention::audio_flash_variant(), "attention_prompt_window"},
      .attention_rows = kernels::window_audio::kRpw,
      .attention_heads = kernels::window_audio::kHpw,
      .fold_first = {kernels::residual::audio_fold_variant(false), "residual_prompt_fold"},
      .fold = {kernels::residual::audio_fold_variant(true), "residual_prompt_fold"},
      .norm = {kernels::residual::audio_norm_variant(), "residual_step_window_norm"},
      .norm_groups = kernels::window_audio::kG,
      .layer_norm = {kernels::media::audio_layer_norm_variant(), "media_layer_norm"},
      .rows = kernels::window_audio::kRows};
  return k;
}

class Clips final : public snd::ClipUnits {
 public:
  Clips(const mqb::media_tower::Ask& ask, const mqb::media_tower::AudioTower& tower, Desc desc, uint32_t request_seconds)
      : ClipUnits(ask, tower, desc.out, mqb::media_tower::config_id("audio_token_id", ask.served, ask.dir), request_seconds),
        dir_(ask.dir), desc_(std::move(desc)) {}
  mqb::media_tower::Tower::Memory memory() const override { return sound_memory(desc_, most_rows()); }
  std::unique_ptr<mqb::media_tower::Tower> tower(l0::Context& card) const override { return make_sound(card, dir_, desc_, most_rows()); }

 private:
  std::string dir_;
  Desc desc_;
};

}  // namespace

bool has_audio(const std::string& dir) { return mqb::media_tower::holds_tower(dir, kConfig, kEncoder); }

Desc sound_desc(const std::string& dir, const mqb::media_tower::AudioTower& t) {
  const Config a = Config::of(dir, kConfig);
  const std::optional<Config> text = a.object("text_config");
  if (!text) a.refuse("text_config", "is not there, and the encoder's layers are read from it");
  a.number("conv_channels", t.channels);
  a.number("hidden_size", t.width);
  a.number("num_mel_bins", t.bands);
  a.number("sliding_window", t.reach);
  text->number("num_hidden_layers", t.layers);
  text->number("hidden_size", t.width);
  text->number("num_attention_heads", t.heads);
  text->number("num_key_value_heads", t.kv_heads);
  text->number("conv_L_cache", t.taps);
  text->number("norm_eps", t.norm);
  if (const auto rope = text->object("rope_parameters")) rope->number("rope_theta", t.theta);
  Desc d{.tower = t, .out = 2048, .attends = {}};
  if (const auto served = Config::root(dir).object("text_config")) d.out = served->width("hidden_size", d.out);
  const common::json::Value* const types = text->find("layer_types");
  if (types == nullptr || !types->is_array() || types->arr().size() != t.layers)
    text->refuse("layer_types", "names no type for each of the " + std::to_string(t.layers) + " layers");
  for (const common::json::Value& type : types->arr()) {
    const std::string name = type.is_string() ? type.str() : "";
    if (name != "conv" && name != "full_attention")
      text->refuse("layer_types", "holds \"" + name + "\", which is neither conv nor full_attention");
    d.attends.push_back(name == "full_attention");
  }
  return d;
}

std::unique_ptr<mqb::media_tower::Tower> make_sound(l0::Context& card, const std::string& dir, const Desc& desc, uint32_t rows,
                                                    uint32_t chunk_rows) {
  return std::make_unique<snd::Encoder>(card, desc, kernels_of(), table_of, dir, rows, chunk_rows);
}
mqb::media_tower::Tower::Memory sound_memory(const Desc& desc, uint32_t rows, uint32_t chunk_rows) {
  return snd::Encoder::plan(desc, kernels_of(), table_of, rows, chunk_rows);
}

std::unique_ptr<mqb::media_tower::Units> media_units(const mqb::media_tower::Ask& ask, const mqb::media_tower::AudioTower& tower,
                                                     uint32_t request_seconds) {
  const std::string dir(ask.dir);
  if (ask.kind != mqb::media_tower::Kind::Audio || !has_audio(dir)) return nullptr;
  return std::make_unique<Clips>(ask, tower, sound_desc(dir, tower), request_seconds);
}

}  // namespace model::d1
