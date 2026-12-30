#include "kernels/media/kernels.h"
#include "model/muse15/tower.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>

#include "common/json.h"
#include "mqb/loader/safetensors.h"
#include "mqb/media_tower/config.h"
#include "mqb/media_tower/image/tower.h"
#include "mqb/media_tower/image/weights.h"

namespace model::muse {
namespace {

namespace loader = mqb::loader;
using kernels::media::Epi;
using mqb::prefill::arg_val;
using mqb::prefill::PtrArg;
using img::Product;
using loader::Encoding, loader::Form, loader::Slot, loader::Way;
using Sizes = loader::Dims;
using mqb::media_tower::Config;
using mqb::media_tower::kAsStored, mqb::media_tower::kTurned, mqb::media_tower::turned, mqb::media_tower::vector_of;

constexpr const char *kConfig = "vision_config", *kTower = "model.vision_tower.", *kAdapter = "model.vision_adapter.",
                     *kProjection = "model.vision_projection.";
constexpr const char* kType = "muse_glimmer_vision";

// A linear [N][K] in groups of 32 of K as the release stores it: 4-bit affine codes with a scale and a minimum a group,
// or int8 with a scale, one plane behind the other.
struct Packed {
  const uint8_t* codes = nullptr;
  uint32_t N = 0, K = 0;
  bool int4 = false;
  const uint8_t* scale() const { return codes + size_t(N) * (int4 ? K / 2 : K); }
  const uint8_t* least() const { return scale() + size_t(N) * (K / 32) * 2; }
};
struct LayerWeights {
  Slot norm1, norm1_bias, norm2, norm2_bias, qkv_bias, out_bias, up_bias, down_bias;
  Slot q, k, v, out, up, down;   // Packed
};
struct Weights {
  Slot embed, pos, inv_freq, zero, pre, pre_bias, post, post_bias, adapter1, adapter2, project;
  std::vector<LayerWeights> layers;
};
using L = img::Line<Weights>;
constexpr std::array kModel = std::to_array<L>({
    img::patches_line(&Weights::embed, "vision_tower.patch_embedder.patch_embedding"),
    img::positions_line(&Weights::pos, "vision_tower.patch_embedder.position_embedding_table"),
    img::frequencies_line(&Weights::inv_freq),
    img::zeros_line(&Weights::zero),
    img::width_line(&Weights::pre, "vision_tower.ln_pre"),
    img::width_line(&Weights::pre_bias, "vision_tower.ln_pre.bias"),
    img::width_line(&Weights::post, "vision_tower.ln_post"),
    img::width_line(&Weights::post_bias, "vision_tower.ln_post.bias"),
    {.to = &Weights::adapter1, .from = "vision_adapter.fc1", .ways = kTurned,
     .dims = [](const img::Desc& d) { return turned(d.merged(), {d.tower.projector}); }},
    {.to = &Weights::adapter2, .from = "vision_adapter.fc2", .ways = kTurned,
     .dims = [](const img::Desc& d) { return turned(d.tower.projector, {d.tower.projector}); }},
    {.to = &Weights::project, .from = "vision_projection", .ways = kTurned,
     .dims = [](const img::Desc& d) { return turned(d.tower.projector, {d.out}); }},
});
constexpr Way kCodes4[] = {{.in = Encoding::Plain, .out = Form::Raw, .dtype = "U8"}};
constexpr Way kCodes8[] = {{.in = Encoding::Plain, .out = Form::Raw, .dtype = "I8"}};
constexpr Way kGroups[] = {{.in = Encoding::Plain, .out = Form::Raw, .dtype = "F16"}};
constexpr Sizes half(uint32_t N, uint32_t K) { return {.K = K / 2, .N = {N}}; }
constexpr Sizes groups(uint32_t N, uint32_t K) { return {.K = K / 32, .N = {N}}; }
using T = LayerWeights;
using LL = img::Line<T>;
constexpr auto kSquareHalf = [](const img::Desc& d) { return half(d.tower.width, d.tower.width); };
constexpr auto kSquareGroups = [](const img::Desc& d) { return groups(d.tower.width, d.tower.width); };
constexpr auto kUpGroups = [](const img::Desc& d) { return groups(d.tower.mlp, d.tower.width); };
constexpr std::array kLayer = std::to_array<LL>({
    img::width_line(&T::norm1, "vision_tower.layers.{l}.norm1"),
    img::width_line(&T::norm1_bias, "vision_tower.layers.{l}.norm1.bias"),
    img::width_line(&T::norm2, "vision_tower.layers.{l}.norm2"),
    img::width_line(&T::norm2_bias, "vision_tower.layers.{l}.norm2.bias"),
    img::width_line(&T::qkv_bias, "vision_tower.layers.{l}.attn.q_proj.bias"),
    {.to = &T::qkv_bias, .behind = true, .from = "vision_tower.layers.{l}.attn.k_proj.bias", .ways = kAsStored, .dims = img::width_vector},
    {.to = &T::qkv_bias, .behind = true, .from = "vision_tower.layers.{l}.attn.v_proj.bias", .ways = kAsStored, .dims = img::width_vector},
    img::width_line(&T::out_bias, "vision_tower.layers.{l}.attn.proj.bias"),
    {.to = &T::up_bias, .from = "vision_tower.layers.{l}.mlp.fc1.bias", .ways = kAsStored,
     .dims = [](const img::Desc& d) { return vector_of(d.tower.mlp); }},
    img::width_line(&T::down_bias, "vision_tower.layers.{l}.mlp.fc2.bias"),
    {.to = &T::q, .from = "vision_tower.layers.{l}.attn.q_proj.weight_packed", .ways = kCodes4, .dims = kSquareHalf},
    {.to = &T::q, .behind = true, .from = "vision_tower.layers.{l}.attn.q_proj.weight_scale", .ways = kGroups, .dims = kSquareGroups},
    {.to = &T::q, .behind = true, .from = "vision_tower.layers.{l}.attn.q_proj.weight_min", .ways = kGroups, .dims = kSquareGroups},
    {.to = &T::k, .from = "vision_tower.layers.{l}.attn.k_proj.weight_packed", .ways = kCodes4, .dims = kSquareHalf},
    {.to = &T::k, .behind = true, .from = "vision_tower.layers.{l}.attn.k_proj.weight_scale", .ways = kGroups, .dims = kSquareGroups},
    {.to = &T::k, .behind = true, .from = "vision_tower.layers.{l}.attn.k_proj.weight_min", .ways = kGroups, .dims = kSquareGroups},
    {.to = &T::v, .from = "vision_tower.layers.{l}.attn.v_proj.weight", .ways = kCodes8,
     .dims = [](const img::Desc& d) { return Sizes{.K = d.tower.width, .N = {d.tower.width}}; }},
    {.to = &T::v, .behind = true, .from = "vision_tower.layers.{l}.attn.v_proj.weight_scale", .ways = kGroups, .dims = kSquareGroups},
    {.to = &T::out, .from = "vision_tower.layers.{l}.attn.proj.weight_packed", .ways = kCodes4, .dims = kSquareHalf},
    {.to = &T::out, .behind = true, .from = "vision_tower.layers.{l}.attn.proj.weight_scale", .ways = kGroups, .dims = kSquareGroups},
    {.to = &T::out, .behind = true, .from = "vision_tower.layers.{l}.attn.proj.weight_min", .ways = kGroups, .dims = kSquareGroups},
    {.to = &T::up, .from = "vision_tower.layers.{l}.mlp.fc1.weight_packed", .ways = kCodes4,
     .dims = [](const img::Desc& d) { return half(d.tower.mlp, d.tower.width); }},
    {.to = &T::up, .behind = true, .from = "vision_tower.layers.{l}.mlp.fc1.weight_scale", .ways = kGroups, .dims = kUpGroups},
    {.to = &T::up, .behind = true, .from = "vision_tower.layers.{l}.mlp.fc1.weight_min", .ways = kGroups, .dims = kUpGroups},
    {.to = &T::down, .from = "vision_tower.layers.{l}.mlp.fc2.weight", .ways = kCodes8,
     .dims = [](const img::Desc& d) { return Sizes{.K = d.tower.mlp, .N = {d.tower.width}}; }},
    {.to = &T::down, .behind = true, .from = "vision_tower.layers.{l}.mlp.fc2.weight_scale", .ways = kGroups,
     .dims = [](const img::Desc& d) { return groups(d.tower.width, d.tower.mlp); }},
});
constexpr model::Check kModelFilled = loader::filled(kModel, "src/model/muse15/tower.cc");
static_assert(kModelFilled.ok, kModelFilled.error);
constexpr model::Check kLayerFilled = loader::filled(kLayer, "src/model/muse15/tower.cc");
static_assert(kLayerFilled.ok, kLayerFilled.error);

loader::Table table_of(Weights& w, const img::Desc& d, std::shared_ptr<const loader::Checkpoint> checkpoint) {
  loader::Table t = mqb::media_tower::table_over(std::move(checkpoint), {kTower, kAdapter, kProjection});
  w.layers.resize(d.tower.layers);
  t.add(w, kModel, d);
  for (uint32_t l = 0; l < d.tower.layers; ++l) t.add(w.layers[l], kLayer, d, l);
  t.close();
  return t;
}

// The scratch and, behind it, the tables of a picture's places the host works out.
struct Room {
  img::Scratch at;
  size_t taps, tap_weights, to_window, to_raster, places;
  Room(const TowerDesc& d, uint32_t patches) {
    const mqb::media_tower::ImageTower& t = d.tower;
    const uint32_t qkv = 3 * t.width;
    mqb::media_tower::Cut c;
    at = img::scratch(c, {.rows = patches, .hidden = t.width, .heads = t.heads, .head_dim = d.head(),
                          .x_least = size_t(mqb::media_tower::pad_n(patches / (t.merge * t.merge))) * d.merged(),
                          .slab = size_t(t.width) * std::max(t.mlp, qkv),
                          .sums = std::max({qkv, t.mlp, t.projector, d.out}),
                          .act = std::max(t.mlp, t.projector), .out = d.out,
                          .in = mqb::media_tower::pad_k(d.patch_dim())});
    const size_t n = size_t(patches) * 4;
    taps = c.take(n * 4);
    tap_weights = c.take(n * 4);
    to_window = c.take(n);
    to_raster = c.take(n);
    places = c.take(n * 2);
    at.bytes = c.off;
  }
};

// A picture's places: each patch's four taps of the position table (align_corners false, zeros outside it), the order
// of the patches window by window, the windows' patches, and each patch's (w + 1, h + 1) in that order.
struct Places {
  std::vector<uint32_t> taps, to_window, to_raster, wh;
  std::vector<float> tap_weights;
  std::vector<img::Segment> windows, all;

  void of(uint32_t grid_h, uint32_t grid_w, uint32_t pos_side) {
    const uint32_t n = grid_h * grid_w;
    all = {{0, n}};
    taps.resize(size_t(n) * 4);
    tap_weights.resize(size_t(n) * 4);
    const int32_t side = int32_t(pos_side);
    struct Axis {
      uint32_t at[2];
      float weight[2];
    };
    const auto axis = [&](uint32_t i, uint32_t size) {
      const float src = (float(i) + 0.5f) * float(side) / float(size) - 0.5f;
      Axis a{};
      for (int o = 0; o < 2; ++o) {
        const int32_t r = int32_t(std::floor(src)) + o;
        a.at[o] = uint32_t(std::clamp(r, 0, side - 1));
        a.weight[o] = r >= 0 && r < side ? std::max(0.0f, 1.0f - std::abs(src - float(r))) : 0.0f;
      }
      return a;
    };
    // the table is read with the grid's sides exchanged, as the model's own code does (grid_thw[:, [0, 2, 1]])
    for (uint32_t i = 0; i < n; ++i) {
      const Axis h = axis(i / grid_h, grid_w), w = axis(i % grid_h, grid_h);
      for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b) {
          taps[size_t(i) * 4 + a * 2 + b] = h.at[a] * pos_side + w.at[b];
          tap_weights[size_t(i) * 4 + a * 2 + b] = h.weight[a] * w.weight[b];
        }
    }
    to_window.clear();
    to_raster.resize(n);
    windows.clear();
    for (uint32_t y0 = 0; y0 < grid_h; y0 += pos_side)
      for (uint32_t x0 = 0; x0 < grid_w; x0 += pos_side) {
        const uint32_t first = uint32_t(to_window.size());
        for (uint32_t y = y0; y < std::min(y0 + pos_side, grid_h); ++y)
          for (uint32_t x = x0; x < std::min(x0 + pos_side, grid_w); ++x) {
            to_raster[y * grid_w + x] = uint32_t(to_window.size());
            to_window.push_back(y * grid_w + x);
          }
        windows.push_back({first, uint32_t(to_window.size()) - first});
      }
    wh.resize(size_t(n) * 2);
    for (uint32_t p = 0; p < n; ++p) {
      wh[size_t(p) * 2] = to_window[p] % grid_w + 1;
      wh[size_t(p) * 2 + 1] = to_window[p] / grid_w + 1;
    }
  }
  // The runs of neighbours in that order, by the raster row each starts at: a stage's rows back in raster order.
  std::vector<img::Segment> raster_runs() const {
    std::vector<img::Segment> runs;
    for (const uint32_t at : to_window)
      if (!runs.empty() && runs.back().first + runs.back().rows == at) ++runs.back().rows;
      else runs.push_back({at, 1});
    return runs;
  }
};

class Tower final : public img::Vit {
 public:
  Tower(l0::Context& card, const std::string& dir, const TowerDesc& d, uint32_t patches)
      : Vit(card, Room(d, patches).at, patches), d_(d), room_(d, patches) {
    load(table_of(w_, d_, loader::Checkpoint::open(dir)));
    for (const LayerWeights& a : w_.layers)
      layers_.push_back({.norm1 = a.norm1.as<uint16_t>(), .norm1_bias = a.norm1_bias.as<uint16_t>(),
                         .qkv_bias = a.qkv_bias.as<uint16_t>(), .out_bias = a.out_bias.as<uint16_t>(),
                         .norm2 = a.norm2.as<uint16_t>(), .norm2_bias = a.norm2_bias.as<uint16_t>(),
                         .up_bias = a.up_bias.as<uint16_t>(), .down_bias = a.down_bias.as<uint16_t>()});
  }

 private:
  // A packed linear into the slab, bf16 [K][pitch] from column `first` on.
  void unpack(img::Walk& w, const Packed& p, uint32_t first, uint32_t pitch) const {
    if (p.int4)
      w.cx.launch(w.kernel("media_tower_int4_int8", "media_tower_dequant_q4"), p.N / 32, p.K / 32, 1,
                  {PtrArg(p.codes), PtrArg(p.scale()), PtrArg(p.least()), PtrArg(w.slab()), arg_val(p.N), arg_val(p.K),
                   arg_val(first), arg_val(pitch)});
    else
      w.cx.launch(w.kernel("media_tower_int4_int8", "media_tower_dequant_i8"), p.N / 32, p.K / 32, 1,
                  {PtrArg(p.codes), PtrArg(p.scale()), PtrArg(w.slab()), arg_val(p.N), arg_val(p.K), arg_val(first),
                   arg_val(pitch)});
  }
  const uint16_t* unpacked(img::Walk& w, uint32_t l, Product p) const {
    const LayerWeights& a = w_.layers[l];
    const uint32_t H = d_.tower.width, I = d_.tower.mlp;
    const auto four = [](const Slot& s, uint32_t N, uint32_t K) { return Packed{s.as<uint8_t>(), N, K, true}; };
    const auto eight = [](const Slot& s, uint32_t N, uint32_t K) { return Packed{s.as<uint8_t>(), N, K, false}; };
    switch (p) {
      case Product::Qkv:
        unpack(w, four(a.q, H, H), 0, 3 * H);
        unpack(w, four(a.k, H, H), H, 3 * H);
        unpack(w, eight(a.v, H, H), 2 * H, 3 * H);
        break;
      case Product::Attention: unpack(w, four(a.out, H, H), 0, H); break;
      case Product::Up: unpack(w, four(a.up, I, H), 0, I); break;
      case Product::Down: unpack(w, eight(a.down, H, I), 0, H); break;
    }
    return w.slab();
  }

  void picture(const mqb::media_tower::Input& in, uint16_t* out, img::Walk& w, std::vector<Stage>* stages) override {
    const uint32_t n = in.grid.rows(), H = d_.tower.width;
    if (in.grid.t != 1) throw std::invalid_argument("vision tower: a picture is one frame");
    uint16_t *const x = w.x(), *const xn = w.xn();
    places_.of(in.grid.h, in.grid.w, d_.tower.positions);
    const auto table = [&](size_t off, const auto& v) { w.cx.copy(w.at(off), v.data(), v.size() * 4); };
    table(room_.taps, places_.taps);
    table(room_.tap_weights, places_.tap_weights);
    table(room_.to_window, places_.to_window);
    table(room_.to_raster, places_.to_raster);
    table(room_.places, places_.wh);

    // the patches with their places, normed, then window by window
    w.patches(in, w_.embed.as<uint16_t>(), H, [&](uint32_t r0, uint32_t r) {
      w.cx.launch(w.kernel("media_tower_int4_int8", "media_tower_pos_embed"), r, 1, 1,
                  {PtrArg(w.sums()), arg_val(H), PtrArg(w_.pos.as<uint16_t>()), PtrArg(w.at(room_.taps)),
                   PtrArg(w.at(room_.tap_weights)), PtrArg(x), arg_val(r0)});
    });
    w.norm(kNorm, x, xn, w_.pre.as<uint16_t>(), w_.pre_bias.as<uint16_t>(), n);
    w.keep(stages, "embed", xn, n, H);
    gather(w, xn, room_.to_window, x, n);

    const std::vector<img::Segment> runs = stages ? places_.raster_runs() : std::vector<img::Segment>{};
    const img::Body body{.hidden = H, .heads = d_.tower.heads, .head_dim = d_.head(), .mlp = d_.tower.mlp, .norm = kNorm,
                         .attention = "media_flash_attn_hd96", .queries = 32, .act = Epi::GeluErf, .add = Epi::Resid};
    w.layers(
        body, layers_, n, [&](uint32_t l, Product p) { return unpacked(w, l, p); },
        [&](const img::Layer& a, uint32_t r0, uint32_t r) {
          w.cx.launch(w.kernel("media_tower_int4_int8", "media_tower_qkv_rope"), r, 1, 1,
                      {PtrArg(w.sums()), arg_val(3 * H), PtrArg(a.qkv_bias), PtrArg(w_.inv_freq.as<uint16_t>()),
                       PtrArg(w.at(room_.places)), PtrArg(w.qkv()), arg_val(r0), arg_val(w.rows())});
        },
        [&](uint32_t l) { return std::span<const img::Segment>(d_.full_attn[l] ? places_.all : places_.windows); },
        [&](uint32_t l) {
          if (l % 12 == 0) w.keep(stages, "block" + std::to_string(l), x, n, H, runs);
          if (l + 1 == d_.tower.layers) w.keep(stages, "last", x, n, H, runs);
        });

    // back to raster order, the norm, four patches' channels interleaved into one row
    gather(w, x, room_.to_raster, xn, n);
    w.norm(kNorm, xn, w.qkv(), w_.post.as<uint16_t>(), w_.post_bias.as<uint16_t>(), n);
    const uint32_t tokens = in.out.rows(), proj = d_.tower.projector, text = d_.out;
    w.cx.launch(w.kernel("media_tower_int4_int8", "media_tower_pixel_shuffle"), tokens, 1, 1,
                {PtrArg(w.qkv()), PtrArg(x), arg_val(in.grid.w)});
    w.keep(stages, "tower", x, tokens, d_.merged());

    // the adapter, the projection and its norm; their linears have no bias
    w.chunks(tokens, [&](uint32_t r0, uint32_t r) {
      w.linear(x + size_t(r0) * d_.merged(), r, d_.merged(), w_.adapter1.as<uint16_t>(), proj, w_.zero.as<uint16_t>(),
               Epi::GeluErf, w.act());
      w.linear(w.act(), r, proj, w_.adapter2.as<uint16_t>(), proj, w_.zero.as<uint16_t>(), Epi::GeluErf, w.act());
      w.product(w.act(), r, proj, w_.project.as<uint16_t>(), text);
      w.cx.launch(w.kernel("media_tower_int4_int8", "media_tower_rms_norm"), r, 1, 1,
                  {PtrArg(w.sums()), arg_val(text), PtrArg(w.out()), arg_val(text), arg_val(d_.text_rms_eps)});
      w.deliver(out, r0, r, text);
    });
  }

  void gather(img::Walk& w, const uint16_t* from, size_t order, uint16_t* to, uint32_t n) const {
    w.cx.launch(w.kernel("media_tower_int4_int8", "media_tower_gather"), n, 1, 1, {PtrArg(from), PtrArg(w.at(order)), PtrArg(to)});
  }

  static constexpr const char* kNorm = "media_layer_norm_1536";
  TowerDesc d_;
  Weights w_;
  Room room_;
  std::vector<img::Layer> layers_;
  Places places_;   // the last picture's: its list copies them to the card
};

}  // namespace

TowerDesc tower_desc(const std::string& dir, const mqb::media_tower::ImageTower& t) {
  const Config v = Config::of(dir, kConfig), root = Config::root(dir);
  TowerDesc d;
  d.tower = t;
  v.text("model_type", kType);
  v.number("num_hidden_layers", t.layers);
  v.number("hidden_size", t.width);
  v.number("num_attention_heads", t.heads);
  v.number("intermediate_size", t.mlp);
  v.number("patch_size", t.patch);
  v.number("patch_temporal", t.temporal);
  v.number("merge_size", t.merge);
  v.number("pos_emb_height", t.positions);
  v.number("pos_emb_width", t.positions);
  v.number("layer_norm_eps", t.norm);
  v.text("hidden_act", "gelu");
  root.number("out_hidden_size", d.merged());
  root.number("projector_hidden_size", t.projector);
  root.text("projector_hidden_act", "gelu");
  d.out = 6656;
  if (const auto text = root.object("text_config")) {
    d.out = text->width("hidden_size", d.out);
    d.text_rms_eps = float(text->value("rms_norm_eps", d.text_rms_eps));
  }
  if (const auto rope = v.object("rope_parameters")) {
    rope->text("rope_type", "default");
    rope->number("rope_theta", t.theta);
  }
  const common::json::Value* types = v.find("layer_types");
  if (types == nullptr || !types->is_array() || types->arr().size() != t.layers)
    v.refuse("layer_types", "names no type for each of the " + std::to_string(t.layers) + " layers");
  for (const common::json::Value& type : types->arr()) {
    const std::string name = type.is_string() ? type.str() : "";
    if (name != "full_attention" && name != "window_attention")
      v.refuse("layer_types", "holds a layer_type \"" + name + "\" that is neither full_attention nor window_attention");
    d.full_attn.push_back(name == "full_attention");
  }
  return d;
}

bool has_tower(const std::string& dir) { return mqb::media_tower::holds_tower(dir, kConfig, kTower, kType); }

void check_tower_layout(const std::string& dir) {
  const loader::SafetensorsSet files(dir, loader::SafetensorsSet::Whole{});
  for (const auto& [name, dtype] : {std::pair<std::string, std::string>{"attn.q_proj.weight_packed", "U8"},
                                    {"attn.v_proj.weight", "I8"}, {"mlp.fc1.weight_packed", "U8"}, {"mlp.fc2.weight", "I8"}}) {
    const std::string full = std::string(kTower) + "layers.0." + name;
    const auto it = files.tensors().find(full);
    if (it == files.tensors().end()) throw std::runtime_error("vision tower: " + dir + " has no " + full + files.missing(full));
    if (it->second.dtype != dtype)
      throw std::runtime_error("vision tower: " + full + " is stored as " + it->second.dtype + ", the tower reads " + dtype);
  }
}

mqb::media_tower::Tower::Memory tower_memory(const TowerDesc& d, uint32_t patches) {
  Weights w;
  return {.weights = table_of(w, d, nullptr).bytes(loader::Place::Card), .scratch = Room(d, patches).at.bytes};
}

std::unique_ptr<mqb::media_tower::Tower> make_tower(l0::Context& card, const std::string& dir, const TowerDesc& d,
                                         uint32_t patches) {
  return std::make_unique<Tower>(card, dir, d, patches);
}

}  // namespace model::muse
