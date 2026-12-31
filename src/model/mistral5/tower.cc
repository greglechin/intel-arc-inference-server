#include "model/mistral5/tower.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "mqb/media_tower/config.h"
#include "mqb/media_tower/image/tower.h"
#include "mqb/media_tower/image/weights.h"

namespace model::mistral5 {
namespace {

namespace loader = mqb::loader;
using kernels::media::Epi;
using mqb::media_tower::Config;
using mqb::media_tower::kTurned, mqb::media_tower::turned, mqb::media_tower::pad_k, mqb::media_tower::pad_n;

constexpr const char *kConfig = "vision_encoder", *kTensors = "vision_encoder.";

struct Layer {
  loader::Slot norm1, qkv, out, norm2, up, down;
  const uint16_t* of(img::Product p) const {
    return (p == img::Product::Qkv ? qkv : p == img::Product::Attention ? out : p == img::Product::Up ? up : down).as<uint16_t>();
  }
};
struct Weights {
  loader::Slot embed, frequencies, zero, pre, post, merge, project1, project2;
  std::vector<Layer> layers;
};
using L = img::Line<Weights>;
constexpr std::array kModel = std::to_array<L>({
    img::patches_line(&Weights::embed, "vision_encoder.patch_conv"),
    // theta^(-2 i / head), i even for a patch's row, then i odd for its column
    {.to = &Weights::frequencies, .bytes_of = [](const TowerDesc& d) { return size_t(d.head() / 2) * 4; },
     .made = [](const TowerDesc& d, const loader::Named&, std::span<std::byte> to) {
       auto* const f = reinterpret_cast<float*>(to.data());
       const uint32_t axis = d.head() / 4;
       for (uint32_t j = 0; j < 2 * axis; ++j)
         f[j] = 1.0f / std::pow(float(d.tower.theta), float(2 * (2 * (j % axis) + j / axis)) / float(d.head()));
     }},
    // the bias of every product: there is none, and the queries', keys' and values' is the widest
    {.to = &Weights::zero, .bytes_of = [](const TowerDesc& d) { return size_t(std::max(3 * d.tower.width, d.out)) * 2; },
     .made = [](const TowerDesc&, const loader::Named&, std::span<std::byte> to) { std::memset(to.data(), 0, to.size()); }},
    img::width_line(&Weights::pre, "vision_encoder.ln_pre"),
    img::width_line(&Weights::post, "pre_mm_projector_norm"),
    // The release's merger reads a channel's four patches side by side; the rows here lie patch behind patch, so its
    // columns are put in that order. Turned as every product: [inputs][outputs].
    {.to = &Weights::merge, .from = "patch_merger.merging_layer.weight",
     .bytes_of = [](const TowerDesc& d) { return size_t(pad_k(d.merged())) * pad_n(d.tower.width) * 2; },
     .made = [](const TowerDesc& d, const loader::Named& c, std::span<std::byte> to) {
       const uint32_t H = d.tower.width, K = d.merged(), four = d.tower.merge * d.tower.merge;
       const auto* const from = reinterpret_cast<const uint16_t*>(c.tensor("patch_merger.merging_layer.weight", "BF16", uint64_t(H) * K));
       auto* const w = reinterpret_cast<uint16_t*>(to.data());
       for (uint32_t n = 0; n < H; ++n)
         for (uint32_t h = 0; h < H; ++h)
           for (uint32_t p = 0; p < four; ++p) w[(size_t(p) * H + h) * H + n] = from[size_t(n) * K + h * four + p];
     }},
    {.to = &Weights::project1, .from = "vision_language_adapter.w_in", .ways = kTurned,
     .dims = [](const TowerDesc& d) { return turned(d.tower.width, {d.tower.projector}); }},
    {.to = &Weights::project2, .from = "vision_language_adapter.w_out", .ways = kTurned,
     .dims = [](const TowerDesc& d) { return turned(d.tower.projector, {d.out}); }},
});
constexpr std::array kLayer = std::to_array<img::Line<Layer>>({
    img::width_line(&Layer::norm1, "vision_encoder.transformer.layers.{l}.attention_norm"),
    {.to = &Layer::qkv, .from = "vision_encoder.transformer.layers.{l}.attention.wq|wk|wv", .ways = kTurned,
     .dims = [](const TowerDesc& d) { return turned(d.tower.width, {d.tower.width, d.tower.width, d.tower.width}); }},
    {.to = &Layer::out, .from = "vision_encoder.transformer.layers.{l}.attention.wo", .ways = kTurned,
     .dims = [](const TowerDesc& d) { return turned(d.tower.width, {d.tower.width}); }},
    img::width_line(&Layer::norm2, "vision_encoder.transformer.layers.{l}.ffn_norm"),
    // the gate, then what it multiplies
    {.to = &Layer::up, .from = "vision_encoder.transformer.layers.{l}.feed_forward.w1|w3", .ways = kTurned,
     .dims = [](const TowerDesc& d) { return turned(d.tower.width, {d.tower.mlp, d.tower.mlp}); }},
    {.to = &Layer::down, .from = "vision_encoder.transformer.layers.{l}.feed_forward.w2", .ways = kTurned,
     .dims = [](const TowerDesc& d) { return turned(d.tower.mlp, {d.tower.width}); }},
});
constexpr model::Check kModelFilled = loader::filled(kModel, "src/model/mistral5/tower.cc");
static_assert(kModelFilled.ok, kModelFilled.error);
constexpr model::Check kLayerFilled = loader::filled(kLayer, "src/model/mistral5/tower.cc");
static_assert(kLayerFilled.ok, kLayerFilled.error);
static_assert(kTowerBuilt.width % 256 == 0);   // the merger's outputs are whole tiles

loader::Table table_of(Weights& w, const TowerDesc& d, std::shared_ptr<const loader::Checkpoint> checkpoint) {
  loader::Table t = mqb::media_tower::table_over(std::move(checkpoint), {kTensors, "pre_mm_projector_norm.", "patch_merger.", "vision_language_adapter."});
  w.layers.resize(d.tower.layers);
  t.add(w, kModel, d);
  for (uint32_t l = 0; l < d.tower.layers; ++l) t.add(w.layers[l], kLayer, d, l);
  t.close();
  return t;
}

img::Scratch room(const TowerDesc& d, uint32_t patches) {
  const mqb::media_tower::ImageTower& t = d.tower;
  mqb::media_tower::Cut c;
  // the merger reads the last norm's rows four as one, up to the 256-row tile past the last
  return img::scratch(c, {.rows = patches, .hidden = t.width, .heads = t.heads, .head_dim = d.head(),
                          .xn_least = size_t(pad_n(patches / (t.merge * t.merge))) * d.merged(),
                          .sums = std::max({pad_n(3 * t.width), pad_n(kernels::media::epi_sums(Epi::GatedSilu, t.mlp)), pad_n(t.projector), pad_n(d.out)}),
                          .act = std::max({t.mlp, t.width, t.projector}), .out = d.out, .in = pad_k(d.patch_dim())});
}

class Tower final : public img::Vit {
 public:
  Tower(l0::Context& card, const std::string& dir, const TowerDesc& d, uint32_t patches) : Vit(card, room(d, patches), patches), d_(d) {
    load(table_of(w_, d_, loader::Checkpoint::open(dir)));
    const auto* const zero = w_.zero.as<uint16_t>();
    for (const Layer& l : w_.layers)
      layers_.push_back({.norm1 = l.norm1.as<uint16_t>(), .norm1_bias = zero, .qkv_bias = zero, .out_bias = zero,
                         .norm2 = l.norm2.as<uint16_t>(), .norm2_bias = zero, .up_bias = zero, .down_bias = zero});
  }

 private:
  void picture(const mqb::media_tower::Input& in, uint16_t* out, img::Walk& w, std::vector<Stage>* stages) override {
    if (in.grid.t != 1) throw std::invalid_argument("vision tower: a picture is one frame");
    const uint32_t H = d_.tower.width, h = in.grid.h, wide = in.grid.w, rows = in.grid.rows();
    const auto* const zero = w_.zero.as<uint16_t>();
    w.patches(in, w_.embed.as<uint16_t>(), H, [&](uint32_t r0, uint32_t r) { w.finish(Epi::Bias, r, H, zero, w.xn() + size_t(r0) * H); });
    w.norm(kNorm, w.xn(), w.x(), w_.pre.as<uint16_t>(), zero, rows);
    w.keep(stages, "embed", w.x(), rows, H);

    const img::Body body{.hidden = H, .heads = d_.tower.heads, .head_dim = d_.head(), .mlp = d_.tower.mlp, .norm = kNorm,
                         .attention = "media_flash_attn_hd128", .queries = 32, .act = Epi::GatedSilu, .add = Epi::Resid};
    const img::Segment whole[]{{0, rows}};
    w.layers(
        body, layers_, rows, [&](uint32_t l, img::Product p) { return w_.layers[l].of(p); },
        [&](const img::Layer& a, uint32_t r0, uint32_t r) {
          w.rotate("media_qkv_rows_first", H, a.qkv_bias, w_.frequencies.as<uint16_t>(), r0, r, h, wide);
        },
        [&](uint32_t) { return std::span<const img::Segment>(whole); },
        [&](uint32_t l) {
          if (l == 0) w.keep(stages, "block0", w.x(), rows, H);
        });
    w.keep(stages, "last", w.x(), rows, H);

    w.norm(kNorm, w.x(), w.xn(), w_.post.as<uint16_t>(), zero, rows);
    const uint32_t merged = d_.merged(), inner = d_.tower.projector;
    w.chunks(in.out.rows(), [&](uint32_t r0, uint32_t r) {
      w.linear(w.xn() + size_t(r0) * merged, r, merged, w_.merge.as<uint16_t>(), H, zero, Epi::Bias, w.act());
      w.linear(w.act(), r, H, w_.project1.as<uint16_t>(), inner, zero, Epi::GeluTanh, w.act());
      w.linear(w.act(), r, inner, w_.project2.as<uint16_t>(), d_.out, zero, Epi::Bias, w.out());
      w.deliver(out, r0, r, d_.out);
    });
  }

  static constexpr const char* kNorm = "media_rms_norm_2048";
  TowerDesc d_;
  Weights w_;
  std::vector<img::Layer> layers_;
};

}  // namespace

TowerDesc tower_desc(const std::string& dir, const mqb::media_tower::ImageTower& t) {
  const Config v = Config::of(dir, kConfig);
  v.number("num_hidden_layers", t.layers);
  v.number("hidden_size", t.width);
  v.number("num_attention_heads", t.heads);
  v.number("intermediate_size", t.mlp);
  v.number("patch_size", t.patch);
  v.number("spatial_merge_size", t.merge);
  v.number("num_channels", TowerDesc::kChannels);
  v.number("rope_theta", t.theta);
  // A key the release leaves out counts as built for. Where the makers' default is another (no merge, an adapter bias),
  // the tensors differ too, and the table refuses the checkpoint by their names.
  v.text("mm_projector_id", "patch_merge");
  v.flag("add_pre_mm_projector_layer_norm", true);
  v.flag("adapter_bias", false);
  v.flag("projector_gelu_tanh_approximate", true);
  Config::root(dir).number("dim", t.projector);   // the adapter is as wide as the text model, inside and out
  return {.tower = t, .out = t.projector};
}

bool has_tower(const std::string& dir) { return mqb::media_tower::holds_tower(dir, kConfig, kTensors); }

mqb::media_tower::Tower::Memory tower_memory(const TowerDesc& d, uint32_t patches) {
  Weights w;
  return {.weights = table_of(w, d, nullptr).bytes(loader::Place::Card), .scratch = room(d, patches).bytes};
}

std::unique_ptr<mqb::media_tower::Tower> make_tower(l0::Context& card, const std::string& dir, const TowerDesc& d, uint32_t patches) {
  return std::make_unique<Tower>(card, dir, d, patches);
}

}  // namespace model::mistral5
