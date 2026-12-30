#include "kernels/media/kernels.h"
#include "model/inkling2/tower.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/bf16.h"
#include "mqb/media_tower/config.h"
#include "mqb/media_tower/image/tower.h"
#include "mqb/media_tower/image/weights.h"

namespace model::inkling2 {
namespace {

namespace loader = mqb::loader;
using kernels::media::Epi;
using mqb::media_tower::Config;
using mqb::media_tower::kTurned, mqb::media_tower::turned;

constexpr const char *kConfig = "vision_config", *kTensors = "model.visual.";
constexpr const char* kType = "inkling2_vision";

struct Layer : img::DenseLayer {
  loader::Slot scale1, scale2;   // on both residual adds
};
struct Weights {
  loader::Slot embed, pos, inv_freq, zero, first, pre, pre_bias, project1, project2;
  std::vector<Layer> layers;
};
using L = img::Line<Weights>;
constexpr std::array kModel = std::to_array<L>({
    img::patches_line(&Weights::embed, "visual.backbone.embeddings.patch_embedding"),
    img::positions_line(&Weights::pos, "visual.backbone.embeddings.position_embedding"),
    img::frequencies_line(&Weights::inv_freq),
    img::zeros_line(&Weights::zero),
    // the class token's row: class_embedding + cls_position_embedding, rounded to bf16
    {.to = &Weights::first, .from = "visual.backbone.embeddings.class_embedding|cls_position_embedding",
     .bytes_of = [](const TowerDesc& d) { return size_t(d.tower.width) * 2; },
     .made = [](const TowerDesc& d, const loader::Named& c, std::span<std::byte> to) {
       const auto row = [&](const char* name) {
         return reinterpret_cast<const uint16_t*>(c.tensor(std::string("visual.backbone.embeddings.") + name, "BF16", d.tower.width));
       };
       const uint16_t *const token = row("class_embedding"), *const place = row("cls_position_embedding");
       auto* const out = reinterpret_cast<uint16_t*>(to.data());
       for (uint32_t i = 0; i < d.tower.width; ++i)
         out[i] = common::f32_to_bf16(common::bf16_to_f32(token[i]) + common::bf16_to_f32(place[i]));
     }},
    img::width_line(&Weights::pre, "visual.backbone.ln_pre"),
    img::width_line(&Weights::pre_bias, "visual.backbone.ln_pre.bias"),
    {.to = &Weights::project1, .from = "visual.proj_in", .ways = kTurned,
     .dims = [](const TowerDesc& d) { return turned(d.merged(), {d.tower.projector}); }},
    {.to = &Weights::project2, .from = "visual.proj_out", .ways = kTurned,
     .dims = [](const TowerDesc& d) { return turned(d.tower.projector, {d.out}); }},
});
constexpr std::array kDense = img::dense_layer({
    .norm1 = "visual.backbone.layers.{l}.ln_1", .norm1_bias = "visual.backbone.layers.{l}.ln_1.bias",
    .qkv = "visual.backbone.layers.{l}.self_attn.q_proj|k_proj|v_proj",
    .qkv_bias = {"visual.backbone.layers.{l}.self_attn.q_proj.bias", "visual.backbone.layers.{l}.self_attn.k_proj.bias",
                 "visual.backbone.layers.{l}.self_attn.v_proj.bias"},
    .out = "visual.backbone.layers.{l}.self_attn.out_proj", .out_bias = "visual.backbone.layers.{l}.self_attn.out_proj.bias",
    .norm2 = "visual.backbone.layers.{l}.ln_2", .norm2_bias = "visual.backbone.layers.{l}.ln_2.bias",
    .up = "visual.backbone.layers.{l}.mlp.c_fc", .up_bias = "visual.backbone.layers.{l}.mlp.c_fc.bias",
    .down = "visual.backbone.layers.{l}.mlp.c_proj", .down_bias = "visual.backbone.layers.{l}.mlp.c_proj.bias"});
constexpr std::array kScales = std::to_array<img::Line<Layer>>({
    img::width_line(&Layer::scale1, "visual.backbone.layers.{l}.ls_1.gamma"),
    img::width_line(&Layer::scale2, "visual.backbone.layers.{l}.ls_2.gamma"),
});
constexpr model::Check kModelFilled = loader::filled(kModel, "src/model/inkling2/tower.cc");
static_assert(kModelFilled.ok, kModelFilled.error);
constexpr model::Check kDenseFilled = loader::filled(kDense, "src/model/inkling2/tower.cc");
static_assert(kDenseFilled.ok, kDenseFilled.error);
constexpr model::Check kScalesFilled = loader::filled(kScales, "src/model/inkling2/tower.cc");
static_assert(kScalesFilled.ok, kScalesFilled.error);

loader::Table table_of(Weights& w, const TowerDesc& d, std::shared_ptr<const loader::Checkpoint> checkpoint) {
  loader::Table t = mqb::media_tower::table_over(std::move(checkpoint), {kTensors});
  w.layers.resize(d.tower.layers);
  t.add(w, kModel, d);
  for (uint32_t l = 0; l < d.tower.layers; ++l) {
    t.add(static_cast<img::DenseLayer&>(w.layers[l]), kDense, d, l);
    t.add(w.layers[l], kScales, d, l);
  }
  t.close();
  return t;
}

img::Scratch room(const TowerDesc& d, uint32_t patches) {
  using mqb::media_tower::pad_k, mqb::media_tower::pad_n;
  const mqb::media_tower::ImageTower& t = d.tower;
  mqb::media_tower::Cut c;
  // the projector reads the residual's patch rows (from row 1) four as one, up to the 256-row tile past the last
  return img::scratch(c, {.rows = patches + 1, .hidden = t.width, .heads = t.heads, .head_dim = d.head(),
                          .x_least = t.width + size_t(pad_n(patches / (t.merge * t.merge))) * d.merged(),
                          .sums = std::max({pad_n(3 * t.width), pad_n(t.mlp), pad_n(t.projector), pad_n(d.out)}),
                          .act = std::max(t.mlp, t.projector), .out = d.out, .in = pad_k(d.patch_dim())});
}

class Tower final : public img::Vit {
 public:
  Tower(l0::Context& card, const std::string& dir, const TowerDesc& d, uint32_t patches)
      : Vit(card, room(d, patches), patches), d_(d) {
    load(table_of(w_, d_, loader::Checkpoint::open(dir)));
    for (const Layer& l : w_.layers) {
      layers_.push_back(l.vectors());
      layers_.back().scale1 = l.scale1.as<uint16_t>();
      layers_.back().scale2 = l.scale2.as<uint16_t>();
    }
  }

 private:
  void picture(const mqb::media_tower::Input& in, uint16_t* out, img::Walk& w, std::vector<Stage>* stages) override {
    if (in.grid.t != 1) throw std::invalid_argument("vision tower: a picture is one frame");
    const uint32_t H = d_.tower.width, h = in.grid.h, wide = in.grid.w, rows = in.grid.rows() + 1;
    // the class token's row, then the patches with their places as rows 1 .. n; the norm makes the residual of them
    w.cx.copy(w.xn(), w_.first.ptr(), size_t(H) * 2);
    w.patches(in, w_.embed.as<uint16_t>(), H, [&](uint32_t r0, uint32_t r) {
      w.embed("media_embed_halfpix", H, w_.zero.as<uint16_t>(), w_.pos.as<uint16_t>(), w.xn(), r0, r, h, wide);
    });
    w.norm(kNorm, w.xn(), w.x(), w_.pre.as<uint16_t>(), w_.pre_bias.as<uint16_t>(), rows);

    const img::Body body{.hidden = H, .heads = d_.tower.heads, .head_dim = d_.head(), .mlp = d_.tower.mlp, .norm = kNorm,
                         .attention = "media_flash_attn_hd64", .queries = kernels::media::kFlashQueries,
                         .act = Epi::GeluErf, .add = Epi::ResidScaled};
    const img::Segment whole[]{{0, rows}};   // the picture is one segment, the class token first
    w.layers(
        body, layers_, rows, [&](uint32_t l, img::Product p) { return w_.layers[l].of(p); },
        [&](const img::Layer& a, uint32_t r0, uint32_t r) {
          w.rotate("media_qkv_pairs", H, a.qkv_bias, w_.inv_freq.as<uint16_t>(), r0, r, h, wide);
        },
        [&](uint32_t) { return std::span<const img::Segment>(whole); }, [](uint32_t) {});
    w.keep(stages, "last", w.x(), rows, H);

    // the projector: the patch rows of the residual (no final norm), four consecutive patches as one row; no bias
    const uint32_t mw = d_.merged();
    w.chunks(in.out.rows(), [&](uint32_t r0, uint32_t r) {
      w.linear(w.x() + H + size_t(r0) * mw, r, mw, w_.project1.as<uint16_t>(), d_.tower.projector, w_.zero.as<uint16_t>(), Epi::GeluErf,
               w.act());
      w.linear(w.act(), r, d_.tower.projector, w_.project2.as<uint16_t>(), d_.out, w_.zero.as<uint16_t>(), Epi::Bias, w.out());
      w.deliver(out, r0, r, d_.out);
    });
  }

  static constexpr const char* kNorm = "media_layer_norm_1024";
  TowerDesc d_;
  Weights w_;
  std::vector<img::Layer> layers_;
};

}  // namespace

TowerDesc tower_desc(const std::string& dir, const mqb::media_tower::ImageTower& t) {
  const Config v = Config::of(dir, kConfig);
  v.text("model_type", kType);
  v.number("num_hidden_layers", t.layers);
  v.number("hidden_size", t.width);
  v.number("num_attention_heads", t.heads);
  v.number("mlp_ratio", double(t.mlp) / t.width);
  v.number("intermediate_size", t.mlp);
  v.number("native_patch_size", t.patch);
  v.number("patch_size", t.patch);
  v.number("adapter_merge_size", t.merge);
  v.number("spatial_merge_size", t.merge);
  v.number("num_channels", TowerDesc::kChannels);
  v.number("posemb_grid_size", t.positions);
  v.number("projection_hidden_dim", t.projector);
  v.number("layer_norm_eps", t.norm);
  v.text("hidden_act", "gelu");
  v.flag("projector_bias", false);
  if (const auto rope = v.object("rope_parameters")) {
    rope->text("rope_type", "axial");
    rope->number("rope_theta", t.theta);
  }
  return {.tower = t, .out = v.width("text_hidden_size", 4608)};
}

bool has_tower(const std::string& dir) { return mqb::media_tower::holds_tower(dir, kConfig, kTensors, kType); }

mqb::media_tower::Tower::Memory tower_memory(const TowerDesc& d, uint32_t patches) {
  Weights w;
  return {.weights = table_of(w, d, nullptr).bytes(loader::Place::Card), .scratch = room(d, patches).bytes};
}

std::unique_ptr<mqb::media_tower::Tower> make_tower(l0::Context& card, const std::string& dir, const TowerDesc& d,
                                         uint32_t patches) {
  return std::make_unique<Tower>(card, dir, d, patches);
}

}  // namespace model::inkling2
