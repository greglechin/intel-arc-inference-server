#include "kernels/media/kernels.h"
#include "model/qwen_vision/tower.h"

#include <algorithm>
#include <format>
#include <stdexcept>
#include <utility>
#include <vector>

#include "common/json.h"
#include "mqb/media_tower/config.h"
#include "mqb/media_tower/image/tower.h"
#include "mqb/media_tower/image/weights.h"

namespace model::qwen_vision {
namespace {

namespace loader = mqb::loader;
using kernels::media::Epi;
using mqb::media_tower::Config;
using mqb::media_tower::kAsStored, mqb::media_tower::kTurned, mqb::media_tower::turned, mqb::media_tower::vector_of;

constexpr const char* kConfig = "vision_config";
constexpr const char* kTensors = "model.visual.";

struct Weights {
  loader::Slot embed, embed_bias, pos, inv_freq, norm, norm_bias, merge1, merge1_bias, merge2, merge2_bias;
  std::vector<img::DenseLayer> layers;
};
using L = img::Line<Weights>;
// The merger's norm is each patch's; its products read the merged patches as one row.
constexpr std::array kModel = std::to_array<L>({
    img::patches_line(&Weights::embed, "visual.patch_embed.proj"),   // stored as a Conv3d
    img::width_line(&Weights::embed_bias, "visual.patch_embed.proj.bias"),
    img::positions_line(&Weights::pos, "visual.pos_embed"),
    img::frequencies_line(&Weights::inv_freq),
    img::width_line(&Weights::norm, "visual.merger.norm"),
    img::width_line(&Weights::norm_bias, "visual.merger.norm.bias"),
    {.to = &Weights::merge1, .from = "visual.merger.linear_fc1", .ways = kTurned,
     .dims = [](const TowerDesc& d) { return turned(d.merged(), {d.merged()}); }},
    {.to = &Weights::merge1_bias, .from = "visual.merger.linear_fc1.bias", .ways = kAsStored,
     .dims = [](const TowerDesc& d) { return vector_of(d.merged()); }},
    {.to = &Weights::merge2, .from = "visual.merger.linear_fc2", .ways = kTurned,
     .dims = [](const TowerDesc& d) { return turned(d.merged(), {d.out}); }},
    {.to = &Weights::merge2_bias, .from = "visual.merger.linear_fc2.bias", .ways = kAsStored,
     .dims = [](const TowerDesc& d) { return vector_of(d.out); }},
});
constexpr std::array kLayer = img::dense_layer({
    .norm1 = "visual.blocks.{l}.norm1", .norm1_bias = "visual.blocks.{l}.norm1.bias", .qkv = "visual.blocks.{l}.attn.qkv",
    .qkv_bias = {"visual.blocks.{l}.attn.qkv.bias"}, .out = "visual.blocks.{l}.attn.proj",
    .out_bias = "visual.blocks.{l}.attn.proj.bias", .norm2 = "visual.blocks.{l}.norm2",
    .norm2_bias = "visual.blocks.{l}.norm2.bias", .up = "visual.blocks.{l}.mlp.linear_fc1",
    .up_bias = "visual.blocks.{l}.mlp.linear_fc1.bias", .down = "visual.blocks.{l}.mlp.linear_fc2",
    .down_bias = "visual.blocks.{l}.mlp.linear_fc2.bias"});
constexpr model::Check kModelFilled = loader::filled(kModel, "src/model/qwen_vision/tower.cc");
static_assert(kModelFilled.ok, kModelFilled.error);
constexpr model::Check kLayerFilled = loader::filled(kLayer, "src/model/qwen_vision/tower.cc");
static_assert(kLayerFilled.ok, kLayerFilled.error);

loader::Table table_of(Weights& w, const TowerDesc& d, std::shared_ptr<const loader::Checkpoint> checkpoint) {
  loader::Table t = mqb::media_tower::table_over(std::move(checkpoint), {kTensors});
  w.layers.resize(d.tower.layers);
  t.add(w, kModel, d);
  for (uint32_t l = 0; l < d.tower.layers; ++l) t.add(w.layers[l], kLayer, d, l);
  t.close();
  return t;
}

img::Scratch room(const TowerDesc& d, uint32_t patches) {
  using mqb::media_tower::pad_k, mqb::media_tower::pad_n;
  const mqb::media_tower::ImageTower& t = d.tower;
  const uint32_t mw = d.merged();
  mqb::media_tower::Cut c;
  // the merger reads the norm's output four patches as one row, up to the 256-row tile past the last
  return img::scratch(c, {.rows = patches, .hidden = t.width, .heads = t.heads, .head_dim = d.head(),
                          .xn_least = size_t(pad_n(patches / (t.merge * t.merge))) * mw,
                          .sums = std::max({pad_n(3 * t.width), pad_n(t.mlp), pad_n(mw), pad_n(d.out)}),
                          .act = std::max(pad_k(t.mlp), mw), .out = d.out, .in = pad_k(d.patch_dim())});
}

class Tower final : public img::Vit {
 public:
  Tower(l0::Context& card, const std::string& dir, const TowerDesc& d, uint32_t patches)
      : Vit(card, room(d, patches), patches), d_(d) {
    load(table_of(w_, d_, loader::Checkpoint::open(dir)));
    for (const img::DenseLayer& l : w_.layers) layers_.push_back(l.vectors());
  }

 private:
  void picture(const mqb::media_tower::Input& in, uint16_t* out, img::Walk& w, std::vector<Stage>* stages) override {
    const uint32_t n = in.grid.rows(), H = d_.tower.width, h = in.grid.h, wide = in.grid.w;
    w.patches(in, w_.embed.as<uint16_t>(), H, [&](uint32_t r0, uint32_t r) {
      w.embed("media_embed", H, w_.embed_bias.as<uint16_t>(), w_.pos.as<uint16_t>(), w.x(), r0, r, h, wide);
    });

    // fc1's columns past its 4,304 have zero weights and a zero bias: GELU leaves exact zeros there for fc2 to read
    const img::Body body{.hidden = H, .heads = d_.tower.heads, .head_dim = d_.head(),
                         .mlp = mqb::media_tower::pad_k(d_.tower.mlp), .norm = "media_layer_norm", .attention = "media_flash_attn",
                         .queries = kernels::media::kFlashQueries, .act = Epi::GeluTanh, .add = Epi::Resid};
    std::vector<img::Segment> frames;   // each is attended on its own
    for (uint32_t f = 0; f < in.grid.t; ++f) frames.push_back({f * h * wide, h * wide});
    w.layers(
        body, layers_, n, [&](uint32_t l, img::Product p) { return w_.layers[l].of(p); },
        [&](const img::Layer& a, uint32_t r0, uint32_t r) {
          w.rotate("media_qkv", H, a.qkv_bias, w_.inv_freq.as<uint16_t>(), r0, r, h, wide);
        },
        [&](uint32_t) { return std::span<const img::Segment>(frames); }, [](uint32_t) {});
    w.keep(stages, "last", w.x(), n, H);

    // the merger: the norm of each patch, four consecutive patches as one row
    const uint32_t mw = d_.merged();
    w.norm("media_layer_norm", w.x(), w.xn(), w_.norm.as<uint16_t>(), w_.norm_bias.as<uint16_t>(), n);
    w.chunks(in.out.rows(), [&](uint32_t r0, uint32_t r) {
      w.linear(w.xn() + size_t(r0) * mw, r, mw, w_.merge1.as<uint16_t>(), mw, w_.merge1_bias.as<uint16_t>(), Epi::GeluErf,
               w.act());
      w.linear(w.act(), r, mw, w_.merge2.as<uint16_t>(), d_.out, w_.merge2_bias.as<uint16_t>(), Epi::Bias, w.out());
      w.deliver(out, r0, r, d_.out);
    });
  }

  TowerDesc d_;
  Weights w_;
  std::vector<img::Layer> layers_;
};

}  // namespace

TowerDesc tower_desc(const std::string& dir, const mqb::media_tower::ImageTower& t) {
  const Config v = Config::of(dir, kConfig);
  v.number("depth", t.layers);
  v.number("hidden_size", t.width);
  v.number("num_heads", t.heads);
  v.number("intermediate_size", t.mlp);
  v.number("patch_size", t.patch);
  v.number("temporal_patch_size", t.temporal);
  v.number("spatial_merge_size", t.merge);
  v.number("in_channels", TowerDesc::kChannels);
  v.number("num_position_embeddings", double(t.positions) * t.positions);
  v.text("hidden_act", "gelu_pytorch_tanh");
  if (const common::json::Value* a = v.find("deepstack_visual_indexes");
      a != nullptr && (!a->is_array() || !a->arr().empty()))
    v.refuse("deepstack_visual_indexes", "is not empty; the vision tower does not feed intermediate layers to the text "
                                         "model");
  if (const auto rope = v.object("rope_parameters")) {
    rope->text("rope_type", "axial");
    rope->number("rope_theta", t.theta);
  }
  return {.tower = t, .out = v.width("out_hidden_size", 2048)};
}

bool has_tower(const std::string& dir) { return mqb::media_tower::holds_tower(dir, kConfig, kTensors); }

void check_mrope(const std::string& dir) {
  const Config root = Config::root(dir);
  const auto text = root.object("text_config");
  const auto& want = kernels::media::kMropeSection;
  for (const char* key : {"rope_parameters", "rope_scaling"}) {
    const auto rope = (text ? *text : root).object(key);
    if (!rope) continue;
    if (const common::json::Value* s = rope->find("mrope_section"); s != nullptr) {
      std::string got;
      if (s->is_array())
        for (const common::json::Value& v : s->arr())
          got += (got.empty() ? "[" : ", ") + (v.is_number() ? std::format("{}", v.num()) : "no number");
      got += "]";
      if (const std::string built = std::format("[{}, {}, {}]", want[0], want[1], want[2]); got != built)
        rope->refuse("mrope_section", std::format("is {}, the M-RoPE kernels are built for {} (MROPE_H_END {}, "
                                                  "MROPE_W_END {}); a picture's rows would take other positions", got,
                                                  built, kernels::media::kMropeHEnd, kernels::media::kMropeWEnd));
    }
    rope->flag("mrope_interleaved", true);
  }
}

mqb::media_tower::Tower::Memory tower_memory(const TowerDesc& d, uint32_t patches) {
  Weights w;
  return {.weights = table_of(w, d, nullptr).bytes(loader::Place::Card), .scratch = room(d, patches).bytes};
}

std::unique_ptr<mqb::media_tower::Tower> make_tower(l0::Context& card, const std::string& dir, const TowerDesc& d,
                                         uint32_t patches) {
  return std::make_unique<Tower>(card, dir, d, patches);
}

}  // namespace model::qwen_vision
