#include "mqb/speculation/kinds/dflash/tensors.h"

#include <array>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string_view>

#include "common/bf16.h"
#include "mqb/loader/encodings/gptq.h"

namespace mqb::speculation::dflash {
namespace {
using mqb::loader::Cut, mqb::loader::Encoding, mqb::loader::Form, mqb::loader::Line, mqb::loader::Making, mqb::loader::Share,
    mqb::loader::Split, mqb::loader::Way;
using Sizes = mqb::loader::Dims;

struct Of {
  const DFlashDesc* d = nullptr;   // the whole drafter
  uint32_t layer = 0;
};
using LayerLine = Line<LayerWeights, Of>;
using ModelLine = Line<Weights, Of>;

constexpr Way kInt8[] = {{.in = Encoding::Plain, .out = Form::Int8Rows, .making = Making::Int8Row}};
constexpr Way kInt4[] = {{.in = Encoding::Gptq, .out = Form::Tiles},
                         {.in = Encoding::Plain, .out = Form::Tiles, .making = Making::RtnInt4}};   // a linear the export left bf16
constexpr Way kFq4[] = {{.in = Encoding::Fq4, .out = Form::Fq4Columns}};
constexpr Way kBf16[] = {{.in = Encoding::Plain, .out = Form::Bf16Tiles}};
constexpr Way kTurned[] = {{.in = Encoding::Plain, .out = Form::Bf16Turned}};
constexpr Way kRaw[] = {{.in = Encoding::Plain, .out = Form::Raw}};
constexpr Way kWiden[] = {{.in = Encoding::Plain, .out = Form::F32, .making = Making::Widen}};

using When = bool (*)(const Of&);
constexpr When kConv = [](const Of& o) { return o.d->v2(); };
constexpr When kBridge = [](const Of& o) { return o.d->dspine(); };

constexpr auto kHidden = [](const Of& o) { return Sizes{.K = o.d->hidden, .N = {1}}; };
constexpr auto kKproj = [](const Of& o) { return Sizes{.K = o.d->hidden, .N = {o.d->kproj_n()}}; };
constexpr auto kBase = [](const Of& o) { return Sizes{.K = o.d->hidden, .N = {2 * o.d->conv_taps}}; };
constexpr auto kBook = [](const Of& o) { return Sizes{.K = o.d->sel_rank, .N = {o.d->vocab}}; };

// A layer's linears; `conv`: the ways its kernel projections lie in.
template <const auto& ways, const auto& conv>
constexpr std::array kLinears = std::to_array<LayerLine>({
    {.to = &LayerWeights::qkv, .from = "layers.{l}.self_attn.q_proj|k_proj|v_proj", .ways = ways, .split = Split::Outputs,
     .dims = [](const Of& o) { return Sizes{.K = o.d->hidden, .N = {o.d->q_n(), o.d->kv_n(), o.d->kv_n()}}; }},
    {.to = &LayerWeights::o, .from = "layers.{l}.self_attn.o_proj", .ways = ways, .split = Split::Inputs,
     .dims = [](const Of& o) { return Sizes{.K = o.d->q_n(), .N = {o.d->hidden}}; }},
    {.to = &LayerWeights::gate_up, .from = "layers.{l}.mlp.gate_proj|up_proj", .ways = ways, .split = Split::Outputs,
     .dims = [](const Of& o) { return Sizes{.K = o.d->hidden, .N = {o.d->inter, o.d->inter}}; }},
    {.to = &LayerWeights::down, .from = "layers.{l}.mlp.down_proj", .ways = ways, .split = Split::Inputs,
     .dims = [](const Of& o) { return Sizes{.K = o.d->inter, .N = {o.d->hidden}}; }},
    {.to = &LayerWeights::attn_kproj, .from = "layers.{l}.attention_conv.kernel_projection", .ways = conv, .dims = kKproj, .when = kConv},
    {.to = &LayerWeights::mlp_kproj, .from = "layers.{l}.mlp_conv.kernel_projection", .ways = conv, .dims = kKproj, .when = kConv},
});
template <const auto& ways>
constexpr std::array kFc = std::to_array<ModelLine>({
    {.to = &Weights::fc, .from = "fc", .ways = ways,
     .dims = [](const Of& o) { return Sizes{.K = o.d->fc_k(o.d->hidden), .N = {o.d->hidden}}; }},
});
template <const auto& ways>
constexpr std::array kSelector = std::to_array<ModelLine>({
    {.to = &Weights::sel_proj, .from = "candidate_selector.hidden_projection", .ways = ways,
     .dims = [](const Of& o) { return Sizes{.K = o.d->hidden, .N = {o.d->sel_rank}}; }},
    {.to = &Weights::pred, .from = "candidate_selector.predecessor_codebook", .ways = kRaw, .dims = kBook},
    {.to = &Weights::succ, .from = "candidate_selector.successor_codebook", .ways = kRaw, .dims = kBook},
});

constexpr std::array kLayer = std::to_array<LayerLine>({
    {.to = &LayerWeights::norms, .from = "layers.{l}.input_layernorm|post_attention_layernorm", .ways = kWiden,
     .dims = [](const Of& o) { return Sizes{.K = o.d->hidden, .N = {1, 1}}; }},
    {.to = &LayerWeights::attn_base, .from = "layers.{l}.attention_conv.base_kernel", .ways = kWiden, .dims = kBase, .when = kConv},
    {.to = &LayerWeights::mlp_base, .from = "layers.{l}.mlp_conv.base_kernel", .ways = kWiden, .dims = kBase, .when = kConv},
    // the bridge reads behind every layer: a matrix each in one tensor, the last layer's in its own
    {.to = &LayerWeights::read, .from = "selected_prefix_bridge.early_read_weights", .ways = kBf16,
     .dims = [](const Of& o) { return Sizes{.K = o.d->hidden, .N = {(o.d->layers - 1) * o.d->code_size}}; },
     .cut = [](const Of& o, Share, uint32_t l) { return Cut{.outputs = {{0, l * o.d->code_size, o.d->code_size}}}; },
     .when = [](const Of& o) { return o.d->dspine() && o.layer + 1 < o.d->layers; }},
    {.to = &LayerWeights::read, .from = "selected_prefix_bridge.read_weight", .ways = kBf16,
     .dims = [](const Of& o) { return Sizes{.K = o.d->hidden, .N = {o.d->code_size}}; },
     .when = [](const Of& o) { return o.d->dspine() && o.layer + 1 == o.d->layers; }},
    {.to = &LayerWeights::write, .from = "selected_prefix_bridge.feature_write_weights", .ways = kBf16,
     .dims = [](const Of& o) { return Sizes{.K = o.d->sel_rank, .N = {o.d->layers * o.d->hidden}}; },
     .cut = [](const Of& o, Share, uint32_t l) { return Cut{.outputs = {{0, l * o.d->hidden, o.d->hidden}}}; }, .when = kBridge},
});
constexpr std::array kQkNorm = std::to_array<ModelLine>({   // every layer's behind the one before
    {.to = &Weights::qk_norm, .behind = true, .from = "layers.{l}.self_attn.q_norm|k_norm", .ways = kWiden,
     .dims = [](const Of& o) { return Sizes{.K = o.d->head_dim, .N = {1, 1}}; }},
});
constexpr std::array kModel = std::to_array<ModelLine>({
    {.to = &Weights::hidden_norm, .from = "hidden_norm", .ways = kWiden, .dims = kHidden},
    {.to = &Weights::final_norm, .from = "norm", .ways = kWiden, .dims = kHidden},
    {.to = &Weights::codes, .from = "selected_prefix_bridge.gate|predecessor_gate|prev", .ways = kBf16,
     .dims = [](const Of& o) { return Sizes{.K = o.d->code_size, .N = {o.d->sel_rank, o.d->sel_rank, o.d->sel_rank}}; }, .when = kBridge},
    {.to = &Weights::bias, .from = "selected_prefix_bridge.gate.bias", .ways = kWiden,
     .dims = [](const Of& o) { return Sizes{.K = o.d->sel_rank, .N = {1}}; }, .when = kBridge},
    {.to = &Weights::tg, .from = "serial_tables:tg", .ways = kRaw, .dims = kBook, .when = kBridge},
    {.to = &Weights::tsv, .from = "serial_tables:tsv", .ways = kRaw,
     .dims = [](const Of& o) { return Sizes{.K = 2 * o.d->sel_rank, .N = {o.d->vocab}}; }, .when = kBridge},
});

// The spellings of the published drafters, in one.
std::string canon(std::string_view of) {
  std::string n(of.starts_with("model.") ? of.substr(6) : of);
  for (const auto& [a, b] : {std::pair<std::string_view, std::string_view>{"midlayer.", "layers.0."},
                             {"encoder.output_norm_enc.", "hidden_norm."}, {"encoder.fc.", "fc."}})
    for (size_t at = n.find(a); at != std::string::npos; at = n.find(a, at + b.size())) n.replace(at, a.size(), b);
  return n;
}

template <const auto& ways, const auto& conv>
void add(mqb::loader::Table& t, Weights& w, Of of, const Holds& holds) {
  if (holds.layers) {
    t.add(w, kFc<ways>, of);
    for (uint32_t l = 0; l < of.d->layers; ++l) of.layer = l, t.add(w.layers[l], kLinears<ways, conv>, of, l);
  }
  if (holds.selector && of.d->v2()) t.add(w, kSelector<conv>, of);
}
}  // namespace

mqb::loader::Table table_of(Weights& w, const DFlashDesc& d, const Holds& holds, mqb::loader::Share at,
                            std::shared_ptr<const mqb::loader::Checkpoint> checkpoint) {
  Of of{.d = &d};
  w.desc = at.cards > 1 ? dflash_tp_card_desc(d) : d;
  mqb::loader::Table t(std::move(checkpoint), at);
  t.rename(canon);
  t.skip("mask_embedding:*", "the mask's row, which the drafter's start reads");
  if (!holds.layers) t.skip("*", "on the card with the layers");
  if (!holds.selector) t.skip("candidate_selector.*", "on the card that walks");
  if (holds.layers) {
    w.layers.resize(d.layers);
    for (uint32_t l = 0; l < d.layers; ++l) {
      of.layer = l;
      t.add(w.layers[l], kLayer, of, l);
      t.add(w, kQkNorm, of, l);
    }
    t.add(w, kModel, of);
  }
  switch (holds.packing) {
    case Packing::Int8: add<kInt8, kInt8>(t, w, of, holds); break;
    case Packing::Int4: add<kInt4, kInt4>(t, w, of, holds); break;
    case Packing::Fq4: add<kFq4, kTurned>(t, w, of, holds); break;
  }
  t.close();
  return t;
}

bool gptq(const mqb::loader::Checkpoint& c) {
  if (!c.config().find("quantization_config")) return false;
  (void)mqb::loader::QuantConfig::parse(c.config());   // throws on another arithmetic than the kernels'
  return true;
}

std::vector<float> own_mask(const mqb::loader::Checkpoint& c, const DFlashDesc& d) {
  if (std::filesystem::exists(c.dir() + "mask_embedding.pt"))
    throw std::runtime_error(c.dir() + ": mask_embedding.pt is a torch pickle, which is not read: convert it with "
                             "tools/oracle/dflash_mask_embedding.py to mask_embedding.safetensors");
  const auto it = c.files().tensors().find("mask_embedding:embedding");
  if (it == c.files().tensors().end()) return {};
  std::vector<float> row(d.hidden);
  if (it->second.dtype == "F32") {
    std::memcpy(row.data(), c.tensor(it->first, "F32", d.hidden), row.size() * 4);
  } else {
    const uint8_t* const bf16 = c.tensor(it->first, "BF16", d.hidden);
    for (uint32_t i = 0; i < d.hidden; ++i) {
      uint16_t h;
      std::memcpy(&h, bf16 + size_t(i) * 2, 2);
      row[i] = common::bf16_to_f32(h);
    }
  }
  return row;
}

}  // namespace mqb::speculation::dflash
