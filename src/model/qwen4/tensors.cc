#include "model/qwen4/tensors.h"

#include <array>
#include <cstring>
#include <meta>
#include <string>
#include <string_view>

#include "common/bf16.h"
#include "common/exp_torch.h"
#include "mqb/loader/filled.h"
#include "mqb/loader/makings/rope.h"

namespace model::qwen4 {
namespace {
using mqb::loader::Cut, mqb::loader::Encoding, mqb::loader::Form, mqb::loader::Fuse, mqb::loader::Making, mqb::loader::Place,
    mqb::loader::Share, mqb::loader::Split, mqb::loader::Way;
using Sizes = mqb::loader::Dims;

// What the lines ask: the whole model and which layer of it, whatever the card.
struct Of {
  const Qwen4ExpDesc* d = nullptr;
  uint32_t layer = 0, max_len = 0;
  bool qsa = false;
  bool holds_embedding = false;
};
using LayerLine = mqb::loader::Line<Q4Layer, Of>;
using PartLine = mqb::loader::Line<Q4DevicePart, Of>;

constexpr Way kLinear[] = {{.in = Encoding::Gptq, .out = Form::Columns, .bits = 4}, {.in = Encoding::Gptq, .out = Form::Columns, .bits = 8}};
constexpr Way kInt8[] = {{.in = Encoding::Gptq, .out = Form::Tiles, .bits = 8}};
constexpr Way kInt4[] = {{.in = Encoding::Gptq, .out = Form::Tiles, .bits = 4}};
constexpr Way kInt3[] = {{.in = Encoding::Gptq, .out = Form::Tiles, .bits = 3}};
// The drafting head's experts: shipped as the model's, or int4 made here of bf16. It only drafts, so this moves how many
// drafts are kept, never an answer.
constexpr Way kHeadExperts[] = {{.in = Encoding::Gptq, .out = Form::Tiles, .bits = 4},
                                {.in = Encoding::Gptq, .out = Form::Tiles, .bits = 8},
                                {.in = Encoding::Plain, .out = Form::Tiles, .making = Making::RtnInt4}};
constexpr Way kBf16[] = {{.in = Encoding::Plain, .out = Form::Bf16Tiles}};
constexpr Way kGroups[] = {{.in = Encoding::Plain, .out = Form::Int8Groups, .making = Making::Int8Group32}};
constexpr Way kRows[] = {{.in = Encoding::Plain, .out = Form::Int8Rows, .making = Making::Int8Row}};
constexpr Way kRaw[] = {{.in = Encoding::Plain, .out = Form::Raw}};
constexpr Way kWiden[] = {{.in = Encoding::Plain, .out = Form::F32, .making = Making::Widen}};
constexpr Way kGain[] = {{.in = Encoding::Plain, .out = Form::F32, .making = Making::OnePlusW}};
constexpr Way kNegExp[] = {{.in = Encoding::Plain, .out = Form::F32, .making = Making::NegExp}};

using When = bool (*)(const Of&);
constexpr When kDelta = [](const Of& o) { return !o.qsa; };
constexpr When kQsa = [](const Of& o) { return o.qsa; };
constexpr When kDense = [](const Of& o) { return o.d->dense(); };
constexpr When kMoe = [](const Of& o) { return !o.d->dense(); };
constexpr When kPle = [](const Of& o) { return o.layer == o.d->ple_layer; };

constexpr auto kHidden = [](const Of& o) { return Sizes{.K = o.d->hidden, .N = {o.d->hidden}}; };
constexpr auto kStreams = [](const Of& o) { return Sizes{.K = o.d->hc_n(), .N = {1}}; };   // a norm over the four streams
constexpr auto kUp = [](const Of& o) { return Sizes{.K = o.d->hc_low, .N = {o.d->hc_n()}}; };
constexpr auto kVHeads = [](const Of& o) { return Sizes{.K = o.d->gdn_v_heads, .N = {1}}; };
constexpr auto kKeyNorm = [](const Of& o) { return Sizes{.K = o.d->head_dim, .N = {1, 1}}; };
constexpr auto kIndexNorm = [](const Of& o) { return Sizes{.K = o.d->idx_dim, .N = {1}}; };
constexpr auto kQkvg = [](const Of& o) { return Sizes{.K = o.d->hidden, .N = {2 * o.d->q_n(), o.d->kv_n(), o.d->kv_n()}}; };
constexpr auto kQsaOut = [](const Of& o) { return Sizes{.K = o.d->q_n(), .N = {o.d->hidden}}; };
constexpr auto kIndexer = [](const Of& o) { return Sizes{.K = o.d->hidden, .N = {o.d->idx_n()}}; };
constexpr auto kRouter = [](const Of& o) { return Sizes{.K = o.d->hidden, .N = {o.d->experts, 1}, .pad_to = o.d->router_n()}; };
constexpr auto kGateUp = [](const Of& o) {
  return Sizes{.K = o.d->hidden, .N = {o.d->moe_inter, o.d->moe_inter}, .items = o.d->experts};
};
constexpr auto kDown = [](const Of& o) { return Sizes{.K = o.d->moe_inter, .N = {o.d->hidden}, .items = o.d->experts}; };
constexpr auto kSharedGateUp = [](const Of& o) { return Sizes{.K = o.d->hidden, .N = {o.d->shared_inter, o.d->shared_inter}}; };
constexpr auto kSharedDown = [](const Of& o) { return Sizes{.K = o.d->shared_inter, .N = {o.d->hidden}}; };
constexpr auto kDenseGateUp = [](const Of& o) { return Sizes{.K = o.d->hidden, .N = {o.d->dense_inter, o.d->dense_inter}}; };
constexpr auto kDenseDown = [](const Of& o) { return Sizes{.K = o.d->dense_inter, .N = {o.d->hidden}}; };

// One tensor holds q's, k's and v's channels one behind the other, the convolution's as in_proj_qkv, which has z's
// beside it.
Cut qkv_runs(const Of& o, Share at, uint32_t) {
  return run_of_each(at, {o.d->gdn_k_heads * o.d->gdn_head, o.d->gdn_k_heads * o.d->gdn_head, o.d->gdn_v_heads * o.d->gdn_head});
}
Cut qkvz_runs(const Of& o, Share at, uint32_t) {
  return run_of_each(at, {o.d->gdn_k_heads * o.d->gdn_head, o.d->gdn_k_heads * o.d->gdn_head, o.d->gdn_v_heads * o.d->gdn_head}, o.d->gdn_z_n());
}
// Every card's a and b, card after card, zero columns behind them: each multiplies by all and reads its own.
Cut ab_runs(const Of& o, Share at, uint32_t) {
  Cut c{.pad_to = Qwen4ExpDesc::kAbPaddedN};
  const uint32_t n = o.d->gdn_v_heads / at.cards;
  for (uint32_t r = 0; r < at.cards; ++r)
    for (const uint32_t part : {0u, 1u}) c.outputs.push_back({part, r * n, n});
  return c;
}

consteval std::string_view name(std::string_view prefix, std::string_view rest) {
  return std::define_static_string(std::string(prefix) + std::string(rest));
}
constexpr std::string_view kText = "model.language_model.", kLayerName = "model.language_model.layers.{l}.", kHead = "mtp.layers.0.";

// A gated residual's block: down with the inject rows behind it, up, the norm over the streams.
template <class G, bool inject = true>
consteval std::array<mqb::loader::Line<G, Of>, 3> residual(Slot G::* to, std::string_view prefix) {
  using Line = mqb::loader::Line<G, Of>;
  Line down{.to = to, .from = name(prefix, inject ? ".input_mix_weight_down|block_inject_weight" : ".input_mix_weight_down"), .ways = kGroups};
  if constexpr (inject)
    down.dims = [](const Of& o) { return Sizes{.K = o.d->hc_n(), .N = {o.d->hc_low, o.d->hc}, .pad_to = o.d->hc_down_rows()}; };
  else
    down.dims = [](const Of& o) { return Sizes{.K = o.d->hc_n(), .N = {o.d->hc_low}}; };
  return {down, Line{.to = to, .behind = true, .from = name(prefix, ".input_mix_weight_up"), .ways = kGroups, .dims = kUp},
          Line{.to = to, .behind = true, .from = name(prefix, ".hc_norm"), .ways = kGain, .dims = kStreams}};
}
template <class T, size_t a, size_t b>
consteval std::array<T, a + b> joined(const std::array<T, a>& x, const std::array<T, b>& y) {
  std::array<T, a + b> out;
  for (size_t i = 0; i < a; ++i) out[i] = x[i];
  for (size_t i = 0; i < b; ++i) out[a + i] = y[i];
  return out;
}

// What the model's layers and the drafting head's have alike: the residuals, the router, the indexer, the norms.
consteval auto common_lines(std::string_view p) {
  return joined(joined(residual(&Q4Layer::hc_attn, name(p, "attn_hyper_connection")),
                       residual(&Q4Layer::hc_mlp, name(p, "mlp_hyper_connection"))),
                std::to_array<LayerLine>({
                    {.to = &Q4Layer::qsa_idx, .from = name(p, "self_attn.indexer.index_qk_proj"), .ways = kBf16, .dims = kIndexer, .when = kQsa},
                    // q4_qsa_small's order
                    {.to = &Q4Layer::qsa_small, .from = name(p, "self_attn.q_norm|k_norm"), .ways = kGain, .dims = kKeyNorm, .when = kQsa},
                    {.to = &Q4Layer::qsa_small, .behind = true, .from = name(p, "self_attn.indexer.q_layernorm"), .ways = kGain,
                     .dims = kIndexNorm, .when = kQsa},
                    {.to = &Q4Layer::qsa_small, .behind = true, .from = name(p, "self_attn.indexer.k_layernorm"), .ways = kGain,
                     .dims = kIndexNorm, .when = kQsa},
                    {.to = &Q4Layer::router, .from = name(p, "mlp.gate|shared_expert_gate"), .ways = kBf16, .dims = kRouter, .when = kMoe},
                }));
}
template <const auto& ways>
consteval std::array<LayerLine, 2> experts(When when) {
  return {LayerLine{.to = &Q4Layer::gate_up, .from = name(kLayerName, "mlp.experts.{e}.gate_proj|up_proj"), .ways = ways,
                    .split = Split::Outputs, .fuse = mqb::loader::Fuse::Turns16, .dims = kGateUp, .aside = &Q4Layer::mirror, .when = when},
          LayerLine{.to = &Q4Layer::down, .from = name(kLayerName, "mlp.experts.{e}.down_proj"), .ways = ways, .split = Split::Inputs,
                    .dims = kDown, .aside = &Q4Layer::mirror, .when = when}};
}

constexpr std::array kCommon = common_lines(kLayerName);
// The experts, by the bits of the layer.
constexpr std::array kExperts3 = experts<kInt3>(kMoe), kExperts4 = experts<kInt4>(kMoe), kExperts8 = experts<kInt8>(kMoe);
constexpr Way kShared[] = {{.in = Encoding::Gptq, .out = Form::Tiles, .bits = 4}, {.in = Encoding::Gptq, .out = Form::Tiles, .bits = 8}};
constexpr std::array kLayer = std::to_array<LayerLine>({
    {.to = &Q4Layer::gdn_qkvz, .from = name(kLayerName, "linear_attn.in_proj_qkv|in_proj_z"), .ways = kLinear,
     .dims = [](const Of& o) { return Sizes{.K = o.d->hidden, .N = {o.d->conv_rows(), o.d->gdn_z_n()}}; }, .cut = qkvz_runs, .when = kDelta},
    {.to = &Q4Layer::gdn_ab, .from = name(kLayerName, "linear_attn.in_proj_a|in_proj_b"), .ways = kBf16,
     .dims = [](const Of& o) { return Sizes{.K = o.d->hidden, .N = {o.d->gdn_v_heads, o.d->gdn_v_heads}}; }, .cut = ab_runs, .when = kDelta},
    {.to = &Q4Layer::gdn_out, .from = name(kLayerName, "linear_attn.out_proj"), .ways = kLinear, .split = Split::Inputs,
     .dims = [](const Of& o) { return Sizes{.K = o.d->gdn_z_n(), .N = {o.d->hidden}}; }, .when = kDelta},
    // mqb::blocks::DeltaBlock's order
    {.to = &Q4Layer::gdn_small, .from = name(kLayerName, "linear_attn.conv1d"), .ways = kWiden,
     .dims = [](const Of& o) { return Sizes{.K = o.d->conv_taps, .N = {o.d->conv_rows()}}; }, .cut = qkv_runs, .when = kDelta},
    {.to = &Q4Layer::gdn_small, .behind = true, .from = name(kLayerName, "linear_attn.A_log"), .ways = kNegExp, .split = Split::Inputs,
     .dims = kVHeads, .when = kDelta},
    {.to = &Q4Layer::gdn_small, .behind = true, .from = name(kLayerName, "linear_attn.dt_bias"), .ways = kWiden, .split = Split::Inputs,
     .dims = kVHeads, .when = kDelta},
    {.to = &Q4Layer::gdn_small, .behind = true, .from = name(kLayerName, "linear_attn.norm"), .ways = kRaw,
     .dims = [](const Of& o) { return Sizes{.K = o.d->gdn_head, .N = {1}}; }, .when = kDelta},
    {.to = &Q4Layer::qsa_qkvg, .from = name(kLayerName, "self_attn.q_proj|k_proj|v_proj"), .ways = kLinear, .split = Split::Outputs,
     .dims = kQkvg, .when = kQsa},
    {.to = &Q4Layer::qsa_o, .from = name(kLayerName, "self_attn.o_proj"), .ways = kLinear, .split = Split::Inputs, .dims = kQsaOut,
     .when = kQsa},
    {.to = &Q4Layer::shared, .from = name(kLayerName, "mlp.shared_expert.gate_proj|up_proj"), .ways = kShared, .split = Split::Outputs,
     .fuse = mqb::loader::Fuse::Turns16, .dims = kSharedGateUp, .when = kMoe},
    {.to = &Q4Layer::shared, .behind = true, .from = name(kLayerName, "mlp.shared_expert.down_proj"), .ways = kShared,
     .split = Split::Inputs, .dims = kSharedDown, .when = kMoe},
    {.to = &Q4Layer::mlp_gate_up, .from = name(kLayerName, "mlp.gate_proj|up_proj"), .ways = kLinear, .split = Split::Outputs,
     .fuse = mqb::loader::Fuse::Turns16, .dims = kDenseGateUp, .when = kDense},
    {.to = &Q4Layer::mlp_down, .from = name(kLayerName, "mlp.down_proj"), .ways = kLinear, .split = Split::Inputs, .dims = kDenseDown,
     .when = kDense},
    // q4_ple_offsets' order
    {.to = &Q4Layer::ple, .from = name(kLayerName, "ple.key_proj|value_proj"), .ways = kBf16,
     .dims = [](const Of& o) { return Sizes{.K = o.d->ple_e(), .N = {o.d->hc_n(), o.d->hidden}}; }, .when = kPle},
    {.to = &Q4Layer::ple, .behind = true, .from = name(kLayerName, "ple.norm_key"), .ways = kGain, .dims = kStreams, .when = kPle},
    {.to = &Q4Layer::ple, .behind = true, .from = name(kLayerName, "ple.norm_query"), .ways = kGain, .dims = kStreams, .when = kPle},
    {.to = &Q4Layer::ple, .behind = true, .from = name(kLayerName, "ple.norm_conv"), .ways = kGain, .dims = kStreams, .when = kPle},
    {.to = &Q4Layer::ple, .behind = true, .from = name(kLayerName, "ple.conv1d"), .ways = kWiden,
     .dims = [](const Of& o) { return Sizes{.K = o.d->ple_conv_taps, .N = {o.d->hc_n()}}; }, .when = kPle},
});

// The drafting head: an attention layer with experts of its own, bf16 but for them, whole on its card.
constexpr std::array kHeadLayer = joined(common_lines(kHead), std::to_array<LayerLine>({
    {.to = &Q4Layer::qsa_qkvg, .from = name(kHead, "self_attn.q_proj|k_proj|v_proj"), .ways = kBf16, .dims = kQkvg},
    {.to = &Q4Layer::qsa_o, .from = name(kHead, "self_attn.o_proj"), .ways = kBf16, .dims = kQsaOut},
    {.to = &Q4Layer::gate_up, .from = name(kHead, "mlp.experts.{e}.gate_proj|up_proj"), .ways = kHeadExperts, .fuse = mqb::loader::Fuse::Turns16,
     .dims = kGateUp, .when = kMoe},
    {.to = &Q4Layer::down, .from = name(kHead, "mlp.experts.{e}.down_proj"), .ways = kHeadExperts, .dims = kDown, .when = kMoe},
    {.to = &Q4Layer::shared, .from = name(kHead, "mlp.shared_expert.gate_proj|up_proj"), .ways = kBf16, .fuse = mqb::loader::Fuse::Turns16,
     .dims = kSharedGateUp, .when = kMoe},
    {.to = &Q4Layer::shared, .behind = true, .from = name(kHead, "mlp.shared_expert.down_proj"), .ways = kBf16, .dims = kSharedDown,
     .when = kMoe},
    {.to = &Q4Layer::mlp_gate_up, .from = name(kHead, "mlp.gate_proj|up_proj"), .ways = kBf16, .fuse = mqb::loader::Fuse::Turns16, .dims = kDenseGateUp,
     .when = kDense},
    {.to = &Q4Layer::mlp_down, .from = name(kHead, "mlp.down_proj"), .ways = kBf16, .dims = kDenseDown, .when = kDense},
}));
constexpr std::array kHeadPart = joined(residual<Q4DevicePart, false>(&Q4DevicePart::mtp_mixer, "mtp.hyper_connection_mixer"),
                                        std::to_array<PartLine>({
    // q4_mtp_fc_offsets' order
    {.to = &Q4DevicePart::mtp_fc, .from = "mtp.fc_embedding", .ways = kBf16, .dims = kHidden},
    {.to = &Q4DevicePart::mtp_fc, .behind = true, .from = "mtp.fc_hidden", .ways = kBf16, .dims = kHidden},
    {.to = &Q4DevicePart::mtp_fc, .behind = true, .from = "mtp.pre_fc_norm_embedding", .ways = kGain,
     .dims = [](const Of& o) { return Sizes{.K = o.d->hidden, .N = {1}}; }},
    {.to = &Q4DevicePart::mtp_fc, .behind = true, .from = "mtp.pre_fc_norm_hidden", .ways = kGain, .dims = kStreams},
}));

constexpr std::array kPart = joined(
    residual<Q4DevicePart, false>(&Q4DevicePart::final_mixer, name(kText, "hyper_connection_mixer")), std::to_array<PartLine>({
        {.to = &Q4DevicePart::embed, .from = name(kText, "embed_tokens"), .ways = kRaw,
         .dims = [](const Of& o) { return Sizes{.K = o.d->hidden, .N = {o.d->vocab}}; }, .place = Place::Host,
         .when = [](const Of& o) { return o.holds_embedding; }},
        {.to = &Q4DevicePart::lm_head, .from = "lm_head", .ways = kRows, .split = Split::Outputs,
         .dims = [](const Of& o) { return Sizes{.K = o.d->hidden, .N = {o.d->vocab}}; }},
        {.to = &Q4DevicePart::rope, .bytes_of = [](const Of& o) { return o.d->rope_table_bytes(o.max_len); },
         .made = [](const Of& o, const mqb::loader::Named&, std::span<std::byte> to) {
           mqb::loader::rope_table(to, o.d->rope_dims, o.d->rope_theta, mqb::loader::Angles::F32Bf16);
         }},
        {.to = &Q4DevicePart::hc_sig, .bytes_of = [](const Of&) { return size_t(65536) * 2; },
         .made = [](const Of&, const mqb::loader::Named&, std::span<std::byte> to) {
           std::memcpy(to.data(), q4_hc_sig_table().data(), to.size());
         }},
    }));

constexpr model::Check kFilled = mqb::loader::filled(joined(joined(kCommon, kExperts4), kLayer), "src/model/qwen4/tensors.cc");
static_assert(kFilled.ok, kFilled.error);
constexpr model::Check kPartFilled = mqb::loader::filled(joined(kPart, kHeadPart), "src/model/qwen4/tensors.cc");
static_assert(kPartFilled.ok, kPartFilled.error);
}  // namespace

mqb::loader::Table table_of(Q4DevicePart& part, const Qwen4ExpDesc& d, const TableAsk& ask, const mqb::experts::Tier& tier,
                            mqb::loader::Share at, std::shared_ptr<const mqb::loader::Checkpoint> checkpoint) {
  Of of{.d = &d, .max_len = ask.max_len, .holds_embedding = at.rank == 0};
  const mqb::loader::Residence residence{.on_card = tier.vram, .items = d.experts};
  mqb::loader::Table t(std::move(checkpoint), at);
  t.skip("model.visual.*", "the image tower");
  t.skip("expert-profile:*", "how often an expert is used, which the plan reads");
  if (!of.holds_embedding) t.skip("model.language_model.embed_tokens.weight", "in host memory, by card 0");
  if (d.has_ple())   // the table's bf16 rows and the numbers its hash follows from (checked beside the load)
    t.skip(Qwen4ExpDesc::layer_prefix(d.ple_layer) + "ple.ple_embedding.*", "the n-gram table, whose rows are read from its int8 file");
  part.layers.resize(d.layers);
  for (uint32_t l = 0; l < d.layers; ++l) {
    Q4Layer& layer = part.layers[l];
    of.layer = l;
    of.qsa = d.is_qsa(l);
    t.add(layer, kCommon, of, l);
    t.add(layer, kLayer, of, l);
    const auto& experts = d.forms.int8() ? kExperts8 : d.forms.int3(l) ? kExperts3 : kExperts4;
    t.add(layer, experts, of, l, d.dense() ? nullptr : &residence);
  }
  t.add(part, kPart, of);
  const bool head = ask.head && at.rank + 1 == at.cards;
  if (head) {
    part.mtp = std::make_unique<Q4Layer>();
    of.qsa = true;
    t.add(*part.mtp, kHeadLayer, of);
    t.add(part, kHeadPart, of);
  } else {
    t.skip("mtp.*", ask.head ? "the drafting head, on the last card" : "the drafting head, which nothing here drafts with");
  }
  t.close();
  return t;
}

std::vector<float> q4_rope_table(const Qwen4ExpDesc& d, uint32_t rows, uint32_t first) {
  std::vector<float> t(d.rope_table_bytes(rows) / 4);
  mqb::loader::rope_table(std::as_writable_bytes(std::span(t)), d.rope_dims, d.rope_theta, mqb::loader::Angles::F32Bf16, first);
  return t;
}

std::vector<uint16_t> q4_hc_sig_table() {
  std::vector<uint16_t> t(65536);
  for (uint32_t h = 0; h < t.size(); ++h)
    t[h] = common::f32_to_bf16(1.0f / (1.0f + common::exp_torch(-common::bf16_to_f32(uint16_t(h)))));
  return t;
}

}  // namespace model::qwen4
