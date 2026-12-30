#include "model/mistral5/tensors.h"

#include <array>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>
#include <map>
#include <meta>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/bf16.h"
#include "mqb/loader/filled.h"

namespace model::mistral5 {
namespace {
using common::ExpertFpFormat;
using mqb::loader::Encoding, mqb::loader::Form, mqb::loader::Making, mqb::loader::Place, mqb::loader::Split, mqb::loader::Way;
using Sizes = mqb::loader::Dims;

// What the lines ask: the whole model, and which block of it on which card.
struct Of {
  const Mistral5Desc* d = nullptr;
  uint32_t block = 0;
  bool sparse_here = false;     // this card holds the block's sparse attention
  bool holds_embedding = false;
  const Block& b() const { return d->blocks[block]; }
};
using BlockLine = mqb::loader::Line<BlockWeights, Of>;
using DraftLine = mqb::loader::Line<DraftWeights, Of>;
using ModelLine = mqb::loader::Line<Weights, Of>;

constexpr Way kBf16[] = {{.in = Encoding::Plain, .out = Form::Bf16Tiles}};
constexpr Way kFp8[] = {{.in = Encoding::Qscale, .out = Form::FpTiles, .making = Making::RtnE4m3, .fp = ExpertFpFormat::Mxfp8}};
constexpr Way kExperts[] = {{.in = Encoding::ExpertFp, .out = Form::FpTiles, .fp = ExpertFpFormat::Mxfp4}};
constexpr Way kWiden[] = {{.in = Encoding::Plain, .out = Form::F32, .making = Making::Widen}};
constexpr Way kNegExp[] = {{.in = Encoding::Plain, .out = Form::F32, .making = Making::NegExp}};
constexpr Way kF32[] = {{.in = Encoding::Plain, .out = Form::Raw, .dtype = "F32"}};
constexpr Way kRaw[] = {{.in = Encoding::Plain, .out = Form::Raw}};
constexpr Way kInt8[] = {{.in = Encoding::Plain, .out = Form::Int8Rows, .making = Making::Int8Row}};

using When = bool (*)(const Of&);
constexpr When kDelta = [](const Of& o) { return o.b().mixer == Mixer::Delta; };
constexpr When kSparse = [](const Of& o) { return o.sparse_here; };
constexpr When kFeed = [](const Of& o) { return o.b().feed != Feed::None; };
constexpr When kMoe = [](const Of& o) { return o.b().feed == Feed::Experts; };
constexpr When kDense = [](const Of& o) { return o.b().feed == Feed::Dense; };

constexpr auto kHidden = [](const Of& o) { return Sizes{.K = o.d->hidden, .N = {1}}; };
constexpr auto kLatent = [](const Of& o) { return Sizes{.K = o.d->experts.hidden, .N = {1}}; };
constexpr auto kKey = [](const Of& o) { return Sizes{.K = o.d->index.dim, .N = {1}}; };
constexpr auto kHeads = [](const Of& o) { return Sizes{.K = o.d->delta.heads, .N = {1}}; };

float sigmoid(float x) { return float(1.0 / (1.0 + std::exp(-double(x)))); }

// A stream's weights for one reader or writer, from the checkpoint's logits: sigmoid(x) rounded to bf16, as the reference
// multiplies by it; 2 sigmoid(x); 1 - f sigmoid(-x).
void weights_of(const Of& o, const mqb::loader::Named& c, const std::string& name, uint32_t row, float* to) {
  const auto* const x = reinterpret_cast<const uint16_t*>(c.tensor(name, "BF16", o.d->streams));
  for (uint32_t s = 0; s < o.d->streams; ++s) {
    const float v = common::bf16_to_f32(x[s]);
    switch (row) {
      case Mix::GainMixer:
      case Mix::GainFeed: to[row * 4 + s] = 2.0f * sigmoid(v); break;
      case Mix::KeepMixer:
      case Mix::KeepFeed: to[row * 4 + s] = std::fma(sigmoid(-v), -float(o.d->max_forget), 1.0f); break;
      default: to[row * 4 + s] = common::bf16_to_f32(common::f32_to_bf16(sigmoid(v)));
    }
  }
}
size_t mix_bytes(const Of&) { return size_t(Mix::kRows) * 4 * 4; }
// The block's scalars and the row of its weights each of them gives.
std::vector<std::pair<std::string, uint32_t>> scalars_of(const Of& o) {
  const std::string block = std::format("blocks.{}.", o.block);
  std::vector<std::pair<std::string, uint32_t>> out{{block + "attention_connection.read_logit", Mix::ReadMixer},
                                                    {block + "attention_connection.write_logit", Mix::GainMixer},
                                                    {block + "attention_connection.retention_logit", Mix::KeepMixer}};
  if (o.b().feed == Feed::None) return out;
  out.insert(out.end(), {{block + "ffn_connection.read_logit", Mix::ReadFeed},
                         {block + "ffn_connection.write_logit", Mix::GainFeed},
                         {block + "ffn_connection.retention_logit", Mix::KeepFeed}});
  if (o.b().feed == Feed::Experts) out.emplace_back(block + "shortcut_moe_reader.read_logit", Mix::ReadExperts);
  return out;
}
std::vector<std::string> scalar_names(const Of& o) {
  std::vector<std::string> out;
  for (auto& [name, row] : scalars_of(o)) out.push_back(std::move(name));
  return out;
}
void mix(const Of& o, const mqb::loader::Named& c, std::span<std::byte> to) {
  auto* const w = reinterpret_cast<float*>(to.data());
  std::fill_n(w, to.size() / 4, 0.0f);
  for (const auto& [name, row] : scalars_of(o)) weights_of(o, c, name, row, w);
}

consteval std::string_view name(std::string_view prefix, std::string_view rest) {
  return std::define_static_string(std::string(prefix) + std::string(rest));
}
template <class T, size_t a, size_t b>
consteval std::array<T, a + b> joined(const std::array<T, a>& x, const std::array<T, b>& y) {
  std::array<T, a + b> out;
  for (size_t i = 0; i < a; ++i) out[i] = x[i];
  for (size_t i = 0; i < b; ++i) out[a + i] = y[i];
  return out;
}

// What a block with experts and the drafting layer have alike, under the table's names. `cut`: the cards share it.
consteval auto shared_lines(std::string_view p, std::string_view experts, bool cut) {
  const Split rows = cut ? Split::Outputs : Split::Whole, inputs = cut ? Split::Inputs : Split::Whole;
  return std::to_array<BlockLine>({
      {.to = &BlockWeights::norms, .from = name(p, "attention_norm"), .ways = kWiden, .dims = kHidden},
      {.to = &BlockWeights::norms, .behind = true, .from = name(p, "ffn_norm"), .ways = kWiden, .dims = kHidden, .when = kFeed},
      {.to = &BlockWeights::norms, .behind = true, .from = name(p, "shortcut_moe_pre_norm"), .ways = kWiden, .dims = kHidden, .when = kMoe},
      {.to = &BlockWeights::norms, .behind = true, .from = name(p, "routed_expert_norm"), .ways = kWiden, .dims = kLatent, .when = kMoe},
      {.to = &BlockWeights::sparse_in, .from = name(p, "attention.wq|wk|wv"), .ways = kFp8,
       .dims = [](const Of& o) { return Sizes{.K = o.d->hidden, .N = {o.d->q_n(), o.d->head_dim, o.d->head_dim}}; }, .when = kSparse},
      {.to = &BlockWeights::sparse_out, .from = name(p, "attention.wo"), .ways = kFp8,
       .dims = [](const Of& o) { return Sizes{.K = o.d->q_n(), .N = {o.d->hidden}}; }, .when = kSparse},
      {.to = &BlockWeights::index_q, .from = name(p, "attention.indexer.wq_b"), .ways = kFp8,
       .dims = [](const Of& o) { return Sizes{.K = o.d->hidden, .N = {o.d->index.heads * o.d->index.dim}}; }, .when = kSparse},
      {.to = &BlockWeights::index_kw, .from = name(p, "attention.indexer.wk|weights_proj"), .ways = kBf16,
       .dims = [](const Of& o) { return Sizes{.K = o.d->hidden, .N = {o.d->index.dim, o.d->index.heads}, .pad_to = o.d->index.dim + 16}; },
       .when = kSparse},
      // IndexSmall's order
      {.to = &BlockWeights::index_small, .from = name(p, "attention.indexer.q_input_norm.weight"), .ways = kWiden, .dims = kHidden, .when = kSparse},
      {.to = &BlockWeights::index_small, .behind = true, .from = name(p, "attention.indexer.q_input_norm.bias"), .ways = kWiden, .dims = kHidden,
       .when = kSparse},
      {.to = &BlockWeights::index_small, .behind = true, .from = name(p, "attention.indexer.k_norm.weight"), .ways = kWiden, .dims = kKey,
       .when = kSparse},
      {.to = &BlockWeights::index_small, .behind = true, .from = name(p, "attention.indexer.k_norm.bias"), .ways = kWiden, .dims = kKey,
       .when = kSparse},
      {.to = &BlockWeights::router, .from = name(p, "gate|routed_expert_down_proj"), .ways = kBf16,
       .dims = [](const Of& o) { return Sizes{.K = o.d->hidden, .N = {o.d->experts.count, o.d->experts.hidden}}; }, .when = kMoe},
      {.to = &BlockWeights::bias, .from = name(p, "router_biases"), .ways = kF32,
       .dims = [](const Of& o) { return Sizes{.K = o.d->experts.count, .N = {1}}; }, .when = kMoe},
      {.to = &BlockWeights::latent_up, .from = name(p, "routed_expert_up_proj"), .ways = kBf16, .split = inputs,
       .dims = [](const Of& o) { return Sizes{.K = o.d->experts.hidden, .N = {o.d->hidden}}; }, .when = kMoe},
      {.to = &BlockWeights::shared_up, .from = name(p, "shared_experts.w1"), .ways = kFp8, .split = rows,
       .dims = [](const Of& o) { return Sizes{.K = o.d->hidden, .N = {o.d->experts.shared_inter}}; }, .when = kMoe},
      {.to = &BlockWeights::shared_down, .from = name(p, "shared_experts.w2"), .ways = kFp8, .split = inputs,
       .dims = [](const Of& o) { return Sizes{.K = o.d->experts.shared_inter, .N = {o.d->hidden}}; }, .when = kMoe},
      {.to = &BlockWeights::expert_up, .from = name(experts, "{e}.w1.weight"), .ways = kExperts, .split = rows,
       .dims = [](const Of& o) { return Sizes{.K = o.d->experts.hidden, .N = {o.d->experts.inter}, .items = o.d->experts.count}; },
       .aside = cut ? &BlockWeights::expert_host : nullptr, .when = kMoe},
      {.to = &BlockWeights::expert_down, .from = name(experts, "{e}.w2.weight"), .ways = kExperts, .split = inputs,
       .dims = [](const Of& o) { return Sizes{.K = o.d->experts.inter, .N = {o.d->experts.hidden}, .items = o.d->experts.count}; },
       .aside = cut ? &BlockWeights::expert_host : nullptr, .when = kMoe},
  });
}

// The table numbers the blocks, not the sublayers, and the experts' layers by themselves (names_of).
constexpr std::string_view kBlock = "blocks.{l}.", kExpertsOf = "experts.{l}.", kDraft = "draft.", kDraftExperts = "draft.experts.";
constexpr std::array kAlike = shared_lines(kBlock, kExpertsOf, true);
// All but the experts' two lines, whose number is another one.
template <size_t from, size_t n>
consteval std::array<BlockLine, n> part_of(const auto& lines) {
  std::array<BlockLine, n> out;
  for (size_t i = 0; i < n; ++i) out[i] = lines[from + i];
  return out;
}
constexpr std::array kCommon = part_of<0, kAlike.size() - 2>(kAlike);
constexpr std::array kRouted = part_of<kAlike.size() - 2, 2>(kAlike);

constexpr std::array kOwn = std::to_array<BlockLine>({
    {.to = &BlockWeights::mix, .bytes_of = mix_bytes, .made = mix, .reads = scalar_names},
    {.to = &BlockWeights::delta_in, .from = name(kBlock, "attention.wq|wk|wv|wo_gate"), .ways = kBf16, .split = Split::Outputs,
     .dims = [](const Of& o) { return Sizes{.K = o.d->hidden, .N = {o.d->delta.q_n(), o.d->delta.k_n(), o.d->delta.v_n(), o.d->delta.gate_n()}}; },
     .when = kDelta},
    {.to = &BlockWeights::delta_gates, .from = name(kBlock, "attention.w_decay|w_beta"), .ways = kBf16, .split = Split::Outputs,
     .dims = [](const Of& o) { return Sizes{.K = o.d->hidden, .N = {o.d->delta.heads, o.d->delta.heads * o.d->delta.updates}}; }, .when = kDelta},
    {.to = &BlockWeights::delta_out, .from = name(kBlock, "attention.wo"), .ways = kBf16, .split = Split::Inputs,
     .dims = [](const Of& o) { return Sizes{.K = o.d->delta.gate_n(), .N = {o.d->hidden}}; }, .when = kDelta},
    // DeltaSmall's order
    {.to = &BlockWeights::delta_small, .from = name(kBlock, "attention.q_conv1d|k_conv1d|v_conv1d"), .ways = kWiden, .split = Split::Outputs,
     .dims = [](const Of& o) { return Sizes{.K = o.d->delta.conv, .N = {o.d->delta.q_n(), o.d->delta.k_n(), o.d->delta.v_n()}}; }, .when = kDelta},
    {.to = &BlockWeights::delta_small, .behind = true, .from = name(kBlock, "attention.decay.A_log"), .ways = kNegExp, .split = Split::Inputs,
     .dims = kHeads, .when = kDelta},
    {.to = &BlockWeights::delta_small, .behind = true, .from = name(kBlock, "attention.decay.dt_bias"), .ways = kWiden, .split = Split::Inputs,
     .dims = kHeads, .when = kDelta},
    {.to = &BlockWeights::delta_small, .behind = true, .from = name(kBlock, "attention.o_norm"), .ways = kWiden, .split = Split::Inputs,
     .dims = [](const Of& o) { return Sizes{.K = o.d->delta.gate_n(), .N = {1}}; }, .when = kDelta},
    {.to = &BlockWeights::dense_up, .from = name(kBlock, "ffn.ffn.w1"), .ways = kFp8, .split = Split::Outputs,
     .dims = [](const Of& o) { return Sizes{.K = o.d->hidden, .N = {o.d->dense_inter}}; }, .when = kDense},
    {.to = &BlockWeights::dense_down, .from = name(kBlock, "ffn.ffn.w2"), .ways = kFp8, .split = Split::Inputs,
     .dims = [](const Of& o) { return Sizes{.K = o.d->dense_inter, .N = {o.d->hidden}}; }, .when = kDense},
});

constexpr std::array kDraftBlock = shared_lines(kDraft, kDraftExperts, false);
constexpr std::array kDraftPart = std::to_array<DraftLine>({
    {.to = &DraftWeights::fuse, .from = "mtp_linear", .ways = kFp8,
     .dims = [](const Of& o) { return Sizes{.K = 2 * o.d->hidden, .N = {o.d->hidden}}; }},
    {.to = &DraftWeights::norms, .from = "mtp_norm_e", .ways = kWiden, .dims = kHidden},
    {.to = &DraftWeights::norms, .behind = true, .from = "mtp_norm_h", .ways = kWiden, .dims = kHidden},
    {.to = &DraftWeights::norms, .behind = true, .from = "mtp_norm", .ways = kWiden, .dims = kHidden},
});

constexpr std::array kModel = std::to_array<ModelLine>({
    {.to = &Weights::norm, .from = "norm", .ways = kWiden, .dims = kHidden},
    {.to = &Weights::norm, .behind = true, .from = "wide_residual_readout.read_logit", .bytes_of = [](const Of&) { return size_t(16); },
     .made = [](const Of& o, const mqb::loader::Named& c, std::span<std::byte> to) {
       std::array<float, 4> w{};
       weights_of(o, c, "wide_residual_readout.read_logit", Mix::ReadMixer, w.data());
       std::memcpy(to.data(), w.data(), to.size());
     }},
    {.to = &Weights::head, .from = "output", .ways = kInt8, .split = Split::Outputs,
     .dims = [](const Of& o) { return Sizes{.K = o.d->hidden, .N = {o.d->vocab}}; }},
    {.to = &Weights::embed, .from = "tok_embeddings", .ways = kRaw,
     .dims = [](const Of& o) { return Sizes{.K = o.d->hidden, .N = {o.d->vocab}}; }, .place = Place::Host,
     .when = [](const Of& o) { return o.holds_embedding; }},
});

constexpr model::Check kBlockFilled = mqb::loader::filled(joined(kAlike, kOwn), "src/model/mistral5/tensors.cc");
static_assert(kBlockFilled.ok, kBlockFilled.error);
constexpr model::Check kDraftFilled = mqb::loader::filled(kDraftPart, "src/model/mistral5/tensors.cc");
static_assert(kDraftFilled.ok, kDraftFilled.error);
constexpr model::Check kModelFilled = mqb::loader::filled(kModel, "src/model/mistral5/tensors.cc");
static_assert(kModelFilled.ok, kModelFilled.error);

// The release's names to the table's: a sublayer's number to its block's, an expert's to its layer's among the experts',
// a connection's scalars side by side.
std::string table_name(const std::map<uint32_t, uint32_t>& block_of, const Mistral5Desc& d, std::string_view from) {
  std::string rest(from);
  if (from.starts_with("mtp_layers.0.")) {
    rest = std::string(kDraft) + rest.substr(13);
  } else if (from.starts_with("layers.")) {
    const size_t dot = rest.find('.', 7);
    if (dot == std::string::npos) return rest;
    uint32_t l = 0;
    for (size_t i = 7; i < dot; ++i) {
      if (rest[i] < '0' || rest[i] > '9') return rest;
      l = l * 10 + uint32_t(rest[i] - '0');
    }
    const auto b = block_of.find(l);
    if (b == block_of.end()) return rest;   // no line asks for it: Table::close names it
    rest = rest.substr(dot + 1);
    if (rest.starts_with("experts.")) return std::format("experts.{}.", d.blocks[b->second].feed_at) + rest.substr(8);
    rest = std::format("blocks.{}.", b->second) + rest;
  }
  for (const std::string_view part : {"reader.", "writer.", "discount."})
    if (const size_t at = rest.find(part); at != std::string::npos && rest.ends_with("_logit") && rest.contains("connection."))
      rest.erase(at, part.size());
  return rest;
}

}  // namespace

mqb::loader::Table table_of(Weights& w, const Mistral5Desc& d, bool draft, const mqb::experts::Tier& tier, mqb::loader::Share at,
                            std::shared_ptr<const mqb::loader::Checkpoint> checkpoint) {
  std::map<uint32_t, uint32_t> block_of;
  for (uint32_t b = 0; b < d.blocks.size(); ++b) {
    block_of.emplace(d.blocks[b].mixer_layer, b);
    if (d.blocks[b].feed != Feed::None) block_of.emplace(d.blocks[b].feed_layer, b);
  }
  Of of{.d = &d, .holds_embedding = at.rank == 0};
  const mqb::loader::Residence residence{.on_card = tier.vram, .items = d.experts.count};
  mqb::loader::Table t(std::move(checkpoint), at);
  t.rename([&](std::string_view n) { return table_name(block_of, d, n); });
  for (const char* const tower : {"vision_encoder.*", "patch_merger.*", "pre_mm_projector_norm.*", "vision_language_adapter.*"})
    t.skip(tower, "the image tower");
  if (!of.holds_embedding) t.skip("tok_embeddings.weight", "in host memory, by card 0");
  t.add(w, kModel, of);
  w.blocks.resize(d.blocks.size());
  for (uint32_t b = 0; b < d.blocks.size(); ++b) {
    of.block = b;
    const Block& block = d.blocks[b];
    of.sparse_here = block.mixer == Mixer::Sparse && sparse_card(block.mixer_at, at.cards) == at.rank;
    if (block.mixer == Mixer::Sparse && !of.sparse_here) t.skip(std::format("blocks.{}.attention.*", b), "a sparse attention, on the other card");
    t.add(w.blocks[b], kCommon, of, b);
    t.add(w.blocks[b], kOwn, of, b);
    t.add(w.blocks[b], kRouted, of, block.feed_at, &residence);
  }
  if (draft && at.rank + 1 == at.cards) {
    w.draft = std::make_unique<DraftWeights>();
    // a sparse attention with experts, which the block of that shape stands for
    for (of.block = 0; of.b().mixer != Mixer::Sparse || of.b().feed != Feed::Experts;) ++of.block;
    of.sparse_here = true;
    t.add(w.draft->block, kDraftBlock, of);
    t.add(*w.draft, kDraftPart, of);
  } else {
    t.skip("draft.*", draft ? "the drafting layer, on the last card" : "the drafting layer, which nothing here drafts with");
    t.skip("mtp_*", draft ? "the drafting layer, on the last card" : "the drafting layer, which nothing here drafts with");
  }
  t.close();
  return t;
}

}  // namespace model::mistral5
