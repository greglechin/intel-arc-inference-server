#include "model/inkling2/tensors.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/bf16.h"
#include "common/parallel_for.h"
#include "mqb/loader/forms/int8_rows.h"

namespace model::inkling2 {
namespace {
using D = Inkling2Desc;
using common::ExpertFpFormat;
using Sizes = mqb::loader::Dims;
using mqb::loader::Cut, mqb::loader::Encoding, mqb::loader::Form, mqb::loader::Fuse, mqb::loader::Making, mqb::loader::Share,
    mqb::loader::Split, mqb::loader::Way;

struct At {   // what a layer's lines ask
  bool local = false, core = false;
};
using Line = mqb::loader::Line<Arena, At>;
using When = bool (*)(const At&);
constexpr When kLocal = [](const At& a) { return a.local; };
constexpr When kFull = [](const At& a) { return !a.local; };
constexpr When kCore = [](const At& a) { return a.core; };

constexpr Way kRaw[] = {{.in = Encoding::Plain, .out = Form::Raw}};
constexpr Way kRawF32[] = {{.in = Encoding::Plain, .out = Form::Raw, .dtype = "F32"}};
constexpr Way kFloats[] = {{.in = Encoding::Plain, .out = Form::F32, .making = Making::Widen}};
constexpr Way kInt8[] = {{.in = Encoding::Plain, .out = Form::Int8Rows, .making = Making::Int8Row}};
constexpr Way kBf16[] = {{.in = Encoding::Plain, .out = Form::Bf16Tiles}};
constexpr Way kExperts[] = {{.in = Encoding::ExpertFp, .out = Form::FpTiles, .fp = ExpertFpFormat::Nvfp4},
                            {.in = Encoding::ExpertFp, .out = Form::FpTiles, .fp = ExpertFpFormat::Mxfp8}};

// N rows of K values as `way` lays them, whole or a card's run of the rows or of the inputs. An int8 linear that is not
// cut has zero rows up to a whole 64.
template <uint32_t N, uint32_t K>
consteval Line line(std::string_view from, std::span<const Way> ways, Split split = Split::Whole, When when = nullptr) {
  Line l{.to = &Arena::all, .behind = true, .from = from, .ways = ways, .split = split,
         .dims = [](const At&) { return Sizes{.K = K, .N = {N}}; }, .when = when, .align = 64};
  if (ways.data() == kInt8 && split != Split::Outputs)
    l.dims = [](const At&) { return Sizes{.K = K, .N = {N}, .pad_to = (N + 63) / 64 * 64}; };
  return l;
}

// The rows of the vocabulary the tokenizer names; the head's last rows are zero.
Cut head_rows(const At&, Share, uint32_t) { return {.outputs = {{0, 0, D::vocab_used}}, .pad_to = D::head_rows}; }

constexpr std::array kModel = std::to_array<Line>({
    {.to = &Arena::all, .behind = true, .from = "model.llm.unembed.weight", .ways = kInt8,
     .dims = [](const At&) { return Sizes{.K = D::hidden, .N = {D::vocab}}; }, .cut = head_rows, .align = 64},
    {.to = &Arena::coarse, .ways = kRaw, .of = &Arena::all},
    line<D::vocab, D::hidden>("model.llm.embed.weight", kRaw),
    line<1, D::hidden>("model.llm.embed_norm.weight", kFloats),
    line<1, D::hidden>("model.llm.norm.weight", kFloats),
    line<1, D::hidden>("model.llm.attn_res.output_query", kRawF32),
    line<2 * (D::core_end - D::core_start), D::hidden>("model.llm.middle_cycle_cross_pass_queries", kRawF32),
    line<2 * (D::core_end - D::core_start), D::hidden>("model.llm.middle_cycle_cross_pass_kv_queries", kRawF32),
});

// The query a layer's attention reads the layers before it by; by the number of the layer before.
constexpr std::array kAttentionQuery = std::to_array<Line>({
    line<1, D::hidden>("model.llm.attn_res.attn_queries.{l}", kRawF32, Split::Whole, kLocal),
    line<3, D::hidden>("model.llm.attn_res.attn_queries.{l}", kRawF32, Split::Whole, kFull),
});
constexpr std::array kLayer = std::to_array<Line>({
    line<1, D::hidden>("model.llm.attn_res.mlp_queries.{l}", kRawF32),
    line<D::q_n, D::hidden>("model.llm.layers.{l}.attn.wq_du.weight", kInt8, Split::Outputs),
    line<D::q_n, D::hidden>("model.llm.layers.{l}.attn.gate_attn.weight", kInt8, Split::Outputs),
    line<D::kv_n, D::hidden>("model.llm.layers.{l}.attn.wk_dv.weight", kInt8, Split::Outputs),
    line<D::kv_n, D::hidden>("model.llm.layers.{l}.attn.wv_dv.weight", kInt8, Split::Outputs),
    line<D::hidden, D::q_n>("model.llm.layers.{l}.attn.wo_ud.weight", kInt8, Split::Inputs),
    line<D::q_heads * D::relative_dim, D::hidden>("model.llm.layers.{l}.attn.wr_du.weight", kInt8, Split::Outputs),
    line<D::q_heads, D::hidden>("model.llm.layers.{l}.attn.attn_sink_proj.weight", kInt8),
    line<D::q_heads, D::head_dim>("model.llm.layers.{l}.attn.q_l2_clip.scale", kFloats),
    line<D::q_heads, D::relative_dim>("model.llm.layers.{l}.attn.rel_l2_clip.scale", kFloats),
    line<D::relative_dim, D::relative_extent>("model.llm.layers.{l}.attn.rel_logits_proj.proj", kFloats),
    line<D::kv_n, D::conv_taps>("model.llm.layers.{l}.attn.k_sconv.weight", kFloats, Split::Whole, kLocal),
    line<D::conv_taps, D::kv_n>("model.llm.layers.{l}.attn.k_sconv.static_w", kFloats, Split::Whole, kFull),
    line<D::kv_heads * D::conv_taps, D::hidden>("model.llm.layers.{l}.attn.k_sconv.weight_proj", kInt8, Split::Whole, kFull),
    line<D::kv_n, D::conv_taps>("model.llm.layers.{l}.attn.v_sconv.weight", kFloats, Split::Whole, kLocal),
    line<D::conv_taps, D::kv_n>("model.llm.layers.{l}.attn.v_sconv.static_w", kFloats, Split::Whole, kFull),
    line<D::kv_heads * D::conv_taps, D::hidden>("model.llm.layers.{l}.attn.v_sconv.weight_proj", kInt8, Split::Whole, kFull),
    line<1, D::hidden>("model.llm.layers.{l}.attn_norm.weight", kFloats, Split::Whole, kLocal),
    line<1, D::hidden>("model.llm.layers.{l}.q_input_norm.weight", kFloats, Split::Whole, kFull),
    line<1, D::hidden>("model.llm.layers.{l}.k_input_norm.weight", kFloats, Split::Whole, kFull),
    line<1, D::hidden>("model.llm.layers.{l}.v_input_norm.weight", kFloats, Split::Whole, kFull),
    line<1, D::hidden>("model.llm.layers.{l}.mlp_norm.weight", kFloats),
    line<D::hidden, D::conv_taps>("model.llm.layers.{l}.attn_sconv.weight", kFloats),
    line<D::hidden, D::conv_taps>("model.llm.layers.{l}.mlp_sconv.weight", kFloats),
    line<D::experts, D::hidden>("model.llm.layers.{l}.mlp.gate.weight", kBf16),
    line<1, D::experts>("model.llm.layers.{l}.mlp.gate.bias", kRawF32),
    line<D::controller_rank, 2 * D::hidden>("model.llm.layers.{l}.controllers.attn.down_weight", kBf16, Split::Whole, kCore),
    line<D::hidden, D::controller_rank>("model.llm.layers.{l}.controllers.attn.gain_weight", kBf16, Split::Whole, kCore),
    line<D::hidden, D::controller_rank>("model.llm.layers.{l}.controllers.attn.forget_weight", kBf16, Split::Whole, kCore),
    line<D::controller_rank, 2 * D::hidden>("model.llm.layers.{l}.controllers.k.down_weight", kBf16, Split::Whole, kCore),
    line<D::hidden, D::controller_rank>("model.llm.layers.{l}.controllers.k.gain_weight", kBf16, Split::Whole, kCore),
    line<D::hidden, D::controller_rank>("model.llm.layers.{l}.controllers.k.forget_weight", kBf16, Split::Whole, kCore),
    line<D::controller_rank, 2 * D::hidden>("model.llm.layers.{l}.controllers.v.down_weight", kBf16, Split::Whole, kCore),
    line<D::hidden, D::controller_rank>("model.llm.layers.{l}.controllers.v.gain_weight", kBf16, Split::Whole, kCore),
    line<D::hidden, D::controller_rank>("model.llm.layers.{l}.controllers.v.forget_weight", kBf16, Split::Whole, kCore),
    line<D::controller_rank, 2 * D::hidden>("model.llm.layers.{l}.controllers.mlp.down_weight", kBf16, Split::Whole, kCore),
    line<D::hidden, D::controller_rank>("model.llm.layers.{l}.controllers.mlp.gain_weight", kBf16, Split::Whole, kCore),
    line<D::hidden, D::controller_rank>("model.llm.layers.{l}.controllers.mlp.forget_weight", kBf16, Split::Whole, kCore),
    // gate and up in turns, a row each: a card takes its run of both
    {.to = &Arena::all, .behind = true, .from = "model.llm.layers.{l}.mlp.experts.w13_weight", .ways = kExperts,
     .split = Split::Outputs, .fuse = mqb::loader::Fuse::Pairs16,
     .dims = [](const At&) { return Sizes{.K = D::hidden, .N = {2 * D::inter}, .items = D::experts}; }, .align = 64},
    {.to = &Arena::all, .behind = true, .from = "model.llm.layers.{l}.mlp.experts.w2_weight", .ways = kExperts,
     .split = Split::Inputs, .dims = [](const At&) { return Sizes{.K = D::inter, .N = {D::hidden}, .items = D::experts}; },
     .align = 64},
});

constexpr std::array kDrafter = std::to_array<Line>({
    line<D::draft_layers + 1, 4>("mtp:fuse_weight", kFloats),
    line<1, D::hidden>("mtp:mask_embed", kRaw),
    line<1, D::hidden>("mtp:norm.weight", kFloats),
});
constexpr std::array kDrafterLayer = std::to_array<Line>({
    line<1, D::hidden>("mtp:layers.{l}.dflare_norm.weight", kFloats),
    line<1, D::hidden>("mtp:layers.{l}.input_layernorm.weight", kFloats),
    line<1, D::hidden>("mtp:layers.{l}.post_attention_layernorm.weight", kFloats),
    line<1, D::head_dim>("mtp:layers.{l}.self_attn.q_norm.weight", kFloats),
    line<1, D::head_dim>("mtp:layers.{l}.self_attn.k_norm.weight", kFloats),
    line<1, D::head_dim>("mtp:layers.{l}.self_attn.k_norm_ctx.weight", kFloats),
    line<D::q_n, D::hidden>("mtp:layers.{l}.self_attn.q_proj.weight", kBf16, Split::Outputs),
    line<D::kv_n, D::hidden>("mtp:layers.{l}.self_attn.k_proj.weight", kBf16, Split::Outputs),
    line<D::kv_n, D::hidden>("mtp:layers.{l}.self_attn.v_proj.weight", kBf16, Split::Outputs),
    line<D::kv_n, D::hidden>("mtp:layers.{l}.self_attn.k_proj_ctx.weight", kBf16, Split::Outputs),
    line<D::kv_n, D::hidden>("mtp:layers.{l}.self_attn.v_proj_ctx.weight", kBf16, Split::Outputs),
    line<D::hidden, D::q_n>("mtp:layers.{l}.self_attn.o_proj.weight", kBf16, Split::Inputs),
    line<D::draft_inter, D::hidden>("mtp:layers.{l}.mlp.gate_proj.weight", kBf16, Split::Outputs),
    line<D::draft_inter, D::hidden>("mtp:layers.{l}.mlp.up_proj.weight", kBf16, Split::Outputs),
    line<D::hidden, D::draft_inter>("mtp:layers.{l}.mlp.down_proj.weight", kBf16, Split::Inputs),
});

// The recurrent latent's projection and the output bias carried through the target's head: each head row times both, from
// the files' bf16 values, added in fp64 in the file's order, then laid out as the int8 head is.
void fold(const At&, const mqb::loader::Named& c, std::span<std::byte> to) {
  constexpr uint32_t R = D::markov_rank, H = D::hidden;
  const auto words = [&](const char* name, size_t n) { return reinterpret_cast<const uint16_t*>(c.tensor(name, "BF16", n)); };
  const uint16_t* const projection = words("mtp:markov_head.hidden_out.weight", size_t(H) * R);
  const uint16_t* const bias = words("mtp:markov_head.hidden_out.bias", H);
  const uint16_t* const head = words("model.llm.unembed.weight", size_t(D::vocab) * H);
  std::vector<double> matrix(size_t(H) * R), offset(H);
  std::transform(projection, projection + matrix.size(), matrix.begin(), common::bf16_to_f32);
  std::transform(bias, bias + H, offset.begin(), common::bf16_to_f32);
  std::vector<uint16_t> folded(size_t(D::head_rows) * R);
  auto* const biases = reinterpret_cast<float*>(to.data() + kFoldBias);
  constexpr uint32_t kRows = 256;   // a thread's at a time
  common::parallel_for((D::vocab_used + kRows - 1) / kRows, 0, [&](size_t block) {
    for (uint32_t n = uint32_t(block) * kRows; n < std::min(D::vocab_used, uint32_t(block + 1) * kRows); ++n) {
      std::array<double, R> latent{};
      double sum = 0;
      for (uint32_t k = 0; k < H; ++k) {   // every sum in the file's order; the latents share vector instructions
        const double w = common::bf16_to_f32(head[size_t(n) * H + k]);
        const double* const row = matrix.data() + size_t(k) * R;
        for (uint32_t r = 0; r < R; ++r) latent[r] += w * row[r];
        sum += w * offset[k];
      }
      for (uint32_t r = 0; r < R; ++r) folded[size_t(n) * R + r] = common::f32_to_bf16(float(latent[r]));
      biases[n] = float(sum);
    }
  });
  mqb::loader::quantise_int8_tiled(folded.data(), R, D::head_rows, reinterpret_cast<int8_t*>(to.data()),
                                   reinterpret_cast<float*>(to.data() + kFoldScales));
}
constexpr std::array kDrafterHead = std::to_array<Line>({
    line<1, D::hidden>("mtp:markov_head.dflare_norm.weight", kFloats),
    line<D::vocab, D::markov_rank>("mtp:markov_head.markov_w1.weight", kRaw),
    line<3 * D::markov_rank, 2 * D::markov_rank + 2 * D::hidden>("mtp:markov_head.rnn_proj.weight", kBf16),
    line<1, 3 * D::markov_rank>("mtp:markov_head.rnn_proj.bias", kFloats),
    {.to = &Arena::all, .behind = true, .from = "mtp:markov_head.hidden_out.weight|bias",
     .dims = [](const At&) { return Sizes{.K = D::markov_rank, .N = {D::head_rows}}; },
     .bytes_of = [](const At&) { return kFoldBias + size_t(D::head_rows) * 4; }, .made = fold,
     .reads = [](const At&) { return std::vector<std::string>{"model.llm.unembed.weight"}; }, .align = 64},
});
static_assert(kFoldScales % 64 == 0 && kFoldBias % 64 == 0);
}  // namespace

mqb::loader::Table table_of(Weights& w, const D& d, bool drafter, mqb::loader::Share at,
                            std::shared_ptr<const mqb::loader::Checkpoint> checkpoint) {
  if (drafter && checkpoint && !checkpoint->files().tensors().contains("mtp:fuse_weight"))
    throw std::runtime_error(checkpoint->dir() + " has no mtp.safetensors, the model's own drafter: use --spec off or restore it");
  mqb::loader::Table t(std::move(checkpoint), at);
  t.skip("model.visual.*", "the image tower");
  if (!drafter) t.skip("mtp:*", "the model's own drafter, which is off");
  t.add(w.model, kModel, At{});
  for (uint32_t l = 0; l < D::layers; ++l) {
    const At of{.local = d.local[l], .core = l >= D::core_start && l < D::core_end};
    if (l) t.add(w.layers[l], kAttentionQuery, of, l - 1);
    t.add(w.layers[l], kLayer, of, l);
  }
  if (drafter) {
    t.add(w.drafter, kDrafter, At{});
    for (uint32_t l = 0; l < D::draft_layers; ++l) t.add(w.drafter, kDrafterLayer, At{}, l);
    t.add(w.drafter, kDrafterHead, At{});
  }
  uint32_t matrix = 0;   // two a layer; the lists pick a layer's kernels by the config's format of its experts
  for (const mqb::loader::Fill& f : t.fills())
    if (f.packer && f.way.in == Encoding::ExpertFp && f.way.fp != d.expert_format[matrix++ / 2] && t.has_files())
      throw std::runtime_error(t.checkpoint().dir() + "hf_quant_config.json names another format of " + f.name + " than the file has");
  t.close();
  return t;
}

}  // namespace model::inkling2
