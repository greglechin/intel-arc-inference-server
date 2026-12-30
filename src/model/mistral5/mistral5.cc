#include "model/mistral5/mistral5.h"

#include <algorithm>
#include <format>
#include <stdexcept>

#include "common/json_reflect.h"

namespace model::mistral5 {
namespace {

using common::json::Value;

[[noreturn]] void bad(const std::string& what) {
  throw std::runtime_error("params.json: " + what + " - the engine's Mistral 5 (model/mistral5/mistral5.h) is not written "
                           "for it");
}

const Value& object(const Value& o, const char* key) {
  const Value* v = o.find(key);
  if (!v || !v->is_object()) bad(std::string("'") + key + "' is missing or not an object");
  return *v;
}

// The sizes, read (common::json::read); the members are the file's keys.
struct Sizes {
  uint32_t dim, n_layers, head_dim, hidden_dim, n_heads, vocab_size, max_position_embeddings;
  double norm_eps, squared_relu_tanh_clamp_scale;
};
struct DsaSizes {
  uint32_t topk, n_heads, head_dim;
  double norm_eps;
};
struct MoeSizes {
  uint32_t num_experts, num_experts_per_tok, expert_hidden_dim, num_shared_experts, expert_latent_dim;
  double routed_scale;
};
struct GdpSizes {
  uint32_t n_qk_heads, qk_head_dim, v_head_dim, conv_kernel_size, num_householder;
};
struct MtpSizes {
  uint32_t n_layers, depth;
};

// The forms, held (common::json::expect).
struct Forms {
  uint32_t n_kv_heads = 1;
  bool tied_embeddings = false, unemb_logits_in_fp32 = true;
  std::string nope, layer_naming_convention, ffn_type;
};
struct DsaForms {
  uint32_t rope_head_dim = 0;
  bool match_nope, ssmax_scaling = false, fp8_indexer, fp8_kv_cache;
};
struct MoeForms {
  uint32_t route_every_n = 1, first_k_dense_replace = 0, num_expert_groups = 1, num_expert_groups_per_tok = 1;
  bool expert_latent_rms_norm, shortcut_moe_pos1, use_load_balancing_bias;
  std::string experts_fake_quant, renorm_strategy, router_bias_space;
};
struct Decay {
  std::string activation;
};
struct GdpForms {
  uint32_t n_v_heads;
  std::string output_gate;
  Decay decay;
};
struct MtpForms {
  std::string target_activation_layers, norm_strategy, nope;
  bool is_moe, shortcut_moe;
};
struct Quant {
  std::string qformat_weight, qscheme_weight, qformat_act, qscheme_act;
  bool qdynamic_act, use_ue8m0_for_qscales, quantize_kv_a, quantize_attn_projections, quantize_indexer_q_projection;
  uint32_t block_size_out;
};
struct Converted {
  bool PackMxfp4RoutedExperts;
};

// Keys that change the model where they hold anything.
void hold_unset(const Value& o, std::initializer_list<const char*> keys) {
  for (const char* const key : keys)
    if (const Value* v = o.find(key); v && !v->is_null())
      bad(std::string("'") + key + "' is " + common::json::show(*v) + ", not null");
}

// `sharing` names the sublayers that select positions of their own: every sparse attention, and nothing else.
void check_sharing(const std::string& list, const std::vector<Block>& blocks, uint32_t layers) {
  std::vector<bool> selects(layers, false);
  for (const Block& b : blocks)
    if (b.mixer == Mixer::Sparse) selects[b.mixer_layer] = true;
  size_t at = 0;
  for (uint32_t l = 0; l < layers; ++l) {
    const size_t end = std::min(list.find(',', at), list.size());
    const std::string word = at <= list.size() ? list.substr(at, end - at) : "";
    if (word != (selects[l] ? "full" : "off"))
      bad(std::format("'dsa.sharing' has '{}' at sublayer {:d}, where the pattern asks for '{}'", word, l,
                      selects[l] ? "full" : "off"));
    at = end + 1;
  }
  if (at <= list.size()) bad(std::format("'dsa.sharing' is longer than the {:d} sublayers", layers));
}

}  // namespace

uint32_t Mistral5Desc::with(Mixer m) const { return uint32_t(std::ranges::count(blocks, m, &Block::mixer)); }
uint32_t Mistral5Desc::with(Feed f) const { return uint32_t(std::ranges::count(blocks, f, &Block::feed)); }

std::vector<Block> blocks_of(std::string_view pattern) {
  std::vector<Block> out;
  uint32_t mixers[2] = {}, feeds[3] = {};
  for (uint32_t l = 0; l < pattern.size(); ++l) {
    const char c = pattern[l];
    if (c == 'M' || c == '*') {
      const Mixer m = c == 'M' ? Mixer::Delta : Mixer::Sparse;
      out.push_back({.mixer = m, .mixer_layer = l, .mixer_at = mixers[size_t(m)]++});
    } else if (c == 'E' || c == '-') {
      if (out.empty() || out.back().feed != Feed::None)
        bad(std::format("'hybrid_layer_pattern' has the feed-forward '{}' at {:d} without a mixer in front of it", c, l));
      Block& b = out.back();
      b.feed = c == 'E' ? Feed::Experts : Feed::Dense;
      b.feed_layer = l;
      b.feed_at = feeds[size_t(b.feed)]++;
    } else {
      bad(std::format("'hybrid_layer_pattern' has '{}' at {:d}, not one of M * E -", c, l));
    }
  }
  if (out.empty()) bad("'hybrid_layer_pattern' is empty");
  return out;
}

Mistral5Desc mistral5_desc(const Value& p) {
  if (!p.is_object()) bad("not a JSON object");
  const auto in = [](std::string where) {
    return [where = std::move(where)](const std::string& what) { bad(where.empty() ? what : where + ": " + what); };
  };
  const Value &dsa = object(p, "dsa"), &moe = object(p, "moe"), &gdp = object(p, "gdp"), &mtp = object(p, "mtp");
  const Value &draft = object(mtp, "dsa"), &residual = object(p, "residual"), &wide = object(residual, "wide_residual");
  const Value &quant = object(p, "quantization"), &retention = object(wide, "retention");

  const Sizes s = common::json::read<Sizes>(p, in(""));
  const DsaSizes d = common::json::read<DsaSizes>(dsa, in("dsa"));
  const MoeSizes m = common::json::read<MoeSizes>(moe, in("moe"));
  const GdpSizes g = common::json::read<GdpSizes>(gdp, in("gdp"));
  const MtpSizes t = common::json::read<MtpSizes>(mtp, in("mtp"));
  struct WideSizes {
    uint32_t num_residuals;
  };
  struct RetentionSizes {
    double max_forget;
  };
  struct QuantSizes {
    uint32_t block_size_in;
  };

  common::json::expect(p, Forms{.nope = "nope", .layer_naming_convention = "megatron", .ffn_type = "squared_relu"}, in(""));
  hold_unset(p, {"ragged_attention", "softmax_tanh_gating", "llama_4_scaling", "q_lora_rank", "kv_lora_rank",
                 "qk_rope_head_dim", "qk_nope_head_dim", "v_head_dim", "yarn", "kv_sharing"});
  common::json::expect(dsa, DsaForms{.match_nope = true, .fp8_indexer = true, .fp8_kv_cache = true}, in("dsa"));
  common::json::expect(moe,
                       MoeForms{.expert_latent_rms_norm = true, .shortcut_moe_pos1 = true, .use_load_balancing_bias = true,
                                .experts_fake_quant = "mxfp4", .renorm_strategy = "NORMALIZED_SIGMOID",
                                .router_bias_space = "score"},
                       in("moe"));
  common::json::expect(gdp, GdpForms{.n_v_heads = g.n_qk_heads, .output_gate = "mamba2", .decay = {.activation = "softplus"}},
                       in("gdp"));
  hold_unset(object(gdp, "decay"), {"lower_bound"});
  hold_unset(residual, {"residual_discount"});
  struct WideForms {
    bool wide_embedding = false;
  };
  common::json::expect(wide, WideForms{}, in("residual.wide_residual"));
  common::json::expect(quant,
                       Quant{.qformat_weight = "fp8_e4m3", .qscheme_weight = "BLOCK", .qformat_act = "fp8_e4m3",
                             .qscheme_act = "BLOCK", .qdynamic_act = true, .use_ue8m0_for_qscales = true,
                             .quantize_kv_a = false, .quantize_attn_projections = true,
                             .quantize_indexer_q_projection = true, .block_size_out = 1},
                       in("quantization"));
  common::json::expect(object(p, "converted"), Converted{.PackMxfp4RoutedExperts = true}, in("converted"));
  // the drafting layer: the model's own widths, its K/V in bf16
  common::json::expect(mtp,
                       MtpForms{.target_activation_layers = "-1", .norm_strategy = "megatron", .nope = "nope",
                                .is_moe = true, .shortcut_moe = true},
                       in("mtp"));
  hold_unset(mtp, {"ragged_attention", "dspark"});
  common::json::expect(draft, DsaSizes{d}, in("mtp.dsa"));
  common::json::expect(draft, DsaForms{.match_nope = true, .fp8_indexer = true, .fp8_kv_cache = false}, in("mtp.dsa"));

  if (m.num_shared_experts != 1) bad(std::format("'moe.num_shared_experts' is {:d}, not 1", m.num_shared_experts));
  if (t.n_layers != 1) bad(std::format("'mtp.n_layers' is {:d}, not 1", t.n_layers));
  if (m.num_experts_per_tok == 0 || m.num_experts_per_tok > m.num_experts)
    bad(std::format("'moe.num_experts_per_tok' is {:d} of {:d} experts", m.num_experts_per_tok, m.num_experts));

  Mistral5Desc out{
      .hidden = s.dim,
      .vocab = s.vocab_size,
      .trained_max_len = s.max_position_embeddings,
      .streams = common::json::read<WideSizes>(wide, in("residual.wide_residual")).num_residuals,
      .dense_inter = s.hidden_dim,
      .q_heads = s.n_heads,
      .head_dim = s.head_dim,
      .scale_block = common::json::read<QuantSizes>(quant, in("quantization")).block_size_in,
      .draft_layers = t.n_layers,
      .draft_depth = t.depth,
      .eps = s.norm_eps,
      .max_forget = common::json::read<RetentionSizes>(retention, in("residual.wide_residual.retention")).max_forget,
      .act_clamp = s.squared_relu_tanh_clamp_scale,
      .delta = {.heads = g.n_qk_heads, .qk_dim = g.qk_head_dim, .v_dim = g.v_head_dim, .conv = g.conv_kernel_size,
                .updates = g.num_householder},
      .index = {.topk = d.topk, .heads = d.n_heads, .dim = d.head_dim, .eps = d.norm_eps},
      .experts = {.count = m.num_experts, .top = m.num_experts_per_tok, .hidden = m.expert_latent_dim,
                  .inter = m.expert_hidden_dim, .shared_inter = m.expert_hidden_dim, .scale = m.routed_scale},
      .blocks = {}};
  const Value* const pattern = p.find("hybrid_layer_pattern");
  if (!pattern || !pattern->is_string()) bad("'hybrid_layer_pattern' is missing or not a string");
  if (pattern->str().size() != s.n_layers)
    bad(std::format("'hybrid_layer_pattern' has {:d} sublayers, 'n_layers' is {:d}", pattern->str().size(), s.n_layers));
  out.blocks = blocks_of(pattern->str());
  const Value* const sharing = dsa.find("sharing");
  if (!sharing || !sharing->is_string()) bad("'dsa.sharing' is missing or not a string");
  check_sharing(sharing->str(), out.blocks, s.n_layers);
  return out;
}

const Mistral5Desc& nano() {
  static const Mistral5Desc d{
      .hidden = 3072, .vocab = 262144, .trained_max_len = 1048576, .streams = 3, .dense_inter = 12288, .q_heads = 16,
      .head_dim = 256, .scale_block = 32, .draft_layers = 1, .draft_depth = 3, .eps = 1e-5, .max_forget = 0.1, .act_clamp = 16,
      .delta = {.heads = 24, .qk_dim = 128, .v_dim = 64, .conv = 4, .updates = 3},
      .index = {.topk = 2048, .heads = 4, .dim = 128, .eps = 1e-6},
      .experts = {.count = 512, .top = 10, .hidden = 768, .inter = 4096, .shared_inter = 4096, .scale = 3.16},
      .blocks = blocks_of("M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-")};
  return d;
}

}  // namespace model::mistral5
