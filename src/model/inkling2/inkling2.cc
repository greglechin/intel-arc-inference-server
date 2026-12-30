#include "model/inkling2/inkling2.h"

#include <cmath>
#include <stdexcept>
#include <string_view>
#include "common/json_reflect.h"
#include "model/inkling2/expert_fp_config.h"

namespace model {
namespace {
using J = common::json::Value;
using D = Inkling2Desc;

[[noreturn]] void refuse(const std::string& what) {
  throw std::runtime_error("Inkling 2 Mini: " + what + ". Use the fixed-loop Inkling 2 Mini checkpoint.");
}

[[noreturn]] void unsupported(std::string_view key, const std::string& expected) {
  refuse(std::string(key) + " must be " + expected);
}

// config.json's keys held to the descriptor by common::json::expect, in the order the checks run: a member without an
// initializer is required, the rest may be absent (their initializer is the class default the engine is written for).
struct LoopKeys {
  bool is_varloop;
  uint32_t core_start, core_end, num_passes, gate_rank;
};
struct TextKeys {   // text_config
  std::string model_type;
  LoopKeys loop_config;
  uint32_t num_hidden_layers, hidden_size, num_attention_heads, num_key_value_heads, head_dim, swa_head_dim,
      swa_num_attention_heads, swa_num_key_value_heads, d_rel, rel_extent, sliding_window_size, sconv_kernel_size,
      n_layers_per_attn_res_block, n_routed_experts, num_experts_per_tok, n_shared_experts, intermediate_size,
      route_scale, vocab_size, unpadded_vocab_size, model_max_length;
  double mlp_gate_softcap, mlp_up_softcap, final_logit_softcapping;
  uint32_t log_scaling_n_floor;
  bool q_bias, o_bias, use_value_norm_no_gamma, attn_res_normalize_values, use_gate_bias;
  std::string scoring_func = "sigmoid";
};
struct DraftKeys {   // mtp_config: the DSpark drafter
  uint32_t num_hidden_layers, hidden_size, num_attention_heads, num_key_value_heads, head_dim, intermediate_size,
      sliding_window_size, markov_rank, block_size, rope_theta;
  bool q_bias, o_bias;
  std::string markov_head_type;
  uint32_t max_position_embeddings = D::trained_max_len;
};

float positive(const J& j, const char* key) {
  const float n = float(j.at(key).num());
  if (!std::isfinite(n) || n <= 0) unsupported(key, "finite and positive");
  return n;
}

}  // namespace

Inkling2Desc inkling2_desc_from_config(const J& config, const J& quant) {
  if (config.at("model_type").str() != kInkling2Type) unsupported("model_type", std::string(kInkling2Type));
  const auto fail = [](const std::string& what) { refuse(what); };
  const auto& t = config.at("text_config");
  common::json::expect(
      t,
      TextKeys{.model_type = "inkling2_loop_text",
               .loop_config = {.is_varloop = false, .core_start = D::core_start, .core_end = D::core_end,
                               .num_passes = D::passes, .gate_rank = D::controller_rank},
               .num_hidden_layers = D::layers, .hidden_size = D::hidden, .num_attention_heads = D::q_heads,
               .num_key_value_heads = D::kv_heads, .head_dim = D::head_dim, .swa_head_dim = D::head_dim,
               .swa_num_attention_heads = D::q_heads, .swa_num_key_value_heads = D::kv_heads,
               .d_rel = D::relative_dim, .rel_extent = D::relative_extent, .sliding_window_size = D::window,
               .sconv_kernel_size = D::conv_taps, .n_layers_per_attn_res_block = D::block_layers,
               .n_routed_experts = D::experts, .num_experts_per_tok = D::top_k, .n_shared_experts = 0,
               .intermediate_size = D::inter, .route_scale = D::routed_scale, .vocab_size = D::vocab,
               .unpadded_vocab_size = D::vocab_used, .model_max_length = D::trained_max_len,
               .mlp_gate_softcap = D::gate_cap, .mlp_up_softcap = D::up_cap, .final_logit_softcapping = D::logit_cap,
               .log_scaling_n_floor = 8192, .q_bias = false, .o_bias = false, .use_value_norm_no_gamma = true,
               .attn_res_normalize_values = true, .use_gate_bias = true},
      fail);
  D d;
  d.eps = positive(t, "rms_norm_eps");
  d.qk_clip = positive(t, "qk_l2_clip_threshold");
  d.relative_clip = positive(t, "rel_l2_clip_threshold");
  d.log_alpha = positive(t, "log_scaling_alpha");
  d.log_floor = uint32_t(t.at("log_scaling_n_floor").num());
  const auto eos = config.at("eos_token_id").num();
  if (!(eos >= 0 && eos < D::vocab_used && std::floor(eos) == eos)) unsupported("eos_token_id", "a live token ID");
  d.eos = uint32_t(eos);
  for (const auto& val : t.at("local_layer_ids").arr()) {
    const auto n = val.num();
    if (!(n >= 0 && n < D::layers && std::floor(n) == n) || d.local[uint32_t(n)])
      unsupported("local_layer_ids", "distinct layer indices");
    d.local[uint32_t(n)] = true;
  }
  const auto formats = inkling2::expert_fp_formats(quant);
  for (uint32_t l = 0; l < D::layers; ++l) {
    if (d.local[l] != ((l + 1) % D::block_layers != 0))
      unsupported("local_layer_ids", "sliding attention except layers 5, 11, 17 and 23");
    const auto prefix = inkling2_layer_prefix(l) + "mlp.experts.";
    const auto up = formats.find(prefix + "w13_weight"), down = formats.find(prefix + "w2_weight");
    if (up == formats.end() || down == formats.end() || up->second != down->second)
      unsupported(prefix + "weight_transform", "matching NVFP4 or MXFP8 formats");
    d.expert_format[l] = up->second;
  }
  auto add = [&](uint32_t first, uint32_t last, uint32_t pass, bool controller) {
    for (uint32_t l = first; l < last; ++l) {
      auto& slot = d.local[l] ? d.window_visits : d.full_visits;
      d.visits.push_back({l, pass, d.local[l] ? D::window : 0, slot++, uint32_t(d.visits.size()),
                          controller, l % D::block_layers == 0});
    }
  };
  add(0, D::core_start, 0, false);
  for (uint32_t p = 0; p < D::passes; ++p) add(D::core_start, D::core_end, p, p != 0);
  add(D::core_end, D::layers, D::passes - 1, false);

  const auto& m = config.at("mtp_config");
  common::json::expect(m,
                       DraftKeys{.num_hidden_layers = D::draft_layers, .hidden_size = D::hidden,
                                 .num_attention_heads = D::q_heads, .num_key_value_heads = D::kv_heads,
                                 .head_dim = D::head_dim, .intermediate_size = D::draft_inter,
                                 .sliding_window_size = D::window, .markov_rank = D::markov_rank, .block_size = 8,
                                 .rope_theta = 1000000, .q_bias = false, .o_bias = false,
                                 .markov_head_type = "rnn_hidden"},
                       fail);
  auto& draft = d.draft;
  draft.form = mqb::speculation::dflash::DFlashForm::OwnDSpark;
  draft.architecture = "Inkling 2 Mini DSpark";
  draft.version = 1;
  draft.layers = D::draft_layers;
  draft.hidden = D::hidden;
  draft.q_heads = D::q_heads;
  draft.kv_heads = D::kv_heads;
  draft.head_dim = D::head_dim;
  draft.inter = D::draft_inter;
  draft.vocab = D::head_rows;
  draft.num_target_layers = D::visit_count;
  draft.window = {D::window, 0, D::window};
  draft.causal = {false, false, false};
  draft.block = 8;
  draft.sel_rank = D::markov_rank;
  draft.softcap = D::logit_cap;
  draft.theta = m.at("rope_theta").num();
  draft.eps = positive(m, "rms_norm_eps");
  if (draft.eps != 1e-6f) unsupported("mtp_config.rms_norm_eps", "1e-6");
  const auto& local = m.at("local_layer_ids").arr();
  if (local.size() != 2 || local[0].num() != 0 || local[1].num() != 2)
    unsupported("mtp_config.local_layer_ids", "[0, 2]");
  const auto& taps = m.at("target_layer_ids").arr();
  constexpr std::array<uint32_t, 4> expected{5, 23, 41, 48};
  if (taps.size() != expected.size()) unsupported("mtp_config.target_layer_ids", "[5, 23, 41, 48]");
  for (size_t i = 0; i < expected.size(); ++i) {
    if (taps[i].num() != expected[i]) unsupported("mtp_config.target_layer_ids", "[5, 23, 41, 48]");
    draft.taps.push_back(expected[i]);
  }
  return d;
}

}  // namespace model
