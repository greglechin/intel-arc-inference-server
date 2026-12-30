#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "common/json.h"

namespace model {
struct BlockDrafter;   // model/settings.h
}

// a DFlash / DFlash 2 drafter as data - the checkpoint's config.json held to the semantics
// tools/oracle/dflash_ref.py ports from vLLM (`config_from_dict`, `resolve_layer_attention`), and the drafter held
// to the target it drafts for. Host only (no device, no file I/O beyond what the caller parsed).
//
// One descriptor covers both versions, switched by the checkpoint's config: DFlash 2
// (`DFlash2DraftModel`, or a dflash_config naming `selector_rank` / `conv_kernel_size`) adds the two grouped
// convolutions per layer and the candidate selector; DFlash (v1, `DFlashDraftModel`) has neither and drafts each
// mask row from its own logits.
//
// **Refused by name** (each throw names the key): a quantization_config other than an AutoRound int4 export's
// (quant_method auto-round or gptq; its arithmetic held by the drafter's table), an activation other than silu,
// a rope_type other than default or partial rotary, `sample_from_anchor` (not DFlash), `use_aux_hidden_state` false (no fc), target_layer_ids not strictly increasing,
// a draft vocabulary of the drafter's own (`draft_vocab_size` != vocab_size: d2t, which DFlash 2 does not define),
// attention biases, an attention value scale or sink bias (no checkpoint we serve has one), a conv
// group that does not divide the hidden size, a block below 2 rows.
namespace mqb::speculation::dflash {

// Whose semantics a drafter follows. Vllm: (DFlash / DFlash 2 from vLLM's qwen3_dflash*.py - every field
// below).
//
// DSpine (`DSpineDraftModel`; Tencent/DSpine's dspine_mlx model.py / bridge.py /
// propose.py, which port sglang_dspine's forward): the DFlash v1 backbone (no convolutions, no selector) with
//   * causal attention inside the block (is_causal), mask rows at the position they predict (DFlash's rule, rows 1 .. K);
//   * the code bridge after every layer: the layer's output row read down to a code (code_size), each row's code gated
//     into the next row's features (rank), written back to the hidden size;
//   * the serial refinement over the head's top head_topk a row: the pairwise table of the last write's gate between the
//     predecessor's pick and each candidate, walked left to right - DFlash 2's selector walk with a gated edge
//     (sel_rank = the bridge's rank, sel_top_k = head_topk).
// block_size sits at the top level of its config, the rest under dflash_config.
enum class DFlashForm : uint32_t { Vllm = 0, OwnDSpark = 4, DSpine = 5 };

struct DFlashDesc {
  DFlashForm form = DFlashForm::Vllm;
  uint32_t version = 2;                 // 1 = DFlash, 2 = DFlash 2
  uint32_t layers = 0, hidden = 0, q_heads = 0, kv_heads = 0, head_dim = 0, inter = 0;
  uint32_t vocab = 0;                   // config.json vocab_size: the target's embedding / head rows
  uint32_t block = 0;                   // dflash_config.block_size: 1 anchor + (block - 1) mask rows
  uint32_t mask_id = 0;                 // dflash_config.mask_token_id
  uint32_t num_target_layers = 0;       // config.json num_target_layers (0 = not declared)
  std::vector<uint32_t> taps;           // dflash_config.target_layer_ids: the residual AFTER each target layer
  std::vector<uint32_t> window;         // per layer: the sliding window, 0 = full attention
  std::vector<bool> rope;               // per layer: q and k are rotated (all but no_rope_layers)
  // dflash_config.tap_mode "block_readout": a tap is what the block behind the target layer reads, behind its norm (the
  // last layer's: the final norm's output). Else the residual after the layer.
  bool readout = false;
  std::vector<bool> causal;             // per layer (`is_causal`, then dflash_config.causal, then layer types)
  float eps = 1e-6f;
  double theta = 1e6;                   // rope_parameters.rope_theta (default rope, full rotary)
  bool neox = true;
  // DFlash 2 only (0 / 1.0 / 0 on v1):
  uint32_t conv_group = 0, conv_taps = 0, sel_rank = 0, sel_top_k = 0;
  float in_scale = 1.0f;                // input_embedding_scale
  float out_mult = 1.0f;                // v2: output_multiplier; v1: logit_scale (the head's scale)
  float softcap = 0.0f;                 // v2: final_logit_softcapping (0 = none)
  // v2: selector_softcap_mode "after_correction" - the unary logits stay raw and the softcap is applied to the edge
  // score (cap tanh((unary + edge) / cap)); vLLM's default "before_correction" caps the unary.
  bool softcap_after = false;
  std::string architecture;
  // DSpine only: the bridge's code width (selected_prefix_code_bridge.code_size); its rank is sel_rank, the refinement's
  // candidates a row sel_top_k.
  uint32_t code_size = 0;

  uint32_t q_n() const { return q_heads * head_dim; }
  uint32_t kv_n() const { return kv_heads * head_dim; }
  uint32_t qkv_n() const { return q_n() + 2 * kv_n(); }      // q || k || v, the block's projection
  uint32_t gate_up_n() const { return 2 * inter; }           // gate || up, concatenated
  uint32_t groups() const { return conv_group ? hidden / conv_group : 0; }
  // kernel_projection's rows: [2 sides (prepare, finish)][conv_taps][groups].
  uint32_t kproj_n() const { return 2 * conv_taps * groups(); }
  uint32_t max_k() const { return block - 1; }
  uint32_t fc_k(uint32_t target_hidden) const { return uint32_t(taps.size()) * target_hidden; }
  bool v2() const { return version == 2; }
  bool all_sliding() const;             // every layer has a window (a ring suffices)
  bool all_rotated() const;             // every layer has RoPE
  uint32_t max_window() const;          // the largest window (0 when none is sliding)
  bool dspine() const { return form == DFlashForm::DSpine; }
  // The context positions a block row reads back from the anchor: window - 1 (the vLLM rule |q - k| <= window - 1).
  uint32_t context_reach(uint32_t layer) const { return window.at(layer) - 1; }
};

// The target a drafter is held to, by its parts.
struct DFlashTargetShape {
  std::string name;
  uint32_t layers = 0, hidden = 0;
  uint32_t vocab_rows = 0;              // its lm_head's (and embedding's) rows
  uint32_t taps = 0;                    // the hidden rows it can tap, where they are not one a layer
};

// config.json -> the descriptor (refusals above). `architectures[0]` must be DFlashDraftModel or DFlash2DraftModel
// - or DSpineDraftModel.
// DSpine: DSpineDraftModel, refused by name besides DFlash's rules (config.py's checks): draft_block_causal false, a
// decode mode other than serial, a terminal write, a feature write mode other than independent, feature writes off,
// feature layers other than every layer, a code bridge without code_size / rank, a refinement other than
// exact_sender version 1, a second pass other than serial_table redoing the last layer, and refinement widths that
// disagree.
// DSpark: DSparkDraftModel (the speculators form above), refused by name besides DFlash's rules: no
// transformer_layer_config, sample_from_anchor not true (absent is refused too: speculators' default is true, vLLM's
// update_dspark reads false), a markov_head_type other than vanilla, markov_rank 0, a quantization_config (bf16 first),
// sliding_window_non_causal true, tie_word_embeddings, aux_hidden_state_layer_ids holding 0, and a target_hidden_size that
// is not the drafter's hidden size.
DFlashDesc dflash_desc_from_config(const common::json::Value& config_json);
// True for those four architectures (a CLI's dispatch reads only this).
bool is_dflash_architecture(const std::string& architecture);
inline constexpr const char* kDSpineArchitecture = "DSpineDraftModel";

// The drafter held to its target: it shares the target's embedding and lm_head, so
// its hidden size must be the target's and its vocab_size the target's head rows (`target_vocab_rows`); every tap
// layer must exist (target_layer_ids[i] < target.layers - the residual after the last layer is the pre-final-norm
// hidden, a legal tap); a declared num_target_layers must equal target.layers; the mask id must be a row of the shared
// embedding (< target_vocab_rows; a padded row is legal). Throws naming the key.
void check_dflash_target(const DFlashDesc& d, const DFlashTargetShape& target);
// The drafter held to its description in the settings of the model `model` (src/model/<model>/config.jsonc, "drafters"),
// before the device. Throws naming the model, the key of the checkpoint's config.json and both values.
void check_drafter(const DFlashDesc& d, const model::BlockDrafter& as, std::string_view model);
// one `--parallel tp` card's half of a drafter (a block drafter in halves) - half the q and kv heads
// and half the MLP; every other field the whole drafter's (its hidden, layers, taps, window, convolutions, selector,
// vocabulary). Throws unless the heads and the MLP halve into whole 16-row tiles.
DFlashDesc dflash_tp_card_desc(const DFlashDesc& d);

}  // namespace mqb::speculation::dflash
