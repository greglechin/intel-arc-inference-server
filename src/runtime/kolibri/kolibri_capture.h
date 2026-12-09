#pragma once
#include <cstdint>
#include <vector>

#include "l0/context.h"
#include "l0/memory.h"
#include "loader/kolibri1_loader.h"
#include "runtime/capture.h"   // CapturedStep - the same record
#include "runtime/kolibri/kolibri_buffers.h"

// Kolibri-1's decode step, captured once and replayed per token - a straight walk (every per-token value read
// from runtime::Control at execution, the expert ids produced and consumed on the device) over every layer:
//
//   first        kol_embed_gather, prep_res_fold SP0 (Σ resid² for layer 0's norm)
//   every layer  kol_norm_finish (input_layernorm), q||k||v GEMV (gemv int4 S2 | gemv_bf16),
//                kol_attn_prep (q/k head norm, RoPE in sliding layers; k, v -> the ring or the cache),
//                kol_attn_decode + kol_attn_reduce, o_proj GEMV,
//                prep_res_fold _Z (o_proj's row `a` and Σa²), kol_post_add (post_attn_norm, resid +=,
//                Σ resid²), kol_norm_finish (post_attention_layernorm), router gemv_bf16 (fp32 logits),
//                kol_route, kol_moe_gate_up, kol_moe_down (into `mo`), prep_res_fold SP0 (Σmo²),
//                kol_post_add (post_ffn_norm)                                       15
//   last         kol_norm_finish (model.norm), lm_head (gemv_bf16 | gemv_i8w), the two argmax stages
//
// 756 launches at 50 layers (runtime::kolibri::decode_launches), asserted at capture.
//
// tap (debug): `resid` copied to tap row l after each layer's last launch (layer l's output), or after its
// attention half's kol_post_add (tap_at AfterAttn).
namespace runtime::kolibri {

CapturedStep build(l0::Context& ctx, const loader::KolDevicePart& part, const model::Kolibri1Desc& d,
                   KolibriBuffers& b, l0::Mem* tap = nullptr, TapAt tap_at = TapAt::LayerOut);

// Kolibri DSpark: the verify lists - the same walk at M = 1..8 rows over KolibriVerifyBuffers' scratch (the
// persistent group, KV and rings, is KolibriBuffers'), the anchor and up to 7 drafts at positions pos .. pos + M - 1
// (n_active = M; the gather reads Control::cur_token[0..M-1]), with these changes:
//   every M-row launch runs exactly M real rows (one captured list per M); the attention is the flash form only, and at
//   M > 4 runs twice (kol_attn.cl's M <= 4 builds) - rows 0..3 over the Control block, rows 4..M-1 over control_hi (pos
//   + 4, M - 4 rows), each with its own attn_q / attn_out rows (verify_list_launches counts the second pair);
//   the head at M rows writes [M][vocab] fp32 logits; argmax stage 2 writes out_token[0..M-1] - and advances
//   Control::pos / cur_token[0], which KolibriEngine::verify puts back (the host commits);
//   with a drafter (`taps`), after layer l's last kol_post_add (l in tap_layers) every row's residual is copied into taps
//   [row][tap][hidden].
// The launch count is runtime::kolibri::verify_list_launches' (asserted).
struct VerifyBind {
  KolibriVerifyBuffers* vb = nullptr;                 // the verify scratch and control_hi
  uint32_t M = 1;
  l0::Mem* taps = nullptr;                            // a drafter's taps() bf16 [8][taps][hidden], or null
  const std::vector<uint32_t>* tap_layers = nullptr;  // ascending, each < the target's layers
};
CapturedStep build_verify(l0::Context& ctx, const loader::KolDevicePart& part, const model::Kolibri1Desc& d,
                          KolibriBuffers& b, const VerifyBind& v);

}  // namespace runtime::kolibri
