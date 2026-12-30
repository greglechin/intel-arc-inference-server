#pragma once
#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>

#include "kernels/kernels.h"
#include "model/inkling2/inkling2.h"
#include "model/qwen4/qwen4exp.h"

// The widths the kernels are built at (their sets are src/kernels/<folder>/CMakeLists.txt's), and the row counts the
// lists of several folders share.
namespace kernels {

inline constexpr unsigned kVocabUsed = 248077;
inline constexpr unsigned kGdnHd = 128, kAbN = 128;

// --- the shape sets ------------------------------------------------------------------------------------------------
// A shape set is the values the binaries of its models bake (their sources' #ifndef defaults are Flash-Next's) and
// src/kernels/<folder>/CMakeLists.txt's add_<folder>_shape_set build at; a descriptor runs on the set its config.json's widths are
// (shapes_of). A set's binary names carry the shapes that differ from Flash-Next's, per source (qsa_tag: sparse_attention_select's
// _H<heads>); Flash-Next's own names carry none.
struct ShapeSet {
  const char* name;
  unsigned hidden, hc, hc_low, q_heads, kv_heads, head_dim, gdn_k_heads, gdn_v_heads, idx_heads, idx_dim;
  unsigned experts, top_k, inter, ple_heads, ple_dim, vocab;
  unsigned dense = 0;   // a dense model's intermediate_size (experts, top_k, inter 0); 0 on a MoE set
  bool gate_silu = false;   // the GDN output gate: silu (residual_step_gated_head / delta_prompt_head _OB), else sigmoid (_SIG)
  // experts_step_table's in-work-group K splits (UP_KS / DN_KS: src/kernels/experts/CMakeLists.txt's add_experts_shape_set)
  unsigned moe_up_ks = 4, moe_dn_ks = 2;
  // The wide lists' row count whose MoE finish (tp: and cards_step_sum) runs the next normed combine in its own launch
  // (HC_TAIL, residual/hyper_tail.h, the same bits); 0: never. It is faster at q4m's 16 rows only: slower at 5-8 rows
  // on both models, on Flash-Next at 16, and on q4m's 32-row list, so no other tail is built.
  unsigned hc_tail_rows = 0;
  // the target's attention and indexer preps take three rotary positions a token (M-RoPE: attention/mrope.h, a request's images):
  // they bind the _MR twins (mr_tag). Only a set's kMropeSets form, what shapes_of gives a descriptor with a vision
  // tower loaded (model::Qwen4ExpDesc::mrope); the sets below bind the plain binaries.
  bool mrope = false;
  constexpr unsigned idx_n() const { return (idx_heads + 1) * idx_dim; }
  // The derived widths (model::Qwen4ExpDesc's, GDN heads x 128): 10240, 16384, 13312, 6144, 12800 at Flash-Next's.
  constexpr unsigned hc_n() const { return hc * hidden; }
  constexpr unsigned qkvz_n() const { return (2 * gdn_k_heads + gdn_v_heads) * 128 + gdn_v_heads * 128; }
  constexpr unsigned qkvg_n() const { return 2 * q_heads * head_dim + 2 * kv_heads * head_dim; }
  constexpr unsigned z_n() const { return gdn_v_heads * 128; }   // out_proj's K = o_proj's (q heads x head dim)
  constexpr unsigned ple_e() const { return ple_heads * ple_dim; }
  constexpr unsigned ple_kv_n() const { return hc_n() + hidden; }
  constexpr unsigned slots() const { return top_k + 1; }
};
inline constexpr ShapeSet kFlashNext{"qwen3.8-flash-next", 2560, 4, 320, 24, 2, 256, 16, 48,
                                     4, 128, 512, 10, 640, 16, 160, 248320};

// q4d: the dense Qwen4 (model_type qwen4) at Qwen3.8-27B's hidden 5120, attention 24 / 4, GDN 16 / 48, intermediate
// 17408, with the class's 16 x 256 indexer and 4 / 640 hyper-connections, no PLE, the silu output gate
// (tools/testdata/q4d.config.json).
inline constexpr ShapeSet kQwen4Dense{"q4d", 5120, 4, 640, 24, 4, 256, 16, 48, 16, 256, 0, 0, 0, 0, 0, kFlashNext.vocab, 17408, true};

// q4m: Qwen4-MoE at Qwen4-35B-A3B's widths - hidden 2048, attention 16 / 2, GDN 16 / 32, 256 experts
// top 8 x 512, hyper-connections 4 / 256, PLE 16 x 128, Flash-Next's 4 x 128 indexer, the sigmoid gate
// (tools/testdata/q4m.config.json).
// Its MoE K splits 2 / 1 (bitwise q4ref at each split).
inline constexpr ShapeSet kQwen4Moe{"q4m", 2048, 4, 256, 16, 2, 256, 16, 32, 4, 128, 256, 8, 512, 16, 128, kFlashNext.vocab, 0, false, 2, 1, 16};
inline constexpr const ShapeSet* kShapeSets[] = {&kFlashNext, &kQwen4Dense, &kQwen4Moe};

// The sets whose checkpoints ship a vision tower (Flash-Next, q4m) with their M-RoPE twins bound: kShapeSets' order,
// null where a set builds none (q4d).
inline constexpr ShapeSet with_mrope(ShapeSet s) {
  s.mrope = true;
  return s;
}
inline constexpr ShapeSet kFlashNextMr = with_mrope(kFlashNext), kQwen4MoeMr = with_mrope(kQwen4Moe);
inline constexpr const ShapeSet* kMropeSets[] = {&kFlashNextMr, nullptr, &kQwen4MoeMr};

// `sh` is set `s` in either form (kShapeSets' or kMropeSets'): a set's name is its identity.
inline constexpr bool is_set(const ShapeSet& sh, const ShapeSet& s) { return std::string_view(sh.name) == s.name; }
static_assert(kFlashNext.idx_n() == 640);
static_assert(kFlashNext.hc_n() == 10240 && kFlashNext.qkvz_n() == 16384 && kFlashNext.qkvg_n() == 13312 &&
              kFlashNext.z_n() == 6144 && kFlashNext.ple_kv_n() == 12800 && kFlashNext.ple_e() == 2560);

// linear::out_variant names GDN out_proj and QSA o_proj by one K: equal in every set (6144; 4096 at q4m)
static_assert(kQwen4Moe.z_n() == kQwen4Moe.q_heads * kQwen4Moe.head_dim &&
              kQwen4Dense.z_n() == kQwen4Dense.q_heads * kQwen4Dense.head_dim);

// The set whose widths are d's, or nullptr (the config is no built set); with d.mrope (a vision tower loaded) its
// kMropeSets form where it has one.
inline const ShapeSet* shapes_of(const model::Qwen4ExpDesc& d) {
  for (size_t i = 0; i < std::size(kShapeSets); ++i) {
    const ShapeSet* s = kShapeSets[i];
    if (d.hidden == s->hidden && d.hc == s->hc && d.hc_low == s->hc_low && d.q_heads == s->q_heads &&
        d.kv_heads == s->kv_heads && d.head_dim == s->head_dim && d.gdn_k_heads == s->gdn_k_heads &&
        d.gdn_v_heads == s->gdn_v_heads && d.idx_heads == s->idx_heads && d.idx_dim == s->idx_dim &&
        d.experts == s->experts && d.top_k == s->top_k && d.moe_inter == s->inter && d.shared_inter == s->inter &&
        d.ple_heads == s->ple_heads && d.ple_dim == s->ple_dim && d.vocab == s->vocab && d.dense_inter == s->dense &&
        d.gate_silu == s->gate_silu)
      return d.mrope && kMropeSets[i] ? kMropeSets[i] : s;
  }
  return nullptr;
}

// As shapes_of, throwing when d is no built set.
inline const ShapeSet& shapes(const model::Qwen4ExpDesc& d) {
  if (const ShapeSet* s = shapes_of(d)) return *s;
  throw std::runtime_error(d.name + ": its widths (hidden " + std::to_string(d.hidden) + ", " + std::to_string(d.q_heads) +
                           " / " + std::to_string(d.kv_heads) + " heads, indexer " + std::to_string(d.idx_heads) + " x " +
                           std::to_string(d.idx_dim) + ", " + std::to_string(d.experts) + " experts top " +
                           std::to_string(d.top_k) + " x " + std::to_string(d.moe_inter) +
                           ") are no built shape set; add one with the add_<folder>_shape_set lines of src/kernels/<folder>/CMakeLists.txt");
}

// sparse_attention_select's name tag: "" at Flash-Next's 4 x 128, else "_H<heads>" (+ "D<dim>" off 128).
inline std::string qsa_tag(const ShapeSet& s) {
  if (s.idx_heads == kFlashNext.idx_heads && s.idx_dim == kFlashNext.idx_dim) return "";
  return "_H" + std::to_string(s.idx_heads) + (s.idx_dim == kFlashNext.idx_dim ? "" : "D" + std::to_string(s.idx_dim));
}

// "_MR" on a set with M-RoPE: the target's attention_step_prep, indexer prep and prompt-pass writers (attention/step.cl / attention/cache_int8.cl /
// attention/prompt_prep.cl / sparse_attention/select.cl at -DMROPE; the prompt pass's also MROPE_ROWS). The MTP head's own writers (attention_step_prep _S1,
// the _KVO prompt writer, the indexer's prompt-pass prep) stay at index positions and carry no tag.
inline std::string mr_tag(const ShapeSet& s) { return s.mrope ? "_MR" : ""; }

// The other sources' tags (the add_<folder>_shape_set functions): residual_hyper / drafter_mtp_fuse / the HC fin "_D<hidden>"
// (+ "L<low rank>" off 320), embedding_ngram_step / embedding_ngram_prompt "_D<hidden>P<heads>x<dim>", the decode attention "_Q<q>KV<kv>" - each ""
// at Flash-Next's shapes.
inline std::string hc_tag(const ShapeSet& s) {
  if (s.hidden == kFlashNext.hidden && s.hc_low == kFlashNext.hc_low) return "";
  return "_D" + std::to_string(s.hidden) + (s.hc_low == kFlashNext.hc_low ? "" : "L" + std::to_string(s.hc_low));
}
inline std::string ple_tag(const ShapeSet& s) {
  return s.hidden == kFlashNext.hidden && s.ple_heads == kFlashNext.ple_heads && s.ple_dim == kFlashNext.ple_dim
             ? ""
             : "_D" + std::to_string(s.hidden) + "P" + std::to_string(s.ple_heads) + "x" + std::to_string(s.ple_dim);
}
inline std::string attn_tag(const ShapeSet& s) {
  return s.q_heads == kFlashNext.q_heads && s.kv_heads == kFlashNext.kv_heads
             ? ""
             : "_Q" + std::to_string(s.q_heads) + "KV" + std::to_string(s.kv_heads);
}
inline constexpr unsigned router_n(const ShapeSet& s) { return (s.experts + 1 + 15) / 16 * 16; }   // 528, 272
inline std::string m_(unsigned M) { return "_M" + std::to_string(M); }

// The list over several requests' verifies: a list binary's build over every request's run in one launch (attention_step_prep /
// attention_step_prep_kv8, sparse_attention_select's and sparse_attention_step's RUNS: the segment table, each run's Control and page table), at the list's
// rows; bound in its paged form (kv_paged). sparse_attention_select's is its 4-row decode form at the list's rows
// (sparse_attention::qsa_variant(M)): runs of at most 4 rows. `runs`: the list's requests - up to 4 the 4-run build (_RUNS4), up to 8
// the 8-run one (_RUNS8: a tp card's 32-row list, src/kernels/runs_table.h), up to 16 the 16-run one (_RUNS16: its
// 64-row list).
inline constexpr unsigned runs_build(unsigned runs) { return runs > 8 ? 16 : runs > 4 ? 8 : 4; }
inline std::string runs_variant(const std::string& v, unsigned runs = 4) {
  return v + "_RUNS" + std::to_string(runs_build(runs));
}

// =================================================================================================================
// Qwen3.8-Flash-Next's PREFILL binaries by name - the host half of src/kernels/CMakeLists.txt's
// prefill block. A chunk of at most kPfC positions on the `l0` backend (model/qwen4/prompt.h has the walk):
// the linears as slab GEMMs (linear/prompt_bf16.cl's linear_prompt_bf16_T0 over int4 dequant slabs or bf16 slabs), HC /
// indexer / PLE-gather sources rebuilt at M = kPfC, Qwen3.8's GDN chain (mqb::blocks::PromptDelta) with the sigmoid gated head,
// flash at 24 / 2 heads for the rows with <= 2051 visible positions and sparse_attention_prompt over each row's
// own list past them, the MoE through a 512-expert ushort sort and grouped GEMMs. New sources
// (src/kernels/):
//   experts/prompt_table.cl    experts_prompt_table_sort, experts_prompt_table_gather[_routed], experts_prompt_table_dequant_{gu,dn}, experts_prompt_table_combine
//   sparse_attention/prompt.cl   sparse_attention_prompt (DPAS over a gathered list)                               card only
//   embedding/ngram_prompt.cl    embedding_ngram_prompt_gate, embedding_ngram_prompt_conv, embedding_ngram_prompt_ring                               plain OpenCL C
// and three existing sources take a define each: delta/prompt_head.cl GDN_GATE_SIGMOID (`delta_prompt_head_SIG`),
// sparse_attention/select.cl QSA_PF
// (the M = kPfC prep without the in-launch ring write + sparse_attention_select_ring; `_PF`), embedding/ngram_step.cl PLE_PF (the gather's tokens
// from the chunk's id buffer, no ring write; `_PF`).
// the binaries that bake the chunk's rows (M = C: the HC, the indexer, the PLE gather and block, the head pass,
// tp's fold) are also built at kPfCWide; a variant's `C` is the scratch's chunk rows (model::qwen4::kPfC or
// kPfCWide), never a chunk's own (the fold's slots are M rows apart). In these sources M only bounds n_active, so a
// row's bits are the same at either build.
inline constexpr unsigned kPfC = 2048, kPfCWide = 4096, kPfCMax = 16384, kPfTm = 32, kPfSlab = 1024;

// a tensor-parallel card's prefill binaries (src/kernels/CMakeLists.txt's tensor-parallel prefill block, a shape set's
// add_q4_shape_set_tp; the walk: model/qwen4/prompt.cc, tp). The card's linears, GDN at half the heads
// (8 / 24 at Flash-Next's), the attention at half the q / kv heads (12 / 1), the MoE at the half width (320) with the
// down's bf16 rows and the card's combine, the fold of the two cards' partials. `sh` the model's set.
inline constexpr unsigned kTpGdnK = 8, kTpGdnV = 24, kTpQHeads = 12, kTpKvHeads = 1;

// =================================================================================================================
// Qwen3.8-Flash-Next's MTP head and verify lists by name - the host half of src/kernels/
// CMakeLists.txt's block (B70_Q4EXP and B70_MTP). What the lists bind (model/qwen4/record.cc):
//   verify at M = k + 1 (1..4), every device: decode list at M rows - every kernel rebuilt at M = 2..4 (the
//     sources, attention_step_prep _Q24KV2 / _S1, residual_step_gated_head _SIG, embedding_step D2560, the GEMVs at this family's
//     shapes) - with the GDN step `delta_step_defer_M<M>_G1` (verify-cost-m8's DEFERRED build, no per-row state,
//     the committed rows replayed by the next launch; PEND_PAR = ONE layer's pending rows: the engine lays a layer's
//     two parities side by side, layer-major, so it does not bake a layer count - Qwen3.8's `delta_step_defer_M<M>`
//     bakes 48 layers a parity) and, on the PLE layer at M > 1, embedding_ngram_prompt (three-launch
//     cut of embedding_ngram_step_block, which is M = 1 only) at C = 4; head_argmax_stage1_M<M> is Qwen3.8's (vocab 248077 used);
//   the head's KV pass in every verify list (last device): drafter_mtp_fuse (norm, fuse) at M, fc_embedding linear_step_bf16 {2560,
//     2560} at M and fc_hidden at M = 4 a row, the attn side's gated residual (_X: H materialised by the fuse), the
//     head's bf16 q||gate||k||v and indexer at M, attention_step_prep _Q24KV2_S1 and sparse_attention_select at M;
//   a draft step (M = 1): drafter_mtp_fuse_M1, the fc's, the head's QSA layer (bf16 dense, int4 experts, bf16 shared: _SHB) and
//     its final mixer, lm_head, argmax - every M = 1 decode binary but drafter_mtp_fuse and the fc's;
//   the prefill's head pass (M = kPfC): drafter_mtp_fuse _PF (the chunk's ids), the fc's as bf16 slabs {2560, 2560}, then the prefill's
//     binaries (combine _X / _Y_NN, the HC down slab, up_mix, the k||v slab of q||gate||k||v, the indexer slab,
//     attention_prompt_prep_q16, sparse_attention_select _PF).
// The norm form of pre_fc_norm_hidden is a binary: `_SINGLE` (one RMS over the row's 10240, vLLM's) or
inline constexpr unsigned kMtpVerifyRows = 4;   // = model::qwen4::kVerifyRows

// The 16-row verify list (prompt lookup's long runs; src/kernels/CMakeLists.txt's 16-row block, model::qwen4::
// kWideRows): the verify list's walk at 16 rows, its ids in Control::wide_cur / wide_out. Where a rejected row would
// overwrite a ring slot the next step reads, the list writes none and the commit list writes the accepted rows':
// the indexer prep is sparse_attention/select.cl's prefill form at the GEMV's pitch (sparse_attention::wide_qsa_variant: sparse_attention_select_ring is its commit
// launch), the PLE gather its prefill form (ids from wide_cur) and the PLE block embedding_ngram_prompt at C = 16 (its ring launch
// at the commit). The CPU route's MoE build (experts_step_table_M16_..._TBL_U_CPU) is bound where the engine has the route.
// The 8-row verify lists (the DFlash drafter's up to 7 drafts; the 8-row block, model::qwen4::kDfRows) are the
// same form at M = 5..8 rows: a 5..8-row launch would overwrite tail-ring slots of the open block, so their ring
// writes move to the commit list as well. Their ids are Control::cur_token / out_token (8 slots: the narrow lists'
// embedding_step and head_argmax_stage2), the engine copying them to wide_cur for the PLE gather and the commit's ring.
inline constexpr unsigned kWideRows = 16;
using InklingDesc = model::Inkling2Desc;

namespace window_text {
inline constexpr unsigned kRows = 65536, kHidden = 2048, kQHeads = 16, kKvHeads = 4, kHd = 128;
inline constexpr unsigned kQkvN = 3088, kQkvLd = 3328, kWindow = 256, kTaps = 7;
inline constexpr unsigned kG = 16;                                    // residual_prompt_fold / norm / post-add chunks
inline constexpr unsigned kNormW = 16;                                // residual_step_window_norm's work-groups a row
inline constexpr unsigned kConvWg = 256;
inline constexpr unsigned kKt = 64, kRpw = 8, kHpw = 4;               // the flash's key tile, rows, heads a work-group
inline constexpr unsigned kSetRpw = 16;                               // the full layers' `set` flash: rows a sub-group
}  // namespace window_text

namespace window_audio {
// d1-Omni-2B's audio encoder (an LFM2 over one clip's rows) and its downsampler: hidden 768, 8 / 4 heads x 96,
// q||k||v 1536, a causal window of 32, 3 conv taps; the downsampler's maps hold 256 channels over 128 mel bins. A clip
// is at most kRows rows (the attention prep build's M).
inline constexpr unsigned kRows = 7680, kHidden = 768, kQHeads = 8, kKvHeads = 4, kHd = 96;
inline constexpr unsigned kQkvN = 1536, kWindow = 32, kTaps = 3;
inline constexpr unsigned kMel = 128, kConvCh = 256;                  // media_audio_conv's work-group is kConvCh
inline constexpr unsigned kRpw = 16, kHpw = 2;                        // the flash: rows a sub-group, heads a work-group
inline constexpr unsigned kG = 3;                                     // residual_prompt_fold / norm chunks (and the norm's WGs)
}  // namespace window_audio

}  // namespace kernels
