#pragma once
#include <string>

#include "kernels/embedding/variants.h"
#include "kernels/kernels.h"
#include "kernels/shapes.h"

// The names of this folder's kernels (embedding/) and the shapes their launches take.
namespace kernels::embedding {

// The token-boundary kernels (src/kernels/embedding/step.cl, head/argmax.cl). `M` is
// the launch grid's y extent, i.e. the tokens in flight; it appears in the name
// because the runtime asks for kernels by (kernel, M), even though these two
// generate M-independent code (M only bounds a compile-time assert).
inline std::string embed_gather_variant(unsigned M, unsigned hidden = kRefHidden) {
  return "embedding_step_M" + std::to_string(M) + hidden_suffix(hidden);
}
inline std::string pf_embed_gather_variant(unsigned hidden = kRefHidden) {
  return "embedding_prompt" + hidden_suffix(hidden);
}
inline constexpr unsigned kPleEos = 248044;
inline constexpr unsigned kPleRing = 16;      // the PLE id ring and conv ring: slot p % 16 (rows p - 3, p - 6, p - 9)
inline constexpr unsigned kPleWg = 160, kPleBlockWg = 256;
inline constexpr unsigned kPleCheckWg = 64;
inline constexpr unsigned kEmbedWg = 256;
inline constexpr unsigned kPleConsts = 3 + 2 * kFlashNext.ple_heads;   // u64: multipliers [3], sizes [16], offsets [16]

// embedding/ngram_step.cl: the gather by the table's scale dtype (bf16 the default file), the block, the check. `staged`: the q
// rows the host staged (--n-gram-location ssd, _ST; bf16 scales only).
// `pf`: the prefill form (_PF, before the staged tag and the shape tag).
inline std::string ple_gather_variant(unsigned M, bool bf16_scale, bool staged = false, const ShapeSet& sh = kFlashNext,
                                      bool pf = false) {
  return "embedding_ngram_step_gather" + m_(M) + (bf16_scale ? "_BF16" : "_F32") + (pf ? "_PF" : "") + (staged ? "_ST" : "") +
         ple_tag(sh);
}
inline std::string ple_block_variant(unsigned M, const ShapeSet& sh = kFlashNext) { return "embedding_ngram_step_block" + m_(M) + ple_tag(sh); }

// embedding_ngram_step_check lives in every embedding_ngram_step binary; the engine binds the gather's.
inline std::string ple_check_variant(bool bf16_scale, const ShapeSet& sh = kFlashNext) {
  return ple_gather_variant(1, bf16_scale, false, sh);
}

// The reused kernels at this family's shapes.
inline std::string embed_variant(unsigned M, const ShapeSet& sh = kFlashNext) {   // embedding_step_M1_D2560
  return embed_gather_variant(M, sh.hidden);
}
inline constexpr unsigned kPfPleWg = 256, kPfRingWg = 128;   // embedding_ngram_prompt_*; sparse_attention_select_ring (= residual::kPrepWg)
inline std::string pf_ple_variant(unsigned C = kPfC, const ShapeSet& sh = kFlashNext) {   // "embedding_ngram_prompt_C2048"
  return "embedding_ngram_prompt_C" + std::to_string(C) + ple_tag(sh);
}
inline std::string pf_ple_gather_variant(bool bf16_scale, unsigned C = kPfC, bool staged = false,
                                         const ShapeSet& sh = kFlashNext) {
  return ple_gather_variant(C, bf16_scale, staged, sh, true);
}

// The reused prefill binaries at this family's shapes.
inline std::string pf_embed_variant(const ShapeSet& sh = kFlashNext) { return pf_embed_gather_variant(sh.hidden); }   // embedding_prompt_D2560
inline std::string pf_ple_verify_variant(const ShapeSet& sh = kFlashNext) { return pf_ple_variant(kMtpVerifyRows, sh); }   // embedding_ngram_prompt_C4
inline std::string wide_ple_variant(unsigned M = kWideRows, const ShapeSet& sh = kFlashNext) {   // embedding_ngram_prompt_C16
  return pf_ple_variant(M, sh);
}
inline std::string embed_rows(unsigned m) { return name("embed", {m}); }
inline std::string window_embed_variant() { return name("window_embed"); }

}  // namespace kernels::embedding
