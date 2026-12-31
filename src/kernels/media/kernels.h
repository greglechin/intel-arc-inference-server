#pragma once
#include <string>

#include "kernels/kernels.h"
#include "kernels/media/variants.h"

// The names of this folder's kernels (media/) and the shapes their launches take.
namespace kernels::media {

// the 3x3 stride-2 convolutions: conv_in (one input channel, SiLU) or the depthwise ones
inline std::string audio_conv_variant(bool depthwise) { return name("audio_conv", {depthwise}); }
inline std::string audio_layer_norm_variant() { return name("audio_ln"); }   // the projector's LayerNorm (media_layer_norm)

// Shapes the towers' kernels bake in, which the host otherwise takes from the checkpoint (VisionDesc / InklingDesc
// heads and merge): 16 heads (`#define HEADS 16` in media/flash_attn.cl and media/attn.cl, media/attn_hd.cl's default) and
// the 2 x 2 merge blocks media/embed.cl's media_embed and media/qkv.cl walk the patches in (`bw = grid_w / 2`,
// `within / (4 * bw)`). vision_desc and inkling_vision_desc refuse a config that differs; vision_kernel_shapes_test
// reads the sources for these values.
inline constexpr unsigned kHeads = 16, kMerge = 2;

// The Qwen family's M-RoPE builds of the text model's attention and indexer preps (src/kernels/attention/mrope.h, the _MR
// kernels) bake text_config.rope_parameters.mrope_section [11, 11, 10], interleaved: frequency i is h's when
// i % 3 == 1 and i < MROPE_H_END = 3 * 11, w's when i % 3 == 2 and i < MROPE_W_END = 3 * 10
// (src/kernels/CMakeLists.txt's MROPE_DECODE_DEFINES and MROPE_ROWS_DEFINES). vision_desc refuses a checkpoint whose
// config says otherwise; vision_kernel_shapes_test reads both defines.
inline constexpr unsigned kMropeSection[3] = {11, 11, 10};
inline constexpr unsigned kMropeHEnd = 3 * kMropeSection[1], kMropeWEnd = 3 * kMropeSection[2];

// media_epilogue's epilogue after the GEMM's fp32 sums; ResidScaled (Inkling's layer scale) takes the scale vector as one more
// argument; BiasSilu is the 1x1 convolutions of d1-Omni-2B's audio downsampler; GatedSilu (Mistral 5's feed-forward) reads
// two products side by side, the gate's columns and then as many it multiplies, and no bias
enum class Epi { Bias, Resid, GeluTanh, GeluErf, ResidScaled, BiasSilu, GatedSilu };
// The columns of sums behind `n` finished ones.
constexpr unsigned epi_sums(Epi e, unsigned n) { return e == Epi::GatedSilu ? 2 * n : n; }
inline std::string epi_variant(Epi e) {
  switch (e) {
    case Epi::Bias: return "media_epilogue_bias";
    case Epi::Resid: return "media_epilogue_resid";
    case Epi::GeluTanh: return "media_epilogue_gelu_tanh";
    case Epi::GeluErf: return "media_epilogue_gelu_erf";
    case Epi::ResidScaled: return "media_epilogue_resid_scaled";
    case Epi::BiasSilu: return "media_epilogue_bias_silu";
    case Epi::GatedSilu: return "media_epilogue_gated_silu";
  }
  return "";
}

// work-group sizes: the grid is one group a patch row (media_layer_norm, media_epilogue, media_embed, media_qkv) or 64 queries a head
// (media_attn, media_attn_hd64; media_flash_attn, media_flash_attn_hd64: 8 rows x RB x NSG of its source)
inline constexpr unsigned kAttnQueries = 64;
inline constexpr unsigned kFlashQueries = 64;

}  // namespace kernels::media
