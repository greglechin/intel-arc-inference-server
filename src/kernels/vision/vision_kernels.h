#pragma once
#include <string>

// The vision tower's binaries by name (src/kernels/vision/CMakeLists.txt) and the shapes they are built for. Every
// kernel's `__kernel` entry is the file's name (vis_epi's four forms share the entry `vis_epi`).
namespace kernels::vision {

inline constexpr unsigned kHidden = 1152, kHeads = 16, kHeadDim = 72, kMerge = 2;

// vis_epi's epilogue after the GEMM's fp32 sums
enum class Epi { Bias, Resid, GeluTanh, GeluErf };
inline std::string epi_variant(Epi e) {
  switch (e) {
    case Epi::Bias: return "vis_epi_bias";
    case Epi::Resid: return "vis_epi_resid";
    case Epi::GeluTanh: return "vis_epi_gelu_tanh";
    case Epi::GeluErf: return "vis_epi_gelu_erf";
  }
  return "";
}

// work-group sizes: the grid is one group a patch row (vis_ln, vis_epi, vis_embed_pos, vis_qkv) or 64 queries a head
// (vis_attn, vis_flash_attn: 8 rows x RB x NSG of its source)
inline constexpr unsigned kAttnQueries = 64;
inline constexpr unsigned kFlashQueries = 64;

}  // namespace kernels::vision
