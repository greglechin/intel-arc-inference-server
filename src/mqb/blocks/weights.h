#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// What a model's table says of its weights: the linears and how each device weight is assembled, and the small
// tensors of a layer. Data only.
namespace mqb::blocks {

// One GEMV's compiled configuration. layout/S are tuned values; the table
// below is the single place they live. Layout 0 is GPTQ-native
// `w[K/8][N]` plus a separate `scales[K/64][N]` allocation. Layout 1 is the
// subgroup-tiled repack with scales inline. Capture checks that the separate
// scale allocation exists exactly for layout 0.
// `layout` is meaningful for WeightKind::Int4 only; bf16 weights have a single
// tiled layout (common::repack_bf16_tiled) and carry layout 0 as a filler.
struct GemvShape { uint32_t K, N, S, layout; };

// kCount is the table size, not a linear: it bounds every ordinal lookup.
enum class LinearId { QkvZ, AB, OutProj, GateUp, Down, Qkv, OProj, LmHead, kCount };
constexpr size_t kLinearCount = static_cast<size_t>(LinearId::kCount);

// How a fused device weight is assembled from checkpoint tensors.
enum class Fuse { Single, Concat, Interleave16 };

// Int8 exists for ONE row: `lm_head` quantised at load (int8 rows with an
// fp32 scale per row, linear_step_int8). No checkpoint ships it and no per-layer row uses it.
enum class WeightKind { Int4, Bf16, Int8 };

struct FusedLinear {
  LinearId id;
  GemvShape shape;
  WeightKind kind;
  Fuse fuse;
  std::vector<std::string> parts;   // checkpoint prefixes, in order; layer-relative
  uint32_t pad_n = 0;               // zero-pad N to shape.N (a||b: 96 -> 128)
};

enum class LayerKind { GDN, FA };

struct LayerDesc {
  uint32_t index;
  LayerKind kind;
  std::vector<FusedLinear> linears;      // in per-token execution order
};

}  // namespace mqb::blocks
