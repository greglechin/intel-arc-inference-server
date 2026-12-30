#pragma once
// The weights every image tower holds in the same form, as lines of its table: the layers whose products are stored as
// they are read, the patches' embedding, the positions. A tower names the checkpoint's tensors.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <span>
#include <string_view>

#include "mqb/loader/filled.h"
#include "mqb/media_tower/image/desc.h"
#include "mqb/media_tower/image/walk.h"
#include "mqb/media_tower/weights.h"

namespace mqb::media_tower::image {

using loader::Slot;
template <class G>
using Line = loader::Line<G, Desc>;

// A layer's buffers, bf16: vectors as stored, products turned (weights.h).
struct DenseLayer {
  Slot norm1, norm1_bias, qkv, qkv_bias, out, out_bias, norm2, norm2_bias, up, up_bias, down, down_bias;
  const uint16_t* of(Product p) const {
    return (p == Product::Qkv ? qkv : p == Product::Attention ? out : p == Product::Up ? up : down).as<uint16_t>();
  }
  Layer vectors() const {
    return {.norm1 = norm1.as<uint16_t>(), .norm1_bias = norm1_bias.as<uint16_t>(), .qkv_bias = qkv_bias.as<uint16_t>(),
            .out_bias = out_bias.as<uint16_t>(), .norm2 = norm2.as<uint16_t>(), .norm2_bias = norm2_bias.as<uint16_t>(),
            .up_bias = up_bias.as<uint16_t>(), .down_bias = down_bias.as<uint16_t>()};
  }
};
// The tensors of a layer by their names. The queries', keys' and values' product is one tensor or three parts of one name;
// its bias one tensor or three.
struct DenseNames {
  std::string_view norm1, norm1_bias, qkv;
  std::array<std::string_view, 3> qkv_bias;
  std::string_view out, out_bias, norm2, norm2_bias, up, up_bias, down, down_bias;
};

constexpr loader::Dims width_vector(const Desc& d) { return vector_of(d.tower.width); }
inline bool never(const Desc&) { return false; }

consteval std::array<Line<DenseLayer>, 14> dense_layer(const DenseNames& n) {
  using G = DenseLayer;
  const auto vector = [](Slot G::* to, std::string_view from) {
    return Line<G>{.to = to, .from = from, .ways = kAsStored, .dims = width_vector};
  };
  const bool fused = !n.qkv.contains('|'), one_bias = n.qkv_bias[1].empty();
  const auto qkv_bias = [&](size_t part) {
    Line<G> l = vector(&G::qkv_bias, n.qkv_bias[part]);
    l.behind = part != 0;
    if (one_bias && part == 0) l.dims = [](const Desc& d) { return vector_of(3 * d.tower.width); };
    if (one_bias && part != 0) l.when = never;
    return l;
  };
  return {
      vector(&G::norm1, n.norm1), vector(&G::norm1_bias, n.norm1_bias),
      Line<G>{.to = &G::qkv, .from = n.qkv, .ways = kTurned,
              .dims = fused ? +[](const Desc& d) { return turned(d.tower.width, {3 * d.tower.width}); }
                            : +[](const Desc& d) { return turned(d.tower.width, {d.tower.width, d.tower.width, d.tower.width}); }},
      qkv_bias(0), qkv_bias(1), qkv_bias(2),
      Line<G>{.to = &G::out, .from = n.out, .ways = kTurned,
              .dims = [](const Desc& d) { return turned(d.tower.width, {d.tower.width}); }},
      vector(&G::out_bias, n.out_bias), vector(&G::norm2, n.norm2), vector(&G::norm2_bias, n.norm2_bias),
      Line<G>{.to = &G::up, .from = n.up, .ways = kTurned,
              .dims = [](const Desc& d) { return turned(d.tower.width, {d.tower.mlp}); }},
      // zeros behind it: the second product reads whole 32s of what the first leaves
      Line<G>{.to = &G::up_bias, .from = n.up_bias, .ways = kAsStored,
              .dims = [](const Desc& d) { return loader::Dims{.K = 1, .N = {d.tower.mlp}, .pad_to = pad_k(d.tower.mlp)}; }},
      Line<G>{.to = &G::down, .from = n.down, .ways = kTurned,
              .dims = [](const Desc& d) { return turned(d.tower.mlp, {d.tower.width}); }},
      vector(&G::down_bias, n.down_bias),
  };
}

// The patches' embedding (stored as a convolution or as a linear of the patch's values), and the learned positions.
template <class G>
consteval Line<G> patches_line(Slot G::* to, std::string_view from) {
  return {.to = to, .from = from, .ways = kTurned, .dims = [](const Desc& d) { return turned(d.patch_dim(), {d.tower.width}); }};
}
template <class G>
consteval Line<G> positions_line(Slot G::* to, std::string_view from) {
  return {.to = to, .from = from, .ways = kAsStored,
          .dims = [](const Desc& d) { return loader::Dims{.K = d.tower.width, .N = {d.tower.positions * d.tower.positions}}; }};
}
template <class G>
consteval Line<G> width_line(Slot G::* to, std::string_view from) {
  return {.to = to, .from = from, .ways = kAsStored, .dims = width_vector};
}
// The rotary positions' inverse frequencies, fp32 [head / 4]: half of the head an axis.
template <class G>
consteval Line<G> frequencies_line(Slot G::* to) {
  return {.to = to, .bytes_of = [](const Desc& d) { return size_t(d.head() / 4) * 4; },
          .made = [](const Desc& d, const loader::Named&, std::span<std::byte> to) {
            auto* const inv = reinterpret_cast<float*>(to.data());
            for (uint32_t i = 0; i < d.head() / 4; ++i)
              inv[i] = 1.0f / std::pow(float(d.tower.theta), float(2 * i) / float(d.head() / 2));
          }};
}
// bf16 zeros: the bias of the products that have none.
template <class G>
consteval Line<G> zeros_line(Slot G::* to) {
  return {.to = to, .bytes_of = [](const Desc& d) { return size_t(std::max({d.tower.width, d.tower.projector, d.out})) * 2; },
          .made = [](const Desc&, const loader::Named&, std::span<std::byte> to) { std::memset(to.data(), 0, to.size()); }};
}

}  // namespace mqb::media_tower::image
