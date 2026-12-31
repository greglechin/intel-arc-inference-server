#pragma once
// A model's towers as its settings file states them (src/model/<model>/config.jsonc, "media"): what the tower's kernels are
// compiled for and its host preparation runs at. The checkpoint's own config.json is held to these numbers when it is
// opened; what only the checkpoint says - the width of a row, which layers attend how - is read there and stands here
// nowhere. A second model with a tower of the same kind brings its numbers, not a copy of the code.
#include <cstdint>
#include <optional>
#include <string_view>

#include "common/jsonc_reflect.h"
#include "model/holders.h"

namespace mqb::media_tower {

// A vision transformer over square patches: `layers` pre-norm layers, then merge x merge patches made one row.
struct ImageTower {
  using Range = common::jsonc::Range;
  [[=model::Rule{}, =Range{1, 64}]] uint32_t patch;        // pixels along a patch
  [[=model::Rule{}, =Range{1, 4}]] uint32_t temporal = 1;  // copies of the picture a patch holds
  [[=model::Rule{}, =Range{1, 4}]] uint32_t merge;         // patches along the square one row is made of
  [[=model::Rule{}, =Range{1, 128}]] uint32_t layers;
  [[=model::Rule{}]] uint32_t width;                       // of the residual stream
  [[=model::Rule{}]] uint32_t heads;
  [[=model::Rule{}]] uint32_t mlp;
  [[=model::Rule{}, =Range{0, 256}]] uint32_t positions;   // along the learned position table; 0: it has none
  [[=model::Rule{}]] uint32_t projector = 0;               // the width inside the projector; 0: the merged patches' own
  [[=model::Rule{}]] double norm;                          // the layer norms' epsilon
  [[=model::Rule{}]] double theta;                         // of the rotary positions
  constexpr std::string_view refusal() const {
    if (width == 0 || heads == 0 || width % heads != 0) return "has a width that is not whole heads";
    if (width / heads % 4 != 0) return "has heads no two rotary axes share evenly";
    if (mlp == 0) return "has no MLP";
    return norm > 0 && theta > 0 ? "" : "has a norm or a theta that is not positive";
  }
  constexpr bool operator==(const ImageTower&) const = default;
};

// A log-mel spectrum, a downsampler of 3 x 3 convolutions and layers that are either a short convolution or attention
// over the rows just behind.
struct AudioTower {
  using Range = common::jsonc::Range;
  // the spectrum
  [[=model::Rule{}, =Range{8000, 48000}]] uint32_t rate;   // samples a second it is taken at
  [[=model::Rule{}, =Range{16, 4096}]] uint32_t window;    // samples a frame
  [[=model::Rule{}, =Range{1, 4096}]] uint32_t hop;        // samples from one frame to the next
  [[=model::Rule{}, =Range{8, 512}]] uint32_t bands;       // mel bands a frame
  [[=model::Rule{}]] double floor;                         // the least log10 of a band's power
  [[=model::Rule{}, =Range{1, 7200}]] uint32_t seconds;    // of the longest clip
  // the encoder
  [[=model::Rule{}, =Range{8, 8}]] uint32_t stride;        // frames a row: the downsampler halves them three times
  [[=model::Rule{}]] uint32_t channels;                    // of its convolutions
  [[=model::Rule{}, =Range{1, 128}]] uint32_t layers;
  [[=model::Rule{}]] uint32_t width;                       // of the residual stream
  [[=model::Rule{}]] uint32_t heads, kv_heads, head;       // the attention's; values a head
  [[=model::Rule{}]] uint32_t mlp;
  [[=model::Rule{}, =Range{1, 64}]] uint32_t taps;         // of a short convolution
  [[=model::Rule{}]] uint32_t reach;                       // rows an attention layer sees, its own the last
  [[=model::Rule{}]] double norm;
  [[=model::Rule{}]] double theta;
  constexpr uint64_t samples() const { return uint64_t(seconds) * rate; }   // of the longest clip
  constexpr std::string_view refusal() const {
    if (hop > window) return "has a hop over its window: samples between two frames would be heard by none";
    if (bands % 8 != 0) return "has bands the downsampler does not halve three times";
    if (kv_heads == 0 || heads % kv_heads != 0) return "has heads that do not share keys evenly";
    return width != 0 && channels != 0 && mlp != 0 && head != 0 && reach != 0 && norm > 0 && theta > 0
               ? "" : "has a size that is not positive";
  }
  constexpr bool operator==(const AudioTower&) const = default;
};

struct Towers {
  std::optional<ImageTower> image{};
  std::optional<AudioTower> audio{};
};

// The sizes a tower's kernels are compiled for, each a number its host code cannot vary. A plug-in states its own
// (model/limits.h), and the build holds the settings to them.
struct ImageBuilt {
  uint32_t width, heads, merge;
};
struct AudioBuilt {
  uint32_t bands, channels, width, heads, kv_heads, head, taps, reach;
};
struct Built {
  std::optional<ImageBuilt> image{};
  std::optional<AudioBuilt> audio{};
};
// The first field of `asked` that is not what `built` says, or "" where every tower asked for is built.
constexpr std::string_view not_built(const Towers& asked, const Built& built) {
  if (const auto& a = asked.image) {
    const auto& b = built.image;
    if (!b) return "image";
    if (a->width != b->width) return "image.width";
    if (a->heads != b->heads) return "image.heads";
    if (a->merge != b->merge) return "image.merge";
  }
  if (const auto& a = asked.audio) {
    const auto& b = built.audio;
    if (!b) return "audio";
    if (a->bands != b->bands) return "audio.bands";
    if (a->channels != b->channels) return "audio.channels";
    if (a->width != b->width) return "audio.width";
    if (a->heads != b->heads) return "audio.heads";
    if (a->kv_heads != b->kv_heads) return "audio.kv_heads";
    if (a->head != b->head) return "audio.head";
    if (a->taps != b->taps) return "audio.taps";
    if (a->reach != b->reach) return "audio.reach";
  }
  return "";
}

}  // namespace mqb::media_tower
