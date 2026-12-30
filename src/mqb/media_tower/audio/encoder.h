#pragma once
// A sound encoder and its projector on one card, bf16: one clip's log-mel features in, its projected rows out - the rows
// the prompt pass writes over the clip's pads. What it is stands in its settings (AudioTower), what only the checkpoint
// says in Desc; the binaries are the model's (Kernels), and so are the names of its weights.
//
// - The downsampler: three 3 x 3 stride-2 convolutions (one input channel to `channels` with a SiLU, then two depthwise),
//   the depthwise ones each with a product over the channels and a SiLU behind it, and a product of a row's
//   (bands / 8) x channels values to `width`. The maps are time-major [t][f][c]. It runs in chunks of kChunkRows output
//   rows, each chunk's input taking the frames of halo its first row reads (the convolution kernel reads the clip's rows by
//   their clip index and pads only at the clip's ends), so a chunk's bytes are the whole clip's run and the first map stays
//   small however long the clip.
// - The layers over all of a clip's rows at once: short convolutions of `taps` taps and attention over the `reach` rows
//   just behind (RoPE over the whole head), each x = x + mixer(norm(x)), x = x + mlp(norm(x)) (RMSNorm, plain w), then the
//   final norm.
// - The projector: LayerNorm with a bias, a product + bias + GELU (erf), a product + bias.
//
// A clip is encoded alone, its positions from 0: its rows never depend on another clip, on the sequence that reads them or
// on the request around it.
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "l0/context.h"
#include "l0/memory.h"
#include "mqb/media_tower/settings.h"
#include "mqb/media_tower/units.h"
#include "mqb/media_tower/weights.h"
#include "mqb/prefill/kernels.h"

namespace mqb::media_tower::audio {

struct Desc {
  AudioTower tower;
  uint32_t out = 0;            // the width of a row it gives: the text model's
  std::vector<bool> attends;   // a layer: attention, else a short convolution
  uint32_t layer = 0;          // of a layer's lines in the table

  uint32_t row_values() const { return tower.bands / 8 * tower.channels; }   // of the last map
  uint32_t q_n() const { return tower.heads * tower.head; }
  uint32_t kv_n() const { return tower.kv_heads * tower.head; }
  uint32_t qkv_n() const { return q_n() + 2 * kv_n(); }
};

struct Layer {
  loader::Slot mix_in, mix_out, gate_up, down;   // products, turned; gate and up in turns of 16
  loader::Slot taps, qk_norm;                    // of the one kind of layer and of the other, fp32
  loader::Slot norm, norm_mlp;                   // fp32
};
struct Weights {
  loader::Slot conv_in, conv_in_bias, conv_mid, conv_mid_bias, conv_end, conv_end_bias;   // fp32, tap-major [9][channels]
  loader::Slot lin_mid, lin_mid_bias, lin_end, lin_end_bias, lin_out, lin_out_bias;       // lin_out's inputs [f][c]
  loader::Slot final_norm, rope;                                                          // fp32
  loader::Slot norm, norm_bias, project1, project1_bias, project2, project2_bias;
  std::vector<Layer> layers;
};
// What a table's line makes of a product's [N][channels x bands] over the last map: turned, its inputs in the map's order, [bands][channels].
void inputs_by_band(const uint16_t* w, uint32_t N, uint32_t channels, uint32_t bands, std::span<std::byte> to);

// The model's binaries of the encoder's kernels, compiled for its sizes.
struct Kernel {
  std::string binary;
  const char* entry = nullptr;
};
struct Kernels {
  Kernel conv_in, conv_deep;         // the first convolution, and a depthwise one
  Kernel short_conv;
  uint32_t short_conv_columns = 1;   // a work-group's of its width
  Kernel attn_prep, attention;
  uint32_t attention_rows = 1, attention_heads = 1;   // a sub-group's, a work-group's
  Kernel fold_first, fold, norm;     // the residual as it is, or a product's sums added first; and the norm behind it
  uint32_t norm_groups = 1;          // a row's work-groups of the three
  Kernel layer_norm;
  uint32_t rows = 0;                 // the row stride the folds are compiled for: a clip's most rows
};

class Encoder final : public media_tower::Tower {
 public:
  static constexpr uint32_t kChunkRows = 256;   // the downsampler's chunk, in output rows
  using TableOf = loader::Table (*)(Weights& to, const Desc& desc, std::shared_ptr<const loader::Checkpoint> checkpoint);

  Encoder(l0::Context& card, const Desc& desc, const Kernels& kernels, TableOf table, const std::string& dir, uint32_t rows,
          uint32_t chunk_rows = kChunkRows);
  // One clip: its input the features bf16 [frames][bands], its rows bf16 [ceil(frames / 8)][out].
  // `stages`: the residual after the downsampler, after each layer and the final norm's output, each [rows][width].
  void record(std::span<const media_tower::Input* const> inputs, std::span<uint16_t* const> out, l0::CmdList& list,
              std::vector<Stage>* stages = nullptr) override;
  Memory memory() const override { return {.weights = weight_bytes_, .scratch = scratch_.size()}; }
  // The same before anything is loaded, byte for byte, for clips of up to `rows` rows.
  static Memory plan(const Desc& desc, const Kernels& kernels, TableOf table, uint32_t rows, uint32_t chunk_rows = kChunkRows);

 private:
  struct Room {   // where the scratch's parts lie
    size_t map1, map2, map3, sums;                                       // a chunk of the downsampler
    size_t features, resid, x, y, part, h, q, k, v, projected, out, sumsq;   // a clip's rows
    size_t bytes;
    Room(const Desc& d, const Kernels& k, uint32_t rows, uint32_t chunk_rows);
  };
  template <class T = uint16_t>
  T* at(size_t off) const { return reinterpret_cast<T*>(static_cast<uint8_t*>(scratch_.ptr()) + off); }

  l0::Context& card_;
  Desc d_;
  Kernels names_;
  mqb::prefill::KernelCache kernels_;
  uint32_t rows_, chunk_rows_;
  Weights w_;
  size_t weight_bytes_ = 0;
  Room room_;
  l0::Mem scratch_, control_;
};

}  // namespace mqb::media_tower::audio
