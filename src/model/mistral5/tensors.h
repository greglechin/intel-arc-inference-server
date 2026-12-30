#pragma once
// Mistral 5's weights on the cards of a copy, and the table that fills them (mqb/loader/line.h).
//
// Two cards cut the gated delta by its heads: the products in front by rows, the one behind by inputs. The experts', the
// shared expert's and the dense layers' first matrices are cut by rows, their second ones and the projection behind the
// experts by inputs, the output head by the vocabulary. The router with the projection in front of the experts, the
// streams' weights and the norms are whole on every card. A sparse attention has one K/V head, which cannot be cut: the
// layers take turns, each whole on one card, and the drafting layer is whole on the last.
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "model/mistral5/mistral5.h"
#include "mqb/experts/tier.h"
#include "mqb/loader/table.h"

namespace model::mistral5 {

using mqb::loader::Slot;

struct BlockWeights {
  // fp32: the mixer's norm, then the feed-forward's, the experts' own read of the streams and their sum's (NormsAt)
  Slot norms;
  Slot mix;                                              // fp32 [Mix::kRows][4]
  Slot delta_in, delta_gates, delta_out;                 // q || 3 k || 3 v || gate; decay || beta; bf16
  Slot delta_small;                                      // DeltaSmall
  Slot sparse_in, sparse_out;                            // q || k || v; FP8
  Slot index_q, index_kw;                                // FP8; the key || the head weights, bf16
  Slot index_small;                                      // IndexSmall
  Slot router, bias;                                     // the experts' scores || the projection in front of them, bf16; fp32
  Slot expert_up, expert_down;                           // MXFP4, the experts that lie on the card
  Slot expert_host;                                      // the others: their first matrices, then their second ones
  Slot latent_up;                                        // bf16
  Slot shared_up, shared_down;                           // FP8
  Slot dense_up, dense_down;                             // FP8
  void* expert_row = nullptr;   // u64 [2][experts]: where each matrix lies; null: all of them on the card in one range
};

// The weights of the streams, rows of `BlockWeights::mix`, a value a stream: how much of it a reader takes, and what a
// writer multiplies its update and the stream by.
struct Mix {
  enum Row : uint32_t { ReadMixer, ReadExperts, ReadFeed, GainMixer, KeepMixer, GainFeed, KeepFeed, kRows };
};

// Where the parts of a packed slot lie, in bytes.
struct NormsAt {
  size_t mixer = 0, feed = 0, experts = 0, latent = 0;
  static NormsAt of(const Mistral5Desc& d) {
    const size_t row = size_t(d.hidden) * 4;
    return {0, row, 2 * row, 3 * row};
  }
};
// The convolution fp32 [channels][4], -exp(A_log) and dt_bias fp32 [heads], the output norm's weights fp32 [heads x 64],
// of a card's heads.
struct DeltaSmall {
  size_t conv = 0, decay = 0, bias = 0, norm = 0, bytes = 0;
  static DeltaSmall of(const Mistral5Desc& d, uint32_t cards) {
    DeltaSmall s;
    s.decay = size_t(d.delta.conv_n() / cards) * d.delta.conv * 4;
    s.bias = s.decay + size_t(d.delta.heads / cards) * 4;
    s.norm = s.bias + size_t(d.delta.heads / cards) * 4;
    s.bytes = s.norm + size_t(d.delta.gate_n() / cards) * 4;
    return s;
  }
};
// The LayerNorms' weights and biases, fp32: the query's, [hidden] each, then the key's, [index width] each.
struct IndexSmall {
  size_t q_weight = 0, q_bias = 0, k_weight = 0, k_bias = 0, bytes = 0;
  static IndexSmall of(const Mistral5Desc& d) {
    const size_t q = size_t(d.hidden) * 4, k = size_t(d.index.dim) * 4;
    return {0, q, 2 * q, 2 * q + k, 2 * (q + k)};
  }
};

struct DraftWeights {
  BlockWeights block;      // its `mix` stays empty
  Slot fuse;               // the embedding || the target's row -> a row; FP8
  Slot norms;              // fp32: the embedding's, the target's row's, the output's
};

struct Weights {
  std::vector<BlockWeights> blocks;
  Slot norm;               // fp32: the final norm, then the readout's weights of the streams [4]
  Slot head;               // int8 rows with an fp32 scale each, the card's run
  Slot embed;              // bf16 [vocab][hidden] in host memory, on card 0's part: every card reads it
  std::unique_ptr<DraftWeights> draft;   // null: not loaded
};

// The card a sparse attention lies on, by how many stand in front of it.
constexpr uint32_t sparse_card(uint32_t sparse_at, uint32_t cards) { return sparse_at % cards; }

// Card `at`'s lines over `w`, which stays where it is until they are loaded. `tier`: which experts lie on the card, by the
// number of their layer among those with experts. `draft`: the drafting layer, on the last card.
mqb::loader::Table table_of(Weights& w, const Mistral5Desc& d, bool draft, const mqb::experts::Tier& tier, mqb::loader::Share at,
                            std::shared_ptr<const mqb::loader::Checkpoint> checkpoint);

}  // namespace model::mistral5
