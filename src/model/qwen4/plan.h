#pragma once
// The card memory of a share of Qwen4-35B-A3B and Qwen3.8-Flash-Next, before anything is loaded: what it takes at least,
// and what it does with more. The routed experts are the part that can lie in host memory; with more card memory they
// come to the card first, then the prompt pass's wider chunk, then its weights unpacked once at load. Host arithmetic.
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "model/model_family.h"
#include "model/qwen4/lists.h"
#include "model/qwen4/qwen4exp.h"
#include "model/qwen4/sizes.h"
#include "mqb/experts/host_room.h"
#include "mqb/experts/pool_loans.h"
#include "mqb/experts/settings.h"
#include "mqb/experts/tier.h"
#include "mqb/prefill/cut.h"
#include "mqb/speculation/tapped_rows.h"

namespace model::qwen4 {
struct Q4PleHost;

// What a user chose of the copy: the model's own options (FamilyInfo::options, CopyAsk::options) and the chunk.
struct Options {
  mqb::experts::HostMode host_experts = mqb::experts::HostMode::Gpu;
  bool rows_on_drive = true;   // the n-gram table's rows are read from the drive, else pinned in host memory
  std::string weights_cache;   // a directory of repacked weights; empty: none
  uint32_t prompt_rows = kPfC;   // the prompt chunk's rows (CopyAsk::chunk_rows)
};
Options options_of(const CopyAsk& ask, const Settings& settings);

// What a copy is, from the checkpoint's files and the ask.
struct Model {
  Qwen4ExpDesc desc;
  Q4Placement placement;
  Options options;
  uint32_t max_len = 0, cards = 1;
  bool head = false, taps = false;   // the MTP head drafts; a block drafter reads the rows
  bool trees = false;                // ... and its drafts may branch
  std::vector<uint32_t> tap_layers;  // the layers it reads, in slot order
  uint32_t tap_window = 0;           // the positions it reads back
  mqb::prefill::Cut cut;              // of a prompt, on these cards at this pass
  Lists lists;
  std::shared_ptr<const Q4PleHost> ngram;   // the n-gram table's files; null: the model has none
  uint32_t request_rows() const;     // the rows a request's own buffers hold
  uint32_t tap_rows() const;         // the most rows of taps a step leaves (0: none)
  mqb::speculation::TapRows tapped() const {
    return {.layers = tap_layers, .slots = uint32_t(tap_layers.size()), .hidden = desc.hidden};
  }
  mqb::speculation::TappedSteps::Facts step_taps() const { return {.rows = tapped(), .most = tap_rows()}; }
};
Model model_of(const CheckpointFacts& checkpoint, const CopyAsk& ask, uint32_t cards);

// The table of a copy's lists. `host`: a part of the experts lies in host memory and is computed there, for one request
// at a time; else every request can share a step.
Lists table_of(const Model& m, const CopyAsk& ask, bool host);

// The saved states of the recurrent layers' branches, for lists of trees of up to `rows` rows on a card `c`: a third of the
// rows can branch at once.
inline size_t tree_states_bytes(const Qwen4ExpDesc& c, uint32_t rows) {
  return size_t(rows / 3) * c.gdn_v_heads * c.gdn_head * c.gdn_head * 4;
}

// Every card's memory with every routed expert on it, the prompt pass's chunk at `prompt_rows` rows.
std::vector<DevicePlan> shares(const Model& m, uint32_t prompt_rows);

// The least a share runs with, the experts in host memory but for one layer's read-ahead.
FamilyCard::Memory least(const Model& m, uint32_t rank);

// What the shares do with `bytes` a card. `tables`: the n-gram table and the embedding are in host memory already.
struct Settled {
  std::optional<mqb::experts::Tier> tier, tier1;   // each card's resident experts
  uint32_t prompt_rows = 0;                // the prompt chunk's most rows
  std::array<size_t, kQ4TpCards> mixer_slabs{}, residual_slabs{};
  uint32_t pool_segment = 0, pool_borrow = 0;                 // the K/V pool's growth into the experts' memory
  size_t in_host = 0;                      // the experts on no card and the embedding, in host memory
};
// What a start holds with a prompt scratch of `rows` rows (ModelFamily::at_width), `bytes` a card.
AtWidth at_width(const Model& m, const std::string& dir, const std::array<size_t, kQ4TpCards>& bytes, size_t host_free,
                 uint32_t rows);
Settled settle(const Model& m, const std::string& dir, const std::array<size_t, kQ4TpCards>& bytes, size_t host_free,
               bool tables = false);
// The n-gram table and what lies beside it in host memory (ModelFamily::host_table), `bytes` a card.
HostTable host_table(const Model& m, const std::string& dir, const std::array<size_t, kQ4TpCards>& bytes);

}  // namespace model::qwen4
