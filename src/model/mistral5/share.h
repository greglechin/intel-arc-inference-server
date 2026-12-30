#pragma once
// Card r's share of Mistral 5, as the parts of its plug-in hold it: its widths, its memory by what it is for, its kernels and
// its weights. The decode lists (record.cc), the prompt units (prompt.cc), the drafting layer (taps.cc) and the card's
// answers (card.cc) work on these; nothing here records a layer.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "model/mistral5/tensors.h"
#include "model/model_family.h"
#include "mqb/blocks/delta_product.h"
#include "mqb/blocks/gpu_state.h"
#include "mqb/blocks/kernel_set.h"
#include "mqb/blocks/latent_experts.h"
#include "mqb/blocks/row_lists.h"
#include "mqb/blocks/streams.h"
#include "mqb/blocks/token_attention.h"
#include "mqb/engine/seat.h"
#include "mqb/mnemosyne/mqb_mnemosyne.h"
#include "mqb/speculation/chat_pieces.h"

namespace model::mistral5 {

namespace gs = mqb::blocks::gpu_state;
using mqb::blocks::TokenAttention;

inline constexpr size_t kBf16 = 2, kF32 = 4, kU32 = 4;

// What a Keep list reads; `held`: the hidden row each run leaves its request's next one, for the drafting layer.
struct KeepRows {
  mqb::blocks::KeepWords keep{};
  std::array<std::array<uint32_t, 2>, kMostRequests> held = none();
  static constexpr std::array<std::array<uint32_t, 2>, kMostRequests> none() {
    std::array<std::array<uint32_t, 2>, kMostRequests> a{};
    for (std::array<uint32_t, 2>& x : a) x = {mqb::blocks::RowWords::kNone, 0};
    return a;
  }
};

// The copy and this card's widths of it.
struct Dims {
  Mistral5Desc d;
  mqb::engine::Seat at;
  uint32_t requests = 1, max_len = 0;
  uint32_t prompt_rows = 0;   // the prompt scratch's: a chunk's most
  bool draft = false;         // the model's own drafting layer drafts
  bool trees = false;         // drafts may branch
  bool taps = false;          // a block drafter reads the model's rows

  mqb::blocks::DeltaProduct delta() const {
    return {.heads = d.delta.heads / at.cards, .keys = d.delta.qk_dim, .values = d.delta.v_dim, .updates = d.delta.updates};
  }
  mqb::blocks::Streams streams() const { return {.hidden = d.hidden}; }
  // The routed experts of a block, a card's part of each; the drafting layer's are whole.
  mqb::blocks::ExpertWidths experts() const {
    return {.experts = d.experts.count, .chosen = d.experts.top, .hidden = d.experts.hidden, .inter = d.experts.inter / at.cards,
            .split = at.cards > 1};
  }
  mqb::blocks::ExpertWidths draft_experts() const {
    return {.experts = d.experts.count, .chosen = d.experts.top, .hidden = d.experts.hidden, .inter = d.experts.inter};
  }
  uint32_t vocab() const { return d.vocab / at.cards; }
  uint32_t dense_inter() const { return d.dense_inter / at.cards; }
  uint32_t shared_inter() const { return d.experts.shared_inter / at.cards; }
  uint32_t router_n() const { return d.experts.count + d.experts.hidden; }
  bool draft_here() const { return draft && at.rank + 1 == at.cards; }
  bool sparse_here(const Block& b) const { return b.mixer == Mixer::Sparse && sparse_card(b.mixer_at, at.cards) == at.rank; }
  uint32_t sparse_layers() const {
    return uint32_t(std::ranges::count_if(d.blocks, [&](const Block& b) { return sparse_here(b); }));
  }
  uint32_t table_pages() const { return mqb::mnemosyne::kv_pages(max_len); }   // a request's part of the page table
  static constexpr TokenAttention kLayer{.bf16 = false}, kDraftLayer{.bf16 = true};
  // A position's bytes on the pool's pages, this card's.
  size_t kv_row(const TokenAttention& a) const { return a.kv_row() + a.scales_row() + d.index.dim + 1; }
  size_t kv_row_bytes() const { return sparse_layers() * kv_row(kLayer) + (draft_here() ? kv_row(kDraftLayer) : 0); }
};

// The positions the rows' scores have room for where a step reaches `reach`: whole steps, so that a list is recorded again
// seldom as a chat grows.
uint32_t score_stride(uint32_t reach, uint32_t max_len);

// Card memory by name; the plan adds the sizes up, make() allocates by them (mqb/blocks/gpu_state.h).
struct StateSizes {
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("the card names a request's part as pieces")]] size_t delta = 0;
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("the card names a request's part as pieces")]] size_t kept = 0;
  // the target's hidden row at each request's last position, then a step's rows
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("the card names a request's part as pieces")]] size_t hidden = 0;
};
// What a step's lists pass through, for `rows` rows.
struct StepSizes {
  [[=gs::scratch]] size_t words = 0, keep = 0, behind = 0, best = 0;   // read and written by the host
  [[=gs::scratch]] size_t streams = 0;                 // bf16 [rows][3][hidden]
  [[=gs::scratch]] size_t mixer_in = 0, mixer_fp8 = 0; // a mixer's rows, bf16; the same rounded
  [[=gs::scratch]] size_t feed_in = 0;                 // a feed-forward's, rounded
  [[=gs::scratch]] size_t y = 0, gates = 0;            // a mixer's products
  [[=gs::scratch]] size_t raw = 0, mixed = 0, decay = 0;   // [delta block][rows]: what the keep reads
  [[=gs::scratch]] size_t walked = 0, mixer_out = 0;
  [[=gs::scratch]] size_t index_in = 0, index_y = 0, index_q = 0, index_w = 0, q = 0;
  [[=gs::scratch]] size_t scores = 0, hist = 0, counts = 0, lists = 0;
  [[=gs::scratch]] size_t inner = 0, inner_in = 0;     // between two products, and as the second one reads it
  [[=gs::scratch]] size_t part = 0, more = 0;          // this card's parts of an update
  // the routed experts', which run around a mixer: nothing here is a mixer's
  [[=gs::scratch]] size_t experts_in = 0, router = 0, latent = 0, route = 0, plan = 0, expert_inner = 0, expert_parts = 0, latent_out = 0;
  [[=gs::scratch]] size_t logits = 0, best_parts = 0;
  static StepSizes of(const Dims& s, uint32_t rows);
};
struct StateBuffers {
  std::unique_ptr<l0::Mem> delta, kept, hidden;
};
struct StepBuffers {
  std::unique_ptr<l0::Mem> words, keep, behind, best, streams, mixer_in, mixer_fp8, feed_in, y, gates, raw, mixed, decay, walked,
      mixer_out, index_in, index_y, index_q, index_w, q, scores, hist, counts, lists, inner, inner_in, part, more, experts_in,
      router, latent, route, plan, expert_inner, expert_parts, latent_out, logits, best_parts;
};
StateSizes state_sizes(const Dims& s, uint32_t rows);
enum class NoTensor : uint32_t {};
static_assert(gs::sizes_problem<StateSizes, NoTensor>().empty(), gs::sizes_problem<StateSizes, NoTensor>());
static_assert(gs::sizes_problem<StepSizes, NoTensor>().empty(), gs::sizes_problem<StepSizes, NoTensor>());
static_assert(gs::buffers_problem<l0::Mem, StateBuffers, StateSizes>().empty(), gs::buffers_problem<l0::Mem, StateBuffers, StateSizes>());
static_assert(gs::buffers_problem<l0::Mem, StepBuffers, StepSizes>().empty(), gs::buffers_problem<l0::Mem, StepBuffers, StepSizes>());

// The pool's tensors of a sparse attention, this card's. Null: it lies on another one.
struct PoolRows {
  std::unique_ptr<l0::Mem> kv, kv_scales, keys, key_scales;
  TokenAttention::Cache cache() const {
    const auto p = [](const std::unique_ptr<l0::Mem>& m) { return m ? m->ptr() : nullptr; };
    return {p(kv), p(kv_scales), p(keys), p(key_scales)};
  }
};

// Card r's memory and kernels.
struct Share {
  Share(l0::Context& ctx, const Dims& dims, uint32_t rows);

  Dims s;
  uint32_t rows;                 // a step's most
  l0::Context& ctx;
  mqb::blocks::KernelSet kernels;
  l0::CmdList now;               // synchronous: fills
  Weights w;
  const void* embed = nullptr;   // the embedding in host memory, which card 0 loaded
  StateBuffers state;
  StepBuffers step;
  std::vector<PoolRows> pool;    // [sparse layers of the model], then the drafting layer's
  std::unique_ptr<l0::Mem> pages;
  std::vector<CardSeat::Landing> landings;

  // A request's part of a delta block's memory: the tensors lie block after block, a block's requests together.
  mqb::blocks::DeltaProduct::Memory delta_memory(uint32_t delta_at) const;
  // A step's rows of a delta block, which its keep reads.
  mqb::blocks::DeltaProduct::Rows delta_rows(uint32_t delta_at) const;
  // A request's state: a row a request of each tensor, in the order of a chat's image: block after block the delta net's
  // state and the rows its next one reads, then the drafting layer's hidden row.
  std::vector<mqb::speculation::CardRows> state_rows() const;
  // The pieces of tensor `t` of `rows` for `request`, and where the image goes on behind it. `at`: where the tensor begins.
  size_t state_piece(const mqb::speculation::CardRows& t, uint32_t request, size_t at, std::vector<mqb::mnemosyne::CopyPiece>& out) const;
  size_t state_bytes() const;   // of an image
  // Every tensor on the pool's pages, in the order of a chat's image.
  std::vector<mqb::speculation::CardRows> paged() const;
};

inline void* at(const std::unique_ptr<l0::Mem>& m, size_t offset = 0) { return m ? m->as<std::byte>() + offset : nullptr; }

// The landings a copy's lists cross through, in this order: the streams' updates, in two turns; the experts' sums; a drafted
// row, for the cards that hold another share of the head.
struct Crossings {
  static constexpr uint32_t kUpdates = 0, kExperts = 1, kDraft = 2;
  static CrossingAsk ask(const Mistral5Desc& d, uint32_t rows, uint32_t requests, bool draft, uint32_t cards);
};

}  // namespace model::mistral5
