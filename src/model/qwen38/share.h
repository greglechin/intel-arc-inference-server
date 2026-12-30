#pragma once
// Card r's share of Qwen3.8-27B as the parts of its plug-in hold it: what the copy holds, the weights, the memory by
// what it is for, and where each request's state lies. The decode lists, the prompt units and a chat's pieces work on
// these.
//
// Every request has the same things on a card: a delta-net state and a conv ring of the delta-net layers, its part of
// the page table, its words with the host's copy, the delta-net rows its steps leave beside the state where something
// drafts, and with the drafting head the hidden rows it reads, the first the row before the request's position. The
// K/V rows of all requests lie on the pool's pages.
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "mqb/draft_tree/rows.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "model/qwen38/desc.h"
#include "model/model_family.h"
#include "model/qwen38/lists.h"
#include "model/qwen38/weights.h"
#include "mqb/blocks/batch_rows.h"
#include "model/qwen38/buffers.h"
#include "mqb/blocks/control.h"
#include "mqb/prefill/prefill_backend.h"
#include "mqb/media_tower/media.h"
#include "mqb/speculation/tapped_rows.h"

namespace model::q38 {

// The copy, and which card of it this is.
struct Shape {
  const ModelDesc* whole = nullptr;   // the model
  const ModelDesc* card = nullptr;    // this card's part of it; one card: the model
  uint32_t rank = 0, cards = 1;
  uint32_t requests = 1, max_len = 0, pool_pages = 0;
  Pages pages = Pages::InOrder;       // where the requests' K/V rows lie in the pool
  mqb::mnemosyne::KvCache kv = mqb::mnemosyne::KvCache::Bf16;
  mqb::prefill::PrefillBackend pass = mqb::prefill::PrefillBackend::L0;
  uint32_t chunk_rows = 0;            // the prompt scratch's
  uint32_t scratch_rows = 0;          // the decode scratch's
  uint32_t shared_rows = 0;           // the most rows of a list that several requests share; 0: there is none
  bool one_form = true;               // the decode lists round a row alike at every number of rows
  bool prompt_alike = true;           // the prompt pass rounds a row alike in a chunk of any size
  bool step_head = false;             // the model's own drafting head
  bool media = false;
  std::vector<uint32_t> taps{};       // the layers whose output a block drafter reads
  uint32_t window = 0;                // ... and how far back from the newest position
  bool trees = false;                 // drafts may branch

  uint32_t table_pages() const { return mqb::mnemosyne::kv_pages(max_len); }   // a request's part of the page table
  uint32_t kv_rows() const { return pool_pages * mqb::mnemosyne::kKvPage; }    // a layer's K/V rows: the pool's
  size_t hidden_row() const { return size_t(whole->hidden) * 2; }
  mqb::speculation::TapRows tap_rows() const {
    return {.layers = taps, .slots = uint32_t(taps.size()), .hidden = whole->hidden};
  }
  // What the step lists leave a drafter.
  mqb::speculation::TappedSteps::Facts step_taps() const {
    return {.rows = tap_rows(), .most = taps.empty() ? 0 : scratch_rows};
  }
  bool pending() const { return q38::pending(step_head, !taps.empty()); }
};

// The words of a request, on the card and in the host's copy. The lists of its steps read `step` and `head`, the
// drafting head's own `draft`; `kept` is what a Keep list of the request reads, written while the next step's words
// are already in `step`.
struct RequestWords {
  mqb::blocks::Control step, head, draft, kept;
};
// The words of the lists that take any requests' rows through a table: a step's, and the drafting head's.
struct RowsWords {
  mqb::blocks::Control step, head, gather;
  mqb::blocks::BatchRowTable rows, head_rows;
  std::array<mqb::draft_tree::TreeRow, model::q38::DecodeScratchDims::kWideRowsM> tree;
};
struct DraftWords {
  mqb::blocks::Control step;
  mqb::blocks::BatchRowTable rows;
  std::array<mqb::blocks::Control, model::q38::DecodeScratchDims::kM> odds;   // a row's softmax words (Control::draft_stat)
};

// One request on this card.
struct RequestAt {
  uint8_t* gdn = nullptr;               // fp32, every delta-net layer's heads
  uint8_t* ring = nullptr;              // bf16, every delta-net layer's last conv rows
  uint8_t* hidden = nullptr;            // the drafting head's: bf16 rows; null: none
  const uint32_t* pages = nullptr;      // its part of the page table
  uint8_t* pending = nullptr;           // its delta-net rows beside the state, two halves in turn; null: none
  RequestWords* words = nullptr;        // the host's copy of its words
  RequestWords* card = nullptr;         // ... and their place on the card, which the host never reads
  std::shared_ptr<const mqb::media_tower::Placed> media{};
};

struct Share {
  // Buffers alone: the weights are read by then. `spare`: card memory the prompt pass may hold weights in a second
  // form in.
  Share(l0::Context& ctx, Shape shape, Weights weights, size_t spare);
  Share(const Share&) = delete("owns the card's memory; pass it by reference");
  Share& operator=(const Share&) = delete("owns the card's memory; pass it by reference");

  l0::Context& ctx;
  const Shape shape;
  Weights weights;
  const size_t spare;
  model::q38::PersistentBuffers kept;             // the pool's K/V rows and the first request's state
  model::q38::DecodeScratch scratch;
  std::unique_ptr<model::q38::MtpBuffers> head;   // the drafting head's; null: none
  std::unique_ptr<l0::Mem> gdn, rings;         // the further requests' states and rings
  std::unique_ptr<l0::Mem> pending;            // the rows beside the states, request after request
  mqb::speculation::TappedSteps taps;          // the rows a drafter reads of the last step
  l0::Mem table, table_host;                   // u32 [requests][table_pages]
  // [RequestWords x requests][RowsWords][DraftWords]
  l0::Mem words, words_host;
  std::vector<RequestAt> requests;

  size_t gdn_bytes() const { return kept.gdn_state.size(); }   // a request's
  size_t ring_bytes() const { return kept.conv_ring.size(); }
  size_t pending_bytes() const;   // a request's
  RowsWords* rows_words(const l0::Mem& m) const {
    return reinterpret_cast<RowsWords*>(m.as<RequestWords>() + shape.requests);
  }
  DraftWords* draft_words(const l0::Mem& m) const { return reinterpret_cast<DraftWords*>(rows_words(m) + 1); }
  // This card's rows of lm_head: the first of them, and how many of them are ids.
  uint32_t head_rows() const { return weights.head.N; }
  uint32_t head_first() const { return shape.rank * head_rows(); }
  uint32_t head_used() const;
};

}  // namespace model::q38
