#pragma once
// Card r's share of Muse Glimmer 1.5, as the parts of its plug-in hold it: its widths, its memory by what it is for, its
// kernels, its weights and the K/V pool with what the pool can borrow. The decode lists (record.cc), the prompt units
// (prompt.cc) and the table of the weights (tensors.h) work on these.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "kernels/kernels.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/event.h"
#include "l0/memory.h"
#include "l0/virtual_memory.h"
#include "model/model_family.h"
#include "model/muse15/muse15.h"
#include "model/muse15/sizes.h"
#include "mqb/blocks/attention.h"
#include "mqb/blocks/kernel_set.h"
#include "mqb/blocks/launch_list.h"
#include "mqb/blocks/linear.h"
#include "mqb/blocks/slot_matrix.h"
#include "mqb/loader/line.h"
#include "mqb/mnemosyne/mqb_mnemosyne.h"
#include "mqb/speculation/chat_pieces.h"
#include "mqb/speculation/speculation_engine.h"

namespace model::muse {

// The copy and this card's widths of it.
struct Dims {
  Muse15Desc d;
  mqb::engine::Seat at;
  uint32_t requests = 1, max_len = 0;
  bool int8_pass = false;       // the prompt pass is l0-int8
  static constexpr std::string_view kInt8Linears = "linears";   // FamilyInfo::int8_products: every packed linear of a layer
  bool deterministic = true;
  bool taps = false;            // a block drafter reads the model's rows
  bool trees = false;           // ... and its drafts may branch

  uint32_t q_heads() const { return d.q_heads / at.cards; }
  uint32_t kv_heads() const { return d.kv_heads / at.cards; }
  uint32_t q_n() const { return q_heads() * d.head_dim; }
  uint32_t kv_n() const { return kv_heads() * d.head_dim; }
  uint32_t qkvg_n() const { return 2 * q_n() + 2 * kv_n(); }
  uint32_t inter() const { return d.inter / at.cards; }
  uint32_t vocab() const { return d.vocab / at.cards; }
  uint32_t argmax_groups() const { return (vocab() + 1023u) / 1024u; }
  size_t ring_row() const { return size_t(kv_n()) * 2; }             // a sliding layer's K or V of a position
  size_t codes_row() const { return size_t(kv_heads()) * 16 * 4; }   // a global layer's K or V codes of a position
  size_t scales_row() const { return size_t(kv_heads()) * 8 * 4; }   // ... and the scales and offsets of both
  uint32_t table_pages() const { return mqb::mnemosyne::kv_pages(max_len); }   // a request's part of the page table
  uint32_t kv_stride() const { return table_pages() * mqb::mnemosyne::kKvPage; }
  // The binaries' names at these widths. A share no build has kernels for is refused by the first name that is missing.
  std::string shared() const { return at.cards > 1 ? "_TP" : ""; }
  std::string heads() const { return "_Q" + std::to_string(q_heads()) + "KV" + std::to_string(kv_heads()); }
};

// This card's memory and kernels.
class Device : public mqb::blocks::KernelSet {
 public:
  Device(l0::Context& ctx, const Dims& dims)
      : KernelSet(ctx, dims.at.cards > 1), now(l0::CmdList::immediate(ctx)) {}

  std::unique_ptr<l0::Mem> make(size_t FamilyCard::Memory::* what, size_t bytes) {
    const size_t n = std::max<size_t>(bytes, 64);
    auto m = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, n);
    held.*what += n;
    return m;
  }
  std::unique_ptr<l0::Mem> host(size_t bytes) const {
    auto m = std::make_unique<l0::Mem>(ctx, l0::MemKind::Host, std::max<size_t>(bytes, 64));
    std::fill_n(m->as<uint8_t>(), m->size(), uint8_t(0));
    return m;
  }

  l0::CmdList now;   // synchronous: fills and tables, the zeros of lent pages
  FamilyCard::Memory held{};
};

// A linear's bf16 copy for long prompt chunks, where it has one: in memory of its own, or in the pool's segments while
// none of them is lent.
struct WeightCopy {
  std::unique_ptr<l0::Mem> own;
  void* lent = nullptr;
  uint32_t lent_last = 0;   // the last segment it reaches into
  bool lent_out = false;    // the pool has a segment of it
  bool ready = false;       // it holds the weights
  void* place() const { return own ? own->ptr() : lent_out ? nullptr : lent; }
};
using mqb::loader::Slot;
// A packed 4-bit linear as the shared layers bind it.
inline mqb::blocks::Matrix packed4(const Slot& w) {
  return {.form = mqb::blocks::Matrix::Form::Packed4, .K = w.K, .N = w.N, .data = w.ptr(), .scales = w.scales(),
          .offsets = w.offsets()};
}
struct Layer {
  Slot qkvg, o, gate_up, down;       // packed 4-bit linears: q|k|v|g, o_proj, gate|up, down (tensors.h)
  Slot norms;                        // fp32 [4][hidden]
  std::array<WeightCopy, 4> copies;  // of the linears, in that order
  // sliding: bf16 [requests][ring][kv heads][128]; global: the pool's packed 4-bit rows, u32 [pages][page][kv heads][16]
  std::unique_ptr<l0::Mem> k, v;
  std::unique_ptr<l0::Mem> kv_so;  // global: packed f16 {scale, offset}, u32 [pages][page][kv heads][8]
};
struct Weights {
  std::vector<Layer> layers;
  Slot head, emb, final_norm, rope;

  void* norm(const Muse15Desc& d, uint32_t l, uint32_t j) const {
    return mqb::blocks::norm_row(layers[l].norms, d.hidden, j);
  }
  // The norm that opens layer `l`; behind the last layer the final one.
  void* norm_in(const Muse15Desc& d, uint32_t l) const { return l < d.layers ? norm(d, l, 0) : final_norm.ptr(); }
  mqb::speculation::CardRows ring(const Dims& s, uint32_t l, bool v) const {
    return {(v ? layers[l].v : layers[l].k)->as<uint8_t>(), s.ring_row()};
  }
  void* ring_of(const Dims& s, uint32_t l, bool v, uint32_t request) const {
    return ring(s, l, v).base + size_t(request) * kRing * s.ring_row();
  }
  // Every sliding layer's tensors, every global layer's, each in image order.
  std::vector<mqb::speculation::CardRows> rings(const Dims& s) const;
  std::vector<mqb::speculation::CardRows> paged(const Dims& s) const;
};

using mqb::blocks::Launch;

// A packed linear over `rows` activation rows bf16 [rows][K] at `x` into fp32 [rows][N] at `part`. `wide_lists`: the
// copy has lists of 32 rows, whose split of the inputs then holds at every row count.
void product(Device& dev, const Launch& launch, const Dims& s, const Slot& w, const void* x, void* part,
             uint32_t rows, bool wide_lists);
// The residual rows bf16 [rows][hidden] at `h` of `rows` ids, by a step's or a prompt's `binary`.
void embed_rows(Device& dev, const Launch& launch, const Weights& w, const std::string& binary, const void* ids, void* h,
                uint32_t rows);
// The writer of a layer's rows into its ring or the pool, by a step's or a prompt's `binary`: q|k|v|g's one slice, turned
// by the rotary table; over the pool's packed rows the scales they are kept with go in the table's place.
mqb::blocks::AttentionWriter writer(const Dims& s, std::string binary);
// lm_head's partials of `rows` (1, 2, 4, 8 or 16) rows into this card's columns of the capped logits, and each
// row's best id with its value into the Control at `ctrl`.
void head_rows(Device& dev, const Launch& launch, const Dims& s, const void* part, void* logits, void* argmax_part,
               void* ctrl, uint32_t rows);
// The residual rows bf16 [rows][hidden] at `h` behind the `slot`-th tapped layer into rows `row0` on of a drafter's
// taps [..][slots][hidden], which tap_rows_of() names.
inline mqb::speculation::TapRows tap_rows_of(const Dims& s) {
  return {.layers = kTaps, .slots = uint32_t(kTaps.size()), .hidden = s.d.hidden};
}
void tap_rows(Device& dev, const Launch& launch, const Dims& s, const void* h, void* taps, uint32_t slot,
              uint32_t row0, uint32_t rows);

}  // namespace model::muse
