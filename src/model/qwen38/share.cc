#include "model/qwen38/share.h"

#include <algorithm>
#include <cstring>
#include <utility>

#include "kernels/delta/kernels.h"

namespace model::q38 {

using model::q38::DecodeScratchDims;

Share::Share(l0::Context& c, Shape s, Weights w, size_t spare_bytes)
    : ctx(c),
      shape(std::move(s)),
      weights(std::move(w)),
      spare(spare_bytes),
      kept(ctx, shape.kv_rows(), *shape.card, shape.kv, l0::MemKind::Device),
      scratch(ctx, shape.kv_rows(), *shape.card, shape.scratch_rows),
      table(ctx, l0::MemKind::Device, size_t(shape.requests) * shape.table_pages() * 4),
      table_host(ctx, l0::MemKind::Host, table.size()),
      words(ctx, l0::MemKind::Device,
            shape.requests * sizeof(RequestWords) + sizeof(RowsWords) + sizeof(DraftWords)),
      words_host(ctx, l0::MemKind::Host, words.size()) {
  const uint32_t R = shape.requests;
  if (shape.step_head)
    head = shape.cards > 1
               ? std::make_unique<model::q38::MtpBuffers>(ctx, shape.kv_rows(), *shape.card, *shape.whole, shape.kv, R, shape.shared_rows)
               : std::make_unique<model::q38::MtpBuffers>(ctx, shape.kv_rows(), *shape.card, shape.kv, R, shape.shared_rows);
  const auto further = [&](size_t each) {   // of the requests behind the first; null: there is none
    const size_t bytes = (R - 1) * each;
    return bytes != 0 ? std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, bytes) : nullptr;
  };
  gdn = further(gdn_bytes());
  rings = further(ring_bytes());
  if (shape.pending()) pending = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, R * pending_bytes());
  taps = {ctx, shape.step_taps()};
  std::memset(table_host.ptr(), 0, table_host.size());
  std::memset(words_host.ptr(), 0, words_host.size());
  l0::CmdList now = l0::CmdList::immediate(ctx);
  now.fill(table.ptr(), 0u, table.size());
  now.fill(words.ptr(), 0u, words.size());
  for (uint32_t r = 0; r < R; ++r)
    requests.push_back({.gdn = r == 0 ? kept.gdn_state.as<uint8_t>() : gdn->as<uint8_t>() + (r - 1) * gdn_bytes(),
                        .ring = r == 0 ? kept.conv_ring.as<uint8_t>() : rings->as<uint8_t>() + (r - 1) * ring_bytes(),
                        .hidden = head ? head->hh.as<uint8_t>() + size_t(r) * (DecodeScratchDims::kM + 1) * shape.hidden_row()
                                       : nullptr,
                        .pages = table.as<uint32_t>() + size_t(r) * shape.table_pages(),
                        .pending = pending ? pending->as<uint8_t>() + r * pending_bytes() : nullptr,
                        .words = words_host.as<RequestWords>() + r,
                        .card = words.as<RequestWords>() + r});
}

size_t Share::pending_bytes() const {
  const ModelDesc& d = *shape.card;
  return 2 * kernels::delta::gdn_pend_parity_bytes(d.gdn_layers, d.gdn_k_heads, d.gdn_v_heads);
}

uint32_t Share::head_used() const {
  const uint32_t used = shape.whole->vocab_used, first = head_first();
  return used > first ? std::min(head_rows(), used - first) : 0;
}

}  // namespace model::q38
