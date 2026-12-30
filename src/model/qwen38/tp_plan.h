#pragma once
// The buffers a card of two holds for the other one (`--parallel tp`): the decode crossings as the fiber's boxes, and
// what the prompt pass holds beside its scratch. Host arithmetic only.
#include <array>
#include <span>
#include <vector>
#include <cstddef>
#include <cstdint>

#include "model/qwen38/buffer_sizes.h"
#include "mqb/blocks/gpu_state.h"
#include "model/qwen38/desc.h"
#include "mqb/fiber/tp_protocol.h"   // tp::Layout (header-only)
#include "mqb/fiber/ubers_meer_fiber.h"

namespace model::q38 {

// the chunks a prompt pass of two cards has in flight (the wavefront's pair)
inline constexpr uint32_t kTpPrefillChunks = 2;
inline constexpr uint32_t kTpPrefillLandSlots = 2;   // a chunk's landing slots (the units' parity)
// The prompt pass's own allocations on a card beside its PrefillScratch, one
// of each name - in device memory: chunk B's residual rows, both chunks' own halves and landing slots,
// the MTP head's hidden rows ([cap + 1][hidden]) and slab ([2 x hidden][1024]: fc's K), a drafter's tap rows of the prompt's last window;
// in host memory (outside the device plan): the pair's Controls and ids, the head's Controls. Every one is written for a
// chunk before it is read.
struct TpPfDeviceSizes {
  [[=mqb::blocks::gpu_state::scratch]] size_t resid_b = 0;
  [[=mqb::blocks::gpu_state::scratch]] size_t own = 0;
  [[=mqb::blocks::gpu_state::scratch]] size_t own_b = 0;
  [[=mqb::blocks::gpu_state::scratch]] size_t land = 0;
  [[=mqb::blocks::gpu_state::scratch]] size_t hid = 0;
  [[=mqb::blocks::gpu_state::scratch]] size_t hslab = 0;
  [[=mqb::blocks::gpu_state::scratch]] size_t head_rows = 0;   // a pass's ending runs' normed head rows (prefill_runs, the MTP head)
  size_t total() const { return mqb::blocks::gpu_state::bytes(*this); }
};
struct TpPfHostSizes {
  [[=mqb::blocks::gpu_state::scratch]] size_t ctl = 0;
  [[=mqb::blocks::gpu_state::scratch]] size_t ids = 0;
  [[=mqb::blocks::gpu_state::scratch]] size_t hctl = 0;
};
static_assert(mqb::blocks::gpu_state::sizes_problem<TpPfDeviceSizes, model::q38::EngineSnap>().empty(), mqb::blocks::gpu_state::sizes_problem<TpPfDeviceSizes, model::q38::EngineSnap>());
static_assert(mqb::blocks::gpu_state::sizes_problem<TpPfHostSizes, model::q38::EngineSnap>().empty(), mqb::blocks::gpu_state::sizes_problem<TpPfHostSizes, model::q38::EngineSnap>());
TpPfDeviceSizes tp_pf_device_sizes(const model::ModelDesc& card, uint32_t chunk_cap, bool mtp);
// The crossing a per-card descriptor runs: one folded row of each row-parallel linear.
mqb::fiber::tp::Layout tp_layout(const model::ModelDesc& card);
// The decode crossings of a card as the kernels lay them out (UbersMeerFiber::Mailbox's boxes): the landing of
// the lists of up to 8 rows with its counters, and with `wide` (the 16- and 32-row lists) the one laid out for 32
// rows. The folded row lies in the last box at its rows: the lists of both read it.
std::vector<mqb::fiber::UbersMeerFiber::Box> tp_boxes(const model::ModelDesc& card, bool wide);

}  // namespace model::q38
