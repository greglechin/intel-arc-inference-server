#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include "mqb/mnemosyne/kv_form.h"

// The parts of a card's memory as the starts and their lines name them, a KV page pool's shape, and the grid and the
// reserve a plan keeps. Host arithmetic only.
namespace mqb::serve {

// A card's memory by what holds it. `model` is the
// loader's total (the RoPE table included); `kv` the main model's K and V caches;
// `decode_state` everything else the decode lists use (the rest of
// PersistentBuffers, DecodeScratch, and with MTP the head's buffers and the prefill
// hidden rows); `prefill_scratch` PrefillScratch, eager and lazy; `int8` the h8
// path's Int8State.
//
// `drafter`: a drafter's weights and buffers. 0 when off.
struct MemoryComponents {
  size_t model = 0, kv = 0, decode_state = 0, prefill_scratch = 0, int8 = 0;
  size_t drafter = 0;
  size_t total() const { return model + kv + decode_state + prefill_scratch + int8 + drafter; }
};

// a DFlash drafter beside the model - its weights (mqb::speculation::dflash::dflash_weight_bytes) and its buffers
// (mqb/speculation/dflash/dflash_sizes.h: the ring, the taps, the RoPE rows, the draft list's scratch), as
// mqb::speculation::dflash::drafter_plan builds it. The buffers' part that grows with max_len (the drafter's RoPE rows) is
// per_position; the rest does not move with max_len. All zero = no drafter.
struct DrafterPlan {
  size_t weights = 0, fixed = 0, per_position = 0;
  // the target layers the drafter taps (its target_layer_ids' count). With a drafter an engine
  // also holds its own side of it: the state slots of its verify lists and, for a prompt, the tap staging.
  uint32_t n_taps = 0;
  // its ring (the drafter's ring_bytes, a snapshot's tail) inside `fixed` / `per_position`: the staging's last part.
  size_t ring_fixed = 0, ring_per_position = 0;
  // its window when every layer slides (0 otherwise).
  uint32_t window = 0;
  // one sequence's session inside `fixed` / `per_position` - its context ring, tap buffer, control block
  // and readback (mqb/speculation/kinds/dflash); every further sequence slot holds its own.
  size_t session_fixed = 0, session_per_position = 0;
  // beside several sequence slots, the batched draft's row tables and the row lists' taps (once); past
  // kernels::drafter::kSeqs slots the tables at eight blocks add rows_eight, past kSeqsWide those at sixteen and the
  // second rows projection's rows_sixteen.
  size_t rows = 0, rows_eight = 0, rows_sixteen = 0;
  // a block of 16 (DSpine): one sequence's 16-row tap list at bf16 KV - on a tp card its 32-row landing
  bool wide_block = false;
  bool on() const { return weights != 0; }
  size_t bytes(uint32_t max_len) const { return weights + fixed + per_position * size_t(max_len); }
  size_t session(uint32_t len) const { return session_fixed + session_per_position * size_t(len); }
  size_t ring(uint32_t len) const { return ring_fixed + ring_per_position * size_t(len); }
};

// The max_len grid: the L0 prefill backends need max_len % 256 == 0 (
// prefill/attn.cc), which is also a whole number of decode attention blocks (64).
constexpr uint32_t kMaxLenQuantum = 256;
// The device memory the plan leaves free: device memory the plan does not count - the driver's
// own allocations, the kernel modules and command lists (decode, MTP draft / verify,
// prefill), the int8 sign tables, Int8State's per-weight colmax temporaries, the
// prompt chunks' rotary positions with a vision tower (12 B a chunk row), the
// allocator's slack. An estimate.
constexpr double kDefaultReserveGb = 1.25;

// --- a KV page pool shared by the sequences of one card ---------------------------------------------------
//
// `seqs` sequences share KV pages of kKvPage positions; one request grows up to `cap` positions (a multiple
// of kMaxLenQuantum, at most the pool). Every sequence is alike: its fixed state, and a page table as long as the cap.
// `pages` are there from the start; a pool that grows takes more in segments of `seg` pages up to `ceiling`.
// One request's pool is the pages of its cap (one_request): its last page ends at the cap.
struct PoolShape {
  uint32_t seqs = 0, pages = 0, cap = 0;
  uint32_t ceiling = 0;   // the most pages the pool grows to; 0: it does not grow
  uint32_t seg = 0;       // the pages of one segment of growth; 0: it does not grow
  uint32_t most() const { return ceiling != 0 ? ceiling : pages; }
  uint64_t positions() const { return uint64_t(most()) * mnemosyne::kKvPage; }   // of the whole pool, grown to its most
  // The context an engine is built at: one request's cap (its last page ends there), several requests' pool.
  uint32_t engine_len() const { return seqs == 1 ? cap : static_cast<uint32_t>(positions()); }
};
// One request's pool: the pages of its cap.
inline PoolShape one_request(uint32_t cap) { return PoolShape{1, mnemosyne::kv_pages(cap), cap}; }
// Why no engine takes the shape, or "" when one does: at least one sequence and one page; a cap within the pool at
// its most; a pool that grows starts below its ceiling and reaches it in whole segments, and no segment is named
// without a ceiling.
std::string pool_problem(const PoolShape& s);
// Throws std::invalid_argument with pool_problem's reason.
void check(const PoolShape& s);

}  // namespace mqb::serve
