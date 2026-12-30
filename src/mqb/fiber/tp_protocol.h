#pragma once
// the tensor-parallel crossing as host code - the mirror of src/kernels/cards/step.cl's cards_step_send / cards_step_fold, line
// for line (a change to one is a change to both; tools/probe/tp_protocol.h with the slices form,
// the per-row counters and the skip-after-failure rule). tests/mqb/fiber/tp_protocol_test.cc runs it on two host
// threads; tp_plan.h sizes the landing buffers with it.
//
// One landing buffer a direction, in the READER's memory (a card sees flags only in its own VRAM), of
// 32-bit words:
//
//   [slot 0 data | slot 1 data | trailers [2][J] x 16 words | pad to 4 KiB | flags [2][J] x 16 words | pad to 4 KiB]
//
// data = s_msg x mrows x hidden words (a call at M rows uses [s_msg][M][hidden]); J = fold_g x mrows chunks, chunk
// j = g x mrows + m (the K range [g chunk, + chunk) of row m, every slice). Call n uses slot n & 1. Per chunk:
//   send  the part's words, the trailer's line = n (every word), a release fence, flag = n (a plain store, then a fence);
//   fold  spin (bounded) on flag == n with acquire loads unless a failure is already recorded; trailer must be n,
//         read again (bounded) while it is not (else STALE: the flag came without its data); the data read; the
//         parts summed from 0 in one fixed order -
//         card 0's part first, so both cards compute the same bits (and, with slices, one card's chain).
// Counters: one per chunk, per kernel (send's and fold's), in the card's memory, advanced by the kernels; chunk
// (g, 0) also sets rows M .. mrows - 1 to n.
// chunk_flag (cards/step.cl TP_CHUNK_FLAG, the 32-row landing's folded crossings: the bf16 wire and the drafter's fp32 sums):
// send's work-group g writes the K range of all M rows, then one trailer line and one flag, both at row 0's j, and sets
// every row's counter to n; fold's (g, m) - cards_step_fold's or cards_step_sum's - waits on that flag and trailer.
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "kernels/cards/kernels.h"

namespace mqb::fiber {
namespace tp {

enum : uint32_t { kOk = 0, kTimeout = 1, kStale = 2 };
// state words (shared memory, read by the host after the fences)
// kLate: a stale trailer's late arrival, 1 + the loads until it read the call, ~0u if never (cards/step.cl tp_late).
// kLateRead: the stamps read stale after their flag and then the call (cards/wire.h tp_stamp), counted.
enum : uint32_t {
  kStatus = 0, kFlag = 1, kStamp = 2, kWant = 3, kChunk = 4, kFailed = 5, kLate = 6, kLateRead = 7, kStateWords = 8
};
constexpr uint32_t kSlots = 2, kFlagStride = 16, kTrailerStride = 16, kPageWords = 1024;   // one 64-byte line each
constexpr uint32_t kMRows = 8;     // cards/step.cl TP_MROWS: blocks::ListRows::kM
constexpr uint32_t kFoldG = 20;    // the fold's work-groups
// How a kernel waits for the other card's part. A round is what a lane loads before it counts one: how long that takes
// depends on how many lanes poll at once and on the load, so it is measured on the cards for every kernel that waits, at
// every row count (wait_rounds_test), never computed. Kernels whose rounds take alike share a kind.
enum class Wait : uint32_t {
  FlagFew,          // the chunks' flags of one to three rows, a lane a chunk (cards/step.cl cards_step_fold, cards_step_sum)
  FlagRows,         // of four rows and more: each load is an acquire, and these wait for each other
  FlagTail,         // cards_step_sum with the next combine and norm, a work-group a row: 16 chunks a row
  FlagTailWide,     // 20 chunks a row
  Word,             // every lane its own word (cards/step.cl cards_step_mail, the gated-attention model's mail_take)
  Pair,             // every lane two words (experts_step_table_finish_mail)
  Rotation,         // an int3 layer's rotation (experts_rotate_int3_h), two words twice, a step's rows or a prompt chunk's
};
constexpr Wait flag_wait(uint32_t rows) { return rows <= 3 ? Wait::FlagFew : Wait::FlagRows; }
constexpr Wait tail_wait(uint32_t chunks) { return chunks <= 16 ? Wait::FlagTail : Wait::FlagTailWide; }
// Microseconds a round: the slowest kernel and row count of the kind.
constexpr double round_us(Wait kind) {
  switch (kind) {
    case Wait::FlagFew: return 0.25;
    case Wait::FlagRows: return 1.26;
    case Wait::FlagTail: return 0.27;
    case Wait::FlagTailWide: return 0.55;
    case Wait::Word: return 0.17;
    case Wait::Pair: return 0.23;
    case Wait::Rotation: return 0.24;
  }
  std::unreachable();
}
// The rounds a wait polls before it gives up; `limit` != 0: that many instead (a test's). They last at most 1.5 s: a card's
// part comes in microseconds, and a driver that finds a card's work waiting for 5 s takes the card for hung and resets it.
// A flag that comes with a stale trailer starts the count again, twice (cards/wire.h tp_stamp, tp_late), so a flag's wait ends
// after 4.5 s at the latest. Where only some chunks are missing fewer lanes poll and a round is shorter: of four rows' flags
// and more such a wait can end after 0.2 s. A card that is late is mostly not lost: short of host memory the driver stops a
// process's queues on a card while it moves its buffers to swap and back. The failed call's requests are computed again
// (state_lost).
constexpr double kWaitUs = 1.5e6, kWaitMostUs = 3e6;
constexpr double kDriverUs = 5e6;       // the driver's patience
constexpr uint32_t kFlagCounts = 3;     // the counts of a flag's wait: the flag, its trailer read again, the late trailer
constexpr bool waits_for_flag(Wait kind) { return kind <= Wait::FlagTailWide; }
static_assert(kFlagCounts * kWaitUs < kDriverUs);
constexpr uint32_t spin_rounds(Wait kind, uint32_t limit = 0) {
  return limit != 0 ? limit : uint32_t(kWaitUs / round_us(kind));
}

inline size_t round_up(size_t v, size_t a) { return (v + a - 1) / a * a; }

// mrows: the rows the landing is laid out for (cards/step.cl TP_MROWS) - kMRows, or 16 for the host-expert MoE's 16-row
// verify list's own landing, 32 for the dense hybrid's 16- and 32-row lists' (kernels::cards::kTpWideMRows, with chunk_flag).
struct Layout {
  uint32_t hidden = 0, s_msg = 0, fold_g = kFoldG, mrows = kMRows;
  bool chunk_flag = false;
  uint32_t chunks() const { return fold_g * mrows; }
  uint32_t chunk_words() const { return (hidden + fold_g - 1) / fold_g; }   // cards/step.cl CHUNK
  size_t data_words() const { return size_t(s_msg) * mrows * hidden; }
  size_t data(uint32_t slot) const { return size_t(slot) * data_words(); }
  size_t trailer(uint32_t slot, uint32_t j) const {
    return kSlots * data_words() + (size_t(slot) * chunks() + j) * kTrailerStride;
  }
  size_t flag_base() const {
    return round_up(kSlots * data_words() + size_t(kSlots) * chunks() * kTrailerStride, kPageWords);
  }
  size_t flag(uint32_t slot, uint32_t j) const { return flag_base() + (size_t(slot) * chunks() + j) * kFlagStride; }
  size_t total_words() const { return round_up(flag_base() + size_t(kSlots) * chunks() * kFlagStride, kPageWords); }
  size_t total_bytes() const { return total_words() * 4; }
  size_t counter_bytes() const { return size_t(chunks()) * 4; }
};

// A list of `M` rows crosses only on a landing with its kernels' layout, `rows` the landing's (Layout::mrows): on the
// smaller one its writes run past the end.
inline void require_landing(uint32_t rows, uint32_t M) {
  if (rows != kernels::cards::tp_landing_rows(M))
    throw std::logic_error("mqb::fiber::tp: a list of " + std::to_string(M) + " rows crosses on the landing laid out for " +
                           std::to_string(kernels::cards::tp_landing_rows(M)) + " rows, not for " + std::to_string(rows));
}

// A list whose crossing is laid out as `need` fits a landing of `land_bytes` and counters of `ctr_bytes`.
inline void require_landing(size_t land_bytes, size_t ctr_bytes, const Layout& need) {
  if (land_bytes < need.total_bytes() || ctr_bytes < need.counter_bytes())
    throw std::logic_error("mqb::fiber::tp: a crossing laid out for " + std::to_string(need.mrows) + " rows takes " +
                           std::to_string(need.total_bytes()) + " B and " + std::to_string(need.counter_bytes()) +
                           " B of counters, its landing has " + std::to_string(land_bytes) + " and " +
                           std::to_string(ctr_bytes));
}

// --- the host mirror (tp_protocol_test): one "card" is a thread over plain words -------------------------------

inline uint32_t load_acq(const uint32_t* p) {
  return reinterpret_cast<const std::atomic<uint32_t>*>(p)->load(std::memory_order_acquire);
}
inline void store_rel(uint32_t* p, uint32_t v) {
  reinterpret_cast<std::atomic<uint32_t>*>(p)->store(v, std::memory_order_release);
}

inline uint32_t next(const Layout& L, uint32_t* ctr, uint32_t g, uint32_t m, uint32_t M) {
  const uint32_t j = g * L.mrows + m;
  const uint32_t n = ctr[j] + 1;
  ctr[j] = n;
  if (m == 0)
    for (uint32_t r = M; r < L.mrows; ++r) ctr[g * L.mrows + r] = n;
  return n;
}

// cards_step_send's chunk (g, m): `part` is the card's message [s_msg][M][hidden] as floats (slices, or the folded row);
// `drop` skips everything (a lost send), `skip_data` publishes the flag without data or trailer (a stale chunk).
inline void send_chunk(const Layout& L, uint32_t* land, uint32_t* ctr, const float* part, uint32_t M, uint32_t g,
                       uint32_t m, bool drop = false, bool skip_data = false) {
  const uint32_t n = next(L, ctr, g, m, M), slot = n & 1u, j = g * L.mrows + m;
  if (drop) return;
  const uint32_t k0 = g * L.chunk_words(), k1 = std::min(L.hidden, k0 + L.chunk_words());
  if (!skip_data) {
    for (uint32_t s = 0; s < L.s_msg; ++s)
      for (uint32_t k = k0; k < k1; ++k) {
        const size_t e = (size_t(s) * M + m) * L.hidden + k;
        std::memcpy(&land[L.data(slot) + e], &part[e], 4);
      }
    for (uint32_t w = 0; w < kTrailerStride; ++w) land[L.trailer(slot, j) + w] = n;   // the stamp as a whole line
  }
  std::atomic_thread_fence(std::memory_order_release);
  store_rel(&land[L.flag(slot, j)], n);
}

// cards_step_send's work-group g under chunk_flag: the chunk's K range for all M rows, one trailer line and one flag at row
// 0's j, every row's counter set to the call; `drop` / `skip_data` as send_chunk's.
inline void send_chunk_rows(const Layout& L, uint32_t* land, uint32_t* ctr, const float* part, uint32_t M, uint32_t g,
                            bool drop = false, bool skip_data = false) {
  const uint32_t j = g * L.mrows, n = ctr[j] + 1, slot = n & 1u;
  for (uint32_t r = 0; r < L.mrows; ++r) ctr[j + r] = n;
  if (drop) return;
  const uint32_t k0 = g * L.chunk_words(), k1 = std::min(L.hidden, k0 + L.chunk_words());
  if (!skip_data) {
    for (uint32_t m = 0; m < M; ++m)
      for (uint32_t s = 0; s < L.s_msg; ++s)
        for (uint32_t k = k0; k < k1; ++k) {
          const size_t e = (size_t(s) * M + m) * L.hidden + k;
          std::memcpy(&land[L.data(slot) + e], &part[e], 4);
        }
    for (uint32_t w = 0; w < kTrailerStride; ++w) land[L.trailer(slot, j) + w] = n;
  }
  std::atomic_thread_fence(std::memory_order_release);
  store_rel(&land[L.flag(slot, j)], n);
}

// cards_step_fold's wait and chain for chunk (g, m) of card `rank`: `mine` its own part, the peer's in `land`; `out`
// receives the fp32 sum per element (the value the kernel rounds into the residual). Returns the status.
inline uint32_t fold_chunk(const Layout& L, const uint32_t* land, uint32_t* ctr, uint32_t* state, const float* mine,
                           uint32_t rank, uint32_t M, uint32_t g, uint32_t m, uint32_t spin_limit, float* out) {
  const uint32_t want = next(L, ctr, g, m, M), slot = want & 1u, j = g * L.mrows + (L.chunk_flag ? 0 : m);
  uint32_t status = kOk;
  if (reinterpret_cast<std::atomic<uint32_t>*>(state)->load(std::memory_order_relaxed) == 0) {
    uint32_t got = 0, i = 0;
    do {
      got = load_acq(&land[L.flag(slot, j)]);
    } while (got != want && ++i < spin_limit);
    uint32_t stamp = load_acq(&land[L.trailer(slot, j)]);
    for (uint32_t k = 0; got == want && stamp != want && k < spin_limit; ++k)   // tp_stamp: a stale stamp read again
      stamp = load_acq(&land[L.trailer(slot, j)]);
    status = got != want ? kTimeout : (stamp != want ? kStale : kOk);
    if (status != kOk) {
      reinterpret_cast<std::atomic<uint32_t>*>(state + kFailed)->fetch_add(1);
      uint32_t zero = 0;
      if (reinterpret_cast<std::atomic<uint32_t>*>(state)->compare_exchange_strong(zero, status)) {
        state[kFlag] = got;
        state[kStamp] = stamp;
        state[kWant] = want;
        state[kChunk] = j;
      }
    }
  } else {
    status = state[kStatus];
  }
  std::atomic_thread_fence(std::memory_order_acquire);
  const uint32_t k0 = g * L.chunk_words(), k1 = std::min(L.hidden, k0 + L.chunk_words());
  for (uint32_t k = k0; k < k1; ++k) {
    float acc = 0.f;
    for (uint32_t half = 0; half < 2; ++half) {
      const bool local = (half == 0) == (rank == 0);
      for (uint32_t s = 0; s < L.s_msg; ++s) {
        const size_t e = (size_t(s) * M + m) * L.hidden + k;
        float v;
        if (local) {
          v = mine[e];
        } else {
          std::memcpy(&v, &land[L.data(slot) + e], 4);
        }
        acc += v;
      }
    }
    out[size_t(m) * L.hidden + k] = acc;
  }
  return status;
}

}  // namespace tp
}  // namespace mqb::fiber
