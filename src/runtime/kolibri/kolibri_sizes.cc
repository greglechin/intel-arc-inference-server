#include "runtime/kolibri/kolibri_sizes.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <stdexcept>

#include "loader/kolibri1_layout.h"
#include "runtime/control.h"

namespace runtime::kolibri {
namespace {
// The kernels' constants the sizes depend on (src/kernels/kolibri_kernels.h is their home on the host;
// this file stays free of the kernel-dir define - kolibri_capture.cc checks them against it).
constexpr uint32_t kNormG = 20, kAttnTgt = 32, kAttnPart = 130, kArgmaxChunk = 1024, kSlots = 7;
constexpr size_t kLine = 64;   // an empty group's allocation
size_t line(size_t b) { return b ? b : kLine; }

}  // namespace

PersistentSizes persistent_sizes(const model::Kolibri1Desc& d, uint32_t max_len) {
  const uint32_t full = d.full_before(d.layers), sliding = d.layers - full;
  PersistentSizes s;
  s.control = sizeof(Control);
  s.full_k = s.full_v = line(size_t(full) * full_layer_rows_bytes(d, max_len));
  s.ring_k = s.ring_v = line(size_t(sliding) * ring_layer_rows_bytes(d));
  return s;
}

size_t partials_floats(const model::Kolibri1Desc& d) {
  size_t m = 0;
  for (model::KolLinearId id : d.layer_linears()) {
    const model::GemvShape s = d.linear(id).shape;
    m = std::max(m, size_t(s.S) * s.N);
  }
  return m;
}

ScratchSizes scratch_sizes(const model::Kolibri1Desc& d, uint32_t M) {
  ScratchSizes s;
  s.resid = s.x = s.a = s.mo = size_t(M) * d.hidden * 2;
  s.partials = partials_floats(d) * M * 4;
  s.sumsq_a = s.sumsq_r = size_t(kNormG) * M * 4;
  s.attn_q = size_t(M) * d.q_n() * 4;
  s.attn_part = size_t(d.q_heads) * kAttnTgt * std::min(M, kAttnRowsMax) * kAttnPart * 4;
  s.attn_out = size_t(M) * d.q_n() * 2;
  s.logits_r = size_t(M) * d.router_n() * 4;
  s.routes = size_t(d.layers) * M * kRouteWords * 4;
  s.moe_h = size_t(M) * kSlots * d.moe_inter * 2;
  s.logits = size_t(M) * d.vocab * 4;
  s.argmax_part = size_t(M) * ((d.vocab + kArgmaxChunk - 1) / kArgmaxChunk) * 2 * 4;
  return s;
}

// --- Kolibri DSpark: the verify lists ------------------------------------------------------------------
VerifySizes verify_sizes(const model::Kolibri1Desc& d) {
  VerifySizes v;
  static_cast<ScratchSizes&>(v) = scratch_sizes(d, kVerifyRows);
  v.control_hi = sizeof(Control);
  return v;
}
size_t verify_list_launches(const model::Kolibri1Desc& d, uint32_t M) {
  return decode_launches(d) + (M > kAttnRowsMax ? size_t(d.layers) * 2 : 0);
}
uint32_t drafter_prefill_r0(uint32_t pos, uint32_t C, uint32_t end, uint32_t window, bool hooked, uint32_t block) {
  const uint32_t stop = pos + C;
  if (hooked && block != 0 && stop < end && stop % block == 0) return C > window ? C - window : 0;
  const uint32_t from = end > window ? end - window : 0;
  return from > pos ? std::min(C, from - pos) : 0;
}
size_t spec_bytes(const model::Kolibri1Desc& d, const SpecReserve& s) {
  return (s.verify ? verify_sizes(d).total() : 0) + s.drafter + s.replica;
}

size_t decode_launches(const model::Kolibri1Desc& d) {
  return size_t(d.layers) * 15 + 2 + 4;   // embed_gather + prep_res_fold SP0, the layers, the head
}

// --- the prefill chunk ---------------------------------------------------------------------
namespace {
constexpr uint32_t kPfHdrWords = (4 + 384 + 1 + 15) / 16 * 16;   // kernels::kolibri::pf_hdr::words()
constexpr uint32_t kSlabLinears = 2;                              // q||k||v, o_proj
}  // namespace

uint32_t pf_tiles(const model::Kolibri1Desc& d, uint32_t C) {
  return (C * d.top_k + d.experts * (kPfTm - 1)) / kPfTm + (C + kPfTm - 1) / kPfTm;
}
size_t pf_block_gu_bytes(const model::Kolibri1Desc& d) { return size_t(d.hidden) * 2 * d.moe_inter * 2; }
size_t pf_block_dn_bytes(const model::Kolibri1Desc& d) { return size_t(d.moe_inter) * d.hidden * 2; }
uint32_t pf_batch_blocks_gu(const model::Kolibri1Desc& d) { return uint32_t(kPfBatchBytes / pf_block_gu_bytes(d)); }
uint32_t pf_batch_blocks_dn(const model::Kolibri1Desc& d) { return uint32_t(kPfBatchBytes / pf_block_dn_bytes(d)); }
uint32_t pf_batches_gu(const model::Kolibri1Desc& d) {
  const uint32_t per = pf_batch_blocks_gu(d);
  return (d.experts + 1 + per - 1) / per;
}
uint32_t pf_batches_dn(const model::Kolibri1Desc& d) {
  const uint32_t per = pf_batch_blocks_dn(d);
  return (d.experts + 1 + per - 1) / per;
}

PrefillSizes prefill_sizes(const model::Kolibri1Desc& d) {
  const size_t C = kPfC, T = pf_tiles(d, kPfC), R = T * kPfTm;
  uint32_t ld = 0, kmax = 0;
  for (model::KolLinearId id : d.layer_linears()) {
    const model::GemvShape s = d.linear(id).shape;
    ld = std::max(ld, pf_ld(s.N));
    kmax = std::max(kmax, s.K);
  }
  PrefillSizes s;
  s.ids = C * 4;
  s.resid = s.x = s.a = s.mo = C * d.hidden * 2;
  s.partials = C * ld * 4;
  s.slab = size_t(kmax) * kPfSlab * 2;
  s.sumsq_a = s.sumsq_r = size_t(kNormG) * C * 4;
  s.attn_q = C * d.q_n() * 4;
  s.attn_out = C * d.q_n() * 2;
  s.logits = C * d.router_n() * 4;
  s.routes = size_t(d.layers) * C * kRouteWords * 4;
  s.hdr = size_t(kPfHdrWords) * 4;
  s.tiles = T * 2 * 4;
  s.row_tok = R * 4;
  s.pair_row = C * d.top_k * 4;
  s.xg = R * d.hidden * 2;
  s.h = R * d.moe_inter * 2;
  s.w = kPfBatchBytes;
  return s;
}

size_t prefill_chunk_launches(const model::Kolibri1Desc& d) {
  size_t slabs = 0;
  for (model::KolLinearId id : d.layer_linears()) slabs += pf_slabs(d.linear(id).shape.N);
  static_assert(kSlabLinears == 2, "q||k||v and o_proj");
  // norm, 2 x slabs, prep, flash, fold _Z + post_add, norm, router, route, sort, gather, gate||up and
  // down batches x 2, combine, fold SP0 + post_add
  const size_t per_layer = 1 + 2 * slabs + 1 + 1 + 2 + 1 + 1 + 1 + 1 + 1 + 2 * (pf_batches_gu(d) + pf_batches_dn(d)) + 1 + 2;
  return size_t(d.layers) * per_layer + 2;   // the layers, pf_embed_gather + pf_res_fold SP0
}

DevicePlan plan(const model::Kolibri1Desc& d, uint32_t max_len, bool int8_head, bool debug_tap, bool prefill,
                const SpecReserve& spec) {
  DevicePlan dp;
  dp.weights = loader::kol_weight_bytes(d, int8_head);
  dp.rope = loader::kol_has_sliding(d) ? d.rope_table_bytes(max_len) : 0;
  dp.model = dp.weights + dp.rope;
  const PersistentSizes ps = persistent_sizes(d, max_len);
  dp.full_kv = ps.full_k + ps.full_v;
  dp.rings = ps.ring_k + ps.ring_v;
  dp.kv = ps.kv();
  dp.decode_state = ps.control + scratch_sizes(d).total() + (debug_tap ? tap_bytes(d) : 0);
  dp.prefill_scratch = prefill ? prefill_sizes(d).total() : 0;
  // Kolibri DSpark: the drafter and its replica as `drafter`, the verify terms in decode_state.
  dp.drafter = spec.drafter + spec.replica;
  dp.decode_state += spec_bytes(d, spec) - dp.drafter;
  return dp;
}

uint32_t max_len_that_fits(const model::Kolibri1Desc& d, bool int8_head, size_t device_bytes, size_t reserve,
                           uint32_t cap, bool prefill, const SpecReserve& spec) {
  if (cap == 0 || cap > d.trained_max_len) cap = d.trained_max_len;
  if (cap < kMaxLenQuantum)
    throw std::invalid_argument("kolibri::max_len_that_fits: the cap " + std::to_string(cap) + " is below one " +
                                std::to_string(kMaxLenQuantum) + "-position quantum");
  const auto fits = [&](uint32_t len) {
    return plan(d, len, int8_head, false, prefill, spec).total() + reserve <= device_bytes;
  };
  // Every term is non-decreasing in max_len: the quanta that fit are a prefix.
  uint32_t lo = std::min(kMinAutoMaxLen, cap) / kMaxLenQuantum, hi = cap / kMaxLenQuantum;
  if (!fits(lo * kMaxLenQuantum)) return 0;
  while (lo < hi) {
    const uint32_t mid = lo + (hi - lo + 1) / 2;
    if (fits(mid * kMaxLenQuantum))
      lo = mid;
    else
      hi = mid - 1;
  }
  return lo * kMaxLenQuantum;
}

bool fits_one_card(const model::Kolibri1Desc& d, bool int8_head, size_t device_bytes, size_t reserve, bool prefill,
                   const SpecReserve& spec) {
  const uint32_t len = std::min(kMinAutoMaxLen, d.trained_max_len);
  return plan(d, len, int8_head, false, prefill, spec).total() + reserve <= device_bytes;
}

std::string describe(const DevicePlan& p, const model::Kolibri1Desc& d, uint32_t max_len, size_t device_bytes,
                     size_t reserve) {
  return std::format("plan at max_len {:d} (one card, layers [0, {:d})):", max_len, d.layers) +
         format_memory("\n  card", p, device_bytes) +
         std::format("; + reserve {:.3f} GB = {:.3f} GB (weights {:.3f} GB, RoPE {:.3f} GB, full KV {:.3f} GB, "
                     "rings {:.3f} GB)", reserve / 1e9, (p.total() + reserve) / 1e9, p.weights / 1e9, p.rope / 1e9,
                     p.full_kv / 1e9, p.rings / 1e9);
}

// --- prefix-cache snapshots ---------------------------------------------------------------
std::vector<SnapRun> state_runs(const model::Kolibri1Desc& d, uint32_t pos) {
  const uint32_t W = state_positions(d), R = model::Kolibri1Desc::kRing;
  if (W > R)
    throw std::invalid_argument("runtime::kolibri::state_runs: the ring's " + std::to_string(R) +
                                " slots cannot hold the window's " + std::to_string(W) + " positions");
  const size_t row = size_t(d.kv_n()) * 2;
  std::vector<SnapRun> runs;
  for (SnapTensor t : {SnapTensor::RingK, SnapTensor::RingV}) {
    for (uint32_t l = 0; l < d.layers; ++l) {
      if (!d.is_sliding(l)) continue;
      const size_t base = size_t(d.sliding_before(l)) * ring_layer_rows_bytes(d);
      // Positions q in [pos - W, pos): those below 0 first (one zero run over their slots
      // [R - (W - pos), R)), then the rest through the ring, split where the slots wrap.
      int64_t q = int64_t(pos) - int64_t(W);
      const int64_t end = int64_t(pos);
      if (q < 0) {
        const uint32_t n = uint32_t(-q);
        runs.push_back({t, base + size_t(R - n) * row, size_t(n) * row, true});
        q = 0;
      }
      while (q < end) {
        const uint32_t slot = uint32_t(q) & (R - 1);
        const uint32_t n = uint32_t(std::min<int64_t>(end - q, int64_t(R - slot)));
        runs.push_back({t, base + size_t(slot) * row, size_t(n) * row, false});
        q += n;
      }
    }
  }
  return runs;
}

std::vector<SnapRun> kv_runs(const model::Kolibri1Desc& d, uint32_t max_len, uint32_t begin, uint32_t end) {
  if (begin > end || end > max_len)
    throw std::invalid_argument("runtime::kolibri::kv_runs: range [" + std::to_string(begin) + ", " +
                                std::to_string(end) + ") is not within [0, max_len " + std::to_string(max_len) + ")");
  std::vector<SnapRun> runs;
  if (begin == end) return runs;
  const size_t row = size_t(d.kv_n()) * 2;
  for (SnapTensor t : {SnapTensor::FullK, SnapTensor::FullV}) {
    for (uint32_t l = 0; l < d.layers; ++l) {
      if (d.is_sliding(l)) continue;
      const size_t base = size_t(d.full_before(l)) * full_layer_rows_bytes(d, max_len);
      runs.push_back({t, base + size_t(begin) * row, size_t(end - begin) * row, false});
    }
  }
  return runs;
}

}  // namespace runtime::kolibri
