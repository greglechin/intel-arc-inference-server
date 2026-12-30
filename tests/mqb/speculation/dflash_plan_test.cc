// host: the DFlash drafter's buffers and its plan term.
//
//   1. mqb::speculation::dflash::sizes for z-lab/Qwen3.8-27B-DFlash2 beside Qwen3.8: derived numbers - the
//      ring 5 layers x 2048 positions x 20 KB = 41,943,040 B (K and V), the taps 16 x 25,600 bf16 = 819,200 B - and
//      every other buffer from its stated layout.
//   2. drafter_plan: weights = mqb::speculation::dflash::dflash_weight_bytes; the per-position term is the RoPE rows (128 fp32 = 512 B)
//      and fixed + per-position x L = sizes(L).total() at several L.
//   3. several sequences: a further one's session, and the batched pass's tables, taps and scratch.
//   4. rope_table == the host twin's (bitwise) at positions 0..300 and 131000..131071; the lists' launch formulas
//      (87 for DFlash 2, 66 for v1, 8 for the projection).
//   DSpine's block of 16 on one card: its sizes at 16 rows, its drafter term.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "check.h"
#include "common/json.h"
#include "embeds/test_data.h"
#include "kernels/dflash_ref.h"
#include "mqb/speculation/kinds/dflash/bytes.h"
#include "mqb/speculation/kinds/dflash/dflash.h"
#include "model/qwen38/desc.h"
#include "mqb/speculation/dflash/dflash_control.h"
#include "mqb/speculation/dflash/dflash_sizes.h"
#include "mqb/serve/memory_plan.h"

namespace {

constexpr char kDFlash2Config[] = {
#embed "../../model/dflash/qwen38_dflash2_config.json" suffix(, 0)
};
constexpr char kDSpineConfig[] = {
#embed "../../model/qwen38_dspine/config.json" suffix(, 0)
};

mqb::speculation::dflash::DFlashDesc read_desc(const char* config) {
  return mqb::speculation::dflash::dflash_desc_from_config(common::json::parse(config));
}

}  // namespace

int main() {
  const mqb::speculation::dflash::DFlashDesc d = read_desc(kDFlash2Config);
  namespace rd = mqb::speculation::dflash;
  const uint32_t V = 248320;

  // 1. the buffers
  const rd::DFlashSizes s = rd::sizes(d, 5120, V, 16384);
  CHECK_EQ(s.ring_k + s.ring_v, size_t(41943040));          // 5 x 2048 x (8 x 128 x 2 B) x 2
  CHECK_EQ(s.taps, size_t(819200));                          // 16 x 25600 x 2 B: a 16-row list of draft trees writes them
  CHECK_EQ(s.rope, size_t(16384 + 8) * 128 * 4);
  CHECK_EQ(s.resid, size_t(8) * 5120 * 4);
  CHECK_EQ(s.xa, size_t(8) * 17408 * 2);
  CHECK_EQ(s.gout, size_t(8) * 34816 * 4);
  CHECK_EQ(s.co, size_t(8) * 1280 * 4);
  CHECK_EQ(s.part, size_t(32) * 32 * 8 * 130 * 4);
  CHECK_EQ(s.kv, size_t(5) * 8 * 2048 * 4);
  CHECK_EQ(s.logits, size_t(7) * V * 4);
  CHECK_EQ(s.tpart, size_t(7) * 61 * 16 * 8);
  CHECK_EQ(s.hid, size_t(8) * 256 * 4);
  CHECK_EQ(s.out, size_t(3216 + 15 * 256 * 4 + 15 * 4));   // rows 8..15 too (a block of 16), the tree table, its rows' rms
  const auto s4 = rd::sizes(d, 5120, V, 16384, mqb::speculation::dflash::DraftFormat::Int4G64);
  CHECK_EQ(s4.gout, 8 * s.gout);
  CHECK_EQ(s4.co, 16 * s.co);
  CHECK_EQ(s4.kv, 8 * s.kv);
  CHECK_EQ(s4.hid, 16 * s.hid);
  CHECK_EQ(s4.ring_k, s.ring_k);
  CHECK_EQ(s4.ring_v, s.ring_v);
  const auto hc = rd::sizes(d, 5120, V, 16384, mqb::speculation::dflash::DraftFormat::Int8, true);
  CHECK_EQ(hc.tpart, 5 * s.tpart);                  // room for 80 candidates a row
  CHECK_EQ(hc.candidate, size_t(7) * 80 * 4);
  CHECK_EQ(hc.logits, s.logits);
  CHECK_EQ(hc.ring_k + hc.ring_v, s.ring_k + s.ring_v);
  const auto hp = rd::drafter_plan(d, 5120, V, mqb::speculation::dflash::DraftFormat::Int8, true);
  CHECK_EQ(hp.weights, mqb::speculation::dflash::dflash_weight_bytes(d, 5120, mqb::speculation::dflash::DraftFormat::Int8).total() +
                          size_t(V / 16) * (5120 / 64) * 72 * 4);   // the 2-bit candidate head
  CHECK_EQ(hp.fixed + hp.per_position * 16384, hc.total());
  CHECK_EQ(rd::draft_launches(d, true), 89u);   // the rerank's two launches
  std::printf("buffers at max_len 16384: %zu B (ring %zu, taps %zu, rope %zu, logits %zu)\n",
              s.total(), s.ring_k + s.ring_v, s.taps, s.rope, s.logits);

  // 2. the planner's term
  for (mqb::speculation::dflash::DraftFormat f : {mqb::speculation::dflash::DraftFormat::Int8, mqb::speculation::dflash::DraftFormat::Bf16, mqb::speculation::dflash::DraftFormat::Int4G64}) {
    const mqb::serve::DrafterPlan p = rd::drafter_plan(d, 5120, V, f);
    CHECK_EQ(p.weights, mqb::speculation::dflash::dflash_weight_bytes(d, 5120, f).total());
    CHECK_EQ(p.per_position, size_t(512));
    for (uint32_t L : {4096u, 16384u, 131072u, 262144u})
      CHECK_EQ(p.fixed + p.per_position * L, rd::sizes(d, 5120, V, L, f).total());
    std::printf("drafter %s: weights %zu B + buffers %zu B + 512 B / position = %.3f GB at 131072\n",
                mqb::speculation::dflash::draft_format_name(f), p.weights, p.fixed, p.bytes(131072) / 1e9);
  }

  // 3. several sequences: every further one adds its session (ring, taps, control, readback), and the batched pass its
  //    row tables, row taps and wider scratch
  {
    const auto hp4 = rd::drafter_plan(d, 5120, V, mqb::speculation::dflash::DraftFormat::Int4G64, true);
    const rd::DFlashSizes s4 = rd::sizes(d, 5120, V, 4096, mqb::speculation::dflash::DraftFormat::Int4G64, true);
    CHECK_EQ(hp4.session_per_position, size_t(0));   // no full-attention layer: a session does not grow
    CHECK_EQ(hp4.session(32768), s4.ring_k + s4.ring_v + s4.taps + s4.dctl + s4.out);
    CHECK_EQ(s4.ring_k + s4.ring_v, rd::ring_snapshot_bytes(d, 4096));
    // the row tables (two of [32 + 8 x 4] u32) and the row lists' taps, once beside
    // several slots - the allocations DFlashBuffers::add_sessions makes; the taps
    // of 32 rows; the draft scratch grown from 8 to the batched pass's 32 rows.
    const rd::DFlashSizes w4 = rd::sizes(d, 5120, V, 4096, mqb::speculation::dflash::DraftFormat::Int4G64, true, 32);
    CHECK_EQ(rd::seqs_rows(mqb::speculation::dflash::DraftFormat::Int4G64, true), 32u);
    CHECK_EQ(rd::seqs_rows(mqb::speculation::dflash::DraftFormat::Int8, false), 8u);
    CHECK_EQ(w4.taps, s4.taps);
    CHECK_EQ(w4.logits, s4.logits / 7 * 31);
    CHECK_EQ(hp4.rows, size_t{2} * (32 + 8 * 4) * 4 + s4.taps * 2 + (w4.total() - s4.total()));
    // past four sequences both tables at eight blocks ([64 + 8 x 8] u32)
    CHECK_EQ(hp4.rows_eight, size_t{2} * ((64 + 8 * 8) - (32 + 8 * 4)) * 4);
    // past eight (tp's 9 to 16 requests) the draft's table at sixteen blocks ([64 + 8 x 16] u32), the rows projection's
    // two at eight each, the taps of 64 rows; nothing else moves
    for (const uint32_t n : {8u, 9u, 16u}) {
      const rd::RowsSizes r = rd::rows_sizes(s4, n);
      CHECK_EQ(r.seqs, size_t(n > 8 ? 768 : 512));
      CHECK_EQ(r.proj_seqs, size_t(n > 8 ? 1024 : 512));
      CHECK_EQ(r.rows_taps, s4.taps * (n > 8 ? 4 : 2));   // 64 or 32 rows, a session's own taps 16
    }
    std::printf("the batched pass's scratch at 32 rows: %.1f MB more than the block's 8\n",
                double(w4.total() - s4.total()) / 1e6);
  }

  // DSpine (tencent/Qwen3.8-27B-DSpine-b16, its int4 export) on one card: the block of 16 - the ring 5 layers x 8192
  // slots, the taps and scratch at 16 rows, the readback's rows 8..15, the bridge's scratch - its drafter term (the
  // bridge's bf16 linears and the serial tables in the weights).
  {
    const mqb::speculation::dflash::DFlashDesc ds = read_desc(kDSpineConfig);
    constexpr auto I4 = mqb::speculation::dflash::DraftFormat::Int4G64;
    const rd::DFlashSizes z = rd::sizes(ds, 5120, V, 16384, I4, true, ds.block);
    CHECK_EQ(z.ring_k + z.ring_v, size_t(5) * 8192 * (8 * 128 * 2) * 2);   // 167,772,160
    CHECK_EQ(z.taps, size_t(16) * 25600 * 2);
    CHECK_EQ(z.rope, size_t(16384 + 16) * 128 * 4);
    CHECK_EQ(z.out, sizeof(rd::DFlashDraftOut));
    CHECK_EQ(z.logits, size_t(15) * V * 4);
    CHECK_EQ(z.ds_raw, size_t(16) * 5120 * 2);
    CHECK_EQ(z.ds_packed, size_t(16) * 1536 * 4);
    CHECK_EQ(z.ds_base, size_t(15) * 16 * 4);
    CHECK_EQ(z.ds_tree, size_t(3) * 48 * 128 * 128 * 4);   // the target's tree list's saved GDN states
    CHECK_EQ(rd::draft_launches(ds, true), size_t(101));
    CHECK_EQ(mqb::speculation::dflash::dflash_weight_bytes(ds, 5120, I4).codebooks, size_t(3) * V * 512 * 2);   // TG and TSV
    const mqb::serve::DrafterPlan p = rd::drafter_plan(ds, 5120, V, I4, true);
    CHECK_EQ(p.fixed + p.per_position * 16384, z.total());
  }

  // 4. the table and the launches
  const std::vector<float> t = rd::rope_table(1e7, 128, 131072);
  const std::vector<float> tw = dfref::rope_table(1e7, 128, 131072);
  CHECK(std::memcmp(t.data(), tw.data(), 301 * 128 * 4) == 0);
  CHECK(std::memcmp(t.data() + size_t(131000) * 128, tw.data() + size_t(131000) * 128, 72 * 128 * 4) == 0);
  CHECK_EQ(rd::draft_launches(d), size_t(87));
  CHECK_EQ(rd::project_launches(d), size_t(8));
  mqb::speculation::dflash::DFlashDesc v1 = d;
  v1.version = 1;
  CHECK_EQ(rd::draft_launches(v1), size_t(66));

  // 5. the draft's parameters (the only way the host sets K / T / seed): K 1..7; DFlash v1 drafts greedily only (its
  //    sampled q is a full-vocabulary softmax the 16-candidate readback cannot carry) - T != 0 refused by name.
  {
    mqb::speculation::dflash::DFlashCtl c{};
    rd::set_draft_params(c, d, 7, 0.8f, 0x0123456789ABCDEFull);
    CHECK(c.k == 7 && c.temperature == 0.8f && c.seed_lo == 0x89ABCDEFu && c.seed_hi == 0x01234567u);
    bool threw = false;
    try {
      rd::set_draft_params(c, d, 8, 0.0f, 0);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw);
    threw = false;
    try {
      rd::set_draft_params(c, v1, 3, 0.7f, 1);
    } catch (const std::invalid_argument& e) {
      threw = std::string(e.what()).find("v1") != std::string::npos;
    }
    CHECK(threw);
    rd::set_draft_params(c, v1, 3, 0.0f, 1);   // greedy v1 is fine
    CHECK(c.k == 3 && c.temperature == 0.0f);
  }
  // 6. a snapshot carries the whole ring - sizes()' ring_k + ring_v at any max_len (every
  //    layer slides) - and the store's key names the drafter: its shapes, its format and its norm weights.
  for (uint32_t L : {4096u, 16384u, 131072u})
    CHECK_EQ(rd::ring_snapshot_bytes(d, L), rd::sizes(d, 5120, V, L).ring_k + rd::sizes(d, 5120, V, L).ring_v);
  CHECK_EQ(rd::ring_snapshot_bytes(d, 16384), size_t(41943040));
  {
    std::vector<float> norms(2 * 5120, 1.0f);
    const uint64_t k8 = rd::drafter_key(d, mqb::speculation::dflash::DraftFormat::Int8, norms.data(), norms.size() * 4);
    const uint64_t k16 = rd::drafter_key(d, mqb::speculation::dflash::DraftFormat::Bf16, norms.data(), norms.size() * 4);
    const uint64_t k4 = rd::drafter_key(d, mqb::speculation::dflash::DraftFormat::Int4G64, norms.data(), norms.size() * 4);
    CHECK(k4 != 0 && k4 != k8 && k4 != k16);
    // the packed int4 drafter and int4 quantised at load never share a key
    const uint64_t k4p = rd::drafter_key(d, mqb::speculation::dflash::DraftFormat::Int4G64, norms.data(), norms.size() * 4, true);
    CHECK(k4p != 0 && k4p != k4 && k4p != k8 && k4p != k16);
    norms[17] = 1.0078125f;   // one norm weight another checkpoint has
    const uint64_t k8b = rd::drafter_key(d, mqb::speculation::dflash::DraftFormat::Int8, norms.data(), norms.size() * 4);
    mqb::speculation::dflash::DFlashDesc other = d;
    other.taps.back() = 60;
    const uint64_t kt = rd::drafter_key(other, mqb::speculation::dflash::DraftFormat::Int8, norms.data(), norms.size() * 4);
    CHECK(k8 != 0 && k16 != 0 && k8b != 0 && kt != 0);
    CHECK(k8 != k16 && k8 != k8b && k8b != kt);
    CHECK_EQ(k8, rd::drafter_key(d, mqb::speculation::dflash::DraftFormat::Int8, std::vector<float>(2 * 5120, 1.0f).data(),
                                 2 * 5120 * 4));
    std::printf("snapshot ring %zu B; the drafter's key moves with its format, a norm weight and a tap\n",
                rd::ring_snapshot_bytes(d, 16384));
  }
  std::printf("dflash_plan_test: PASS\n");
  return 0;
}
