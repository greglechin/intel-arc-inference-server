// The vision tower's VRAM in the planners of Qwen3.8-27B and Ornith 1.5 (runtime::Engine's models), host arithmetic
// only.
//
// The tower (weights + scratch at the default --vision-max-pixels, cli::VisionSide::planned_bytes) sits on card 0, the
// embedding's: one card, pp's first card, tp's card 0, replica's card 0 (card 1's requests take the features through
// host memory, so card 1 plans as before). Every combination the CLI can ask - --prefill-backend l0 / l0-int8 x
// --kv-cache bf16 / int8 x MTP / DFlash / no proposer x one card, --max-num-seqs 4, replica, pp, tp - is planned with
// the tower at --max-len auto (the trained 262144 as the cap) and at 32768, and:
//   1. the tower's bytes at out_hidden 5120 / 2048 (the planner's figure, whole);
//   2. every plan with the tower fits its card beside it (plan + reserve + tower <= card), and its context is at most
//      the plan without the tower - and the loss is less than the tower's bytes over a position's (what the cache
//      gives up);
//   3. replica's card 1 plans exactly as without images;
//   4. under pp the split moves layers to device 1 (or keeps it) and the described plan names the tower;
//   5. the context lost by each mode, printed.
#include <array>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

#include "check.h"
#include "common/json.h"
#include "model/dflash.h"
#include "model/model_desc.h"
#include "runtime/buffer_sizes.h"
#include "runtime/dflash/dflash_sizes.h"
#include "runtime/memory_plan.h"
#include "runtime/pipeline_plan.h"
#include "runtime/prefill_backend.h"
#include "runtime/tp_plan.h"
#include "runtime/vision/vision_tower.h"

namespace {
using model::WeightKind;
using runtime::KvCache;
using runtime::PrefillBackend;

constexpr size_t kDevice = 32530000000ull;   // one B70 as memory_line() prints it
constexpr size_t kReserve = size_t(runtime::kDefaultReserveGb * 1e9);
constexpr uint32_t kTrained = 262144;
constexpr uint32_t kMaxPixels = 4194304, kPatch = 16;   // --vision-max-pixels' default, the tower's patch edge
constexpr std::array<size_t, 2> kTwo{kDevice, kDevice};

// cli::VisionSide::planned_bytes at a model's text hidden size (the merger's width)
size_t tower_bytes(uint32_t out_hidden) {
  runtime::vision::VisionDesc d;
  d.out_hidden = out_hidden;
  return runtime::vision::weight_bytes(d) + runtime::vision::scratch_bytes(d, kMaxPixels / (kPatch * kPatch));
}

const char* proposer_name(int p) { return p == 0 ? "-" : p == 1 ? "MTP" : "drafter"; }

runtime::PrefillPath path_of(const model::ModelDesc& d, PrefillBackend backend, bool auto_len) {
  runtime::PrefillPath path;
  path.backend = backend;
  path.chunk_cap =
      auto_len && !d.is_moe() ? runtime::PrefillScratchDims::kCMax : runtime::PrefillScratchDims::kCDefault;
  return path;
}

struct Loss {
  uint32_t before = 0, after = 0;
};
// the one-card, pp and tp rows print the same columns; `bound`: a position's bytes (the cache and what grows with it)
// the loss cannot exceed beyond the plan's own slack: one quantum a byte-count step plus the tower over the cache a
// position takes
void check_loss(const Loss& l, size_t tower, size_t position_bytes) {
  CHECK(l.after <= l.before);
  CHECK(size_t(l.before - l.after) * position_bytes <= tower + size_t(2) * runtime::kMaxLenQuantum * position_bytes);
}

// the cache's bytes a position takes on the planned stage(s): the plan at two lengths, differenced
size_t one_card_position_bytes(const model::ModelDesc& d, KvCache kv) {
  const runtime::MemoryPlan a = runtime::plan(d, 32768, false, 0, runtime::PrefillPath{false}, kv),
                            b = runtime::plan(d, 65536, false, 0, runtime::PrefillPath{false}, kv);
  return (b.total() - a.total()) / 32768;
}

void check_one_card(const model::ModelDesc& d, size_t tower, const runtime::DrafterPlan& dflash) {
  for (const PrefillBackend backend : {PrefillBackend::L0, PrefillBackend::L0Int8})
    for (const KvCache kv : {KvCache::Bf16, KvCache::Int8})
      for (const int proposer : {0, 1, 2}) {
        if (proposer == 2 && !dflash.on()) continue;
        const bool mtp = proposer == 1;
        const runtime::DrafterPlan drafter = proposer == 2 ? dflash : runtime::DrafterPlan{};
        const size_t weights = runtime::pp_weights(d, WeightKind::Int8).total() + (mtp ? d.mtp_checkpoint_bytes() : 0);
        const size_t pos_bytes = one_card_position_bytes(d, kv);
        const runtime::PrefillPath path = path_of(d, backend, true);
        // --max-len auto: the cap is the trained context
        Loss l;
        l.before = runtime::max_len_that_fits(d, mtp, weights, kDevice, kReserve, kTrained, path, kv, drafter);
        l.after = runtime::max_len_that_fits(d, mtp, weights, kDevice, kReserve + tower, kTrained, path, kv, drafter);
        CHECK(l.after >= runtime::kMinAutoMaxLen);
        check_loss(l, tower, pos_bytes);
        CHECK(runtime::plan(d, l.after, mtp, weights, path, kv, drafter).total() + kReserve + tower <= kDevice);
        // an explicit 32768 plans with the tower beside it
        const runtime::PrefillPath short_path = path_of(d, backend, false);
        CHECK(runtime::plan(d, 32768, mtp, weights, short_path, kv, drafter).total() + kReserve + tower <= kDevice);
        // --max-num-seqs 4: the pool
        // several requests keep 2048-row chunks
        const runtime::PoolShape before =
            runtime::pool_that_fits(d, 4, mtp, weights, kDevice, kReserve, kTrained, short_path, kv, drafter);
        const runtime::PoolShape after =
            runtime::pool_that_fits(d, 4, mtp, weights, kDevice, kReserve + tower, kTrained, short_path, kv, drafter);
        CHECK(after.pages != 0 && after.pages <= before.pages);
        CHECK(runtime::plan_pool(d, after, mtp, weights, short_path, kv, drafter).total() + kReserve + tower <=
              kDevice);
        CHECK(size_t(before.pages - after.pages) * runtime::kKvPage * pos_bytes <=
              tower + size_t(2) * runtime::kKvPage * pos_bytes);
        // replica: card 0 plans as one card with the tower, card 1 as without it: its own plan
        const uint32_t card1 =
            runtime::max_len_that_fits(d, mtp, weights, kDevice, kReserve, kTrained, path, kv, drafter);
        CHECK_EQ(card1, l.before);
        std::printf("%-8s one card %-7s %-4s %-7s auto %6u -> %6u (-%5u)  4 requests %6llu -> %6llu positions\n",
                    d.name.c_str(), runtime::prefill_backend_name(backend), runtime::kv_cache_name(kv),
                    proposer_name(proposer), l.before, l.after, l.before - l.after,
                    (unsigned long long)before.positions(), (unsigned long long)after.positions());
      }
}

void check_pp(const model::ModelDesc& d, size_t tower, const runtime::DrafterPlan& dflash) {
  for (const PrefillBackend backend : {PrefillBackend::L0, PrefillBackend::L0Int8})
    for (const KvCache kv : {KvCache::Bf16, KvCache::Int8}) {
      if (d.is_moe() && kv == KvCache::Int8) continue;   // a MoE model's int8 KV cache is built for one card
      for (const int proposer : {0, 1, 2}) {
        if (proposer == 2 && !dflash.on()) continue;
        runtime::PpWeights w = runtime::pp_weights(d, WeightKind::Int8);
        w.mtp = d.mtp_checkpoint_bytes();
        runtime::PpExtras x;
        x.mtp = proposer == 1;
        x.hook = true;   // the prefix cache's block shadows
        if (proposer == 2) x.drafter = dflash;
        runtime::PpExtras xv = x;
        xv.vision = tower;
        const runtime::PrefillPath path = path_of(d, backend, true);
        const runtime::PpChoice before = runtime::pp_auto_split_and_len(d, w, kTwo, kReserve, kTrained, kv, path, x),
                                after = runtime::pp_auto_split_and_len(d, w, kTwo, kReserve, kTrained, kv, path, xv);
        CHECK(before.max_len != 0 && after.max_len != 0);
        CHECK(after.max_len <= before.max_len);
        // the tower moves layers to device 1 (or leaves the split)
        CHECK(after.split <= before.split);
        const runtime::PpPlan p = runtime::pp_plan(d, after.split, after.max_len, w, kv, path, xv);
        for (uint32_t i = 0; i < runtime::kPpDevices; ++i)
          CHECK(p.dev[i].total() + runtime::pp_reserve(kReserve, xv, i) <= kTwo[i]);
        const std::string line = runtime::pp_describe(p, kTwo, kReserve);
        CHECK(line.find("vision tower") != std::string::npos);
        CHECK(runtime::pp_describe(runtime::pp_plan(d, before.split, before.max_len, w, kv, path, x), kTwo, kReserve)
                  .find("vision tower") == std::string::npos);
        // an explicit 32768: the auto split at it plans with the tower and fits both devices
        const runtime::PrefillPath explicit_path = path_of(d, backend, false);
        const uint32_t s = runtime::pp_auto_split(d, w, 32768, kv, explicit_path, xv);
        const runtime::PpPlan q = runtime::pp_plan(d, s, 32768, w, kv, explicit_path, xv);
        for (uint32_t i = 0; i < runtime::kPpDevices; ++i)
          CHECK(q.dev[i].total() + runtime::pp_reserve(kReserve, xv, i) <= kTwo[i]);
        // the chunk cap: whatever it gives still fits with the tower
        const uint32_t cap = runtime::pp_chunk_cap_that_fits(d, s, 32768, w, kTwo, kReserve, kv, explicit_path, xv);
        runtime::PrefillPath at = explicit_path;
        at.chunk_cap = cap;
        const runtime::PpPlan r = runtime::pp_plan(d, s, 32768, w, kv, at, xv);
        for (uint32_t i = 0; i < runtime::kPpDevices; ++i)
          CHECK(r.dev[i].total() + runtime::pp_reserve(kReserve, xv, i) <= kTwo[i]);
        std::printf("%-8s pp       %-7s %-4s %-7s auto %6u -> %6u (-%5u), split %u -> %u\n", d.name.c_str(),
                    runtime::prefill_backend_name(backend), runtime::kv_cache_name(kv), proposer_name(proposer),
                    before.max_len, after.max_len, before.max_len - after.max_len, before.split, after.split);
      }
    }
}

void check_tp(const model::ModelDesc& d, size_t tower, const runtime::DrafterPlan& dflash) {
  const model::TpCrossing c = model::TpCrossing::Folded;
  const model::ModelDesc& card = model::tp_card_desc(d, c);
  const std::array<size_t, 2> weights{size_t(10.56e9), size_t(10.56e9)};
  const std::array<size_t, 2> dev = runtime::less_vision(kTwo, tower);
  for (const PrefillBackend backend : {PrefillBackend::L0, PrefillBackend::L0Int8})
    for (const KvCache kv : {KvCache::Bf16, KvCache::Int8})
      for (const int proposer : {0, 1, 2}) {
        const bool mtp = proposer == 1;
        const runtime::DrafterPlan drafter = proposer == 2 ? dflash : runtime::DrafterPlan{};
        const runtime::PrefillPath path = path_of(d, backend, true);
        Loss l;
        l.before = runtime::tp_max_len_that_fits(card, c, weights, kTwo, kReserve, kTrained, kv, path, mtp, drafter);
        l.after = runtime::tp_max_len_that_fits(card, c, weights, dev, kReserve, kTrained, kv, path, mtp, drafter);
        CHECK(l.after >= runtime::kMinAutoMaxLen);
        const size_t pos_bytes = one_card_position_bytes(d, kv) / 2;   // half the kv heads on a card
        check_loss(l, tower, pos_bytes);
        for (uint32_t r = 0; r < 2; ++r)
          CHECK(runtime::tp_card_plan(card, c, l.after, weights[r], kv, path, mtp, drafter).total() + kReserve +
                    (r == 0 ? tower : 0) <=
                kTwo[r]);
        // --max-num-seqs 4 over both cards
        const uint32_t seqs = proposer == 2 ? runtime::SlotDims::kMaxTpDflashSeqs : 4;
        const runtime::PrefillPath short_path = path_of(d, backend, false);   // several requests keep 2048-row chunks
        const runtime::PoolShape before =
            runtime::tp_pool_that_fits(card, c, seqs, weights, kTwo, kReserve, kTrained, kv, short_path, mtp, drafter);
        const runtime::PoolShape after =
            runtime::tp_pool_that_fits(card, c, seqs, weights, dev, kReserve, kTrained, kv, short_path, mtp, drafter);
        CHECK(after.pages != 0 && after.pages <= before.pages);
        for (uint32_t r = 0; r < 2; ++r)
          CHECK(runtime::tp_plan_pool(card, c, after, weights[r], kv, short_path, mtp, drafter).total() + kReserve +
                    (r == 0 ? tower : 0) <=
                kTwo[r]);
        std::printf("%-8s tp       %-7s %-4s %-7s auto %6u -> %6u (-%5u)  %u requests %6llu -> %6llu positions\n",
                    d.name.c_str(), runtime::prefill_backend_name(backend), runtime::kv_cache_name(kv),
                    proposer_name(proposer), l.before, l.after, l.before - l.after, seqs,
                    (unsigned long long)before.positions(), (unsigned long long)after.positions());
      }
}
}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  const size_t t5120 = tower_bytes(5120), t2048 = tower_bytes(2048);
  std::printf("vision tower at %u pixels: Qwen3.8-27B (out_hidden 5120) %zu B = %.3f GB, Ornith 1.5 (2048) %zu B = "
              "%.3f GB\n", kMaxPixels, t5120, t5120 / 1e9, t2048, t2048 / 1e9);
  CHECK(t5120 > t2048);
  CHECK(t5120 - t2048 < 50000000);   // the merger's last linear alone differs

  // Qwen3.8's DFlash 2 drafter, as pp_serve_plan_test and tp_plan_test hold it
  runtime::DrafterPlan dflash;
  dflash.weights = 2053464064;
  dflash.fixed = 62000000;
  dflash.per_position = 512;
  dflash.n_taps = 5;
  model::DFlashDesc dd;
  {
    const std::string path = argc > 1 ? argv[1] : "tests/model/dflash/qwen38_dflash2_config.json";
    std::ifstream f(path);
    std::stringstream text;
    text << f.rdbuf();
    dd = model::dflash_tp_card_desc(model::dflash_desc_from_config(common::json::parse(text.str())));
  }
  const model::ModelDesc& tp_card = model::tp_card_desc(model::qwen38(), model::TpCrossing::Folded);
  const runtime::DrafterPlan tp_dflash = runtime::dflash::drafter_plan(dd, tp_card.hidden, tp_card.lm_int8.shape.N,
                                                                       loader::DraftFormat::Int8, true);

  check_one_card(model::qwen38(), t5120, dflash);
  check_one_card(model::ornith(), t2048, runtime::DrafterPlan{});
  check_pp(model::qwen38(), t5120, dflash);
  check_pp(model::ornith(), t2048, runtime::DrafterPlan{});
  check_tp(model::qwen38(), t5120, tp_dflash);
  std::printf("qwen_vision_plan_test OK\n");
  return 0;
}
