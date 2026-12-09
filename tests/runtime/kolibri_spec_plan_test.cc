// Kolibri DSpark (host): the verify lists' and the drafter's place in Kolibri-1's plan - runtime/kolibri/kolibri_sizes.h's
// arithmetic on model::kolibri1(). No device.
//
//   1. The verify scratch at 8 rows: every term the decode scratch's x 8 but the attention parts (kol_attn.cl's 4 rows), the
//      second Control block.
//   2. The verify lists' launches: the flash decode list's at M <= 4, + 2 a layer at M 5..8 (the second attention half).
//   3. The drafter's prefill tail: the rows inside its 2048 window of the call's end, and with a block hook the last 2048
//      rows of a chunk ending at a mid-prompt block end.
//   4. The plan with --spec dflash on one 32 GiB card at the default and the largest context: the verify terms, the drafter
//      (bf16 weights + buffers + staging) and its 655,360,000 B replica; `--max-len auto` still fits the 30-layer prefix
//      (DERIVED, printed), never above the plain plan's; the whole model fits no card either way.
#include <cstdio>

#include "check.h"
#include "model/kolibri1.h"
#include "runtime/control.h"
#include "runtime/kolibri/kolibri_sizes.h"
#include "runtime/memory_plan.h"

int main() {
  namespace rk = runtime::kolibri;
  const model::Kolibri1Desc& d = model::kolibri1();

  // --- 1. the verify scratch --------------------------------------------------------------------------------------------
  {
    const rk::ScratchSizes one = rk::scratch_sizes(d), v = rk::verify_sizes(d);
    CHECK_EQ(v.resid, one.resid * 8);
    CHECK_EQ(v.partials, one.partials * 8);
    CHECK_EQ(v.sumsq_r, one.sumsq_r * 8);
    CHECK_EQ(v.logits, one.logits * 8);
    CHECK_EQ(v.routes, one.routes * 8);
    CHECK_EQ(v.moe_h, one.moe_h * 8);
    CHECK_EQ(v.attn_part, one.attn_part * 4);
    CHECK_EQ(rk::verify_sizes(d).control_hi, sizeof(runtime::Control));
    CHECK_EQ(rk::route_at_rows(3, 8), size_t(3) * 8 * 32 * 4);
    CHECK_EQ(rk::route_at_rows(3, 1), rk::route_at(3));
    std::printf("1. the verify scratch %zu B (the decode scratch's %zu B)\n", rk::verify_sizes(d).total(), one.total());
  }

  // --- 2. launches --------------------------------------------------------------------------------------------------------
  {
    for (uint32_t M = 1; M <= 8; ++M)
      CHECK_EQ(rk::verify_list_launches(d, M), rk::decode_launches(d) + (M > 4 ? size_t(50) * 2 : 0));
    std::printf("2. verify launches: %zu (M <= 4), %zu (M 5..8)\n", rk::verify_list_launches(d, 4),
                rk::verify_list_launches(d, 8));
  }

  // --- 3. the prefill tail ------------------------------------------------------------------------------------------------
  {
    const uint32_t W = 2048, B = 2048;
    CHECK_EQ(rk::drafter_prefill_r0(0, 1000, 1000, W, false, B), 0u);          // the whole short prompt
    CHECK_EQ(rk::drafter_prefill_r0(0, 2048, 5000, W, false, B), 2048u);       // the first chunk: outside the window
    CHECK_EQ(rk::drafter_prefill_r0(2048, 2048, 5000, W, false, B), 2952u - 2048u);
    CHECK_EQ(rk::drafter_prefill_r0(4096, 904, 5000, W, false, B), 0u);
    CHECK_EQ(rk::drafter_prefill_r0(0, 2048, 5000, W, true, B), 0u);           // a block end: its window, for the snapshot
    CHECK_EQ(rk::prefill_taps_bytes(W, 5, 2560), size_t(52428800));
    std::printf("3. the prefill tail rule (window 2048, block 2048)\n");
  }

  // --- 4. the plan --------------------------------------------------------------------------------------------------------
  {
    const size_t card = size_t(32) << 30, reserve = size_t(1) << 30;
    rk::SpecReserve s;
    s.verify = true;
    s.drafter = 826'000'000 + 160'000'000 + rk::prefill_taps_bytes(2048, 5, 2560);   // DERIVED: bf16 weights + buffers
    s.replica = size_t(d.vocab) * d.hidden * 2;
    for (const uint32_t len : {runtime::kMinAutoMaxLen, d.trained_max_len}) {
      const rk::DevicePlan plain = rk::plan(d, len, true, false, true), spec = rk::plan(d, len, true, false, true, s);
      CHECK_EQ(spec.drafter, s.drafter + s.replica);
      CHECK_EQ(spec.decode_state, plain.decode_state + rk::verify_sizes(d).total());
      CHECK_EQ(spec.total(), plain.total() + rk::spec_bytes(d, s));
    }
    CHECK(!rk::fits_one_card(d, true, card, reserve, true, s));
    model::Kolibri1Desc l30 = d;
    l30.layers = 30;
    const uint32_t plain = rk::max_len_that_fits(l30, true, card, reserve, 0, true);
    const uint32_t spec = rk::max_len_that_fits(l30, true, card, reserve, 0, true, s);
    CHECK(spec >= runtime::kMinAutoMaxLen && spec <= plain);
    std::printf("4. one 32 GiB card, 30 layers, int8 head, prefill: plain max_len %u; with DSpark max_len %u (DERIVED)\n",
                plain, spec);
  }
  std::printf("kolibri_spec_plan_test: OK\n");
  return 0;
}
