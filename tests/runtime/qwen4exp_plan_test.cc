// Qwen3.8-Flash-Next's memory plan as device-free arithmetic (runtime/qwen4exp/
// qwen4exp_sizes.h). Host only. Every number is DERIVED from the descriptor and the loader's formulas
// (loader/qwen4exp_layout.h); the test asserts the formulas and prints the values:
//
//   1. the persistent sizes: KV + indexer keys a position, the GDN state of 36 layers, a 262144-position plan,
//      the PLE state on the PLE layer's device only, empty groups one line;
//   2. layers_that_fit at 32768 / 131072 with the int8 head, one and two 32.53 GB cards
//      and a 1.5 GB reserve: N fits and N + 1 does not (under any split on two cards);
//   3. require_fits: the full model refused on two cards naming the tier plan, --layers 38 refused on
//      one card naming its bytes, the synthetic's N = 4 planned on one card;
//   4. pp_split is runtime::pp_balance over pp_layer_bytes (the pipeline-parallel rule, no second one);
//   5. max_len_that_fits, describe's text, the host PLE table's bytes;
//   6. The decode list's launch counts (791 at 48 layers on one card, two cards, the
//      injected run, the synthetic's 75), the decode scratch at 262144 (the score row is the term that scales),
//      the plan with the scratch at --layers 18 (one card) and 38 (two) at 32768, the full model refused;
//   7. The routed-expert budget (expert_budget) - for the published 48 layers, one and two 32.53 GB
//      cards, the 1.5 GB reserve, the int8 head, max_len 4096 / 32768 / 131072 / 262144,
//      with and without the MTP head and the prefill scratch: non_routed + the device's routed blocks == plan()'s
//      total byte for byte, cache = capacity - reserve - non_routed (0 below), f = min(1, sum(cache) / routed_total).
//      Every case prints `budget-json {...}`; `--budget-json FILE` also writes them to FILE, one a line (the
//      projection's input, tools/oracle/offload_curve.py project).
//   8. The tensor-parallel form (q4_tp_card, tp_plan, tp_expert_budget) - each card's layer bytes
//      the one-card layer's with every split part halved (the hyper-connections, router, indexer, small blocks and PLE
//      whole), a token's reads a card (D, R) against the derivation (2.53 / 0.627 GB), and for both replication forms
//      (the MTP head on both cards; the head on card 1 - the embedding in host RAM either way) at the bench's and
//      the server's configurations: each card's plan, cache, resident count a layer and f, the pinned total.
//   9. The 4096-row prefill scratch's cost (pf_chunk_choice) - one card, pp, tp at the default settings.
//   10. The DFlash drafter's rows under --spec dflash - one card and pp: the plan carries
//       the drafter's weights and buffers (not the MTP head's) and the 8-row lists' verify rows, the total is the sum
//       of the parts it lists, and the
//       expert budget's cache on the drafter's card drops by them (f and the experts that fit before / after).
//   11. Startup's planning at every prompt-pass scratch: tp and pp, --prefill-backend l0 and l0-int8 crossed with
//       --kv-cache bf16 and int8, max_len 65536 / 98304 / 131072, plain and with the MTP head - b70-decode / b70-serve's
//       chunk choice (tp: tp_chunk_choice, the 8192-row budget up to 98304 when host memory holds its tier, else
//       the 4096-row one; pp: pf_chunk_choice at 4096) and the plan and budget at the rows it picks, pp's lent bytes
//       growing with each walk width,
//       and at every wide scratch a --prefill-chunk can ask for; none may throw.
//   12. The read ahead: one card, pp and tp, both passes and KV forms, 65536 and 131072, the MTP head or the DFlash
//       drafter - its two buffers hold each device's misses a layer under the tier at the rows startup picks, and the
//       plan with that tier fits.
//   13. The prompt pass's widths a shape set is built at: no chunk wider than the widest whose binaries exist.
//   14. Several requests on the KV page pool (--max-num-seqs 2..4): the pool's pages and bytes on each device (every
//       request's K / V, scales and keys at the cap, the table), a request's own state, the plan's kv the pool's plus
//       each request's tails; paged_kv_runs over a scattered table (every piece inside one page, the host order and
//       bytes kv_runs'); and every mode the requests run in - one card (the arithmetic only: Flash-Next never fits
//       one), pp and tp - crossed with l0 / l0-int8, kv bf16 / int8, the MTP head or the DFlash drafter, at 2 and 4
//       requests, at 65536 and the longest --max-len auto keeps an expert cache on every card at: the plan with the
//       tier fits, none refuses to start; with the drafter its term is one request's plus a session a further request
//       and the row tables (dflash_seqs_bytes, on the drafter's card; under tp on card 0, beside its layers).
//   15. A model without a PLE layer (q4d's widths): every pass and mode, 1 and 4 requests, no PLE bytes.
//   16. Qwen4-35B-A3B from its config (q4m's widths): one card, pp and tp x l0 / l0-int8 x kv bf16 / int8 x 1, 2, 4 and (two cards) 8
//       requests with the MTP head, at 65536 and the longest auto keeps an expert cache at (up to the trained 1M): the
//       plan builds, the pool holds a request's KV at the cap, and with the tier it fits; with its DFlash 2 drafter the
//       same, and with several requests on one card and pp the shared 16 rows' stage (Qwen4ExpEngine::build_rows), on
//       tp the row cards (Qwen4ExpTpEngine::build_rows).
//   17. The vision tower's bytes on device 0 under Qwen4-35B-A3B's plan.
//   18. The same for Flash-Next (out_hidden 2560): one card (--layers auto), pp and tp x l0 / l0-int8 x kv bf16 /
//       int8 x the MTP head or the DFlash drafter x 1, 2 and 4 requests (pp, tp) at 65536 and the longest context that
//       keeps every card an expert cache: the tower's bytes come off device 0, every plan builds and fits what is
//       left, the tier sized without the tower would not fit; the experts moved to the host tier, the projected
//       decode and the context lost are printed per mode.
//   19. B70_QSA_BF16=1 (the bf16 indexer, Qwen4-35B-A3B on one card): a key block 256 B, the plan and a prefix
//       snapshot exactly the keys' bytes larger (printed at 262144), every pass, KV form, 1 / 2 / 4 requests, the
//       MTP head or the DFlash drafter, and the vision tower on or off at 65536 and the longest auto plan and fit; pp,
//       tp and Flash-Next refused.
//   20. bf16 dense projections and shared expert (a GPTQ export that quantises only the routed experts, Qwen4-35B-A3B
//       on one card): the weights' extra bytes exactly, every one-card l0 bf16-KV combination with the DFlash drafter
//       or none and the vision tower off and on plans and fits; the other modes refused; the live configuration's
//       resident bound and its plan at 262144 printed.
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <format>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "cli/pipeline_args.h"
#include "common/json.h"
#include "kernels/qwen4exp_kernels.h"
#include "loader/dflash_layout.h"
#include "loader/qwen4exp_layout.h"
#include "model/dflash.h"
#include "model/qwen4exp.h"
#include "runtime/control.h"
#include "runtime/dflash/dflash_sizes.h"
#include "runtime/qwen4exp/qwen4exp_sizes.h"
#include "runtime/vision/vision_tower.h"

namespace {

namespace rq = runtime::qwen4exp;
using model::Q4Placement;
using model::Qwen4ExpDesc;

constexpr size_t kCard = 32530000000ull;   // memory_line()'s device total
constexpr size_t kReserve = 1500000000ull;  // runtime::kDefaultReserveGb

template <class F>
void throws_naming(const std::string& what, F fn) {
  bool ok = false;
  try {
    fn();
  } catch (const std::exception& e) {
    ok = std::string(e.what()).find(what) != std::string::npos;
    if (!ok) std::fprintf(stderr, "threw, but without '%s': %s\n", what.c_str(), e.what());
  }
  if (!ok) std::fprintf(stderr, "expected a refusal naming '%s'\n", what.c_str());
  CHECK(ok);
}

// Flash-Next's DFlash 2 drafter (its config.json's shape), held to model::check_flash_next_dflash.
model::DFlashDesc flash_next_drafter(const Qwen4ExpDesc& d) {
  model::DFlashDesc dd;
  dd.version = 2;
  dd.layers = 5;
  dd.hidden = d.hidden;
  dd.q_heads = 32;
  dd.kv_heads = 8;
  dd.head_dim = 128;
  dd.inter = 7680;
  dd.vocab = d.vocab;
  dd.block = 8;
  dd.mask_id = 248077;
  dd.num_target_layers = d.layers;
  dd.taps = {5, 15, 25, 35, 45};
  dd.window.assign(5, 2048);
  dd.causal.assign(5, false);
  dd.conv_group = 16;
  dd.conv_taps = 2;
  dd.sel_rank = 256;
  dd.sel_top_k = 16;
  dd.eps = 1e-6f;
  dd.theta = 1e4;
  model::check_flash_next_dflash(dd);
  return dd;
}

// The Kv group's bytes of a sizes struct (gpu_state's grouping, as the plan adds them).
template <class S>
size_t gs_kv(const S& s) {
  return runtime::gpu_state::bytes(s, runtime::gpu_state::Group::Kv);
}

// Whether N layers fit `devices` cards under ANY placement (the brute force layers_that_fit must agree with).
bool any_fit(const Qwen4ExpDesc& d, uint32_t n, uint32_t devices, uint32_t max_len, bool mtp) {
  const Qwen4ExpDesc t = rq::truncated(d, n);
  const std::array<size_t, runtime::kPpDevices> caps = {kCard, kCard};
  if (devices == 1) return rq::fits(rq::plan(t, Q4Placement::one(t), max_len, true, mtp), caps, kReserve);
  for (uint32_t s = 1; s < n; ++s)
    if (rq::fits(rq::plan(t, Q4Placement::two(t, s), max_len, true, mtp), caps, kReserve)) return true;
  return false;
}

}  // namespace

int main(int argc, char** argv) {
  const char* budget_path = nullptr;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--budget-json") == 0 && i + 1 < argc) {
      budget_path = argv[++i];
    } else {
      std::fprintf(stderr, "usage: qwen4exp_plan_test [--budget-json FILE]\n");
      return 2;
    }
  }
  const Qwen4ExpDesc& ours = model::qwen4exp();
  const std::array<size_t, runtime::kPpDevices> caps = {kCard, kCard};

  // --- 1. the persistent sizes ---------------------------------------------------------------------------
  CHECK_EQ(rq::kv_bytes_per_pos(ours), size_t(12) * (2 * 512 * 2 + (128 / 2 + 8) / 4));
  CHECK_EQ(rq::kv_bytes_per_pos(ours), size_t(24792));
  CHECK_EQ(rq::gdn_state_bytes_per_layer(ours), size_t(48) * 128 * 128 * 4);
  CHECK_EQ(rq::conv_ring_bytes_per_layer(ours), size_t(32) * 10240 * 2);   // 32 deep
  CHECK_EQ(rq::ple_state_bytes(ours), size_t(64) + size_t(16) * 10240 * 2);   // the 16-slot id and conv rings
  {
    const uint32_t L = 262144;
    const rq::PersistentSizes ps = rq::persistent_sizes(ours, Q4Placement::one(ours), 0, L);
    CHECK_EQ(ps.gdn_state, size_t(36) * rq::gdn_state_bytes_per_layer(ours));   // 113.2 MB
    CHECK_EQ(ps.kv, size_t(12) * L * 2048);
    CHECK_EQ(ps.idx_keys, size_t(12) * (L / 4) * 72);
    CHECK_EQ(ps.kv + ps.idx_keys, rq::kv_bytes_per_pos(ours) * L);           // ~6.6 GB
    CHECK_EQ(ps.ple, rq::ple_state_bytes(ours));
    CHECK_EQ(ps.control, sizeof(runtime::Control));
    // two cards split at 2: device 0 holds layers 0, 1 (the PLE layer, no QSA), device 1 the rest
    const Q4Placement two = Q4Placement::two(ours, 2);
    const rq::PersistentSizes p0 = rq::persistent_sizes(ours, two, 0, L), p1 = rq::persistent_sizes(ours, two, 1, L);
    CHECK(p0.kv == 64 && p0.idx_keys == 64 && p0.ple == rq::ple_state_bytes(ours) && p1.ple == 64);
    CHECK_EQ(p0.gdn_state + p1.gdn_state, ps.gdn_state);
    CHECK_EQ(p1.kv, ps.kv);
    std::printf("persistent at 262144 (one card): KV + indexer keys %zu B (%.3f GB), GDN state %zu B (%.1f MB), "
                "conv rings %zu B, PLE state %zu B\n", ps.kv_total(), ps.kv_total() / 1e9, ps.gdn_state,
                ps.gdn_state / 1e6, ps.conv_ring, ps.ple);
  }

  // --- 2. N per card ---------------------------------------------------------------------------------------
  uint32_t n_ours_1 = 0, n_ours_2 = 0;
  for (const Qwen4ExpDesc* d : {&ours})
    for (uint32_t L : {32768u, 131072u})
      for (uint32_t dev : {1u, 2u}) {
        const uint32_t n = rq::layers_that_fit(*d, dev, L, true, false, kCard, kReserve);
        CHECK(n >= 4 && n < 48);
        CHECK(any_fit(*d, n, dev, L, false));
        CHECK(!any_fit(*d, n + 1, dev, L, false));
        const Qwen4ExpDesc t = rq::truncated(*d, n);
        const Q4Placement pl = rq::placement_for(t, dev, L, true, false, kCard, kReserve);
        const std::vector<rq::DevicePlan> p = rq::plan(t, pl, L, true, false);
        CHECK(rq::fits(p, caps, kReserve));
        rq::require_fits(p, caps, kReserve);
        const uint32_t n_mtp = rq::layers_that_fit(*d, dev, L, true, true, kCard, kReserve);
        CHECK(n_mtp <= n && any_fit(*d, n_mtp, dev, L, true) && !any_fit(*d, n_mtp + 1, dev, L, true));
        std::printf("layers_that_fit (int8 head, max_len %u, %u card(s) of %.2f GB, reserve %.1f GB): N = %u "
                    "(%u with the MTP head)\n  %s\n",
                    L, dev, kCard / 1e9, kReserve / 1e9, n, n_mtp, rq::describe(p, pl, L, caps, kReserve).c_str());
        if (L == 32768) (dev == 1 ? n_ours_1 : n_ours_2) = n;
      }

  // --- 3. the refusals --------------------------------------------------------------------------------------
  for (const Qwen4ExpDesc* d : {&ours}) {
    const std::vector<rq::DevicePlan> full = rq::plan(*d, Q4Placement::two(*d, rq::pp_split(*d, 32768, true, false).split),
                                                      32768, true, false);
    CHECK(full[0].whole && !rq::fits(full, caps, kReserve));
    throws_naming("its routed experts partly in host memory", [&] { rq::require_fits(full, caps, kReserve); });
    throws_naming(std::to_string(kCard) + " B", [&] { rq::require_fits(full, caps, kReserve); });
  }
  // the expert tier - the whole model on two cards with the budget's fill fits (each device's
  // arenas within its cache: the same count a layer), the planned weights less the host experts; the fill takes the
  // top n by the profile (ties to the lower id) or by id; the forced placements; a model that does not fit even with
  // every expert on host is refused naming the host bytes.
  {
    const size_t eb = loader::q4_gate_up_block_bytes(ours) + loader::q4_down_block_bytes(ours);
    const Q4Placement p2 = Q4Placement::two(ours, rq::pp_split(ours, 32768, true, true, true).split);
    const rq::ExpertBudget b = rq::expert_budget(ours, p2, 32768, true, true, true, caps, kReserve);
    std::vector<uint32_t> prof(size_t(ours.layers) * ours.experts, 7);
    for (uint32_t l = 0; l < ours.layers; ++l) prof[size_t(l) * ours.experts + 500] = 9;   // expert 500 the most routed
    const rq::ExpertTier t = rq::fill_tier(ours, b, &prof);
    std::vector<rq::DevicePlan> pl = rq::plan(ours, p2, 32768, true, true, false, true);
    const size_t w0 = pl[0].weights;
    rq::apply_tier(pl, ours, t);
    CHECK(rq::fits(pl, caps, kReserve) && !t.all());
    for (uint32_t dev = 0; dev < 2; ++dev) {
      const uint32_t n = t.n_vram(b.first[dev]);
      CHECK_EQ(size_t(n), b.cache[dev] / (size_t(b.end[dev] - b.first[dev]) * eb));
      for (uint32_t l = b.first[dev]; l < b.end[dev]; ++l) {
        CHECK_EQ(t.n_vram(l), n);
        CHECK(t.resident(l, 500) && t.resident(l, 0) && t.resident(l, n - 2) && !t.resident(l, n - 1));
      }
      CHECK_EQ(pl[dev].host_experts, size_t(pl[dev].routed_experts - pl[dev].vram_experts) * eb);
    }
    CHECK_EQ(w0 - pl[0].weights, pl[0].host_experts);
    CHECK_EQ(pl[0].host_experts + pl[1].host_experts, t.host_bytes(ours));
    const rq::ExpertTier byid = rq::fill_tier(ours, b, nullptr);
    CHECK(byid.resident(3, 0) && !byid.resident(3, ours.experts - 1) && byid.n_vram(3) == t.n_vram(3));
    CHECK(rq::fill_tier(ours, b, nullptr, "all").all() && rq::fill_tier(ours, b, nullptr, "none").host_bytes(ours) ==
                                                          size_t(ours.layers) * ours.experts * eb);
    const rq::ExpertTier r1 = rq::fill_tier(ours, b, nullptr, "random:0.5:7"), r2 = rq::fill_tier(ours, b, nullptr, "random:0.5:7");
    CHECK(r1.vram == r2.vram && r1.n_vram(0) == ours.experts / 2 && r1.vram != rq::fill_tier(ours, b, nullptr, "random:0.5:8").vram);
    const rq::ExpertTier adv = rq::fill_tier(ours, b, &prof, "adversarial");
    CHECK(!adv.resident(0, 500) && adv.n_vram(0) == t.n_vram(0));
    throws_naming("all, none, random", [&] { rq::fill_tier(ours, b, nullptr, "half"); });
    std::vector<rq::DevicePlan> tiny = rq::plan(ours, p2, 32768, true, true, false, true);
    rq::apply_tier(tiny, ours, rq::fill_tier(ours, b, nullptr, "none"));
    const std::array<size_t, runtime::kPpDevices> small = {size_t(4e9), size_t(4e9)};
    throws_naming("routed experts in pinned host memory", [&] { rq::require_fits(tiny, small, kReserve); });
    std::printf("the whole model with the tier at 32768 on two cards: %u / %u experts a layer resident (f %.3f), "
                "%.2f GB pinned\n", t.n_vram(0), t.n_vram(47), 1.0 - double(t.host_bytes(ours)) / (48.0 * 512 * eb),
                t.host_bytes(ours) / 1e9);
  }
  {
    const Qwen4ExpDesc t38 = rq::truncated(ours, 38);
    const std::vector<rq::DevicePlan> p = rq::plan(t38, Q4Placement::one(t38), 32768, true, false);
    CHECK(!p[0].whole);
    throws_naming("layers [0, 38)", [&] { rq::require_fits(p, caps, kReserve); });
    throws_naming(std::to_string(p[0].total()) + " B", [&] { rq::require_fits(p, caps, kReserve); });
    const Qwen4ExpDesc t4 = rq::truncated(ours, 4);   // the synthetic checkpoints
    for (const Qwen4ExpDesc* d : {&t4}) {
      const std::vector<rq::DevicePlan> p4 = rq::plan(*d, Q4Placement::one(*d), 32768, true, true);
      rq::require_fits(p4, caps, kReserve);
      CHECK_EQ(rq::max_len_that_fits(*d, Q4Placement::one(*d), true, true, caps, kReserve), 262144u);
      std::printf("the synthetic (4 layers, ours, MTP): %s\n", rq::describe(p4, Q4Placement::one(*d), 32768, caps, kReserve).c_str());
    }
    throws_naming("--layers 1", [&] { rq::truncated(ours, 1); });
    throws_naming("--layers 49", [&] { rq::truncated(ours, 49); });
  }

  // --- 4. the split by bytes is the pipeline-parallel ---------------------------------------------------------------------------
  {
    const uint32_t L = 32768;
    const Qwen4ExpDesc t = rq::truncated(ours, n_ours_2);
    const runtime::PpBalance b = rq::pp_split(t, L, true, false);
    const std::vector<size_t> lb = rq::pp_layer_bytes(t, L);
    CHECK_EQ(lb.size(), size_t(t.layers));
    CHECK_EQ(lb[0], loader::q4_layer_bytes(t, 0).total() + rq::gdn_state_bytes_per_layer(t) + rq::conv_ring_bytes_per_layer(t));
    CHECK_EQ(lb[1], loader::q4_layer_bytes(t, 1).total() + rq::gdn_state_bytes_per_layer(t) + rq::conv_ring_bytes_per_layer(t) +
                        rq::ple_state_bytes(t));
    CHECK_EQ(lb[3], loader::q4_layer_bytes(t, 3).total() + size_t(L) * 2048 + size_t(L / 4) * 72 + 8 * 256);   // 8 tail slots
    const size_t ctl = sizeof(runtime::Control), rope = t.rope_table_bytes(L);
    const runtime::PpBalance direct = runtime::pp_balance(
        lb, rope + ctl, loader::q4_final_mixer_bytes(t) + loader::q4_lm_head_bytes(t, true) + rope + ctl);
    CHECK(direct.split == b.split && direct.dev0 == b.dev0 && direct.dev1 == b.dev1);
    // the plan's totals add up the same terms
    const std::vector<rq::DevicePlan> p = rq::plan(t, Q4Placement::two(t, b.split), L, true, false);
    CHECK_EQ(p[0].weights + p[1].weights, loader::q4_device_weight_bytes(t, Q4Placement::one(t), 0, true, false));
    std::printf("pp_split (%u layers, max_len %u): split %u, device 0 %zu B, device 1 %zu B (16b's "
                "pp_balance)\n", t.layers, L, b.split, b.dev0, b.dev1);
  }

  // --- 5. max_len_that_fits, describe, the host table --------------------------------------------------------
  {
    const Qwen4ExpDesc t = rq::truncated(ours, n_ours_1);
    const uint32_t len = rq::max_len_that_fits(t, Q4Placement::one(t), true, false, caps, kReserve);
    CHECK(len >= 32768 && len % runtime::kMaxLenQuantum == 0);
    CHECK(rq::fits(rq::plan(t, Q4Placement::one(t), len, true, false), caps, kReserve));
    if (len < 262144) CHECK(!rq::fits(rq::plan(t, Q4Placement::one(t), len + runtime::kMaxLenQuantum, true, false), caps, kReserve));
    const std::string s = rq::describe(rq::plan(t, Q4Placement::one(t), len, true, false), Q4Placement::one(t), len, caps, kReserve);
    CHECK(s.find("plan at max_len " + std::to_string(len) + " (one card, layers [0, " + std::to_string(n_ours_1) + "))") == 0);
    CHECK(s.find("device 0") != std::string::npos && s.find("weights") != std::string::npos);
    std::printf("max_len_that_fits (%u layers, one card): %u\n", n_ours_1, len);
  }
  const size_t b16 = rq::host_ple_bytes(ours, loader::Q4PleScale::Bf16), f32 = rq::host_ple_bytes(ours, loader::Q4PleScale::F32);
  CHECK_EQ(b16, size_t(320001446) * (160 + 2));
  CHECK_EQ(f32, size_t(320001446) * (160 + 4));
  // --- 6. The decode list --------------------------------------------------------------------------
  {
    const Q4Placement one = Q4Placement::one(ours);
    CHECK_EQ(rq::decode_launches(ours, one), size_t(1 + 36 * 15 + 12 * 20 + 4 + 6));
    CHECK_EQ(rq::decode_launches(ours, one), size_t(791));
    CHECK_EQ(rq::decode_launches(ours, one, true), size_t(791 - 36));   // injected: no score / cand / select
    const Qwen4ExpDesc t4 = rq::truncated(ours, 4);
    CHECK_EQ(rq::decode_launches(t4, Q4Placement::one(t4)), size_t(1 + 3 * 15 + 20 + 4 + 6));
    CHECK_EQ(rq::decode_launches(t4, Q4Placement::one(t4)), size_t(76));
    for (uint32_t s : {2u, 24u, 47u}) {   // two cards: +1 (the materialising _Y_NN)
      const Q4Placement two = Q4Placement::two(ours, s);
      CHECK_EQ(rq::decode_launches(ours, two), size_t(792));
      CHECK_EQ(rq::device_launches(ours, two, 0) + rq::device_launches(ours, two, 1),
               size_t(792));
    }
    // split at the PLE layer: device 1's PLE prologue folds nothing (the landed H is materialised) - +0
    CHECK_EQ(rq::decode_launches(ours, Q4Placement::two(ours, 1)), size_t(791));
    CHECK_EQ(rq::decode_launches(t4, Q4Placement::two(t4, 2)), size_t(77));
    // the scratch: the score row [M][max_len / 4] fp32 is the term that scales
    const rq::ScratchSizes s32 = rq::scratch_sizes(ours, 32768), s256 = rq::scratch_sizes(ours, 262144);
    CHECK_EQ(s256.scores, size_t(65536 + kernels::qwen4exp::kSelCandRow) * 4);
    CHECK_EQ(s256.total() - s32.total(), s256.scores - s32.scores);
    CHECK_EQ(s256.list, size_t(12) * rq::kListRow * 4);
    CHECK_EQ(s256.partials, size_t(2) * 13312 * 4);   // q||gate||k||v S2 is the widest
    CHECK_EQ(rq::landing_layout(ours).resid_bytes, size_t(20480));
    CHECK_EQ(rq::landing_layout(ours).sumsq_bytes, size_t(0));
    // the plan with the scratch: --layers 18 on one card and 38 on two at 32768 fit, 48 refused
    const Qwen4ExpDesc i18 = rq::truncated(ours, 18), i38 = rq::truncated(ours, 38);
    CHECK(rq::fits(rq::plan(i18, Q4Placement::one(i18), 32768, true, false), caps, kReserve));
    const Q4Placement p38 = rq::placement_for(i38, 2, 32768, true, false, kCard, kReserve);
    CHECK(rq::fits(rq::plan(i38, p38, 32768, true, false), caps, kReserve));
    const Q4Placement p48 = Q4Placement::two(ours, rq::pp_split(ours, 32768, true, false).split);
    throws_naming("its routed experts partly in host memory", [&] { rq::require_fits(rq::plan(ours, p48, 32768, true, false), caps, kReserve); });
    const std::vector<rq::DevicePlan> pd = rq::plan(i18, Q4Placement::one(i18), 32768, true, false, true);
    CHECK_EQ(pd[0].scratch, rq::scratch_sizes(i18, 32768).total() + rq::tap_bytes(i18));
    std::printf("decode: %zu launches a token at 48 layers on one card, %zu injected, 75 at --layers 4, "
                "+1 on two cards; decode scratch %zu B at 32768, %zu B at 262144; --layers 18 / 38 at 32768 "
                "fit one / two cards (split %u)\n", rq::decode_launches(ours, one),
                rq::decode_launches(ours, one, true),
                s32.total(), s256.total(), p38.split);
  }
  // --- 7. The prefill chunk --------------------------------------------------------------------------
  {
    // the launches per chunk (the formula, asserted; printed): a gated residual 4, a GDN layer 84, a QSA layer 73 +
    // score / select (sparse rows) + flash (dense rows) + sparse (sparse rows), the PLE layer + 31, device 0 + 1
    // phase 2: gdn_chunk_q4_launches() is 9 (conv + l2norm in one launch): 6 (the intra-chunk stages in one
    // launch). The MoE block: 9 (router,
    // route, the sort's three launches, gather, one fused GEMM a projection, combine; our int4 shared expert);
    // the router and a||b are a slab re-lay + pf_gemm each - the MoE 10, a||b 2
    const size_t moe = 10;
    // a gated residual: combine, the down slab + pf_gemm, q4_hc_up_act, then past 1024 rows the up linear in one slab
    // + pf_gemm with the fin in its epilogue, at most 1024 rows (hc_short) its 10 slabs + pf_gemm and q4_hc_up_fin
    const size_t hc = 1 + 2 + 1 + 2, hc_short = 1 + 2 + 1 + 20 + 1;
    const size_t gdn = 2 * hc + 32 + 2 + rq::gdn_chunk_q4_launches() + 6 + moe,
                 qsa = 2 * hc + 26 + 2 + 3 + 1 + 6 + moe, ple = 1 + 1 + 26 + 3;
    const size_t gdn_short = gdn + 2 * (hc_short - hc), qsa_short = qsa + 2 * (hc_short - hc);
    CHECK_EQ(rq::gdn_chunk_q4_launches(), size_t(6));
    CHECK_EQ(gdn, size_t(62) + rq::gdn_chunk_q4_launches());
    CHECK_EQ(qsa, size_t(60));
    CHECK_EQ(rq::pf_batches_gu(ours), 7u);
    CHECK_EQ(rq::pf_batches_dn(ours), 4u);
    CHECK_EQ(rq::pf_batch_blocks_gu(ours), 81u);
    CHECK_EQ(rq::pf_batch_blocks_dn(ours), 163u);
    CHECK_EQ(rq::pf_tiles(ours, rq::kPfC), 1200u);
    CHECK_EQ(rq::pf_dense_rows(0, 2048), 2048u);
    CHECK_EQ(rq::pf_dense_rows(1000, 2048), 1051u);
    CHECK_EQ(rq::pf_dense_rows(2000, 2048), 51u);
    CHECK_EQ(rq::pf_dense_rows(2048, 2048), 3u);
    CHECK_EQ(rq::pf_dense_rows(4096, 2048), 0u);
    CHECK_EQ(rq::pf_dense_rows(2048, 2), 2u);
    const Qwen4ExpDesc t4 = rq::truncated(ours, 4);
    const Q4Placement one4 = Q4Placement::one(t4);
    struct Case { uint32_t pos, C; size_t want; const char* what; };
    for (const Case c : {Case{0, 2048, 1 + 3 * gdn + qsa + 1 + ple, "pos 0 (all dense)"},
                         Case{2048, 2048, 1 + 3 * gdn + qsa + 4 + ple, "pos 2048 (3 dense, 2045 sparse)"},
                         Case{4096, 2048, 1 + 3 * gdn + qsa + 3 + ple, "pos 4096 (all sparse)"},
                         Case{2000, 300, 1 + 3 * gdn_short + qsa_short + 4 + ple, "pos 2000 (51 dense of 300)"}}) {
      const size_t n = rq::prefill_chunk_launches(t4, one4, c.pos, c.C);
      CHECK_EQ(n, c.want);
      std::printf("prefill: --layers 4 chunk at %s: %zu launches\n", c.what, n);
    }
    CHECK_EQ(rq::prefill_chunk_launches(t4, one4, 4096, 2048, true), 1 + 3 * gdn + qsa + 1 + ple);   // injected
    const Q4Placement one48 = Q4Placement::one(ours);
    const size_t n48_0 = rq::prefill_chunk_launches(ours, one48, 0, 2048), n48_s = rq::prefill_chunk_launches(ours, one48, 4096, 2048);
    CHECK_EQ(n48_0, 1 + 36 * gdn + 12 * (qsa + 1) + ple);
    CHECK_EQ(n48_s, 1 + 36 * gdn + 12 * (qsa + 3) + ple);
    // a short chunk deep in the cache takes the deep select (one launch more a QSA layer); a wide one does not
    const uint32_t deep = 4 * kernels::qwen4exp::kSelDeep;
    CHECK_EQ(rq::prefill_chunk_launches(ours, one48, deep, 16), rq::prefill_chunk_launches(ours, one48, 4096, 16) + 12);
    CHECK_EQ(rq::prefill_chunk_launches(ours, one48, deep, 128), rq::prefill_chunk_launches(ours, one48, 4096, 128));
    // two cards: device 0 ends with _Y_NN (+1); a split at the PLE layer: device 1's prologue folds nothing (-1)
    const Q4Placement two = Q4Placement::two(ours, 24);
    CHECK_EQ(rq::prefill_chunk_launches(ours, two, 4096, 2048), n48_s + 1);
    CHECK_EQ(rq::prefill_chunk_launches(ours, Q4Placement::two(ours, 1), 4096, 2048), n48_s);
    CHECK_EQ(rq::prefill_device_launches(ours, two, 0, 4096, 2048) + rq::prefill_device_launches(ours, two, 1, 4096, 2048),
             n48_s + 1);
    // the scratch: the score rows [kPfC][max_len / 4] fp32 are the term that scales
    const Qwen4ExpDesc i18 = rq::truncated(ours, 18), i38 = rq::truncated(ours, 38);
    const rq::PrefillSizes p32 = rq::prefill_sizes(i18, 32768), p128 = rq::prefill_sizes(i18, 131072);
    CHECK_EQ(p128.scores, (size_t(2048) * 32768 + kernels::qwen4exp::kPfSelDeepRows * kernels::qwen4exp::kSelCandRow) * 4);
    CHECK_EQ(p128.total() - p32.total(), p128.scores - p32.scores);
    // one gate||up block (lent memory, no chunk writes it), the mw sort's counts and items
    CHECK_EQ(p32.w, rq::pf_block_gu_bytes(i18));
    CHECK_EQ(p32.cnt, size_t(32) * 512 * 4);
    CHECK_EQ(rq::pf_items(i18, 2048), uint32_t(856));   // (20480 + 512 x 63) / 64 + 32
    CHECK_EQ(p32.items, size_t(856) * 16);
    CHECK_EQ(p32.lists, size_t(4) * 2048 * rq::kListRow * 4);   // --layers 18: QSA layers 3, 7, 11, 15
    CHECK(p32.total() > size_t(0.8e9) && p128.total() < size_t(2.2e9));
    CHECK_EQ(rq::pf_landing_layout(ours).resid_bytes, size_t(2048) * 10240 * 2);
    CHECK_EQ(rq::pf_landing_layout(ours).sumsq_bytes, size_t(0));
    // the plan with prefill (32768): the prefill scratch is planned; the N that fit
    const std::vector<rq::DevicePlan> pp = rq::plan(i18, Q4Placement::one(i18), 32768, true, false, false, true);
    CHECK_EQ(pp[0].prefill_scratch, p32.total() + rq::pf_ring_bytes(i18, 0));   // + the read ahead's rows (the buffers
                                                                               // come with the tier: apply_tier)
    // two cards walk the chunks in pairs - each device also holds the pair's first chunk's H, inj and y
    // rows; a pair reads through the read ahead when its rows together reach kPfRingMinRows (a chunk alone: its own)
    CHECK_EQ(rq::pf_pair_bytes(i18), size_t(2048) * (10240 * 2 + 4 * 4 + 2560 * 2));
    for (uint32_t dev = 0; dev < 2; ++dev)
      CHECK_EQ(rq::prefill_state(i18, 2, dev, 32768),
               p32.total() + rq::pf_link_bytes(i18, dev) + rq::pf_pair_bytes(i18) + rq::pf_ring_bytes(i18, 0));
    CHECK_EQ(rq::prefill_state(i18, 1, 0, 32768), p32.total() + rq::pf_ring_bytes(i18, 0));
    CHECK(rq::pf_ring_staged(2048, 2048) && rq::pf_ring_staged(2048, 0) && rq::pf_ring_staged(640, 640));
    CHECK(!rq::pf_ring_staged(1279, 0) && !rq::pf_ring_staged(640, 639) && !rq::pf_ring_staged(64, 64));
    const uint32_t n1d = rq::layers_that_fit(ours, 1, 32768, true, false, kCard, kReserve, false);
    const uint32_t n1p = rq::layers_that_fit(ours, 1, 32768, true, false, kCard, kReserve, true);
    const uint32_t n2d = rq::layers_that_fit(ours, 2, 32768, true, false, kCard, kReserve, false);
    const uint32_t n2p = rq::layers_that_fit(ours, 2, 32768, true, false, kCard, kReserve, true);
    CHECK(n1p >= 1 && n1p <= n1d && n2p >= 1 && n2p <= n2d);
    const Qwen4ExpDesc t1p = rq::truncated(ours, n1p), t2p = rq::truncated(ours, n2p);
    CHECK(rq::fits(rq::plan(t1p, Q4Placement::one(t1p), 32768, true, false, false, true), caps, kReserve));
    const Q4Placement p2p = rq::placement_for(t2p, 2, 32768, true, false, kCard, kReserve, true);
    CHECK(rq::fits(rq::plan(t2p, p2p, 32768, true, false, false, true), caps, kReserve));
    // --max-len auto with prefill planned at --layers 18 (one card) and 38 (two): the length that fits (0 if none)
    const uint32_t len_d = rq::max_len_that_fits(i18, Q4Placement::one(i18), true, false, caps, kReserve, 0, false);
    const uint32_t len_p = rq::max_len_that_fits(i18, Q4Placement::one(i18), true, false, caps, kReserve, 0, true);
    const Q4Placement p38 = rq::placement_for(i38, 2, runtime::kMinAutoMaxLen, true, false, kCard, kReserve, true);
    const uint32_t len_2p = rq::max_len_that_fits(i38, p38, true, false, caps, kReserve, 0, true);
    CHECK(len_p <= len_d);
    std::printf("prefill: 48 layers one card %zu launches a chunk at pos 0, %zu all sparse (+1 on two cards); prefill scratch "
                "--layers 18: %zu B at 32768 (scores %zu, weight batch %zu, xg %zu, GDN %zu, lists %zu), %zu B at 131072\n",
                n48_0, n48_s, p32.total(), p32.scores, p32.w, p32.xg, p32.gdn, p32.lists, p128.total());
    std::printf("prefill: at 32768 with the int8 head: layers_that_fit one card %u decode-only / %u with "
                "prefill, two cards %u / %u; max_len auto --layers 18 one card %u decode-only / %u with prefill; --layers "
                "38 two cards (split %u) %u with prefill\n", n1d, n1p, n2d, n2p, len_d, len_p, p38.split, len_2p);
  }
  // --- 7. The routed-expert budget ------------------------------------------------------------------
  double f_ours_32k = 0;
  {
    std::FILE* out = budget_path ? std::fopen(budget_path, "w") : nullptr;
    if (budget_path && !out) {
      std::fprintf(stderr, "qwen4exp_plan_test: cannot write %s\n", budget_path);
      return 1;
    }
    const size_t block = loader::q4_gate_up_block_bytes(ours) + loader::q4_down_block_bytes(ours);
    CHECK_EQ(block, size_t(1740800) + 870400);
    CHECK_EQ(loader::q4_layer_bytes(ours, 0).experts(), size_t(1336934400));
    size_t lines = 0;
    for (const Qwen4ExpDesc* d : {&ours})
      for (uint32_t devices : {1u, 2u})
        for (uint32_t L : {4096u, 32768u, 131072u, 262144u})
          for (bool mtp : {false, true})
            for (bool prefill : {false, true}) {
              const Q4Placement pl = devices == 1 ? Q4Placement::one(*d)
                                                  : Q4Placement::two(*d, rq::pp_split(*d, L, true, mtp, prefill).split);
              const std::vector<rq::DevicePlan> p = rq::plan(*d, pl, L, true, mtp, false, prefill);
              const rq::ExpertBudget b = rq::expert_budget(*d, pl, L, true, mtp, prefill, caps, kReserve);
              CHECK(b.max_len == L && b.devices == devices && b.mtp == mtp && b.prefill == prefill && b.int8_head);
              CHECK_EQ(b.routed_total, size_t(d->layers) * d->experts * block);
              size_t sum_cache = 0;
              for (uint32_t dev = 0; dev < devices; ++dev) {
                size_t routed = 0;
                for (uint32_t l = pl.first(dev); l < pl.end(dev); ++l)
                  routed += size_t(d->experts) * (loader::q4_gate_up_block_bytes(*d) + loader::q4_down_block_bytes(*d));
                CHECK_EQ(b.first[dev], pl.first(dev));
                CHECK_EQ(b.end[dev], pl.end(dev));
                CHECK_EQ(b.non_routed[dev] + routed, p[dev].total());   // byte for byte
                const size_t used = b.non_routed[dev] + kReserve + 2 * b.ring[dev];   // with prefill the read ahead
                CHECK_EQ(b.cache[dev], used >= caps[dev] ? size_t(0) : caps[dev] - used);
                if (prefill) {   // its buffers: one layer's misses at the count a layer, the largest that leaves room
                  const size_t x = b.expert_bytes, Lh = pl.count(dev), n = b.cache[dev] / (Lh * x);
                  CHECK_EQ(b.ring[dev], (d->experts - n) * x);
                  CHECK(n == d->experts || (Lh * (n + 1) + 2 * (d->experts - n - 1)) * x > b.cache[dev] + 2 * b.ring[dev]);
                } else {
                  CHECK_EQ(b.ring[dev], size_t(0));
                }
                sum_cache += b.cache[dev];
              }
              for (uint32_t dev = devices; dev < runtime::kPpDevices; ++dev)
                CHECK(b.cache[dev] == 0 && b.non_routed[dev] == 0);
              const double f = std::min(1.0, double(sum_cache) / double(b.routed_total));
              CHECK_NEAR(b.f(), f, 1e-12);
              CHECK(b.f() > 0 && b.f() < 1);   // the full model fits neither one nor two cards whole
              const std::string j = rq::budget_json(b);
              CHECK(j.front() == '{' && j.back() == '}' && j.find('\n') == std::string::npos);
              CHECK(j.find("\"max_len\":" + std::to_string(L) + ",") != std::string::npos);
              CHECK(j.find("\"devices\":" + std::to_string(devices) + ",") != std::string::npos);
              CHECK(j.find("\"dense\":\"int4\"") != std::string::npos);
              CHECK(j.find("\"cache\":[") != std::string::npos && j.find("\"f\":") != std::string::npos);
              std::printf("budget-json %s\n", j.c_str());
              if (out) std::fprintf(out, "%s\n", j.c_str());
              ++lines;
              if (devices == 2 && L == 32768 && mtp && prefill) f_ours_32k = b.f();
            }
    CHECK_EQ(lines, size_t(32));
    // The per-token byte model the projection reads (D and R; table): R = 48 x 10 experts,
    // R + D = every layer's read per token + the final mixer + the int8 lm_head; ours ~3.712 GB of D.
    for (const Qwen4ExpDesc* d : {&ours}) {
      const rq::ExpertBudget b = rq::expert_budget(*d, Q4Placement::one(*d), 32768, true, true, true, caps, kReserve);
      size_t reads = 0;
      for (uint32_t l = 0; l < d->layers; ++l) reads += loader::q4_layer_read_per_token(*d, l);
      CHECK_EQ(b.read_routed, size_t(48) * 10 * block);
      CHECK_EQ(b.read_non_routed + b.read_routed,
               reads + loader::q4_final_mixer_bytes(*d) + loader::q4_lm_head_bytes(*d, true));
      CHECK(b.read_mtp_step > loader::q4_lm_head_bytes(*d, true) && b.read_mtp_step < loader::q4_mtp_bytes(*d) +
                                                                                       loader::q4_lm_head_bytes(*d, true));
      std::printf("offload: per decode token: R %.3f GB, D %.3f GB (derived: 1.253 / 3.712), an MTP "
                  "draft step %.3f GB\n", b.read_routed / 1e9,
                  b.read_non_routed / 1e9, b.read_mtp_step / 1e9);
    }
    // Monotone in max_len: every term of the plan is non-decreasing, so the cache is not increasing.
    for (bool mtp : {false, true}) {
      const auto f_at = [&](uint32_t L) {
        return rq::expert_budget(ours, Q4Placement::two(ours, rq::pp_split(ours, L, true, mtp, true).split), L, true,
                                 mtp, true, caps, kReserve).f();
      };
      CHECK(f_at(4096) >= f_at(32768) && f_at(32768) >= f_at(131072) && f_at(131072) >= f_at(262144));
    }
    if (out) std::fclose(out);
    // section 2's ~0.83 at 32k on two cards (derived there by hand); record states the difference.
    std::printf("offload: f (ours, two cards, 32768, int8 head + MTP head + prefill scratch) = %.4f against the offload model's "
                "~0.83 (%+.4f)%s%s\n", f_ours_32k, f_ours_32k - 0.83, budget_path ? "; budget lines -> " : "",
                budget_path ? budget_path : "");
  }
  // --- 8. Tensor parallel ---------------------------------------------------------------
  {
    const Qwen4ExpDesc c0 = model::q4_tp_card(ours, 0), c1 = model::q4_tp_card(ours, 1);
    CHECK_EQ(c0.qkvz_n(), 8192u);
    CHECK_EQ(c0.qkvg_n(), 6656u);
    CHECK_EQ(c0.conv_rows(), 5120u);
    CHECK_EQ(c0.gdn_z_n(), 3072u);
    CHECK_EQ(c0.q_n(), 3072u);
    CHECK_EQ(c0.vocab, 124160u);
    CHECK_EQ(c0.vocab_used + c1.vocab_used, ours.vocab_used);
    CHECK_EQ(loader::q4_gate_up_block_bytes(c0) + loader::q4_down_block_bytes(c0), size_t(1305600));
    for (uint32_t l : {0u, 1u, 3u}) {   // a GDN layer, the PLE layer, a QSA layer
      const loader::Q4LayerBytes o = loader::q4_layer_bytes(ours, l), h = loader::q4_layer_bytes(c0, l);
      CHECK_EQ(h.hc_attn + h.hc_mlp + h.router + h.qsa_idx + h.qsa_small + h.ple,
               o.hc_attn + o.hc_mlp + o.router + o.qsa_idx + o.qsa_small + o.ple);
      CHECK_EQ(2 * h.experts(), o.experts());
      CHECK_EQ(2 * h.shared(), o.shared());
      CHECK_EQ(2 * (h.gdn_qkvz + h.gdn_out + h.qsa_qkvg + h.qsa_o), o.gdn_qkvz + o.gdn_out + o.qsa_qkvg + o.qsa_o);
      CHECK_EQ(h.gdn_ab, o.gdn_ab);   // a||b: the card's 48 real columns of 128, as one card's 96
    }
    throws_naming("not the tensor-parallel form", [&] { rq::tp_plan(ours, Q4Placement::two(ours, 24), 16384, true, false); });
    const rq::ExpertBudget pp = rq::expert_budget(ours, Q4Placement::two(ours, rq::pp_split(ours, 16384, true, false, true).split),
                                                  16384, true, false, true, caps, kReserve);
    const rq::ExpertBudget t0 = rq::tp_expert_budget(ours, Q4Placement::tp2(ours, model::Q4TpEnds::Split), 16384, true,
                                                     false, true, caps, kReserve);
    CHECK_EQ(2 * t0.read_routed, pp.read_routed);
    std::printf("tp plan: a card's reads a token: D %.3f GB (derivation 2.53: the hyper-connections 1.29 whole + "
                "half of the rest - it halved the router, indexer and PLE projections, which stay whole), R %.3f GB "
                "(0.627); one card's D %.3f, R %.3f\n", t0.read_non_routed / 1e9, t0.read_routed / 1e9,
                pp.read_non_routed / 1e9, pp.read_routed / 1e9);
    struct Cfg {
      const char* what;
      uint32_t max_len;
      bool mtp, prefill;
    };
    const double ple = rq::host_ple_bytes(ours, loader::Q4PleScale::Bf16);
    for (const Cfg& g : {Cfg{"b70-decode (16384, plain, prefill)", 16384, false, true},
                         Cfg{"b70-serve (65536, the MTP head, prefill)", 65536, true, true}}) {
      const rq::ExpertBudget p2 = rq::expert_budget(ours, Q4Placement::two(ours, rq::pp_split(ours, g.max_len, true, g.mtp, true).split),
                                                    g.max_len, true, g.mtp, g.prefill, caps, kReserve);
      std::printf("tp plan: %s: pp f %.4f (cache %.3f / %.3f GB)\n", g.what, p2.f(), p2.cache[0] / 1e9, p2.cache[1] / 1e9);
      for (model::Q4TpEnds e : {model::Q4TpEnds::Both, model::Q4TpEnds::Split}) {
        const Q4Placement tp = Q4Placement::tp2(ours, e);
        const std::vector<rq::DevicePlan> pl = rq::tp_plan(ours, tp, g.max_len, true, g.mtp, false, g.prefill);
        const rq::ExpertBudget b = rq::tp_expert_budget(ours, tp, g.max_len, true, g.mtp, g.prefill, caps, kReserve);
        size_t host = 0;
        for (uint32_t r = 0; r < 2; ++r) {
          const size_t routed = size_t(48) * 512 * b.expert_bytes;
          CHECK_EQ(b.non_routed[r] + routed, pl[r].total());
          const uint32_t n = uint32_t(rq::tp_card_f(b, r) * 512 + 0.5);
          host += size_t(48) * (512 - n) * b.expert_bytes;
          std::printf("tp plan:   tp ends %s card %u: weights %.3f GB (non-routed %.3f), kv %.3f, state+scratch+link "
                      "%.3f, prefill %.3f; cache %.3f GB -> %u experts a layer, f %.4f\n", model::q4_tp_ends_name(e), r,
                      pl[r].weights / 1e9, (pl[r].weights - routed) / 1e9, pl[r].kv / 1e9, pl[r].decode_state / 1e9,
                      pl[r].prefill_scratch / 1e9, b.cache[r] / 1e9, n, rq::tp_card_f(b, r));
        }
        std::printf("tp plan:   tp ends %s: pinned %.2f GB (the PLE table %.2f + both cards' host halves %.2f)\n",
                    model::q4_tp_ends_name(e), (ple + host) / 1e9, ple / 1e9, host / 1e9);
      }
    }
  }
  // --- 9. The prompt pass's chunk rows (pf_chunk_choice) ----------------------------------------------------
  // The 4096-row scratch against the 2048-row one at the default settings (the int8 head, the MTP head, the 1.5 GB
  // reserve, 32.53 GB cards) - the whole model one card, pp (the split chosen at 2048) and tp (the embedding in host RAM):
  // what it adds to each card's plan (the prompt pass's experts), what of that decode keeps out of the experts' reach,
  // the projected decode either way and the rule's pick, with the routes uniform (no profile here: the test machine's profile,
  // beside the checkpoint, decides at load). --layers 18 on one card (every expert resident): the wide chunk.
  {
    const size_t xb = loader::q4_gate_up_block_bytes(ours) + loader::q4_down_block_bytes(ours);
    for (uint32_t L : {32768u, 65536u, 131072u}) {
      const rq::PrefillSizes n = rq::prefill_sizes(ours, L), w = rq::prefill_sizes(ours, L, rq::kPfCWide);
      CHECK(w.total() > n.total() && w.slab == n.slab && w.w == n.w && w.scores + size_t(kernels::qwen4exp::kPfSelDeepRows) * kernels::qwen4exp::kSelCandRow * 4 == 2 * n.scores && w.lists == 2 * n.lists);
      CHECK_EQ(rq::pf_lend_bytes(ours, L, rq::kPfC, nullptr, size_t(1) << 28),
               n.xg + n.w + n.h + n.partials + n.slab + n.gdn + n.o + n.q16 + n.attn_out + n.idx_f32 + n.xn + n.x +
                   n.down_f32 + n.y + (size_t(2) << 28));
      struct Form {
        const char* what;
        Q4Placement pl;
        bool tp;
      };
      for (const Form& f : {Form{"one card", Q4Placement::one(ours), false},
                            Form{"pp", Q4Placement::two(ours, rq::pp_split(ours, L, true, true, true).split), false},
                            Form{"tp", Q4Placement::tp2(ours, model::Q4TpEnds::Split), true}}) {
        if (f.tp && L > 65536) continue;
        const auto at = [&](uint32_t rows) {
          return f.tp ? rq::tp_expert_budget(ours, f.pl, L, true, true, true, caps, kReserve, rows)
                      : rq::expert_budget(ours, f.pl, L, true, true, true, caps, kReserve, rows);
        };
        const rq::ExpertBudget bn = at(rq::kPfC), bw = at(rq::kPfCWide);
        CHECK(bn.pf_rows == rq::kPfC && bw.pf_rows == rq::kPfCWide);
        const rq::PfChunkChoice c = rq::pf_chunk_choice(ours, bn, bw, nullptr, f.tp);
        const size_t eb = f.tp ? bn.expert_bytes : xb;
        for (uint32_t i = 0; i < bn.devices; ++i) {
          CHECK(c.grow[i] > c.held[i] && c.held[i] > 0);
          std::printf("wide scratch: %s at %u, card %u: the 4096-row scratch adds %.3f GB (%zu experts%s of %zu cached), decode "
                      "keeps %.3f GB of it (%zu)\n", f.what, L, i, c.grow[i] / 1e9, c.grow[i] / eb, f.tp ? " halves" : "",
                      bn.cache[i] / eb, c.held[i] / 1e9, c.held[i] / eb);
        }
        std::printf("wide scratch: %s at %u: projected decode %.3f -> %.3f ms a token (%+.2f %%, uniform routes): %u rows\n",
                    f.what, L, c.ms_narrow, c.ms_wide, 100 * (c.ms_wide / c.ms_narrow - 1), c.rows);
        if (bn.devices == 2) CHECK_EQ(c.rows, rq::kPfCWide);   // two cards: the wide chunk at every length
      }
    }
    const Qwen4ExpDesc i18 = rq::truncated(ours, 18);
    const Q4Placement p18 = Q4Placement::one(i18);
    const rq::PfChunkChoice c18 =
        rq::pf_chunk_choice(i18, rq::expert_budget(i18, p18, 32768, true, false, true, caps, kReserve),
                            rq::expert_budget(i18, p18, 32768, true, false, true, caps, kReserve, rq::kPfCWide), nullptr,
                            false);
    CHECK_EQ(c18.rows, rq::kPfCWide);
    CHECK(rq::fits(rq::plan(i18, p18, 32768, true, false, false, true, rq::kPfCWide), caps, kReserve));
    std::printf("wide scratch: --layers 18 one card at 32768 (every expert resident): %u rows, the scratch +%.3f GB\n", c18.rows,
                c18.grow[0] / 1e9);
  }
  // --- 10. The DFlash drafter's rows (--spec dflash) --------------------------------------
  {
    const model::DFlashDesc dd = flash_next_drafter(ours);
    const loader::DraftFormat i8 = loader::DraftFormat::Int8;
    const uint32_t L = 32768;
    // the drafter's weights and the 2-bit copy of the int8 head (runtime::dflash::drafter_plan's candidate term)
    const size_t weights = runtime::dflash::drafter_plan(dd, ours.hidden, ours.vocab, i8, true).weights;
    const size_t want = rq::dflash_plan_bytes(dd, ours.hidden, ours.vocab, L, i8);
    CHECK(want > weights);
    const size_t verify_extra =
        rq::scratch_sizes(ours, L, rq::kDfRows).total() -
        rq::scratch_sizes(ours, L, rq::kM).total();
    // one card: the drafter's bytes in `drafter`, the head's not in `weights`, the total the sum of its parts
    const auto p0 = rq::plan(ours, Q4Placement::one(ours), L, true, false);
    const auto pm = rq::plan(ours, Q4Placement::one(ours), L, true, true);
    const auto pd = rq::plan(ours, Q4Placement::one(ours), L, true, false, false, false, rq::kPfC, &dd, i8);
    CHECK(pd[0].dflash && !pd[0].mtp && pd[0].drafter == want);
    CHECK_EQ(pd[0].weights, p0[0].weights);      // the MTP head is not loaded under --spec dflash
    CHECK(pd[0].weights != pm[0].weights);
    CHECK_EQ(pd[0].scratch - p0[0].scratch, verify_extra);   // the verify rows: the 8-row lists'
    const rq::VerifySizes vs = rq::verify_sizes(ours, Q4Placement::one(ours), 0, rq::kDfRows);
    CHECK_EQ(pd[0].state - p0[0].state, vs.gdn_pend + vs.ple_gated + vs.ple_gn + vs.wide_idx);
    CHECK_EQ(pd[0].total(),
             pd[0].model + pd[0].kv + pd[0].decode_state + pd[0].prefill_scratch + pd[0].int8 + pd[0].drafter);
    // pp: the drafter lives on device 1, beside the output head
    const Q4Placement p2 = Q4Placement::two(ours, rq::pp_split(ours, L, true, false, false, &dd, i8).split);
    const auto pd2 = rq::plan(ours, p2, L, true, false, false, false, rq::kPfC, &dd, i8);
    CHECK(!pd2[0].dflash && pd2[0].drafter == 0 && pd2[1].dflash && pd2[1].drafter == want);
    CHECK_EQ(pd2[1].weights, rq::plan(ours, p2, L, true, false)[1].weights);
    // the expert budget: the drafter's bytes lower the cache on its card, so fewer experts fit there
    const auto pd_plain = rq::plan(ours, p2, L, true, false);
    const size_t extra0 = pd2[0].total() - pd_plain[0].total();   // the verify rows, as with the MTP head
    const size_t extra1 = pd2[1].total() - pd_plain[1].total();   // the verify rows + the drafter's bytes
    CHECK(extra1 > extra0);   // device 1 also carries the drafter (pd2[1].drafter == want, checked above)
    const auto b0 = rq::expert_budget(ours, p2, L, true, false, false, caps, kReserve);
    const auto bd = rq::expert_budget(ours, p2, L, true, false, false, caps, kReserve, rq::kPfC, &dd, i8);
    CHECK_EQ(bd.cache[0], b0.cache[0] >= extra0 ? b0.cache[0] - extra0 : 0);
    CHECK_EQ(bd.cache[1], b0.cache[1] >= extra1 ? b0.cache[1] - extra1 : 0);
    CHECK(bd.f() <= b0.f() + 1e-12);
    // tp: the drafter split - its layers, ring and buffers on card 0, the int8 head, the selector and the staging on
    // card 1; the two cards' terms add up to the whole drafter beside the whole head
    {
      const Q4Placement tp = Q4Placement::tp2(ours, model::Q4TpEnds::Split);
      const auto pt = rq::tp_plan(ours, tp, L, true, false, false, false, rq::kPfC, &dd, i8);
      const size_t head = rq::tp_drafter_split_head_bytes(dd, ours.hidden, ours.vocab, L, i8);
      CHECK(pt[0].dflash && pt[1].dflash && head > 0);
      CHECK_EQ(pt[0].drafter + pt[1].drafter, want + rq::tp_drafter_head_bytes(ours));
      CHECK(pt[0].drafter > pt[1].drafter - rq::tp_drafter_head_bytes(ours));
      std::printf("dflash tp: card 0 %.3f GB (the layers), card 1 %.3f GB (the int8 head %.3f + the head side %.3f + "
                  "the staging)\n", pt[0].drafter / 1e9, pt[1].drafter / 1e9, rq::tp_drafter_head_bytes(ours) / 1e9,
                  head / 1e9);
    }
    std::printf("dflash (--spec dflash, int8 linears): weights %.3f GB + buffers %.3f GB = %.3f GB on the last device; "
                "pp device 1 experts that fit %zu -> %zu (f %.4f -> %.4f); one card total %.3f GB\n",
                weights / 1e9, (want - weights) / 1e9, want / 1e9, b0.cache[1] / b0.expert_bytes,
                bd.cache[1] / bd.expert_bytes, b0.f(), bd.f(), pd[0].total() / 1e9);
  }
  // --- 11. Startup's planning at every prompt-pass scratch ------------------------------------------------
  // the calls cli/qwen4exp_decode.h makes before a load (host memory and the routing profile aside: every wide
  // candidate is tried), then the plan and budget at every scratch width
  {
    const Q4Placement tp = Q4Placement::tp2(ours, model::Q4TpEnds::Split);
    size_t cases = 0;
    for (const bool pf_int8 : {false, true})
      for (const bool kv8 : {false, true})
        for (const uint32_t L : {65536u, 98304u, 131072u})
          for (const bool mtp : {false, true}) {
            Qwen4ExpDesc d = ours;
            d.pf_int8 = pf_int8;
            d.kv8 = kv8;
            const std::string what = std::string(pf_int8 ? "l0-int8" : "l0") + (kv8 ? ", kv int8" : ", kv bf16") +
                                     " at " + std::to_string(L) + (mtp ? ", MTP" : "");
            const auto tp_at = [&](uint32_t rows) {
              return rq::tp_expert_budget(d, tp, L, true, mtp, true, caps, kReserve, rows);
            };
            const Q4Placement pp = Q4Placement::two(d, rq::pp_split(d, L, true, mtp, true).split);
            const auto pp_at = [&](uint32_t rows) {
              return rq::expert_budget(d, pp, L, true, mtp, true, caps, kReserve, rows);
            };
            try {
              // tp's chunk choice, host memory holding the long scratch's tier or not
              for (const bool host : {true, false}) {
                const auto fits = [&](const rq::ExpertBudget&) { return host; };
                const rq::PfChunkChoice ct = rq::tp_chunk_choice(d, L, tp_at, fits, nullptr);
                (void)rq::tp_plan(d, tp, L, true, mtp, false, true, ct.rows);
                (void)tp_at(ct.rows);
                CHECK(ct.wide == (host && L <= rq::kPfCLongMaxLen ? rq::kPfCLong : rq::kPfCWide));
              }
              {   // pp: the 4096-row chunk (its 8192 rows measured slower: kPfCLong is tp's)
                const rq::PfChunkChoice cp = rq::pf_chunk_choice(d, pp_at(rq::kPfC), pp_at(rq::kPfCWide), nullptr, false);
                (void)rq::plan(d, pp, L, true, mtp, false, true, cp.rows);
                (void)pp_at(cp.rows);
                // pp's lent bytes grow with each walk width a scratch adds (the tails past a kPfC walk, the far tails
                // past a kPfCWide one - a --prefill-chunk 8192 scratch -, the pair's own rows' with them)
                const auto lent = [&](uint32_t rows) { return rq::pf_lend_bytes(d, L, rows, nullptr, 0, true); };
                CHECK(lent(rq::kPfC) < lent(rq::kPfCWide) && lent(rq::kPfCWide) < lent(rq::kPfCLong));
              }
              for (const uint32_t rows : {rq::kPfC, rq::kPfCWide, 8192u, rq::kPfCMax}) {   // every --prefill-chunk width
                CHECK_EQ(rq::pf_wide_rows(rows), rows);
                (void)rq::tp_plan(d, tp, L, true, mtp, false, true, rows);
                (void)tp_at(rows);
                (void)rq::plan(d, pp, L, true, mtp, false, true, rows);
                (void)pp_at(rows);
              }
              ++cases;
            } catch (const std::exception& e) {
              std::fprintf(stderr, "startup planning refused (%s): %s\n", what.c_str(), e.what());
              CHECK(false);
            }
          }
    std::printf("startup planning: %zu configurations (tp and pp, l0 / l0-int8, kv bf16 / int8, 65536-131072, MTP off / on) "
                "plan at every scratch width\n", cases);
  }
  // --- 12. The read ahead holds every miss ----------------------------------------------------------------
  // one card, pp and tp, l0 / l0-int8, kv bf16 / int8, the default and the largest context, the MTP head or the DFlash
  // drafter (int4, b70-serve's): at the chunk rows startup picks, the budget's ring is each device's misses a layer
  // under the tier it fills (no expert read in place by a staged chunk) and the plan with that tier fits
  {
    const model::DFlashDesc dd = flash_next_drafter(ours);
    const loader::DraftFormat i4 = loader::DraftFormat::Int4G64;
    size_t cases = 0;
    for (const char* mode : {"one card", "pp", "tp"})
      for (const bool pf_int8 : {false, true})
        for (const bool kv8 : {false, true})
          for (const uint32_t L : {65536u, 131072u})
            for (const bool dflash : {false, true}) {
              Qwen4ExpDesc d = ours;
              d.pf_int8 = pf_int8;
              d.kv8 = kv8;
              const bool tp = std::strcmp(mode, "tp") == 0, one = std::strcmp(mode, "one card") == 0;
              const bool mtp = !dflash;
              const model::DFlashDesc* df = dflash ? &dd : nullptr;
              const std::string what = std::string(mode) + (pf_int8 ? ", l0-int8" : ", l0") +
                                       (kv8 ? ", kv int8" : ", kv bf16") + " at " + std::to_string(L) +
                                       (dflash ? ", DFlash" : ", MTP");
              try {
                const Q4Placement pl = tp    ? Q4Placement::tp2(d, model::Q4TpEnds::Split)
                                       : one ? Q4Placement::one(d)
                                             : Q4Placement::two(d, rq::pp_split(d, L, true, mtp, true, df, i4).split);
                const auto at = [&](uint32_t rows) {
                  return tp ? rq::tp_expert_budget(d, pl, L, true, mtp, true, caps, kReserve, rows, df, i4)
                            : rq::expert_budget(d, pl, L, true, mtp, true, caps, kReserve, rows, df, i4);
                };
                const uint32_t rows =
                    !tp ? rq::pf_chunk_choice(d, at(rq::kPfC), at(rq::kPfCWide), nullptr, false).rows
                        : rq::tp_chunk_choice(d, L, at, [](const rq::ExpertBudget&) { return true; }, nullptr)
                              .rows;
                const rq::ExpertBudget b = at(rows);
                std::string line;
                if (tp) {
                  const std::vector<rq::DevicePlan> pd = rq::tp_plan(d, pl, L, true, mtp, false, true, rows, df, i4);
                  std::vector<rq::DevicePlan> fit;
                  for (uint32_t r = 0; r < 2; ++r) {
                    const Qwen4ExpDesc card = model::q4_tp_card(d, r);
                    const rq::ExpertTier t = rq::tp_fill_tier(d, b, r, nullptr);
                    CHECK_EQ(b.ring[r], rq::pf_ring_buffer(card, t.n_vram(0)));
                    std::vector<rq::DevicePlan> c{pd[r]};
                    rq::apply_tier(c, card, t);
                    CHECK_EQ(c[0].prefill_scratch, pd[r].prefill_scratch + 2 * b.ring[r]);
                    fit.push_back(c[0]);
                    line += std::format(" card {}: {} halves a layer resident, ring {:.0f} MiB;", r, t.n_vram(0),
                                        b.ring[r] / 1048576.0);
                  }
                  CHECK(rq::fits(fit, caps, kReserve));
                } else {
                  std::vector<rq::DevicePlan> pd = rq::plan(d, pl, L, true, mtp, false, true, rows, df, i4);
                  const rq::ExpertTier t = rq::fill_tier(d, b, nullptr);
                  rq::apply_tier(pd, d, t);
                  for (uint32_t dev = 0; dev < pl.devices; ++dev) {
                    CHECK_EQ(b.ring[dev], rq::pf_ring_buffer(d, t.n_vram(pl.first(dev))));
                    line += std::format(" device {}: {} experts a layer resident, ring {:.0f} MiB;", dev,
                                        t.n_vram(pl.first(dev)), b.ring[dev] / 1048576.0);
                  }
                  CHECK(rq::fits(pd, caps, kReserve));
                }
                std::printf("read ahead: %s, %u rows:%s\n", what.c_str(), rows, line.c_str());
                ++cases;
              } catch (const std::exception& e) {
                std::fprintf(stderr, "read ahead planning refused (%s): %s\n", what.c_str(), e.what());
                CHECK(false);
              }
            }
    std::printf("read ahead: %zu configurations, every staged miss in the read ahead\n", cases);
  }

  // --- 13. The prompt pass's widths a shape set is built at (pf_widest_built, pf_asked_rows) ----------------------------
  // the planner (cli/qwen4exp_decode.h) picks no chunk wider than the widest whose binaries exist: here `built` is the
  // names of the widths listed, Flash-Next at all four, q4m at 2048 and 4096
  {
    namespace kq = kernels::qwen4exp;
    const auto names_at = [](const Qwen4ExpDesc& d, bool tp, std::vector<uint32_t> widths) {
      std::set<std::string> n;
      for (const uint32_t w : widths) {
        for (const std::string& v : tp ? kq::tp_prefill_variants(d, true, w) : kq::prefill_variants(d, true, w)) n.insert(v);
        n.insert(kq::pf_ple_gather_variant(true, w, true, kq::shapes(d)));   // the staged gather (--n-gram-location ssd)
      }
      return n;
    };
    const auto widest = [](const Qwen4ExpDesc& d, bool tp, const std::set<std::string>& n) {
      return rq::pf_widest_built(d, tp, true, [&](const std::string& v) { return n.count(v) != 0; });
    };
    const Qwen4ExpDesc fn = model::qwen4exp();
    CHECK_EQ(widest(fn, false, names_at(fn, false, {2048, 4096, 8192, 16384})), rq::kPfCMax);
    CHECK_EQ(widest(fn, true, names_at(fn, true, {2048, 4096, 8192})), 8192u);
    Qwen4ExpDesc g2 = fn;   // q4m's widths (kq::kQwen4Moe)
    g2.hidden = 2048;
    g2.hc_low = 256;
    g2.q_heads = 16;
    g2.gdn_k_heads = 16;
    g2.gdn_v_heads = 32;
    g2.experts = 256;
    g2.top_k = 8;
    g2.moe_inter = g2.shared_inter = 512;
    g2.ple_dim = 128;
    CHECK(kq::shapes_of(g2) == &kq::kQwen4Moe);
    CHECK_EQ(widest(g2, false, names_at(g2, false, {2048})), rq::kPfC);
    CHECK_EQ(widest(g2, false, names_at(g2, false, {2048, 4096})), rq::kPfCWide);
    std::set<std::string> gap = names_at(g2, false, {2048, 4096, 8192});   // one 4096-row binary missing: 2048
    for (const std::string& v : kq::prefill_variants(g2, true, rq::kPfCWide))
      if (!names_at(g2, false, {2048}).count(v)) {
        gap.erase(v);
        break;
      }
    CHECK_EQ(widest(g2, false, gap), rq::kPfC);
    std::set<std::string> no_st = names_at(g2, false, {2048, 4096});   // the 4096-row staged gather missing: 2048
    no_st.erase(kq::pf_ple_gather_variant(true, rq::kPfCWide, true, kq::kQwen4Moe));
    CHECK_EQ(widest(g2, false, no_st), rq::kPfC);
    CHECK_EQ(rq::pf_asked_rows(3000, rq::kPfCWide), rq::kPfCWide);
    CHECK_EQ(rq::pf_asked_rows(5000, rq::kPfCMax), 8192u);
    throws_naming("built up to 4096 rows", [] { rq::pf_asked_rows(5000, rq::kPfCWide); });
    std::printf("prompt-pass widths: Flash-Next up to %u rows (tp 8192), q4m up to the widest built\n",
                rq::kPfCMax);
  }
  // --- 14. Several requests on the KV page pool ---------------------------------------------------------------
  {
    // the pool on each device: one request's K / V, scales and keys at the cap, shared page by page
    for (const bool kv8 : {false, true})
      for (const uint32_t n : {2u, 4u, 8u}) {   // (pp's placement: 8 on two cards)
        Qwen4ExpDesc one = ours, pooled = ours;
        one.kv8 = pooled.kv8 = kv8;
        pooled.seqs = n;
        const uint32_t L = 65536;
        const Q4Placement pp = Q4Placement::two(ours, rq::pp_split(ours, L, true, true, true).split);
        CHECK(rq::pooled(pooled) && !rq::pooled(one));
        CHECK_EQ(rq::pool_pages(pooled, L), runtime::kv_pages(L));
        {   // a descriptor's own pool size (qwen4exp_pool_test's: every request at the cap)
          Qwen4ExpDesc wide = pooled;
          wide.pool_pages = n * runtime::kv_pages(L);
          CHECK_EQ(rq::pool_pages(wide, L), n * runtime::kv_pages(L));
        }
        CHECK_EQ(rq::pool_pages(one, L), 0u);
        CHECK_EQ(rq::pool_rows(pooled, L), L);
        for (uint32_t dev = 0; dev < 2; ++dev) {
          const bool head = dev == 1;
          const rq::PoolSizes ps = rq::pool_sizes(pooled, pp, dev, L, head ? &pooled : nullptr);
          const rq::PersistentSizes flat = rq::persistent_sizes(one, pp, dev, L), own = rq::persistent_sizes(pooled, pp, dev, L);
          CHECK_EQ(ps.kv, flat.kv);
          CHECK_EQ(ps.kv_scale, flat.kv_scale);
          CHECK_EQ(ps.idx_keys, flat.idx_keys);
          CHECK(own.kv == 64 && own.kv_scale == 64 && own.idx_keys == 64);   // a request's own: one line each
          CHECK_EQ(own.idx_tail, flat.idx_tail);
          CHECK_EQ(own.state(), flat.state());
          CHECK_EQ(ps.page_table, size_t(n) * runtime::kv_pages(L) * 4);
          const rq::MtpSizes mf = rq::mtp_sizes(one, L, rq::kWideRows), mp = rq::mtp_sizes(pooled, L, rq::kWideRows);
          CHECK_EQ(head ? ps.mtp_kv : size_t(0), head ? mf.kv : size_t(0));
          CHECK(!head || ps.mtp_idx_keys == mf.idx_keys);
          CHECK(mp.kv == 64 && mp.idx_keys == 64 && mp.hh == mf.hh);
          // the plan: the pool once, every request's own (its tails, state, scratch, hand-off) n times
          const rq::DevicePlan a = rq::plan(one, pp, L, true, true)[dev], b = rq::plan(pooled, pp, L, true, true)[dev];
          CHECK_EQ(b.state, n * a.state + ps.page_table);
          CHECK_EQ(b.scratch, n * a.scratch);
          CHECK_EQ(b.link, n * a.link);
          CHECK_EQ(b.kv, n * (own.kv_total() + (head ? gs_kv(mp) : 0)) + gs_kv(ps));
        }
        throws_naming("at most 8", [&] {
          Qwen4ExpDesc five = pooled;
          five.seqs = 9;
          (void)rq::pool_sizes(five, pp, 0, L);
        });
      }
    // the snapshot runs through a scattered table: the bytes and host order of kv_runs, each piece inside its page
    {
      Qwen4ExpDesc d = ours;
      d.seqs = 2;
      const uint32_t L = 8192, rows = rq::pool_rows(d, L);   // 8 pages
      const Q4Placement one = Q4Placement::one(d);
      const std::vector<uint32_t> table = {5, 2, 7, 0};      // the request's positions [0, 8192)
      for (const auto& [b, e] : std::vector<std::pair<uint32_t, uint32_t>>{{0, 8192}, {2048, 6000}, {100, 104}, {0, 0}}) {
        const std::vector<rq::SnapRun> flat = rq::kv_runs(d, one, rows, b, e, true);
        const std::vector<rq::SnapRun> pg = rq::paged_kv_runs(d, one, rows, b, e, true, table);
        size_t fb = 0, pb = 0;
        for (const rq::SnapRun& r : flat) fb += r.bytes;
        for (const rq::SnapRun& r : pg) pb += r.bytes;
        CHECK_EQ(fb, pb);
        CHECK_EQ(pb, rq::kv_snapshot_bytes(d, b, e, true));
        size_t at = 0;   // the pieces in kv_runs' order: each tensor's run cut, never reordered
        for (const rq::SnapRun& r : flat) {
          size_t got = 0;
          while (got < r.bytes) {
            CHECK(at < pg.size() && pg[at].tensor == r.tensor && pg[at].device == r.device);
            got += pg[at++].bytes;
          }
          CHECK_EQ(got, r.bytes);
        }
      }
    }
    // every mode, pass, KV form and proposer at 2 and 4 requests: the default and the longest auto keeps
    const model::DFlashDesc dd = flash_next_drafter(ours);
    const loader::DraftFormat i4 = loader::DraftFormat::Int4G64;
    size_t cases = 0;
    for (const char* mode : {"one card", "pp", "tp"})
      for (const bool pf_int8 : {false, true})
        for (const bool kv8 : {false, true})
          for (const bool dflash : {false, true})
            for (const uint32_t n : {2u, 4u, 8u}) {
              Qwen4ExpDesc d = ours;
              d.pf_int8 = pf_int8;
              d.kv8 = kv8;
              d.seqs = n;
              const bool tp = std::strcmp(mode, "tp") == 0, one = std::strcmp(mode, "one card") == 0;
              if (n > rq::max_seqs(one ? 1 : 2)) continue;   // 4 a card
              const bool mtp = !dflash;
              const model::DFlashDesc* df = dflash ? &dd : nullptr;
              const auto place = [&](uint32_t L) {
                return tp    ? Q4Placement::tp2(d, model::Q4TpEnds::Split)
                       : one ? Q4Placement::one(d)
                             : Q4Placement::two(d, rq::pp_split(d, L, true, mtp, true, df, i4).split);
              };
              const auto at = [&](const Q4Placement& pl, uint32_t L, uint32_t rows) {
                return tp ? rq::tp_expert_budget(d, pl, L, true, mtp, true, caps, kReserve, rows, df, i4)
                          : rq::expert_budget(d, pl, L, true, mtp, true, caps, kReserve, rows, df, i4);
              };
              // the longest of 65536 / 131072 / 262144 that keeps every card an expert cache (settle's walk)
              uint32_t longest = 65536;
              for (uint32_t L = 131072; L <= d.trained_max_len && !one; L *= 2) {
                const rq::ExpertBudget b = at(place(L), L, rq::kPfC);
                if (b.cache[0] == 0 || (b.devices == 2 && b.cache[1] == 0)) break;
                longest = L;
              }
              for (const uint32_t L : {65536u, longest}) {
                const std::string what = std::format("{} requests, {}, {}, kv {}, {} at {}", n, mode,
                                                     pf_int8 ? "l0-int8" : "l0", kv8 ? "int8" : "bf16",
                                                     dflash ? "DFlash" : "MTP", L);
                try {
                  const Q4Placement pl = place(L);
                  const std::vector<rq::DevicePlan> pd =
                      tp ? rq::tp_plan(d, pl, L, true, mtp, false, true, rq::kPfC, df, i4)
                         : rq::plan(d, pl, L, true, mtp, false, true, rq::kPfC, df, i4);
                  // the pool on every device: one request's KV at the cap
                  for (uint32_t dev = 0; dev < pd.size(); ++dev) {
                    const Qwen4ExpDesc c = tp ? model::q4_tp_card(d, dev) : d;
                    const Q4Placement pc = tp ? Q4Placement::one(c) : pl;
                    const bool head = mtp && (tp ? pl.holds_mtp(dev) : dev + 1 == pl.devices);
                    const rq::PoolSizes ps = rq::pool_sizes(c, pc, tp ? 0 : dev, L, head ? &d : nullptr);
                    CHECK(pd[dev].kv >= ps.kv + ps.idx_keys + (head ? ps.mtp_kv : 0));
                    // an idle request's own buffers (Qwen4ExpBuffers::lend_regions) hold experts for the tier: at
                    // least one whole expert (both blocks) a device, at the card's widths
                    const rq::PersistentSizes own = rq::persistent_sizes(c, pc, tp ? 0 : dev, L);
                    const rq::ScratchSizes sc = rq::scratch_sizes(c, L, rq::kWideRows);
                    const rq::VerifySizes vs = rq::verify_sizes(c, pc, tp ? 0 : dev, rq::kWideRows);
                    const size_t lend = own.gdn_state + own.conv_ring + sc.H + sc.xn + sc.x + sc.partials + sc.down_f32 +
                                        sc.inj + sc.ab + sc.gdn_o + sc.idx_f32 + sc.idx_q + sc.scores + sc.attn_q +
                                        sc.attn_gate + sc.attn_part + sc.attn_out + sc.moe_h + sc.y + sc.ple_e +
                                        sc.ple_kv + vs.gdn_pend + vs.wide_idx + vs.ple_gated + vs.ple_gn;
                    CHECK(lend >= loader::q4_gate_up_block_bytes(c) + loader::q4_down_block_bytes(c));
                  }
                  if (dflash) {   // the drafter: one request's term, a session a further request, the row tables,
                                  // the prompt tap staging for a call's passes (one a device, tp kTpPfChunks)
                    Qwen4ExpDesc d1 = d;
                    d1.seqs = 1;
                    const std::vector<rq::DevicePlan> p1 =
                        tp ? rq::tp_plan(d1, pl, L, true, false, false, true, rq::kPfC, df, i4)
                           : rq::plan(d1, pl, L, true, false, false, true, rq::kPfC, df, i4);
                    const size_t more = rq::dflash_seqs_bytes(dd, d.hidden, d.vocab, L, i4, n);
                    CHECK(more > rq::dflash_seqs_bytes(dd, d.hidden, d.vocab, L, i4, n - 1));
                    size_t got = 0, alone = 0;
                    for (uint32_t dev = 0; dev < pd.size(); ++dev) {
                      CHECK(pd[dev].drafter >= p1[dev].drafter);   // no card's share shrinks
                      got += pd[dev].drafter;
                      alone += p1[dev].drafter;
                    }
                    const uint32_t taps = uint32_t(dd.taps.size()), w = dd.max_window();
                    const size_t staged =
                        rq::df_staging_bytes(d.hidden, taps,
                                             rq::df_staging_rows(w, n, (tp ? rq::kTpPfChunks : pl.devices) * rq::kPfC)) -
                        rq::df_staging_bytes(d.hidden, taps, w);
                    CHECK_EQ(got, alone + more + staged);
                    // the sessions beside the layers on card 0, the staging on card 1
                    if (tp) CHECK_EQ(pd[1].drafter, p1[1].drafter + staged);
                  }
                  if (!one) {   // with the tier the plan fits both cards
                    const rq::ExpertBudget b = at(pl, L, rq::kPfC);
                    if (tp) {
                      std::vector<rq::DevicePlan> fit;
                      for (uint32_t r = 0; r < 2; ++r) {
                        std::vector<rq::DevicePlan> c{pd[r]};
                        rq::apply_tier(c, model::q4_tp_card(d, r), rq::tp_fill_tier(d, b, r, nullptr));
                        fit.push_back(c[0]);
                      }
                      CHECK(rq::fits(fit, caps, kReserve));
                    } else {
                      std::vector<rq::DevicePlan> fit = pd;
                      rq::apply_tier(fit, d, rq::fill_tier(d, b, nullptr));
                      CHECK(rq::fits(fit, caps, kReserve));
                    }
                    std::printf("pool: %s - f %.4f, the pool %.3f GB a card\n", what.c_str(), b.f(),
                                pd[0].kv / 1e9);
                  }
                  ++cases;
                } catch (const std::exception& e) {
                  std::fprintf(stderr, "pool planning refused (%s): %s\n", what.c_str(), e.what());
                  CHECK(false);
                }
              }
            }
    std::printf("pool: %zu configurations (one card, pp, tp; l0 / l0-int8; kv bf16 / int8; MTP / DFlash; 2 and 4 "
                "requests; 65536 and the longest auto) planned\n", cases);
  }
  // --- 15. A model without a PLE layer (the dense Qwen4: q4d's widths) - every pass and mode, no PLE bytes -----------
  {
    Qwen4ExpDesc q = ours;
    q.model_type = "qwen4";
    q.name = "qwen4-27b";
    q.layers = 64;
    q.hidden = 5120;
    q.q_heads = 24;
    q.kv_heads = 4;
    q.gdn_k_heads = 16;
    q.gdn_v_heads = 48;
    q.idx_heads = 16;
    q.idx_dim = 256;
    q.experts = q.top_k = q.moe_inter = q.shared_inter = 0;
    q.dense_inter = 17408;
    q.dense_gu_s = 8;
    q.dense_dn_s = 4;
    q.gate_silu = true;
    q.ple_layer = Qwen4ExpDesc::kNoPle;
    q.ngram = q.ple_heads = q.ple_dim = q.ple_conv_taps = q.ple_dilation = q.ple_eos = q.ple_pad = 0;
    q.ple_base = q.ple_seed = 0;
    q.qsa_layer.clear();
    for (uint32_t l = 0; l < q.layers; ++l) q.qsa_layer.push_back(l % 4 == 3);
    CHECK(!q.has_ple() && rq::min_layers(q) == 1 && rq::min_layers(ours) == 2 && rq::truncated(q, 1).layers == 1);
    CHECK_EQ(rq::host_ple_bytes(q, loader::Q4PleScale::Bf16), size_t(0));
    for (uint32_t l = 0; l < q.layers; ++l) CHECK_EQ(loader::q4_layer_bytes(q, l).ple, size_t(0));
    uint32_t plans = 0;
    for (const uint32_t L : {65536u, 262144u})   // the auto floor and the trained context
      for (const bool kv8 : {false, true})
        for (const bool i8 : {false, true})
          for (const uint32_t n : {1u, 4u, 8u})
          for (const int mode : {0, 1, 2}) {   // one card, pp, tp
            if (n > rq::max_seqs(mode == 0 ? 1 : 2)) continue;   // 4 a card
            Qwen4ExpDesc d = q;
            d.kv8 = kv8;
            d.pf_int8 = i8;
            d.seqs = n;
            const Q4Placement pl = mode == 0 ? Q4Placement::one(d)
                                 : mode == 1 ? Q4Placement::two(d, rq::pp_split(d, L, true, true, true).split)
                                             : Q4Placement::tp2(d, model::Q4TpEnds::Split);
            const std::vector<rq::DevicePlan> p =
                mode == 2 ? rq::tp_plan(d, pl, L, true, true, false, true) : rq::plan(d, pl, L, true, true, false, true);
            CHECK_EQ(p.size(), size_t(mode == 0 ? 1 : 2));
            for (uint32_t dev = 0; dev < pl.devices; ++dev) {
              const Qwen4ExpDesc c = mode == 2 ? model::q4_tp_card(d, dev) : d;
              CHECK_EQ(rq::persistent_sizes(c, mode == 2 ? Q4Placement::one(c) : pl, mode == 2 ? 0 : dev, L).ple,
                       size_t(64));   // an empty group's one line, as a pipeline stage without the PLE layer
              const rq::ScratchSizes ss = rq::scratch_sizes(c, L, rq::kM);
              for (const size_t b : {ss.ple_e, ss.ple_kv, ss.ple_ids, ss.ple_consts}) CHECK_EQ(b, size_t(64));   // one line each
            }
            ++plans;
          }
    std::printf("no PLE layer (q4d's widths, 64 layers): %u plans (one card / pp / tp x bf16 / int8 KV x l0 / l0-int8 x "
                "1 / 4 requests x 65536 / 262144) with no PLE bytes\n", plans);
  }
  // --- 16. Qwen4-35B-A3B (q4m's widths, from its config) - every mode, pass and KV form, 1 / 2 / 4 requests -----------
  // at the auto floor (65536) and the longest context that keeps every card an expert cache, up to the trained 1M: the
  // plan builds, the pool holds one request's KV at the cap on each device, and with the tier it fits the cards
  {
    std::string types;
    for (uint32_t l = 0; l < 40; ++l) types += std::string(l ? "," : "") + (l % 4 == 3 ? "\"full_attention\"" : "\"linear_attention\"");
    const std::string cfg =
        R"({"architectures":["Qwen4MoeForConditionalGeneration"],"model_type":"qwen4_moe","text_config":{"model_type":"qwen4_moe_text","hidden_size":2048,"hc_count":4,)"
        R"("hc_lowrank":256,"vocab_size":248320,"max_position_embeddings":1048576,"linear_num_key_heads":16,)"
        R"("linear_num_value_heads":32,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,)"
        R"("num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"indexer_n_heads":4,"indexer_head_dim":128,)"
        R"("indexer_budget":2048,"indexer_compress_ratio":4,"indexer_kv_heads":1,"hidden_act":"silu",)"
        R"("output_gate_type":"sigmoid","num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,)"
        R"("shared_expert_intermediate_size":512,"ple_layer_ids":[2],"ngram_size":3,"heads_per_ngram":8,)"
        R"("ple_embed_dim":2048,"ple_conv_kernel_size":4,"make_ngram_vocab_size_divisible_by":512,)"
        R"("ngram_vocab_size_base":10000000,"eos_token_id":248044,"mtp_num_hidden_layers":1,"num_hidden_layers":40,)"
        R"("rms_norm_eps":1e-06,"full_attention_interval":4,"rope_parameters":{"partial_rotary_factor":0.25,)"
        R"("rope_theta":10000000,"rope_type":"default"},"layer_types":[)" + types + "]}}";
    const Qwen4ExpDesc m = model::qwen4exp_desc(common::json::parse(cfg), ours.forms);
    CHECK(m.name == "qwen4-35b-a3b" && m.layers == 40 && m.trained_max_len == 1048576u);
    CHECK(kernels::qwen4exp::shapes_of(m) == &kernels::qwen4exp::kQwen4Moe);
    size_t cases = 0;
    uint32_t longest_seen = 0;
    for (const int mode : {0, 1, 2})   // one card, pp, tp
      for (const bool pf_int8 : {false, true})
        for (const bool kv8 : {false, true})
          for (const uint32_t n : {1u, 2u, 4u, 8u}) {
            if (n > rq::max_seqs(mode == 0 ? 1 : 2)) continue;   // 4 a card
            Qwen4ExpDesc d = m;
            d.pf_int8 = pf_int8;
            d.kv8 = kv8;
            d.seqs = n;
            const auto place = [&](uint32_t L) {
              return mode == 2   ? Q4Placement::tp2(d, model::Q4TpEnds::Split)
                     : mode == 0 ? Q4Placement::one(d)
                                 : Q4Placement::two(d, rq::pp_split(d, L, true, true, true).split);
            };
            const auto budget = [&](const Q4Placement& pl, uint32_t L) {
              return mode == 2 ? rq::tp_expert_budget(d, pl, L, true, true, true, caps, kReserve)
                               : rq::expert_budget(d, pl, L, true, true, true, caps, kReserve);
            };
            uint32_t longest = 65536;
            for (uint32_t L = 131072; L <= d.trained_max_len; L *= 2) {
              try {
                const rq::ExpertBudget b = budget(place(L), L);
                if (b.cache[0] == 0 || (b.devices == 2 && b.cache[1] == 0)) break;
              } catch (const std::exception&) {
                break;
              }
              longest = L;
            }
            longest_seen = std::max(longest_seen, longest);
            // --max-len auto keeps every routed expert on the cards (a host expert on PCIe 3.0 costs far more than
            // auto's 1 % slack): the residency bound reaches the floor, and at it the chunk the plan takes leaves no
            // expert in host memory (tp with 4 requests at 1M left 80 expert halves of card 1 there)
            {
              const auto at_rows = [&](uint32_t L, uint32_t rows) {
                return mode == 2 ? rq::tp_expert_budget(d, place(L), L, true, true, true, caps, kReserve, rows)
                                 : rq::expert_budget(d, place(L), L, true, true, true, caps, kReserve, rows);
              };
              const uint32_t R = rq::auto_resident_len(d, 65536, d.trained_max_len,
                                                       [&](uint32_t L) { return at_rows(L, rq::kPfCWide); }, mode == 2);
              CHECK(R >= 65536u);
              const rq::PfChunkChoice ch =
                  mode == 2 ? rq::tp_chunk_choice(d, R, [&](uint32_t rows) { return at_rows(R, rows); },
                                                  [](const rq::ExpertBudget&) { return true; }, nullptr, rq::kPfCWide)
                            : rq::pf_chunk_choice(d, at_rows(R, rq::kPfC), at_rows(R, rq::kPfCWide), nullptr, false);
              CHECK_EQ(ch.rows, rq::kPfCWide);
              CHECK(rq::all_resident(d, at_rows(R, ch.rows), mode == 2));
              if (R < d.trained_max_len) CHECK(!rq::all_resident(d, at_rows(2 * R, rq::kPfCWide), mode == 2));
              std::printf("auto residency: Qwen4-35B-A3B %s, %u request(s), %s, kv %s: every expert resident up to %u "
                          "(chunk %u)\n", mode == 0 ? "one card" : mode == 1 ? "pp" : "tp", n,
                          pf_int8 ? "l0-int8" : "l0", kv8 ? "int8" : "bf16", R, ch.rows);
            }
            for (const uint32_t L : {65536u, longest}) {
              const char* mn = mode == 0 ? "one card" : mode == 1 ? "pp" : "tp";
              const std::string what = std::format("Qwen4-35B-A3B {} request(s), {}, {}, kv {}, MTP at {}", n, mn,
                                                   pf_int8 ? "l0-int8" : "l0", kv8 ? "int8" : "bf16", L);
              try {
                const Q4Placement pl = place(L);
                const std::vector<rq::DevicePlan> pd =
                    mode == 2 ? rq::tp_plan(d, pl, L, true, true, false, true) : rq::plan(d, pl, L, true, true, false, true);
                CHECK_EQ(pd.size(), size_t(mode == 0 ? 1 : 2));
                if (n > 1)
                  for (uint32_t dev = 0; dev < pd.size(); ++dev) {
                    const Qwen4ExpDesc c = mode == 2 ? model::q4_tp_card(d, dev) : d;
                    const Q4Placement pc = mode == 2 ? Q4Placement::one(c) : pl;
                    const bool head = mode == 2 ? pl.holds_mtp(dev) : dev + 1 == pl.devices;
                    const rq::PoolSizes ps = rq::pool_sizes(c, pc, mode == 2 ? 0 : dev, L, head ? &d : nullptr);
                    CHECK(pd[dev].kv >= ps.kv + ps.idx_keys + (head ? ps.mtp_kv : 0));
                  }
                const rq::ExpertBudget b = budget(pl, L);
                if (mode == 2) {
                  std::vector<rq::DevicePlan> fit;
                  for (uint32_t r = 0; r < 2; ++r) {
                    std::vector<rq::DevicePlan> c{pd[r]};
                    rq::apply_tier(c, model::q4_tp_card(d, r), rq::tp_fill_tier(d, b, r, nullptr));
                    fit.push_back(c[0]);
                  }
                  CHECK(rq::fits(fit, caps, kReserve));
                } else {
                  std::vector<rq::DevicePlan> fit = pd;
                  rq::apply_tier(fit, d, rq::fill_tier(d, b, nullptr));
                  CHECK(rq::fits(fit, caps, kReserve));
                }
                ++cases;
              } catch (const std::exception& e) {
                std::fprintf(stderr, "planning refused (%s): %s\n", what.c_str(), e.what());
                CHECK(false);
              }
            }
          }
    std::printf("Qwen4-35B-A3B: %zu configurations (one card, pp, tp; l0 / l0-int8; kv bf16 / int8; 1, 2, 4 and 8 "
                "requests; 65536 and the longest auto, up to %u) planned and fit\n", cases, longest_seen);
    // four cards (--parallel replica-tp / replica-pp): N requests as two pairs, a pair planned as its two-card mode for
    // ceil(N / 2) - the 1, 2, 4 and 8 above, so every N in {1, 2, 4, 8, 16} is a planned configuration; N = 1 keeps
    // the second pair idle and 17 are refused
    for (const char* mode : {"replica-tp", "replica-pp"}) {
      cli::PipelineArgs args;
      cli::parse_parallel(mode, args);
      for (const uint32_t total : {1u, 2u, 4u, 8u, 2 * rq::kMaxSeqs}) {
        CHECK_EQ(cli::check_max_num_seqs(args, total, true), total);
        const uint32_t per_pair = cli::per_pair_requests(total, cli::pair_count(4));
        CHECK(per_pair == 1 || per_pair == 2 || per_pair == 4 || per_pair == 8);
        CHECK(per_pair <= rq::max_seqs(2));
      }
    }
    {
      cli::PipelineArgs args;
      cli::parse_parallel("replica-tp", args);
      bool refused = false;
      try {
        cli::check_slot_limit(args, 2 * rq::kMaxSeqs + 1, 4);
      } catch (const std::runtime_error&) {
        refused = true;
      }
      CHECK(refused);
    }
    // its DFlash 2 drafter (RadixArk/Qwen4-35B-A3B-Dflash2, int8 at load) - one card (replica: one card's plan a
    // card), pp and tp, 1, 2 and 4 requests (a drafter session a further request): every pass and KV form at 65536 and
    // the longest auto, the plan carries the drafter (and its sessions) and fits with the tier
    model::DFlashDesc qd;
    qd.version = 2;
    qd.layers = 5;
    qd.hidden = 2048;
    qd.q_heads = 16;
    qd.kv_heads = 2;
    qd.head_dim = 128;
    qd.inter = 6144;
    qd.vocab = 248320;
    qd.block = 8;
    qd.mask_id = 248077;
    qd.taps = {19, 23, 27, 31, 35};
    qd.window.assign(5, 2048);
    qd.causal.assign(5, true);
    qd.conv_group = 16;
    qd.conv_taps = 2;
    qd.sel_rank = 256;
    qd.sel_top_k = 16;
    qd.eps = 1e-6f;
    qd.theta = 1e7;
    model::check_qwen4_moe_dflash(qd);
    model::check_dflash_target(qd, {m.name, m.layers, m.hidden, m.vocab});
    const loader::DraftFormat i8 = loader::DraftFormat::Int8;
    size_t df_cases = 0;
    for (const int mode : {0, 1, 2})   // one card, pp, tp
      for (const bool pf_int8 : {false, true})
        for (const bool kv8 : {false, true})
          for (const uint32_t n : {1u, 2u, 4u, 8u}) {
            if (n > rq::max_seqs(mode == 0 ? 1 : 2)) continue;   // 4 a card
            Qwen4ExpDesc d = m;
            d.pf_int8 = pf_int8;
            d.kv8 = kv8;
            d.seqs = n;
            const bool tp = mode == 2;
            const auto place = [&](uint32_t L) {
              return tp          ? Q4Placement::tp2(d, model::Q4TpEnds::Split)
                     : mode == 0 ? Q4Placement::one(d)
                                 : Q4Placement::two(d, rq::pp_split(d, L, true, false, true, &qd, i8).split);
            };
            const auto budget = [&](const Q4Placement& pl, uint32_t L) {
              return tp ? rq::tp_expert_budget(d, pl, L, true, false, true, caps, kReserve, rq::kPfC, &qd, i8)
                        : rq::expert_budget(d, pl, L, true, false, true, caps, kReserve, rq::kPfC, &qd, i8);
            };
            uint32_t longest = 65536;
            for (uint32_t L = 131072; L <= d.trained_max_len; L *= 2) {
              try {
                const rq::ExpertBudget b = budget(place(L), L);
                if (b.cache[0] == 0 || (b.devices == 2 && b.cache[1] == 0)) break;
              } catch (const std::exception&) {
                break;
              }
              longest = L;
            }
            for (const uint32_t L : {65536u, longest}) {
              const char* mn = mode == 0 ? "one card" : mode == 1 ? "pp" : "tp";
              const std::string what = std::format("Qwen4-35B-A3B {} request(s), {}, {}, kv {}, DFlash at {}", n, mn,
                                                   pf_int8 ? "l0-int8" : "l0", kv8 ? "int8" : "bf16", L);
              try {
                const Q4Placement pl = place(L);
                const std::vector<rq::DevicePlan> pd =
                    tp ? rq::tp_plan(d, pl, L, true, false, false, true, rq::kPfC, &qd, i8)
                       : rq::plan(d, pl, L, true, false, false, true, rq::kPfC, &qd, i8);
                CHECK_EQ(pd.size(), size_t(mode == 0 ? 1 : 2));
                size_t drafter = 0;
                for (const rq::DevicePlan& p : pd) {
                  CHECK(!p.mtp);
                  drafter += p.drafter;
                }
                CHECK(drafter >= rq::dflash_plan_bytes(qd, d.hidden, d.vocab, L, i8) +
                                     (n > 1 ? rq::dflash_seqs_bytes(qd, d.hidden, d.vocab, L, i8, n) : 0));
                if (n > 1 && !tp)   // one card and pp: a group's shared 16 rows' stage beside every request's 8 rows
                  for (const rq::DevicePlan& p : pd)
                    CHECK(p.scratch >= n * rq::scratch_sizes(d, L, rq::kDfRows).total() +
                                           (n > 4 ? 2 : 1) * rq::scratch_sizes(d, L, rq::kWideRows).total());
                if (n > 1 && tp)   // tp: a group's row card at 16 rows (past 4 requests two groups) beside every request's
                  for (const rq::DevicePlan& p : pd)
                    CHECK(p.scratch >= (n + (n > 4 ? 2 : 1)) *
                                           rq::scratch_sizes(model::q4_tp_card(d, p.device), L, rq::kWideRows).total());
                const rq::ExpertBudget b = budget(pl, L);
                std::vector<rq::DevicePlan> fit;
                if (tp) {
                  for (uint32_t r = 0; r < 2; ++r) {
                    std::vector<rq::DevicePlan> c{pd[r]};
                    rq::apply_tier(c, model::q4_tp_card(d, r), rq::tp_fill_tier(d, b, r, nullptr));
                    fit.push_back(c[0]);
                  }
                } else {
                  fit = pd;
                  rq::apply_tier(fit, d, rq::fill_tier(d, b, nullptr));
                }
                CHECK(rq::fits(fit, caps, kReserve));
                ++df_cases;
              } catch (const std::exception& e) {
                std::fprintf(stderr, "planning refused (%s): %s\n", what.c_str(), e.what());
                CHECK(false);
              }
            }
          }
    std::printf("Qwen4-35B-A3B with its DFlash 2 drafter: %zu configurations (one card, pp, tp; l0 / l0-int8; kv bf16 / "
                "int8; 1, 2, 4 and 8 requests; 65536 and the longest auto) planned and fit\n", df_cases);
    // --- 19. B70_QSA_BF16=1 (Qwen4ExpDesc::idx_bf16: the bf16 indexer, Qwen4-35B-A3B on one card): a key block is
    // 256 B, the plan's kv and a prefix snapshot grow by exactly the keys' bytes; one card x l0 / l0-int8 x kv bf16 /
    // int8 x 1, 2, 4 requests x the MTP head / the DFlash drafter x the vision tower's 1.2 GB off device 0 or not
    // (rq::less_vision, as section 17), at 65536 and the longest auto keeps an expert cache at: the plan builds and
    // fits with the tier; pp, tp and another model's shapes are refused naming the switch
    {
      Qwen4ExpDesc bf = m;
      bf.idx_bf16 = true;
      CHECK_EQ(rq::idx_key_slot_bytes(m), size_t(72));
      CHECK_EQ(rq::idx_key_slot_bytes(bf), size_t(256));
      const size_t qsa = m.qsa_before(m.layers), extra = 256 - 72;
      CHECK_EQ(qsa, size_t(10));
      CHECK_EQ(rq::kv_bytes_per_pos(bf) - rq::kv_bytes_per_pos(m), qsa * extra / m.idx_compress);
      const uint32_t L = 262144, blocks = L / m.idx_compress;
      const auto at = [&](const Qwen4ExpDesc& d) {
        return rq::plan(d, Q4Placement::one(d), L, true, false, false, true, rq::kPfC, &qd, i8)[0];
      };
      const rq::DevicePlan p0 = at(m), p1 = at(bf);
      CHECK_EQ(p1.kv - p0.kv, qsa * blocks * extra);
      CHECK_EQ(p1.total() - p0.total(), qsa * blocks * extra);
      CHECK_EQ(rq::kv_snapshot_bytes(bf, 0, L, false) - rq::kv_snapshot_bytes(m, 0, L, false), qsa * blocks * extra);
      // the disk tier keys the indexer form apart (rq::disk_identity in DiskConfig::model); switched off, as it was
      CHECK(rq::disk_identity(m).empty());
      CHECK(rq::disk_identity(bf) == " indexer bf16");
      std::printf("B70_QSA_BF16: a key block 256 B (int4: 72), %zu B a position more; at %u positions on one card with "
                  "the drafter the plan's kv %zu -> %zu B (+%zu B), total %zu -> %zu B\n",
                  qsa * extra / m.idx_compress, L, p0.kv, p1.kv, p1.kv - p0.kv, p0.total(), p1.total());
      throws_naming("B70_QSA_BF16=1", [&] { rq::plan(bf, Q4Placement::two(bf, bf.layers / 2), 65536, true, true); });
      throws_naming("B70_QSA_BF16=1",
                    [&] { rq::tp_plan(bf, Q4Placement::tp2(bf, model::Q4TpEnds::Split), 65536, true, true); });
      Qwen4ExpDesc fn_bf = ours;
      fn_bf.idx_bf16 = true;
      throws_naming("Qwen4-35B-A3B's shapes only",
                    [&] { rq::plan(fn_bf, Q4Placement::one(fn_bf), 65536, true, true); });
      size_t bf_cases = 0;
      uint32_t bf_longest = 0;
      for (const size_t vision : {size_t(0), size_t(1200000000)})
        for (const bool dflash : {false, true})
          for (const bool pf_int8 : {false, true})
            for (const bool kv8 : {false, true})
              for (const uint32_t n : {1u, 2u, 4u}) {
                const std::array<size_t, runtime::kPpDevices> vcaps = rq::less_vision(caps, vision);
                Qwen4ExpDesc d = bf;
                d.pf_int8 = pf_int8;
                d.kv8 = kv8;
                d.seqs = n;
                const model::DFlashDesc* df = dflash ? &qd : nullptr;
                const auto budget = [&](uint32_t len) {
                  return rq::expert_budget(d, Q4Placement::one(d), len, true, !dflash, true, vcaps, kReserve, rq::kPfC,
                                           df, i8);
                };
                uint32_t longest = 65536;
                for (uint32_t len = 131072; len <= d.trained_max_len; len *= 2) {
                  try {
                    if (budget(len).cache[0] == 0) break;
                  } catch (const std::exception&) {
                    break;
                  }
                  longest = len;
                }
                bf_longest = std::max(bf_longest, longest);
                for (const uint32_t len : {65536u, longest}) {
                  const std::string what =
                      std::format("Qwen4-35B-A3B, B70_QSA_BF16=1, {} request(s), {}, kv {}, {}, tower {} B, at {}", n,
                                  pf_int8 ? "l0-int8" : "l0", kv8 ? "int8" : "bf16", dflash ? "DFlash" : "MTP", vision,
                                  len);
                  try {
                    std::vector<rq::DevicePlan> pd =
                        rq::plan(d, Q4Placement::one(d), len, true, !dflash, false, true, rq::kPfC, df, i8);
                    if (n > 1) {
                      const rq::PoolSizes ps = rq::pool_sizes(d, Q4Placement::one(d), 0, len, dflash ? nullptr : &d);
                      CHECK(pd[0].kv >= ps.kv + ps.idx_keys + (dflash ? 0 : ps.mtp_kv));
                    }
                    rq::apply_tier(pd, d, rq::fill_tier(d, budget(len), nullptr));
                    CHECK(rq::fits(pd, vcaps, kReserve));
                    ++bf_cases;
                  } catch (const std::exception& e) {
                    std::fprintf(stderr, "planning refused (%s): %s\n", what.c_str(), e.what());
                    CHECK(false);
                  }
                }
              }
      std::printf("B70_QSA_BF16: %zu Qwen4-35B-A3B configurations (one card; l0 / l0-int8; kv bf16 / int8; 1, 2 and 4 "
                  "requests; MTP and DFlash; vision off and on; 65536 and the longest auto, up to %u) planned and fit; "
                  "pp, tp and Flash-Next refused\n", bf_cases, bf_longest);
    }
    // --- 20. bf16 dense projections and shared expert (palmfuture/Qwen4-35B-A3B-GPTQ-Int4: only the routed experts
    // int4): the planned weights carry the bf16 bytes; one card x the l0 pass x bf16 KV x 1, 2, 4 requests x the DFlash
    // drafter or no proposer x the vision tower off and on, at 65536 and the longest auto keeps an expert cache at: the
    // plan builds and fits with the tier. pp, tp, l0-int8, int8 KV, the MTP head and Flash-Next's shapes are refused
    // naming the forms; the disk tier keys them apart
    {
      Qwen4ExpDesc pf = m;
      pf.forms.dense = model::Q4Form::Bf16;
      pf.forms.shared = model::Q4Form::Bf16;
      const size_t w_int4 = loader::q4_device_weight_bytes(m, Q4Placement::one(m), 0, true, false);
      const size_t w_bf16 = loader::q4_device_weight_bytes(pf, Q4Placement::one(pf), 0, true, false);
      // each layer's bf16 qkv||z / q||gate||k||v, out_proj / o_proj and shared expert in place of the int4 tiles
      size_t gap = 0;
      for (uint32_t l = 0; l < m.layers; ++l) {
        const loader::Q4LayerBytes a = loader::q4_layer_bytes(m, l), b = loader::q4_layer_bytes(pf, l);
        CHECK(b.gdn_qkvz + b.qsa_qkvg > a.gdn_qkvz + a.qsa_qkvg && b.shared_gate_up > a.shared_gate_up);
        gap += (b.gdn_qkvz + b.gdn_out + b.qsa_qkvg + b.qsa_o + b.shared_gate_up + b.shared_down) -
               (a.gdn_qkvz + a.gdn_out + a.qsa_qkvg + a.qsa_o + a.shared_gate_up + a.shared_down);
      }
      CHECK_EQ(w_bf16 - w_int4, gap);
      CHECK(rq::disk_identity(m).empty());
      CHECK(rq::disk_identity(pf) == " dense bf16 shared bf16");
      // the lists' launch counts the capture checks: the bf16 shared expert runs q4_moe.cl's per-row block in the 8-
      // and 16-row lists (no union plan / finish: 2 a layer fewer); decode and the 2..4-row verifies are unchanged
      // (gemv_bf16 for gemv / gemm_sm, the per-row MoE's two for the union read's two); the prompt pass adds the shared
      // expert's gate||up slab + SiLU GEMM and down's two slab + GEMM pairs (6 a layer)
      {
        const Q4Placement o1 = Q4Placement::one(m), op = Q4Placement::one(pf);
        CHECK_EQ(rq::device_launches(pf, op, 0), rq::device_launches(m, o1, 0));
        for (uint32_t M = 1; M <= rq::kVerifyRows; ++M)
          CHECK_EQ(rq::verify_device_launches(pf, op, 0, M), rq::verify_device_launches(m, o1, 0, M));
        for (const uint32_t M : {5u, 6u, 7u, 8u, uint32_t(rq::kWideRows)})
          for (const bool head : {false, true})
            CHECK_EQ(rq::wide_device_launches(pf, op, 0, M, head) + 2 * m.layers,
                     rq::wide_device_launches(m, o1, 0, M, head));
        for (const uint32_t C : {64u, 2048u, 4096u})
          CHECK_EQ(rq::prefill_device_launches(pf, op, 0, 0, C, false, false),
                   rq::prefill_device_launches(m, o1, 0, 0, C, false, false) + 6 * m.layers);
      }
      std::printf("bf16 dense and shared (palmfuture): one card's weights %zu -> %zu B (+%zu B)\n", w_int4, w_bf16,
                  w_bf16 - w_int4);
      throws_naming("--parallel 1", [&] { rq::plan(pf, Q4Placement::two(pf, pf.layers / 2), 65536, true, false); });
      throws_naming("--parallel 1",
                    [&] { rq::tp_plan(pf, Q4Placement::tp2(pf, model::Q4TpEnds::Split), 65536, true, false); });
      throws_naming("--spec dflash", [&] { rq::plan(pf, Q4Placement::one(pf), 65536, true, true); });
      {
        Qwen4ExpDesc x = pf;
        x.pf_int8 = true;
        throws_naming("--prefill-backend l0", [&] { rq::plan(x, Q4Placement::one(x), 65536, true, false); });
        x = pf;
        x.kv8 = true;
        throws_naming("--kv-cache bf16", [&] { rq::plan(x, Q4Placement::one(x), 65536, true, false); });
        Qwen4ExpDesc fn_pf = ours;
        fn_pf.forms = pf.forms;
        throws_naming("Qwen4-35B-A3B's shapes only",
                      [&] { rq::plan(fn_pf, Q4Placement::one(fn_pf), 65536, true, false); });
      }
      size_t pf_cases = 0;
      uint32_t pf_longest = 0;
      for (const size_t vision : {size_t(0), size_t(1200000000)})
        for (const bool dflash : {false, true})
          for (const uint32_t n : {1u, 2u, 4u}) {
            const std::array<size_t, runtime::kPpDevices> vcaps = rq::less_vision(caps, vision);
            Qwen4ExpDesc d = pf;
            d.seqs = n;
            const model::DFlashDesc* df = dflash ? &qd : nullptr;
            const auto budget = [&](uint32_t len, uint32_t rows) {
              return rq::expert_budget(d, Q4Placement::one(d), len, true, false, true, vcaps, kReserve, rows, df, i8);
            };
            uint32_t longest = 65536;
            for (uint32_t len = 131072; len <= d.trained_max_len; len *= 2) {
              try {
                if (budget(len, rq::kPfC).cache[0] == 0) break;
              } catch (const std::exception&) {
                break;
              }
              longest = len;
            }
            pf_longest = std::max(pf_longest, longest);
            for (const uint32_t len : {65536u, longest}) {
              const std::string what =
                  std::format("Qwen4-35B-A3B bf16 dense and shared, {} request(s), {}, tower {} B, at {}", n,
                              dflash ? "DFlash" : "no proposer", vision, len);
              try {
                std::vector<rq::DevicePlan> pd =
                    rq::plan(d, Q4Placement::one(d), len, true, false, false, true, rq::kPfC, df, i8);
                rq::apply_tier(pd, d, rq::fill_tier(d, budget(len, rq::kPfC), nullptr));
                CHECK(rq::fits(pd, vcaps, kReserve));
                ++pf_cases;
              } catch (const std::exception& e) {
                std::fprintf(stderr, "planning refused (%s): %s\n", what.c_str(), e.what());
                CHECK(false);
              }
            }
            // the live configuration: what --max-len auto keeps resident, and the plan at 262144
            if (vision && dflash && n == 4) {
              const uint32_t R = rq::auto_resident_len(d, 65536, d.trained_max_len,
                                                       [&](uint32_t len) { return budget(len, rq::kPfCWide); }, false);
              const uint32_t R0 = rq::auto_resident_len(
                  m, 65536, m.trained_max_len,
                  [&](uint32_t len) {
                    Qwen4ExpDesc u = m;
                    u.seqs = n;
                    return rq::expert_budget(u, Q4Placement::one(u), len, true, false, true, vcaps, kReserve,
                                             rq::kPfCWide, df, i8);
                  },
                  false);
              std::vector<rq::DevicePlan> p262 =
                  rq::plan(d, Q4Placement::one(d), 262144, true, false, false, true, rq::kPfC, df, i8);
              const rq::ExpertBudget b262 = budget(262144, rq::kPfC);
              rq::apply_tier(p262, d, rq::fill_tier(d, b262, nullptr));
              std::printf("bf16 dense and shared, one card, DFlash 2, 4 requests, vision 1.2 GB: every expert "
                          "resident up to %u (the int4 export: %u); at 262144 the plan %zu B (weights %zu, kv %zu), "
                          "%u of %u experts in VRAM, fits %d\n", R, R0, p262[0].total(), p262[0].weights, p262[0].kv,
                          p262[0].vram_experts, p262[0].routed_experts, int(rq::fits(p262, vcaps, kReserve)));
            }
          }
      std::printf("bf16 dense and shared: %zu Qwen4-35B-A3B configurations (one card; l0; kv bf16; 1, 2 and 4 "
                  "requests; DFlash or none; vision off and on; 65536 and the longest auto, up to %u) planned and fit; "
                  "pp, tp, l0-int8, int8 KV, the MTP head and Flash-Next refused\n", pf_cases, pf_longest);
    }
  }
  // --- 17. The vision tower's bytes on device 0 (Qwen4-35B-A3B's images) - every mode, pass and KV form ---------------
  // 1.2 GB (the tower's weights + scratch) come off device 0 (rq::less_vision) before the KV, the expert cache and the
  // prompt scratch are sized, and pp's split moves layers to device 1 for them: at 65536 and at the longest context
  // that still keeps every card an expert cache the plan builds and fits. The longest context without the tower can
  // lose positions to it; the planner's own search gives how many, per mode (the largest loss over the combinations)
  {
    std::string types;
    for (uint32_t l = 0; l < 40; ++l) types += std::string(l ? ",": "") + (l % 4 == 3 ? "\"full_attention\"" : "\"linear_attention\"");
    const std::string cfg =
        R"({"architectures":["Qwen4MoeForConditionalGeneration"],"model_type":"qwen4_moe","text_config":{"model_type":"qwen4_moe_text","hidden_size":2048,"hc_count":4,)"
        R"("hc_lowrank":256,"vocab_size":248320,"max_position_embeddings":1048576,"linear_num_key_heads":16,)"
        R"("linear_num_value_heads":32,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,)"
        R"("num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"indexer_n_heads":4,"indexer_head_dim":128,)"
        R"("indexer_budget":2048,"indexer_compress_ratio":4,"indexer_kv_heads":1,"hidden_act":"silu",)"
        R"("output_gate_type":"sigmoid","num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,)"
        R"("shared_expert_intermediate_size":512,"ple_layer_ids":[2],"ngram_size":3,"heads_per_ngram":8,)"
        R"("ple_embed_dim":2048,"ple_conv_kernel_size":4,"make_ngram_vocab_size_divisible_by":512,)"
        R"("ngram_vocab_size_base":10000000,"eos_token_id":248044,"mtp_num_hidden_layers":1,"num_hidden_layers":40,)"
        R"("rms_norm_eps":1e-06,"full_attention_interval":4,"rope_parameters":{"partial_rotary_factor":0.25,)"
        R"("rope_theta":10000000,"rope_type":"default"},"layer_types":[)" + types + "]}}";
    const Qwen4ExpDesc m = model::qwen4exp_desc(common::json::parse(cfg), ours.forms);
    constexpr size_t kVision = 1200000000ull;
    const std::array<size_t, runtime::kPpDevices> vcaps = rq::less_vision(caps, kVision);
    CHECK_EQ(vcaps[0], caps[0] - kVision);
    CHECK_EQ(vcaps[1], caps[1]);
    CHECK_EQ(rq::less_vision(caps, caps[0] + 1)[0], size_t(0));
    size_t cases = 0;
    uint32_t lost_seen[3] = {0, 0, 0};   // the most positions the tower costs, per mode
    uint32_t lost_least[3] = {~0u, ~0u, ~0u};   // the fewest
    uint32_t auto_cases[3] = {0, 0, 0}, auto_cut[3] = {0, 0, 0}, auto_lost[3] = {0, 0, 0};   // --max-len auto, one card and pp
    uint32_t longest_seen = 0;
    for (const int mode : {0, 1, 2})
      for (const bool pf_int8 : {false, true})
        for (const bool kv8 : {false, true})
          for (const uint32_t n : {1u, 2u, 4u}) {
            Qwen4ExpDesc d = m;
            d.pf_int8 = pf_int8;
            d.kv8 = kv8;
            d.seqs = n;
            const auto place = [&](uint32_t L, size_t vision) {
              return mode == 2   ? Q4Placement::tp2(d, model::Q4TpEnds::Split)
                     : mode == 0 ? Q4Placement::one(d)
                                 : Q4Placement::two(d, rq::pp_split(d, L, true, true, true, nullptr,
                                                                    loader::DraftFormat::Int8, vision).split);
            };
            const auto budget = [&](const Q4Placement& pl, uint32_t L, size_t vision) {
              const auto c = rq::less_vision(caps, vision);
              return mode == 2 ? rq::tp_expert_budget(d, pl, L, true, true, true, c, kReserve)
                               : rq::expert_budget(d, pl, L, true, true, true, c, kReserve);
            };
            const auto longest_at = [&](size_t vision) {
              uint32_t longest = 65536;
              for (uint32_t L = 131072; L <= d.trained_max_len; L *= 2) {
                try {
                  const rq::ExpertBudget b = budget(place(L, vision), L, vision);
                  if (b.cache[0] == 0 || (b.devices == 2 && b.cache[1] == 0)) break;
                } catch (const std::exception&) {
                  break;
                }
                longest = L;
              }
              return longest;
            };
            const uint32_t without = longest_at(0), with = longest_at(kVision);
            longest_seen = std::max(longest_seen, without);
            // the exact longest context (steps of 4096) that keeps every card an expert cache, with and without the tower
            const auto exact = [&](size_t vision) {
              const auto ok = [&](uint32_t L) {
                try {
                  const rq::ExpertBudget b = budget(place(L, vision), L, vision);
                  return b.cache[0] != 0 && (b.devices != 2 || b.cache[1] != 0);
                } catch (const std::exception&) {
                  return false;
                }
              };
              uint32_t lo = 65536 / 4096, hi = d.trained_max_len / 4096 + 1;   // ok(lo * 4096), not ok(hi * 4096)
              while (hi - lo > 1) {
                const uint32_t mid = (lo + hi) / 2;
                (ok(mid * 4096) ? lo : hi) = mid;
              }
              return lo * 4096;
            };
            const uint32_t lost = exact(0) - exact(kVision);
            lost_seen[mode] = std::max(lost_seen[mode], lost);
            lost_least[mode] = std::min(lost_least[mode], lost);
            // b70-serve's --max-len auto (cli::qwen4exp::settle's rule, one card and pp): the longest of 65536 * 2^k whose
            // plan fits and whose projected decode stays within 1% of 65536's, with and without the tower
            if (mode != 2) {
              const auto auto_len = [&](size_t vision) {
                const auto c = rq::less_vision(caps, vision);
                const std::vector<uint32_t> none;
                const auto tier_at = [&](uint32_t L, rq::ExpertBudget& b) {
                  b = rq::expert_budget(d, place(L, vision), L, true, true, true, c, kReserve);
                  return rq::fill_tier(d, b, nullptr);
                };
                rq::ExpertBudget b;
                const rq::ExpertTier first = tier_at(65536, b);
                const double t0 = rq::tier_decode_ms(b, first, none, false);
                uint32_t best = 65536;
                for (uint32_t L = 65536; L <= d.trained_max_len; L *= 2) {
                  const rq::ExpertTier t = tier_at(L, b);
                  std::vector<rq::DevicePlan> pl = rq::plan(d, place(L, vision), L, true, true, false, true);
                  rq::apply_tier(pl, d, t);
                  if (!rq::fits(pl, c, kReserve) || rq::tier_decode_ms(b, t, none, false) > 1.01 * t0) break;
                  best = L;
                }
                return best;
              };
              const uint32_t a0 = auto_len(0), a1 = auto_len(kVision);
              auto_cases[mode] += 1;
              auto_cut[mode] += a1 < a0;
              auto_lost[mode] = std::max(auto_lost[mode], a0 - a1);
            }
            for (const uint32_t L : {65536u, with}) {
              const char* mn = mode == 0 ? "one card" : mode == 1 ? "pp" : "tp";
              const std::string what = std::format("Qwen4-35B-A3B {} request(s), {}, {}, kv {}, tower {} B, at {}", n, mn,
                                                   pf_int8 ? "l0-int8" : "l0", kv8 ? "int8" : "bf16", kVision, L);
              try {
                const Q4Placement pl = place(L, kVision);
                const std::vector<rq::DevicePlan> pd =
                    mode == 2 ? rq::tp_plan(d, pl, L, true, true, false, true) : rq::plan(d, pl, L, true, true, false, true);
                CHECK_EQ(pd.size(), size_t(mode == 0 ? 1 : 2));
                const rq::ExpertBudget b = budget(pl, L, kVision);
                if (mode == 2) {
                  std::vector<rq::DevicePlan> fit;
                  for (uint32_t r = 0; r < 2; ++r) {
                    std::vector<rq::DevicePlan> c{pd[r]};
                    rq::apply_tier(c, model::q4_tp_card(d, r), rq::tp_fill_tier(d, b, r, nullptr));
                    fit.push_back(c[0]);
                  }
                  CHECK(rq::fits(fit, vcaps, kReserve));
                } else {
                  std::vector<rq::DevicePlan> fit = pd;
                  rq::apply_tier(fit, d, rq::fill_tier(d, b, nullptr));
                  CHECK(rq::fits(fit, vcaps, kReserve));
                }
                ++cases;
              } catch (const std::exception& e) {
                std::fprintf(stderr, "planning refused (%s): %s\n", what.c_str(), e.what());
                CHECK(false);
              }
            }
          }
    std::printf("Qwen4-35B-A3B with 1.2 GB of vision tower on device 0: %zu configurations planned and fit; the longest "
                "context that keeps every card an expert cache (up to %u) loses %u to %u positions on one card, %u to %u under "
                "pp, %u to %u under tp (over the pass, KV form and request count)\n",
                cases, longest_seen, lost_least[0], lost_seen[0], lost_least[1], lost_seen[1], lost_least[2], lost_seen[2]);
    std::printf("  --max-len auto (the longest of 65536 * 2^k whose plan fits and whose projected decode stays within 1%% of "
                "65536's): the tower shortens it in %u of %u combinations on one card (by up to %u positions), %u of %u under "
                "pp (by up to %u)\n",
                auto_cut[0], auto_cases[0], auto_lost[0], auto_cut[1], auto_cases[1], auto_lost[1]);
  }
  // --- 18. The vision tower's bytes on device 0 (Flash-Next's images) - every mode, pass, KV form, proposer ----------
  // The tower is the same one as Qwen4-35B-A3B's at Flash-Next's text width (out_hidden 2560) and --vision-max-pixels'
  // default 4,194,304 pixels: its weights + scratch come off device 0 (rq::less_vision) before the KV, the expert tier
  // and the prompt scratch are sized, and pp's split moves layers to device 1 for them. The whole model (tp, pp) with
  // its routed experts partly in host memory: the tower's VRAM moves experts to the host tier, and the longest context
  // that keeps every card an expert cache can shrink. One card (--layers auto) has every expert resident: the tower
  // takes layers. The default (65536) and the longest context, with the MTP head and the DFlash drafter, 1 / 2 / 4
  // requests (pp and tp), l0 / l0-int8, kv bf16 / int8: every plan builds and fits what the tower leaves.
  {
    runtime::vision::VisionDesc vd;
    vd.out_hidden = ours.hidden;
    const uint32_t patches = 4194304 / (vd.patch * vd.patch);
    const size_t kTower = runtime::vision::weight_bytes(vd) + runtime::vision::scratch_bytes(vd, patches);
    const std::array<size_t, runtime::kPpDevices> vcaps = rq::less_vision(caps, kTower);
    CHECK(vcaps[0] == caps[0] - kTower && vcaps[1] == caps[1] && kTower > 1000000000ull && kTower < 2000000000ull);
    const model::DFlashDesc dd = flash_next_drafter(ours);
    const loader::DraftFormat i4 = loader::DraftFormat::Int4G64;
    // per mode (one card, pp, tp), over the pass, KV form, request count and proposer: the experts a layer on card 0 /
    // card 1 the tower moves to the host tier (the largest, at 65536 and at the longest), the projected decode it adds
    // (ms a token), the longest context's loss, --max-len auto's, and (one card) the layers and context it takes; the
    // plain run's (l0, kv bf16, one request, MTP) residents a layer and decode, without the tower and with it
    struct Stat {
      uint32_t moved[2][2] = {{0, 0}, {0, 0}}, lost_lo = ~0u, lost_hi = 0, auto_cut = 0, auto_cases = 0, auto_lost = 0;
      double ms_add[2] = {0, 0};
      uint32_t n_without = 0, n_with = 0, len_lost = 0, layers_cut = 0, layers_lost = 0;
      size_t cases = 0;
      uint32_t plain_n[2] = {0, 0}, plain_len[2] = {0, 0}, plain_r[2][2][2] = {};   // [without, with]; [at][card][..]
      double plain_ms[2][2] = {};                                                    // [at][without, with]
    } st[3];
    for (const int mode : {0, 1, 2})   // 0 one card (--layers auto), 1 pp, 2 tp
      for (const bool pf_int8 : {false, true})
        for (const bool kv8 : {false, true})
          for (const bool dflash : {false, true})
            for (const uint32_t n : {1u, 2u, 4u}) {
              if (mode == 0 && n > 1) continue;   // --max-num-seqs above 1 is pp and tp
              Qwen4ExpDesc d = ours;
              d.pf_int8 = pf_int8;
              d.kv8 = kv8;
              d.seqs = n;
              const bool mtp = !dflash;
              const model::DFlashDesc* df = dflash ? &dd : nullptr;
              const char* mn = mode == 0 ? "one card" : mode == 1 ? "pp" : "tp";
              const std::string what = std::format("{} request(s), {}, {}, kv {}, {}, tower {} B", n, mn,
                                                   pf_int8 ? "l0-int8" : "l0", kv8 ? "int8" : "bf16",
                                                   dflash ? "DFlash" : "MTP", kTower);
              Stat& s = st[mode];
              try {
                if (mode == 0) {   // --layers auto's N at the smallest auto context, then --max-len auto for it
                  const auto layers_at = [&](size_t vision) {
                    const size_t card = rq::less_vision(caps, vision)[0];
                    return rq::layers_that_fit(d, 1, runtime::kMinAutoMaxLen, true, mtp, card, kReserve, true, df, i4);
                  };
                  const uint32_t n0 = layers_at(0), n1 = layers_at(kTower);
                  CHECK(n1 > 0 && n1 <= n0);
                  const auto longest = [&](uint32_t layers, const std::array<size_t, runtime::kPpDevices>& c) {
                    const Qwen4ExpDesc t = rq::truncated(d, layers);
                    return rq::max_len_that_fits(t, Q4Placement::one(t), true, mtp, c, kReserve, d.trained_max_len,
                                                 true, df, i4);
                  };
                  const uint32_t len0 = longest(n0, caps), len1 = longest(n1, vcaps);
                  CHECK(len1 > 0);
                  const auto one_card_plan = [&](const Qwen4ExpDesc& t, uint32_t L) {
                    return rq::plan(t, Q4Placement::one(t), L, true, mtp, false, true, rq::kPfC, df, i4);
                  };
                  for (const uint32_t L : {std::min(65536u, len1), len1})
                    CHECK(rq::fits(one_card_plan(rq::truncated(d, n1), L), vcaps, kReserve));
                  if (n1 < d.layers) {   // n1 is the largest N that fits what the tower leaves
                    const Qwen4ExpDesc more = rq::truncated(d, n1 + 1);
                    CHECK(!rq::fits(one_card_plan(more, runtime::kMinAutoMaxLen), vcaps, kReserve));
                  }
                  if (n1 < n0) {   // the N that fit without the tower is refused naming its layers
                    const Qwen4ExpDesc t0 = rq::truncated(d, n0);
                    throws_naming("layers [0, " + std::to_string(n0) + ")", [&] {
                      rq::require_fits(one_card_plan(t0, runtime::kMinAutoMaxLen), vcaps, kReserve);
                    });
                  }
                  ++s.cases;
                  if (!pf_int8 && !kv8 && mtp) {
                    s.plain_n[0] = n0;
                    s.plain_n[1] = n1;
                    s.plain_len[0] = len0;
                    s.plain_len[1] = len1;
                  }
                  s.layers_cut += n1 < n0;
                  s.layers_lost = std::max(s.layers_lost, n0 - n1);
                  s.len_lost = std::max(s.len_lost, len0 > len1 ? len0 - len1 : 0u);
                  s.n_without = std::max(s.n_without, n0);
                  s.n_with = std::max(s.n_with, n1);
                  continue;
                }
                const bool tp = mode == 2;
                const auto place = [&](uint32_t L, size_t vision) {
                  return tp ? Q4Placement::tp2(d, model::Q4TpEnds::Split)
                            : Q4Placement::two(d, rq::pp_split(d, L, true, mtp, true, df, i4, vision).split);
                };
                const auto budget = [&](const Q4Placement& pl, uint32_t L, size_t vision) {
                  const auto c = rq::less_vision(caps, vision);
                  return tp ? rq::tp_expert_budget(d, pl, L, true, mtp, true, c, kReserve, rq::kPfC, df, i4)
                            : rq::expert_budget(d, pl, L, true, mtp, true, c, kReserve, rq::kPfC, df, i4);
                };
                const auto tier = [&](const rq::ExpertBudget& b, uint32_t card) {
                  return tp ? rq::tp_fill_tier(d, b, card, nullptr) : rq::fill_tier(d, b, nullptr);
                };
                const auto has_cache = [&](const rq::ExpertBudget& b) {
                  return b.cache[0] != 0 && (b.devices != 2 || b.cache[1] != 0);
                };
                // the longest context (steps of 4096, up to the trained 262144) that keeps every card an expert cache
                const auto exact = [&](size_t vision) {
                  const auto ok = [&](uint32_t L) {
                    try {
                      return has_cache(budget(place(L, vision), L, vision));
                    } catch (const std::exception&) {
                      return false;
                    }
                  };
                  uint32_t lo = 65536 / 4096, hi = d.trained_max_len / 4096 + 1;
                  while (hi - lo > 1) {
                    const uint32_t mid = (lo + hi) / 2;
                    (ok(mid * 4096) ? lo : hi) = mid;
                  }
                  return lo * 4096;
                };
                const uint32_t lost = exact(0) - exact(kTower);
                s.lost_lo = std::min(s.lost_lo, lost);
                s.lost_hi = std::max(s.lost_hi, lost);
                // --max-len auto (settle's rule, host memory aside): the longest of 65536 * 2^k that keeps every card
                // an expert cache and whose projected decode stays within 1% of 65536's
                const auto auto_len = [&](size_t vision) {
                  const std::vector<uint32_t> none;
                  const bool cpu = !tp;
                  rq::ExpertBudget b = budget(place(65536, vision), 65536, vision);
                  const double t0 = rq::tier_decode_ms(b, tier(b, 0), none, cpu);
                  uint32_t best = 65536;
                  for (uint32_t L = 65536; L <= d.trained_max_len; L *= 2) {
                    b = budget(place(L, vision), L, vision);
                    if (!has_cache(b) || rq::tier_decode_ms(b, tier(b, 0), none, cpu) > 1.01 * t0) break;
                    best = L;
                  }
                  return best;
                };
                const uint32_t a0 = auto_len(0), a1 = auto_len(kTower);
                ++s.auto_cases;
                s.auto_cut += a1 < a0;
                s.auto_lost = std::max(s.auto_lost, a0 - a1);
                const uint32_t with = exact(kTower);
                uint32_t li = 0;
                for (const uint32_t L : {65536u, with}) {
                  const Q4Placement pl = place(L, kTower);
                  const std::vector<rq::DevicePlan> pd =
                      tp ? rq::tp_plan(d, pl, L, true, mtp, false, true, rq::kPfC, df, i4)
                         : rq::plan(d, pl, L, true, mtp, false, true, rq::kPfC, df, i4);
                  CHECK_EQ(pd.size(), size_t(2));
                  const rq::ExpertBudget b = budget(pl, L, kTower), b0 = budget(pl, L, 0);
                  const rq::ExpertBudget bn = budget(place(L, 0), L, 0);   // without the tower: its own split
                  CHECK_EQ(b.capacity[0], caps[0] - kTower);
                  CHECK_EQ(b.capacity[1], caps[1]);
                  CHECK(has_cache(b));
                  // with the tower the tier fits the cards; the tier sized without it (the same placement) does not
                  const auto apply = [&](const rq::ExpertBudget& bb) {
                    std::vector<rq::DevicePlan> fit = pd;
                    if (tp) {
                      for (uint32_t r = 0; r < 2; ++r) {
                        std::vector<rq::DevicePlan> c{pd[r]};
                        rq::apply_tier(c, model::q4_tp_card(d, r), rq::tp_fill_tier(d, bb, r, nullptr));
                        fit[r] = c[0];
                      }
                    } else {
                      rq::apply_tier(fit, d, rq::fill_tier(d, bb, nullptr));
                    }
                    return fit;
                  };
                  CHECK(rq::fits(apply(b), vcaps, kReserve));
                  if (b0.cache[0] > 0) CHECK(!rq::fits(apply(b0), vcaps, kReserve));
                  // the experts a layer resident on each card without the tower and with it (pp's split also moves
                  // layers to card 1, which then keeps fewer experts a layer too)
                  const std::vector<uint32_t> none;
                  for (uint32_t card = 0; card < 2; ++card) {
                    const uint32_t r0 = tier(bn, card).n_vram(tp ? 0 : bn.first[card]);
                    const uint32_t r1 = tier(b, card).n_vram(tp ? 0 : b.first[card]);
                    s.moved[li][card] = std::max(s.moved[li][card], r0 > r1 ? r0 - r1 : 0u);
                    if (!pf_int8 && !kv8 && mtp && n == 1) {
                      s.plain_r[li][card][0] = r0;
                      s.plain_r[li][card][1] = r1;
                    }
                  }
                  const double ms0 = rq::tier_decode_ms(bn, tier(bn, 0), none, !tp);
                  const double ms1 = rq::tier_decode_ms(b, tier(b, 0), none, !tp);
                  s.ms_add[li] = std::max(s.ms_add[li], ms1 - ms0);
                  if (!pf_int8 && !kv8 && mtp && n == 1) {
                    s.plain_ms[li][0] = ms0;
                    s.plain_ms[li][1] = ms1;
                  }
                  ++li;
                  ++s.cases;
                }
              } catch (const std::exception& e) {
                std::fprintf(stderr, "planning refused (%s): %s\n", what.c_str(), e.what());
                CHECK(false);
              }
            }
    std::printf("Flash-Next with the vision tower (%zu B: weights %zu + scratch %zu at %u patches) on device 0:\n",
                kTower, runtime::vision::weight_bytes(vd), runtime::vision::scratch_bytes(vd, patches), patches);
    std::printf("  one card, --layers auto at %u: %u layers without it, %u with (fewer in %u of %zu runs, by up "
                "to %u); --max-len auto for the layers: %u -> %u positions (l0, kv bf16, MTP), up to %u shorter\n",
                runtime::kMinAutoMaxLen, st[0].plain_n[0], st[0].plain_n[1], st[0].layers_cut, st[0].cases,
                st[0].layers_lost, st[0].plain_len[0], st[0].plain_len[1], st[0].len_lost);
    for (const int mode : {1, 2}) {
      const Stat& s = st[mode];
      std::printf("  %s: %zu plans fit; experts a layer moved to the host tier (most over the combinations, card 0 / "
                  "card 1): %u / %u at 65536, %u / %u at the longest; projected decode +%.2f / +%.2f ms a token\n",
                  mode == 1 ? "pp" : "tp", s.cases, s.moved[0][0], s.moved[0][1], s.moved[1][0], s.moved[1][1],
                  s.ms_add[0], s.ms_add[1]);
      for (const uint32_t li : {0u, 1u})
        std::printf("      l0, kv bf16, 1 request, MTP, at %s: experts a layer resident %u -> %u on card 0, %u -> %u "
                    "on card 1; projected decode %.2f -> %.2f ms a token\n", li ? "the longest" : "65536",
                    s.plain_r[li][0][0], s.plain_r[li][0][1], s.plain_r[li][1][0], s.plain_r[li][1][1],
                    s.plain_ms[li][0], s.plain_ms[li][1]);
      std::printf("      the longest context that keeps every card an expert cache loses %u to %u positions; "
                  "--max-len auto is shorter in %u of %u combinations (by up to %u)\n", s.lost_lo, s.lost_hi,
                  s.auto_cut, s.auto_cases, s.auto_lost);
    }
  }
  std::printf("qwen4exp_plan_test OK: N at 32768 = %u on one card, %u on two; the host PLE table "
              "%zu B (%.2f GB, bf16 scales) / %zu B (%.2f GB, f32); the full model refused without the expert tier\n",
              n_ours_1, n_ours_2, b16, b16 / 1e9, f32, f32 / 1e9);
  return 0;
}
