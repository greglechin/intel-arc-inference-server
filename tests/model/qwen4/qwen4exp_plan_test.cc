// The memory of Qwen4-35B-A3B and Qwen3.8-Flash-Next as device-free arithmetic (model/qwen4/sizes.h) and what a start does
// with it (model/qwen4/plan.h). Host only: descriptors in place of checkpoints, so every start here is planned without one.
//   1. the persistent sizes, the K/V pool of 1 to 16 requests, the decode's and the prompt pass's scratch, the rows and
//      the reach a list is recorded for;
//   2. the expert tier: what fills it, the placements a test asks for, a plan by bytes with it, its refusal;
//   3. a tensor-parallel card's half of a layer; the crossings' landings by rows and requests; the partial sums as int8;
//   4. a split chunk: a||b's rows inside the peer's, the selected rows once each, an int3 layer's block in two parts;
//   5. the prompt pass's widths a set of binaries takes;
//   6. a model without a PLE layer, the int8 experts' names;
//   7. a start of every model on one card and on two, l0 and l0-int8, K/V bf16 and int8, 1 to 16 requests, the MTP head
//      or a block drafter with trees, at 65,536 positions and at the most that fit: it is planned, never refused, and
//      every card holds what it plans; beside the vision tower too.
#include <algorithm>
#include <array>
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>

#include "check.h"
#include "common/json.h"
#include "fp32_operands_env.h"
#include "kernels/cards/kernels.h"
#include "kernels/embedding/kernels.h"
#include "kernels/linear/kernels.h"
#include "kernels/lists.h"
#include "kernels/shapes.h"
#include "kernels/sparse_attention/kernels.h"
#include "model/qwen4/card.h"
#include "model/qwen4/layout.h"
#include "model/qwen4/plan.h"
#include "model/qwen4/qwen4exp.h"
#include "model/qwen4/sizes.h"
#include "model/qwen_vision/tower.h"
#include "model/settings.h"
#include "mqb/blocks/control.h"
#include "mqb/fiber/tp_protocol.h"
#include "mqb/fiber/ubers_meer_fiber.h"
#include "mqb/prefill/gemm_l0.h"
#include "mqb/serve/memory_plan.h"

namespace {

namespace q4 = model::qwen4;
using model::Q4Placement;
using model::Qwen4ExpDesc;
using Bytes = std::array<size_t, model::kQ4TpCards>;

constexpr size_t kCard = 32530000000ull;   // an Arc Pro B70's memory as its driver names it
constexpr size_t kLeft = kCard - size_t(mqb::serve::kDefaultReserveGb * 1e9);   // ... less what a start leaves free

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

Qwen4ExpDesc moe_35b(uint32_t bits = 4) {   // Qwen4-35B-A3B, from its config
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
  model::Q4Forms forms = model::qwen4exp().forms;
  forms.bits = bits;
  return model::qwen4exp_desc(common::json::parse(cfg), forms);
}
Qwen4ExpDesc int3(Qwen4ExpDesc d) {   // every routed expert int3
  d.forms.routed_bits.assign(d.layers, 3);
  return d;
}
Qwen4ExpDesc dense_27b() {   // Qwen4's dense widths: no experts, no PLE layer
  Qwen4ExpDesc q = model::qwen4exp();
  q.model_type = "qwen4";
  q.name = "qwen4-27b";
  q.layers = 64;
  q.hidden = 5120;
  q.hc_low = 640;
  q.trained_max_len = 1048576;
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
  return q;
}

// Every list of a landing's rows fits it, and none of more rows.
void landing_case(const Qwen4ExpDesc& d) {
  const auto fits = [&](const q4::Landings& s, uint32_t M) {
    mqb::fiber::tp::require_landing(s.mixers, s.mixers_ctr, q4::tp_out_layout(d, M));
    if (M > q4::kVerifyRows) CHECK(size_t(M) * 2 * d.hidden * 4 <= s.experts);   // experts_step_table_finish_mail's box
  };
  for (const uint32_t M : {1u, 2u, 3u, 4u}) fits(q4::landings_of(d, q4::kVerifyRows), M);
  const std::array<uint32_t, 3> wide{q4::kWideRows, q4::kTpRows, q4::kTpRows64};
  for (const uint32_t rows : wide)
    for (const uint32_t M : {5u, 6u, 7u, 8u, 16u, 32u, 64u}) {
      if (M <= rows) fits(q4::landings_of(d, rows), M);
      else if (std::ranges::contains(wide, M))
        throws_naming(std::format("laid out for {} rows", M).c_str(), [&] { fits(q4::landings_of(d, rows), M); });
    }
  CHECK(q4::tp_out_layout(d, q4::kTpRows).total_words() <= q4::tp_out_layout(d, q4::kTpRows64).trailer(0, 0));
}

// tp's partial sums as int8 rows: on every chunk of Qwen4-35B-A3B's l0-int8 pass, on none of l0's or Flash-Next's,
// whatever the KV form; under the switch on every chunk of either model's l0-int8 pass and on l0's past 1024 rows;
// a fold slot holds the halves, the int8 rows, their scales and the sum apart; the binaries are bound
void check_i8_sums(const Qwen4ExpDesc& base) {
  for (const bool int8 : {false, true})
    for (const bool kv8 : {false, true})
      for (const uint32_t rows : {q4::kPfC, q4::kPfCWide, 8192u, q4::kPfCMax}) {
        Qwen4ExpDesc d = base;
        d.pf_int8 = int8;
        d.kv8 = kv8;
        const bool on = int8 && d.experts == 256;
        for (const uint32_t C : {1u, 160u, 1024u, 1025u, rows}) {
          CHECK_EQ(q4::tp_i8_sums(d, C), on);
          CHECK_EQ(q4::tp_i8_sums(model::q4_tp_card(d, 1), C), on);
          mqb::fiber::UbersMeerFiber::set_sums_flag(1);
          CHECK_EQ(q4::tp_i8_sums(d, C), int8 || C > 1024);
          mqb::fiber::UbersMeerFiber::set_sums_flag(0);
          CHECK(!q4::tp_i8_sums(d, C));
          mqb::fiber::UbersMeerFiber::set_sums_flag(-1);
        }
        const q4::TpI8Slot z = q4::tp_i8_slot(d, rows);
        const size_t row = size_t(rows) * d.hidden;
        const size_t slot = q4::pf_dev_sizes(d, q4::kTpCards, rows, false).fold / (q4::kTpPfChunks * 2);
        CHECK(z.half[0] == 0 && z.half[1] == 2 * row);   // where the bf16 halves lie without them
        const size_t part = q4::tp_i8_sum(d, rows).bytes();
        CHECK(part == row + row / 16);   // the values, then the scales
        CHECK(z.part[0] >= z.half[1] + 2 * row && z.part[1] >= z.part[0] + part && slot >= z.part[1] + part);
        const std::vector<std::string> v = kernels::tp_prefill_variants(d, true, rows);
        CHECK(std::count(v.begin(), v.end(), kernels::cards::pf_tp_i8_variant(d.hidden)) == 1);
      }
}

// --- 1. the sizes ---------------------------------------------------------------------------------------------------

void persistent_and_pool(const Qwen4ExpDesc& ours) {
  CHECK_EQ(q4::gdn_state_bytes_per_layer(ours), size_t(48) * 128 * 128 * 4);
  CHECK_EQ(q4::conv_ring_bytes_per_layer(ours), size_t(32) * 10240 * 2);   // 32 deep
  CHECK_EQ(q4::ple_state_bytes(ours), size_t(64) + size_t(16) * 10240 * 2);   // the 16-slot id and conv rings
  const Q4Placement one_card = Q4Placement::one(ours);
  const uint32_t most = 262144;
  const q4::PersistentSizes ps = q4::persistent_sizes(ours, one_card, most);
  CHECK_EQ(ps.gdn_state, size_t(36) * q4::gdn_state_bytes_per_layer(ours));
  CHECK_EQ(ps.ple, q4::ple_state_bytes(ours));
  CHECK_EQ(ps.control, sizeof(mqb::blocks::Control));
  const q4::PoolSizes pl = q4::pool_sizes(ours, one_card, most);
  CHECK_EQ(pl.kv, size_t(12) * most * 2048);
  CHECK_EQ(pl.idx_keys, size_t(12) * (most / 4) * 72);
  CHECK_EQ(pl.page_table, size_t(mqb::mnemosyne::kv_pages(most)) * 4);
  // the pool on each device: one request's K / V, scales and keys at the cap, shared page by page
  for (const bool kv8 : {false, true})
    for (const uint32_t n : {2u, 4u, 8u, 16u}) {
      Qwen4ExpDesc one = ours, pooled = ours;
      one.kv8 = pooled.kv8 = kv8;
      pooled.seqs = n;
      const uint32_t L = 65536;
      CHECK(model::pages_of(pooled.seqs) == model::Pages::Table && model::pages_of(one.seqs) == model::Pages::InOrder);
      CHECK_EQ(q4::pool_pages(pooled, L), mqb::mnemosyne::kv_pages(L));
      CHECK_EQ(q4::pool_pages(one, L), mqb::mnemosyne::kv_pages(L));
      CHECK_EQ(q4::pool_rows(pooled, L), L);
      Qwen4ExpDesc wide = pooled;   // a pool as large as asked
      wide.pool_pages = n * mqb::mnemosyne::kv_pages(L);
      CHECK_EQ(q4::pool_pages(wide, L), n * mqb::mnemosyne::kv_pages(L));
      const q4::PoolSizes many = q4::pool_sizes(pooled, one_card, L, &pooled), lone = q4::pool_sizes(one, one_card, L, &one);
      const q4::PersistentSizes flat = q4::persistent_sizes(one, one_card, L), own = q4::persistent_sizes(pooled, one_card, L);
      CHECK(many.kv == lone.kv && many.kv_scale == lone.kv_scale && many.idx_keys == lone.idx_keys);
      CHECK(many.mtp_kv == lone.mtp_kv && many.mtp_idx_keys == lone.mtp_idx_keys);
      CHECK_EQ(many.page_table, size_t(n) * mqb::mnemosyne::kv_pages(L) * 4);
      for (const q4::PersistentSizes& s : {flat, own}) CHECK(s.kv == 64 && s.kv_scale == 64 && s.idx_keys == 64);   // one line each
      CHECK(own.idx_tail == flat.idx_tail && own.gdn_state == flat.gdn_state && own.conv_ring == flat.conv_ring);
      const uint32_t most = 2 * model::kQwen4.requests_a_card;
      throws_naming("at most " + std::to_string(most), [&] {
        Qwen4ExpDesc more = pooled;
        more.seqs = most + 1;
        (void)q4::pool_sizes(more, one_card, L);
      });
    }
}

void lists_reach() {
  // the row lists' scoring launch: just the work-groups that hold a complete block of a row that ends at `end`
  // (sparse_attention/select.cl's n = (pos + m + 1) / BLK, a work-group kScoreWg blocks), at least one; a list's reach covers every end
  for (uint32_t end : {1u, 3u, 4u, 1023u, 1024u, 1027u, 1028u, 2048u, 2052u, 65536u, 65537u, 262143u, 1048576u}) {
    uint32_t groups = 0;
    while (groups * kernels::sparse_attention::kScoreWg < end / kernels::sparse_attention::kBlock) ++groups;
    CHECK_EQ(kernels::sparse_attention::score_groups(end), std::max(groups, 1u));
    const uint32_t reach = q4::rows_reach(q4::kRowsReach, end, 1048576);
    CHECK(reach >= end && kernels::sparse_attention::score_groups(reach) >=
        kernels::sparse_attention::score_groups(end) && reach < 2 * std::max(end, q4::kRowsReach));
  }
  CHECK_EQ(q4::rows_reach(q4::kRowsReach, 5000, 8192), 8192u);
}

void scratches(const Qwen4ExpDesc& ours) {
  // the decode's: the score row [M][max_len / 4] fp32 is the term that scales
  const q4::ScratchSizes s32 = q4::scratch_sizes(ours, 32768), s256 = q4::scratch_sizes(ours, 262144);
  CHECK_EQ(s256.scores, size_t(65536 + kernels::sparse_attention::kSelCandRow) * 4);
  CHECK_EQ(s256.total() - s32.total(), s256.scores - s32.scores);
  CHECK_EQ(s256.list, size_t(12) * q4::kListRow * 4);
  CHECK_EQ(s256.partials, size_t(2) * 13312 * 4);   // q||gate||k||v S2 is the widest
  // the prompt pass's: the score rows [kPfC][max_len / 4]
  const q4::PrefillSizes p32 = q4::prefill_sizes(ours, 32768), p128 = q4::prefill_sizes(ours, 131072);
  CHECK_EQ(p128.scores, (size_t(2048) * 32768 +
      kernels::sparse_attention::kPfSelDeepRows * kernels::sparse_attention::kSelCandRow) * 4);
  CHECK_EQ(p128.total() - p32.total(), p128.scores - p32.scores);
  CHECK_EQ(p32.cnt, size_t(32) * 512 * 4);
  CHECK_EQ(q4::pf_tiles(ours, q4::kPfC), 1200u);
  CHECK_EQ(q4::pf_items(ours, 2048), uint32_t(856));   // (20480 + 512 x 63) / 64 + 32
  CHECK_EQ(p32.items, size_t(856) * 16);
  CHECK_EQ(p32.lists, size_t(12) * 2048 * q4::kListRow * 4);
  CHECK_EQ(q4::prefill_state(ours, 32768), p32.total() + mqb::experts::table_bytes(ours.layers, ours.experts));   // + the read ahead's rows
  for (const uint32_t L : {32768u, 65536u, 131072u}) {
    const q4::PrefillSizes n = q4::prefill_sizes(ours, L), w = q4::prefill_sizes(ours, L, q4::kPfCWide);
    CHECK(w.total() > n.total() && w.slab == n.slab && w.lists == 2 * n.lists);
    CHECK(w.scores + size_t(kernels::sparse_attention::kPfSelDeepRows) * kernels::sparse_attention::kSelCandRow * 4 ==
        2 * n.scores);
    CHECK_EQ(q4::pf_lend_bytes(ours, L, q4::kPfC, nullptr, size_t(1) << 28),
             n.xg + n.h + n.partials + n.slab + n.gdn + n.o + n.q16 + n.attn_out + n.idx_f32 + n.xn + n.x +
                 n.down_f32 + n.y + (size_t(2) << 28));
  }
  // two chunks in flight read through the read ahead when their rows together reach experts.copy_from_rows
  CHECK(q4::pf_ring_staged(ours, 2048, 2048) && q4::pf_ring_staged(ours, 2048, 0) && q4::pf_ring_staged(ours, 640, 640));
  CHECK(!q4::pf_ring_staged(ours, 1279, 0) && !q4::pf_ring_staged(ours, 640, 639) && !q4::pf_ring_staged(ours, 64, 64));
  // the sets that take the second binaries: short first chunks and deep ones of the kPfC walk, no wider walk
  CHECK(!q4::tp_short_set(ours, 2048, 0, 2048) && !q4::tp_short_set(ours, 2048, 7168, 1024));
  CHECK(q4::tp_short_set(ours, 2048, 3328, 768) && q4::tp_short_set(ours, 2048, 0, 1023) && q4::tp_short_set(ours, 2048, 16384, 2048));
  CHECK(!q4::tp_short_set(ours, 4096, 16384, 512) && !q4::tp_short_set(ours, 16384, 65536, 16384));
  CHECK_EQ(q4::pf_dense_rows(0, 2048), 2048u);
  CHECK_EQ(q4::pf_dense_rows(1000, 2048), 1051u);
  CHECK_EQ(q4::pf_dense_rows(2048, 2048), 3u);
  CHECK_EQ(q4::pf_dense_rows(4096, 2048), 0u);
  CHECK_EQ(q4::pf_dense_rows(2048, 2), 2u);
}

// --- a start --------------------------------------------------------------------------------------------------------

struct Ask {
  uint32_t cards = 1, requests = 1;
  bool pf_int8 = false, kv8 = false, drafter = false;   // drafter: a block drafter whose drafts branch, else the MTP head
};
q4::Model model_of(Qwen4ExpDesc d, const Ask& a, uint32_t max_len) {
  q4::Model m;
  d.pf_int8 = a.pf_int8, d.kv8 = a.kv8, d.seqs = a.requests;
  m.max_len = max_len, m.cards = a.cards;
  m.placement = a.cards > 1 ? Q4Placement::tp2(d) : Q4Placement::one(d);
  m.cut = mqb::prefill::cut_of(model::q4_settings(d), a.cards, a.pf_int8 ? mqb::prefill::Pass::L0Int8 : mqb::prefill::Pass::L0,
                               false);
  m.head = !a.drafter, m.taps = a.drafter, m.trees = a.drafter && !d.dense();
  if (m.taps) m.tap_layers = {5, 15, 25, 35, 39}, m.tap_window = 2048;
  const auto yes = [](const auto&) { return true; };
  m.lists = q4::lists_of(d, {.cards = a.cards, .requests = a.requests, .head = m.head, .draft_most = a.drafter ? 7u : 3u,
                             .trees = m.trees, .best = yes, .built = yes});
  d.draft_trees = m.trees;
  m.desc = d;
  return m;
}
Bytes with_tier(const q4::Model& m, std::vector<q4::DevicePlan>& p, const q4::Settled& s) {
  Bytes host{};
  for (uint32_t r = 0; s.tier && r < m.cards; ++r) {
    std::vector<q4::DevicePlan> one{p[r]};
    q4::apply_tier(one, m.cards > 1 ? model::q4_tp_card(m.desc, r) : m.desc, r ? *s.tier1 : *s.tier);
    p[r] = one[0];
    host[r] = p[r].host_experts;
  }
  return host;
}

// --- 2. the expert tier ---------------------------------------------------------------------------------------------

void tiers(const Qwen4ExpDesc& ours) {
  const size_t eb = q4::q4_expert_bytes(ours, 0);
  CHECK_EQ(eb, size_t(1740800) + 870400);
  const q4::Model m = model_of(ours, {}, 32768);
  std::vector<q4::DevicePlan> plan = q4::shares(m, q4::kPfC);
  const Bytes card{kLeft, kLeft};
  throws_naming(std::to_string(kLeft) + " B", [&] { q4::require_fits(plan, card); });   // every expert on one card
  const mqb::experts::Budget b = q4::expert_budget(ours, m.placement, plan, card);
  // the budget is the plan less its routed experts, the read ahead's two buffers out of what is left
  const size_t routed = size_t(ours.layers) * ours.experts * eb;
  const mqb::experts::Budget::Card& x = b.cards.at(0);
  CHECK(b.cards.size() == 1 && b.layers() == ours.layers && b.experts == ours.experts);
  CHECK(x.room.each == ours.layers * eb && x.room.whole == 0 && x.room.largest == eb);
  CHECK_EQ(x.other + routed, plan[0].total());
  CHECK_EQ(x.room.bytes, kLeft - x.other - 2 * x.ahead);
  size_t reads = 0;
  for (uint32_t l = 0; l < ours.layers; ++l) reads += q4::q4_layer_read_per_token(ours, l);
  CHECK_EQ(b.read_routed, size_t(48) * 10 * eb);
  CHECK_EQ(b.read_other + b.read_routed, reads + q4::q4_final_mixer_bytes(ours) + q4::q4_lm_head_bytes(ours, true));

  // the plan with the fill holds what the budget left
  const mqb::experts::Tier t = mqb::experts::fill(b, 0, nullptr);
  const size_t all = plan[0].weights;
  q4::apply_tier(plan, ours, t);
  q4::require_fits(plan, card);
  CHECK(!t.all() && plan[0].host_experts == q4::host_bytes(t, ours) && all - plan[0].weights == plan[0].host_experts);
  CHECK_EQ(plan[0].host_experts, size_t(plan[0].routed_experts - plan[0].vram_experts) * eb);
  std::vector<q4::DevicePlan> none = q4::shares(m, q4::kPfC);
  q4::apply_tier(none, ours, mqb::experts::fill(b, 0, nullptr, "none"));
  throws_naming("routed experts in pinned host memory", [&] { q4::require_fits(none, {size_t(4e9), size_t(4e9)}); });
}

// --- 3. two cards ---------------------------------------------------------------------------------------------------

void halves(const Qwen4ExpDesc& ours) {
  const Qwen4ExpDesc c0 = model::q4_tp_card(ours, 0), c1 = model::q4_tp_card(ours, 1);
  CHECK_EQ(c0.qkvz_n(), 8192u);
  CHECK_EQ(c0.qkvg_n(), 6656u);
  CHECK_EQ(c0.conv_rows(), 5120u);
  CHECK_EQ(c0.gdn_z_n(), 3072u);
  CHECK_EQ(c0.q_n(), 3072u);
  CHECK_EQ(c0.vocab, 124160u);
  CHECK_EQ(c0.vocab_used + c1.vocab_used, ours.vocab_used);
  CHECK_EQ(q4::q4_expert_bytes(c0, 0), size_t(1305600));
  for (uint32_t l : {0u, 1u, 3u}) {   // a GDN layer, the PLE layer, a QSA layer
    const q4::Q4LayerBytes o = q4::q4_layer_bytes(ours, l), h = q4::q4_layer_bytes(c0, l);
    CHECK_EQ(h.hc_attn + h.hc_mlp + h.router + h.qsa_idx + h.qsa_small + h.ple,
             o.hc_attn + o.hc_mlp + o.router + o.qsa_idx + o.qsa_small + o.ple);
    CHECK_EQ(2 * h.experts(), o.experts());
    CHECK_EQ(2 * h.shared(), o.shared());
    CHECK_EQ(2 * (h.gdn_qkvz + h.gdn_out + h.qsa_qkvg + h.qsa_o), o.gdn_qkvz + o.gdn_out + o.qsa_qkvg + o.qsa_o);
    CHECK_EQ(h.gdn_ab, o.gdn_ab);   // a||b: both cards' 96 real columns of 128, as one card
  }
  const Bytes cards{kLeft, kLeft};
  const q4::Model two = model_of(ours, {.cards = 2}, 65536), one = model_of(ours, {}, 65536);
  const mqb::experts::Budget b2 = q4::expert_budget(ours, two.placement, q4::shares(two, q4::kPfC), cards);
  const mqb::experts::Budget b1 = q4::expert_budget(ours, one.placement, q4::shares(one, q4::kPfC), cards);
  CHECK_EQ(2 * b2.read_routed, b1.read_routed);
  CHECK(b2.cards.size() == 2 && 2 * b2.cards[0].room.each == b1.cards[0].room.each);
}

// The landings two cards ask for: one wide enough for every list, with the MTP head as without it, and the head's rows of
// every request that drafts.
void landings(const Qwen4ExpDesc& d) {
  for (uint32_t n = 1; n <= 2 * model::kQwen4.requests_a_card; ++n)
    for (const bool drafter : {false, true}) {
      const q4::Model m = model_of(d, {.cards = 2, .requests = n, .drafter = drafter}, 65536);
      const q4::Crossings c = q4::crossings_of(m.desc, n, m.head, 2);
      CHECK(c.widths == q4::crossings_of(m.desc, n, !m.head, 2).widths);
      for (size_t i = 0; i < m.lists.rows.size(); ++i) {
        if (m.lists.rows[i].role != model::ListRole::Step) continue;
        const uint32_t rows = std::max(m.lists.forms[i].stage, m.lists.rows[i].rows);
        CHECK(rows <= c.widths.back() && c.widths[c.at(rows)] >= rows);
      }
      const std::vector<model::LandingAsk> asked = q4::ask_of(m.desc, c).landings;
      if (!m.head) {
        CHECK(c.head == 0 && asked.size() == c.head_at());
        continue;
      }
      CHECK(c.head >= n && c.head >= q4::draft_rows(n) && asked.size() == c.head_at() + 1);
      CHECK_EQ(asked.back().rows * asked.back().row_bytes, size_t(c.head) * d.hidden * 2);
    }
}

// The MTP head's own memory beside a step over several requests: its input's rows and their products lie in what the step's
// stage has for its rows, on the card that holds the head.
void head_rows(const Qwen4ExpDesc& d) {
  for (const uint32_t rows : {16u, 32u, 64u}) {
    const q4::ScratchSizes s = q4::scratch_sizes(d, 65536, rows);
    const q4::MtpSizes h = q4::mtp_sizes(d, 65536, rows);
    CHECK(s.x >= h.xe && s.xn >= h.xh && s.attn_gate >= h.fe && s.partials >= h.fh);
  }
}

// --- 4. a split chunk -----------------------------------------------------------------------------------------------

void split_chunks(const Qwen4ExpDesc& ours) {
  // l0-int8's split chunks: where a card's a||b rows land in the chunk's x rows (tp_ab_at: [C][kPfAbPitch] fp32, the GEMM's
  // rows padded to 256) is inside the peer's rows of the fin's fp32 x, at every chunk length of every width (with the
  // mixer's operands from bf16 - B70_FP32_OPS - x itself crosses)
  for (const uint32_t hidden : {ours.hidden, 2048u}) {   // Flash-Next's, Qwen4-35B-A3B's
    Qwen4ExpDesc d = ours;
    d.pf_int8 = true;
    d.hidden = hidden;
    if (!q4::pf_fp32(d, mqb::prefill::kQ4MixerX)) continue;
    for (const uint32_t R : {q4::kPfC, q4::kPfCWide, q4::kPfCLong, q4::kPfCMax}) {
      const size_t xf = q4::pf_x_rows(d, R).xf, row = size_t(hidden) * 4;
      for (uint32_t C = mqb::prefill::kPfSmallMaxRows + 1; C <= R; ++C) {
        const uint32_t cut = q4::tp_rows_cut(d, C);
        for (uint32_t r = 0; r < 2; ++r) {
          const size_t at = q4::tp_ab_at(d, R, C, r) - xf;
          const size_t end = at + size_t(mqb::prefill::pad256(C)) * kernels::linear::kPfAbPitch * 4;
          CHECK(at >= (r == 0 ? cut : 0) * row && end <= (r == 0 ? R : cut) * row);
        }
      }
    }
  }
  // A chunk whose selection the two cards split: the rows a card selected and the rows its peer did are the chunk's, each
  // once, and a card's half fits the landing of the packed rows
  const model::Selection& shared = model::q4_settings(ours).prompt.selection->at(2);
  for (uint32_t C = shared.min_rows; C <= q4::kPfCMax; C += C < 4200 ? 1 : 509) {
    CHECK(q4::tp_split_rows(ours, 0, C) || q4::tp_split_rows(ours, shared.from, C));
    const auto a = q4::tp_selected_rows(ours, C, 0), b = q4::tp_selected_rows(ours, C, 1);
    CHECK(a.first == 0 && a.second == b.first && b.second == C);
    CHECK(std::max(a.second - a.first, b.second - b.first) <= q4::tp_packed_rows(q4::pf_wide_rows(C)));
  }
  // the rows an int3 MoE block keeps between its two parts lie past what the other chunks' gated residuals write in xg
  // ([rows][hc_n] fp32), apart from each other and inside xg, on both passes and caches
  for (const bool partial : {false, true})
    for (const bool pf_int8 : {false, true})
      for (const bool kv8 : {false, true})
        for (const uint32_t rows : {q4::kPfC, q4::kPfCWide, 8192u}) {
          Qwen4ExpDesc d = ours;
          d.forms.routed_bits.assign(d.layers, 3);
          if (partial) std::fill(d.forms.routed_bits.begin() + d.layers / 2, d.forms.routed_bits.end(), 4);
          d.pf_int8 = pf_int8;
          d.kv8 = kv8;
          const Qwen4ExpDesc c = model::q4_tp_card(d, 1);
          const q4::PfRotKeep k = q4::pf_rot_keep(c, rows);
          const size_t T = size_t(q4::pf_tiles(c, rows)) * q4::kPfTm;
          CHECK(q4::pf_rot_two_parts(c, rows));
          CHECK(k.h >= size_t(rows) * c.hc_n() * 4 && k.h % 64 == 0 && k.hq % 64 == 0 && k.send % 64 == 0);
          CHECK(k.hq - k.h == T * c.moe_inter * (q4::pf_fp32(c, mqb::prefill::kQ4Int3) ? 4 : 2));
          CHECK(k.send - k.hq == (pf_int8 ? T * (c.moe_inter + c.moe_inter / 64 * 4) : 0));
          CHECK(k.end == k.send + T * 64 * 4 && k.end <= q4::prefill_sizes(c, 262144, rows).xg);
          CHECK(q4::pf_moe_two_parts(c, rows));
          CHECK(q4::pf_routed_rows(c, rows) >= rows * c.top_k && q4::pf_routed_rows(c, rows) + rows <= T);
          CHECK(q4::pf_dev_sizes(d, q4::kTpCards, rows, false).rot_box / q4::kTpPfChunks >=
                size_t(q4::pf_routed_rows(c, rows)) * 64 * 4);
        }
}

// --- 5. the prompt pass's widths ------------------------------------------------------------------------------------

// The planner picks no chunk wider than the widest whose binaries exist: here `built` is the names of the widths listed.
void widths(const Qwen4ExpDesc& fn, const Qwen4ExpDesc& g2) {
  const auto names_at = [](const Qwen4ExpDesc& d, bool tp, std::vector<uint32_t> widths) {
    std::set<std::string> n;
    for (const uint32_t w : widths) {
      for (const std::string& v : tp ? kernels::tp_prefill_variants(d, true, w) : kernels::prefill_variants(d, true, w)) n.insert(v);
      n.insert(kernels::embedding::pf_ple_gather_variant(true, w, true, kernels::shapes(d)));   // the staged gather (--n-gram-location ssd)
    }
    return n;
  };
  const auto widest = [](const Qwen4ExpDesc& d, bool tp, const std::set<std::string>& n) {
    return q4::pf_widest_built(d, tp, true, [&](const std::string& v) { return n.count(v) != 0; });
  };
  CHECK_EQ(widest(fn, false, names_at(fn, false, {2048, 4096, 8192, 16384})), q4::kPfCMax);
  CHECK_EQ(widest(fn, true, names_at(fn, true, {2048, 4096, 8192})), 8192u);
  CHECK(kernels::shapes_of(g2) == &kernels::kQwen4Moe);
  CHECK_EQ(widest(g2, false, names_at(g2, false, {2048})), q4::kPfC);
  CHECK_EQ(widest(g2, false, names_at(g2, false, {2048, 4096})), q4::kPfCWide);
  std::set<std::string> gap = names_at(g2, false, {2048, 4096, 8192});   // one 4096-row binary missing: 2048
  for (const std::string& v : kernels::prefill_variants(g2, true, q4::kPfCWide))
    if (!names_at(g2, false, {2048}).count(v)) {
      gap.erase(v);
      break;
    }
  CHECK_EQ(widest(g2, false, gap), q4::kPfC);
  std::set<std::string> no_st = names_at(g2, false, {2048, 4096});   // the 4096-row staged gather missing: 2048
  no_st.erase(kernels::embedding::pf_ple_gather_variant(true, q4::kPfCWide, true, kernels::kQwen4Moe));
  CHECK_EQ(widest(g2, false, no_st), q4::kPfC);
  CHECK_EQ(q4::pf_asked_rows(3000, q4::kPfCWide), q4::kPfCWide);
  CHECK_EQ(q4::pf_asked_rows(5000, q4::kPfCMax), 8192u);
  throws_naming("takes at most 4096 rows", [] { q4::pf_asked_rows(5000, q4::kPfCWide); });
  for (const uint32_t rows : {q4::kPfC, q4::kPfCWide, q4::kPfCLong, q4::kPfCMax}) CHECK_EQ(q4::pf_wide_rows(rows), rows);
}

// --- 6. a dense model, int8 experts ---------------------------------------------------------------------------------

void no_ple(const Qwen4ExpDesc& q) {
  CHECK(!q.has_ple());
  for (uint32_t l = 0; l < q.layers; ++l) CHECK_EQ(q4::q4_layer_bytes(q, l).ple, size_t(0));
  // the low rank's 640 down rows and 4 inject rows pad to 656: the prompt pass's down_f32 at pitch 768 a row, and a
  // block's resident slabs the down's 20480 x 768 and the up's 1280 x 20480 bf16, or in the int8 pass the down's alone and
  // beside the pass's own memory the up's int8 columns, 20480 x (640 + 4)
  CHECK(q.hc_down_rows() == 656 && kernels::shapes_of(q) == &kernels::kQwen4Dense);
  CHECK_EQ(q4::prefill_sizes(q, 65536, q4::kPfC).down_f32, size_t(q4::kPfC) * 768 * 4);
  CHECK_EQ(q4::hc_slab_bytes(q, 0, 1), size_t(2) * 20480 * (768 + 1280) * 2);
  Qwen4ExpDesc q8 = q;
  q8.pf_int8 = true;
  CHECK_EQ(q4::hc_slab_bytes(q8, 0, 1), size_t(2) * 20480 * 768 * 2);
  CHECK_EQ(q4::hc_up_i8_bytes(q8, 0, 1), size_t(2) * 20480 * 644);
  CHECK_EQ(q4::hc_up_i8_bytes(q, 0, 1), size_t(0));
  for (const Qwen4ExpDesc& c : {q, model::q4_tp_card(q, 0)}) {   // an empty group's one line
    CHECK_EQ(q4::persistent_sizes(c, Q4Placement::one(c), 65536).ple, size_t(64));
    const q4::ScratchSizes s = q4::scratch_sizes(c, 65536, q4::kM);
    for (const size_t b : {s.ple_e, s.ple_kv, s.ple_ids, s.ple_consts}) CHECK_EQ(b, size_t(64));
  }
}

// Every quantised linear int8 g64: the lists name the layout-4 linears and the _X8 experts, one card does not hold it.
void int8_experts(const Qwen4ExpDesc& m8) {
  CHECK(m8.linear(model::Q4LinearId::GdnQkvz).shape.layout == 4);
  CHECK(model::q4_tp_card(m8, 1).linear(model::Q4LinearId::QsaO).shape.layout == 4);
  CHECK(q4::q4_device_weight_bytes(m8, Q4Placement::one(m8), 0, true, false) > kCard);
  const std::vector<std::string> dec = kernels::tp_decode_variants(m8, 0, false, 1, false),
                                 ver = kernels::tp_decode_variants(m8, 1, false, 4, true),
                                 wide = kernels::tp_wide_variants(model::q4_tp_card(m8, 0), 0, false, kernels::kWideRows, kernels::kQwen4Moe),
                                 deep = kernels::tp_wide_variants(model::q4_tp_card(m8, 0), 0, false, kernels::kTpRows64, kernels::kQwen4Moe),
                                 pf = kernels::tp_prefill_variants(m8),
                                 p8 = kernels::pf_int8_variants(model::q4_tp_card(m8, 0), kernels::shapes(m8));
  const auto has = [](const std::vector<std::string>& v, const std::string& n) {
    return std::find(v.begin(), v.end(), n) != v.end();
  };
  const auto any_with = [](const std::vector<std::string>& v, const char* part) {
    return std::any_of(v.begin(), v.end(), [&](const std::string& n) { return n.find(part) != std::string::npos; });
  };
  CHECK(has(dec, "linear_rows_M1_K2048_N6144_S1_L4_g256") && has(dec, "linear_rows_M1_K2048_N2048_S1_L4_wg_tp"));
  CHECK(has(ver, "linear_rows_M4_K2048_N4608_S2_L4_g256"));
  for (const auto* v : {&dec, &ver, &wide, &deep, &pf})
    for (const std::string& n : *v) {
      if (n.starts_with("experts_step_table_M") || n.starts_with("experts_prompt_int4_")) CHECK(n.ends_with("_X8"));
      // the int8 head (linear_rows_int8) is the int4 export's too
      if ((n.starts_with("linear_step_int4_M") || (n.starts_with("linear_rows") && !n.starts_with("linear_rows_int8"))) &&
          n.find("_L4") == std::string::npos) {
        std::fprintf(stderr, "W8A16 tp card: %s is not a layout-4 build\n", n.c_str());
        CHECK(false);
      }
    }
  CHECK(any_with(dec, "_X8") && any_with(wide, "_X8") && any_with(deep, "_X8") && any_with(pf, "_X8"));
  CHECK(has(deep, "linear_rows_wide_M64_K2048_N6144_S1_L4_rc32_pf1_g256"));
  CHECK(has(wide, "linear_rows_M16_K2048_N6144_S1_L4_g256") && has(wide, "linear_rows_M16_K2048_N2048_S1_L4_wg_tp"));
  CHECK(has(p8, "linear_prompt_int8_requant_L4") && any_with(p8, "experts_prompt_int8_gate_up_") && !any_with(p8, "linear_prompt_int8_requant_L0"));
  for (const std::string& n : p8)
    if (n.starts_with("experts_prompt_int8_gate_up_") || n.starts_with("experts_prompt_int8_down_")) CHECK(n.ends_with("_X8"));
}

// --- 7. starts ------------------------------------------------------------------------------------------------------

size_t total(const model::FamilyCard::Memory& m) { return m.weights + m.kv + m.state + m.scratch; }

// One start: whether it fits at its least; then it settles, and each card holds the plan with its experts, the K/V pool's
// growth and the weights unpacked at load.
bool start(const std::string& what, const std::string& dir, const q4::Model& m, const Bytes& bytes) {
  for (uint32_t r = 0; r < m.cards; ++r)
    if (total(q4::least(m, r)) > bytes[r]) return false;
  try {
    const q4::Settled s = q4::settle(m, dir, bytes, size_t(1) << 40);
    std::vector<q4::DevicePlan> p = q4::shares(m, s.prompt_rows);
    with_tier(m, p, s);
    const mqb::experts::Segment seg = q4::pool_seg(m.desc, m.cards > 1, m.head);
    for (uint32_t r = 0; r < m.cards; ++r) {
      const Qwen4ExpDesc c = m.cards > 1 ? model::q4_tp_card(m.desc, r) : m.desc;
      const q4::PoolSizes pool = q4::pool_sizes(c, Q4Placement::one(c), m.max_len, p[r].mtp ? &m.desc : nullptr);
      CHECK(p[r].kv >= pool.kv + pool.idx_keys + (p[r].mtp ? pool.mtp_kv : 0));   // a request's K/V at the cap
      const size_t mixers = q4::mixer_slab_bytes(c, 0, c.layers), residuals = q4::hc_slab_bytes(c, 0, c.layers);
      CHECK(s.mixer_slabs[r] == 0 || s.mixer_slabs[r] == mixers);
      CHECK(s.residual_slabs[r] == 0 || s.residual_slabs[r] == residuals);
      // the int8 pass's up linears are in the plan of every start, whatever is left for the slabs
      if (m.desc.pf_int8) CHECK(p[r].prefill_scratch >= q4::prefill_sizes(c, m.max_len, s.prompt_rows).total() + q4::hc_up_i8_bytes(c, 0, c.layers));
      CHECK(p[r].total() + s.pool_borrow * seg.bytes[r] + s.mixer_slabs[r] + s.residual_slabs[r] <= bytes[r]);
      if (s.tier && !(r ? s.tier1 : s.tier)->all()) {   // the read ahead's buffers hold every miss of a layer
        const mqb::experts::Tier& t = r ? *s.tier1 : *s.tier;
        uint32_t n = c.experts;
        for (uint32_t l = 0; l < c.layers; ++l) n = std::min(n, t.n_vram(l));
        CHECK_EQ(p[r].prefill_scratch, q4::shares(m, s.prompt_rows)[r].prefill_scratch + 2 * mqb::experts::ahead_buffer(c.experts, n, q4::q4_expert_bytes_max(c)));
        // an idle request's own buffers hold experts for the tier: at least one whole expert at the card's widths
        const q4::PersistentSizes own = q4::persistent_sizes(c, Q4Placement::one(c), m.max_len);
        const q4::ScratchSizes sc = q4::scratch_sizes(c, m.max_len, m.request_rows());
        CHECK(own.gdn_state + own.conv_ring + sc.H + sc.partials + sc.moe_h >= q4::q4_expert_bytes(c, 0));
      }
    }
    for (const uint32_t rows : {q4::kPfC, q4::kPfCWide, q4::kPfCLong, q4::kPfCMax}) {   // every width of the prompt scratch
      (void)q4::shares(m, rows);
      (void)q4::at_width(m, dir, bytes, size_t(1) << 40, rows);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "refused (%s): %s\n", what.c_str(), e.what());
    CHECK(false);
  }
  return true;
}

// Flash-Next with int3 experts in some layers and int4 in the others, on cards of every size from the smallest the plan
// accepts to one that holds every expert.
void mixed_layers(const std::string& dir) {
  for (const uint32_t each : {2u, 3u, 4u}) {   // one int4 layer among so many
    Qwen4ExpDesc d = int3(model::qwen4exp());
    for (uint32_t l = 0; l < d.layers; l += each) d.forms.routed_bits[l] = 4;
    for (const uint32_t cards : {1u, 2u}) {
      const q4::Model m = model_of(d, {.cards = cards, .requests = 1}, 65536);
      size_t least = 0, whole = 0;
      for (uint32_t r = 0; r < cards; ++r) {
        least = std::max(least, total(q4::least(m, r)));
        whole = std::max(whole, q4::shares(m, q4::kPfC)[r].total());
      }
      for (size_t card = least; card < whole; card += (whole - least) / 200)
        CHECK(start(std::format("an int4 layer in {}, {} card(s) of {} B", each, cards, card), dir, m, {card, card}));
    }
  }
}

void starts(const std::string& dir) {
  struct Case {
    const char* name;
    Qwen4ExpDesc desc;
    uint32_t from;   // the cards from which a start of any kind holds 65,536 positions
  };
  const Qwen4ExpDesc& ours = model::qwen4exp();
  const Case cases[] = {{"Flash-Next", ours, 2}, {"Flash-Next, int3 experts", int3(ours), 2}, {"Qwen4-35B-A3B", moe_35b(), 1},
                        {"Qwen4-35B-A3B, int8 experts", moe_35b(8), 2}, {"Qwen4's dense widths", dense_27b(), 2}};
  const model::qwen_vision::TowerDesc td{.tower = *model::kFlashNext.media.image, .out = ours.hidden};
  const mqb::media_tower::Tower::Memory tower = model::qwen_vision::tower_memory(td, 4194304 / (td.tower.patch * td.tower.patch));
  const size_t kTower = tower.weights + tower.scratch, kDrafter = 1500000000;   // a block drafter's part of a card
  for (const Case& c : cases) {
    size_t planned = 0, too_large = 0;
    for (const uint32_t cards : {1u, 2u})
      for (uint32_t n = 1; n <= cards * model::kQwen4.requests_a_card; n *= 2)
        for (const bool pf_int8 : {false, true})
          for (const bool kv8 : {false, true})
            for (const bool drafter : {false, true})
              for (const bool images : {false, true}) {
                const Ask a{cards, n, pf_int8, kv8, drafter};
                const size_t left = kLeft - (drafter ? kDrafter : 0);
                const Bytes bytes{left - (images ? kTower : 0), left};
                const auto what = [&](uint32_t len) {
                  return std::format("{}, {} card(s), {} request(s), {}, kv {}, {}{}, at {}", c.name, cards, n,
                                     pf_int8 ? "l0-int8" : "l0", kv8 ? "int8" : "bf16", drafter ? "a block drafter" : "MTP",
                                     images ? ", images" : "", len);
                };
                const auto fits = [&](uint32_t len) {
                  const q4::Model m = model_of(c.desc, a, len);
                  for (uint32_t r = 0; r < cards; ++r)
                    if (total(q4::least(m, r)) > bytes[r]) return false;
                  return true;
                };
                uint32_t longest = 65536;
                while (2 * longest <= c.desc.trained_max_len && fits(2 * longest)) longest *= 2;
                for (const uint32_t len : {65536u, longest}) {
                  const bool ran = start(what(len), dir, model_of(c.desc, a, len), bytes);
                  if (!ran && cards >= c.from && n == 1) std::fprintf(stderr, "does not fit: %s\n", what(len).c_str());
                  CHECK(ran || cards < c.from || n > 1);
                  ++(ran ? planned : too_large);
                }
              }
    CHECK(planned > 0);
    std::printf("%s: %zu starts planned, %zu too large for their cards\n", c.name, planned, too_large);
  }
}
}  // namespace

int main() {
  fp32_operands_from_env();   // the *_fp32_operands twin: the fp32 forms' plans
  const Qwen4ExpDesc& ours = model::qwen4exp();
  const Qwen4ExpDesc moe = moe_35b();
  CHECK(moe.name == "qwen4-35b-a3b" && moe.layers == 40 && moe.trained_max_len == 1048576u);
  persistent_and_pool(ours);
  lists_reach();
  scratches(ours);
  tiers(ours);
  halves(ours);
  for (const Qwen4ExpDesc& d : {moe, ours}) landings(d), head_rows(d);
  for (const Qwen4ExpDesc& d : {moe, ours}) landing_case(d), check_i8_sums(d);
  split_chunks(ours);
  widths(ours, moe);
  no_ple(dense_27b());
  int8_experts(moe_35b(8));
  // a start reads the routing profile beside its checkpoint: a folder without one
  const std::filesystem::path dir = std::filesystem::temp_directory_path() / std::format("qwen4_plan_{}", ::getpid());
  std::filesystem::create_directories(dir);
  std::ofstream(dir / "config.json") << "{}";
  mixed_layers(dir.string());
  starts(dir.string());
  std::filesystem::remove_all(dir);
  std::puts("qwen4exp_plan_test OK");
  return 0;
}
