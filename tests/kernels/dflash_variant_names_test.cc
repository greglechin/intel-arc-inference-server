// Every binary the DFlash lists bind (kernels::drafter::draft_variants, every drafter form x head form x both drafter
// versions) is compiled, and every row of the DFlash kernel table (kernels::sets::kDflash) is bound by a drafter's
// lists. Also: kernels::drafter::kQwen38 - the shapes the names spell - is z-lab/Qwen3.8-27B-DFlash2's config beside
// Qwen3.8. Host only (names, no device).
//
//   dflash_variant_names_test <config.json>
#include <algorithm>
#include <array>
#include <cstdio>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "check.h"
#include "kernel_manifest.h"
#include "common/json.h"
#include "kernels/cards/kernels.h"
#include "kernels/drafter/kernels.h"
#include "kernels/linear/kernels.h"
#include "kernels/sets/dflash.h"
#include "mqb/speculation/kinds/dflash/dflash.h"
#include "model/qwen38/desc.h"

int main(int argc, char** argv) {
  const auto default_names = kernels::drafter::draft_variants(true, 1u, true);
  CHECK(std::find(default_names.begin(), default_names.end(), kernels::drafter::attn_variant(kernels::drafter::kQwen38,
      1, 4)) != default_names.end());
  CHECK(argc == 2);
  std::ifstream f(argv[1]);
  std::stringstream ss;
  ss << f.rdbuf();
  const mqb::speculation::dflash::DFlashDesc d = mqb::speculation::dflash::dflash_desc_from_config(common::json::parse(ss.str()));
  const kernels::drafter::Shape& s = kernels::drafter::kQwen38;
  CHECK(d.hidden == s.H && d.inter == s.I && d.q_heads == s.NH && d.kv_heads == s.NKV && d.head_dim == s.HD);
  CHECK(d.max_window() == s.win && s.ring == s.win && d.conv_group == s.group && d.conv_taps == s.ctaps);
  CHECK(d.sel_rank == s.rank && d.vocab == s.vocab && model::qwen38().vocab_used == s.used);
  CHECK(d.sel_top_k == kernels::drafter::kTopK && d.block == kernels::drafter::kM && d.taps.size() == 5);
  CHECK(s.ring % kernels::drafter::kAttnPb == 0 && kernels::drafter::kTopK * kernels::drafter::kQs ==
      kernels::drafter::kWg && s.rank % kernels::drafter::kQs == 0);

  std::set<std::string> bound;
  for (const auto& shape : {std::array<unsigned, 3>{5120, 6144, 4}, {4096, 5120, 4}, {5120, 34816, 8},
                            {17408, 5120, 4}, {25600, 5120, 8}, {5120, 2048, 8}, {5120, 1280, 16}, {5120, 256, 16}}) {
    const auto [K, N, S] = shape;
    CHECK_EQ(kernels::drafter::int4_slices(K, N), S);
    const auto* t = kernels::linear::small_m_tuning(K, N, S, 1);
    CHECK(t && kernels::linear::gemm_sm_out_s(*t) == S);
    // the batched passes' 16 and 32 (DSpine's block of 16 shares the 16)
    CHECK((kernels::linear::gemm_sm_built_m(*t) == std::vector<unsigned>{8, 16, 32}));
    CHECK_EQ(kernels::drafter::linear_variant(2u, 8, K, N), kernels::linear::gemm_sm_variant(8, *t));
  }
  for (const auto& [K, N, S] : {std::array<unsigned, 3>{2304, 6144, 4}, {4096, 2304, 4}, {2304, 13824, 4},
                               {6912, 2304, 4}, {2304, 576, 12}, {2304, 256, 12}, {9216, 2304, 8}, {2304, 2048, 4}}) {
    CHECK_EQ(kernels::drafter::int4_slices(K, N), S);
    CHECK_EQ(K % (64 * S), 0u);
  }
  for (bool v2 : {true, false})
    for (unsigned fmt : {0u, 1u, 2u})
      for (bool int8_head : {true, false})
        for (const auto& [heads, rows] : {std::pair<unsigned, unsigned>{0, 0}, {1, 1}, {1, 2}, {1, 4}})
          for (const auto& v : kernels::drafter::draft_variants(v2, fmt, int8_head, heads, rows))
            bound.insert(v);
  const auto* candidate = kernels::linear::small_m_tuning(5120, 248320, 1, 1);
  CHECK(candidate && kernels::linear::gemm_sm_built_m(*candidate) == std::vector<unsigned>{7});
  for (bool v2 : {false, true})
    for (unsigned fmt : {0u, 1u, 2u})
        for (auto [bits, c] : {std::pair<unsigned, unsigned>{4, 64}, {2, 80}}) {   // 2 / 80 the default
          const auto names = kernels::drafter::draft_variants(v2, fmt, true, 0, 0, true, false, 1, bits, c);
          CHECK(std::find(names.begin(), names.end(), kernels::drafter::candidate_topk_variant(c)) != names.end());
          CHECK(std::find(names.begin(), names.end(), kernels::drafter::rerank_variant(c)) != names.end());
          CHECK(std::find(names.begin(), names.end(), kernels::drafter::topk_variant(248320, 248077)) == names.end());
          bound.insert(names.begin(), names.end());
        }
  bound.insert(kernels::drafter::proj_wide_variant());   // the block drafter's wide projection
  {   // the DPAS part beside the H1 / B4 reduce
    for (unsigned ks : {1u, 2u, 4u}) {
      const auto names = kernels::drafter::draft_variants(true, 1u, true, 1, 4, true, true, ks);
      CHECK(std::find(names.begin(), names.end(), kernels::drafter::attn_dpas_variant(kernels::drafter::kQwen38,
          ks)) != names.end());
      bound.insert(names.begin(), names.end());
    }
  }
  for (bool split : {false, true}) {
    const auto names = kernels::drafter::seqs_variants(kernels::drafter::kM, split);
    bound.insert(names.begin(), names.end());
  }
  for (unsigned M : {kernels::drafter::kSeqsRowsHalf, kernels::drafter::kSeqsRows}) {   // the int4 drafter's packed lists
    const auto wide = kernels::drafter::seqs_variants(M, true);
    bound.insert(wide.begin(), wide.end());
  }
  {   // past four requests on one card: the pass over eight blocks in 32 rows, the rows projection over eight rings
    const auto eight = kernels::drafter::seqs_variants(kernels::drafter::kSeqsRows, true, kernels::drafter::kQwen38,
        kernels::drafter::kSeqsWide);
    bound.insert(eight.begin(), eight.end());
    bound.insert(kernels::drafter::prep_seqs_wide_variant(kernels::drafter::kM, false));
    bound.insert(kernels::drafter::prep_seqs_wide_variant(kernels::drafter::kM, true));
    bound.insert(kernels::drafter::prep_seqs_wide_variant(kernels::drafter::kSeqsRows, true));
  }
  const auto spine = kernels::drafter::spine_draft_variants();   // DSpine's 16-row draft and projection lists
  bound.insert(spine.begin(), spine.end());
  int bad = 0;
  for (const std::string& v : bound)
    if (!kernel_declared(v)) {
      std::fprintf(stderr, "the DFlash lists bind %s, which no CMake line declares\n", v.c_str());
      ++bad;
    }
  // The table's rows against every drafter's lists: Qwen3.8's above, its tp halves, Flash-Next's, Qwen4-35B-A3B's,
  // Inkling's and DSpark's; the two part builds tools/probe/probe_df_attn_seqs.cc compares against are bound by name there.
  std::set<std::string> all = bound;
  for (unsigned fmt : {1u, 2u})
    for (unsigned rank : {0u, 1u})
      for (unsigned c : {64u, 80u})
        for (const auto& v : kernels::drafter::tp_draft_variants(fmt, rank, 2, c)) all.insert(v);
  for (unsigned rank : {0u, 1u})   // the batched draft under tp, at 16 and 32 rows
    for (unsigned M : {kernels::drafter::kSeqsRowsHalf, kernels::drafter::kSeqsRows})
      for (const auto& v : kernels::drafter::tp_seqs_variants(rank, M)) all.insert(v);
  all.insert(kernels::drafter::prep_seqs_wide_variant(kernels::drafter::kSeqsRows, true, kernels::drafter::kQwen38Tp.NH));   // and past four requests its projection
  for (unsigned rank : {0u, 1u})   // DSpine's halves under tp
    for (const auto& v : kernels::drafter::tp_spine_draft_variants(rank)) all.insert(v);
  for (bool int4 : {false, true})
    for (const auto& v : kernels::drafter::flash_next_draft_variants(int4)) all.insert(v);
  for (const auto& v : kernels::drafter::qwen4_moe_draft_variants()) all.insert(v);
  // its batched draft (several requests): the blocks packed into 8, 16 or 32 rows, or eight blocks in 32 or 64 rows
  // (DFlashCapture::draft_seqs beside the split head)
  for (unsigned M : {kernels::drafter::kM, kernels::drafter::kSeqsRowsHalf, kernels::drafter::kSeqsRows,
      kernels::drafter::kSeqsRowsWide})
    for (const auto& v : kernels::drafter::qwen4_moe_seqs_variants(M)) all.insert(v);
  for (const auto& v : kernels::drafter::seqs_variants(kernels::drafter::kSeqsRows, false, kernels::drafter::kQwen4Moe,
      kernels::drafter::kSeqsWide)) all.insert(v);
  for (unsigned M : {kernels::drafter::kM, kernels::drafter::kSeqsRows})   // its rows projection over eight requests' rings
    all.insert(kernels::drafter::prep_seqs_wide_variant(M, false, kernels::drafter::kQwen4Moe.NH,
        kernels::drafter::kQwen4Moe.H));
  // Flash-Next's batched draft under tp (its layers on card 0): the same rows and the rows projection
  for (unsigned M : {kernels::drafter::kM, kernels::drafter::kSeqsRowsHalf, kernels::drafter::kSeqsRows,
      kernels::drafter::kSeqsRowsWide})
    for (const auto& v : kernels::drafter::seqs_variants(M, false, kernels::drafter::kFlashNext)) all.insert(v);
  for (const auto& v : kernels::drafter::seqs_variants(kernels::drafter::kSeqsRows, false,
      kernels::drafter::kFlashNext, kernels::drafter::kSeqsWide)) all.insert(v);
  for (unsigned M : {kernels::drafter::kM, kernels::drafter::kSeqsRows})
    all.insert(kernels::drafter::prep_seqs_wide_variant(M, false, kernels::drafter::kFlashNext.NH,
        kernels::drafter::kFlashNext.H));
  // both drafters' pass over nine to sixteen requests in 64 rows
  for (const kernels::drafter::Shape* s : {&kernels::drafter::kQwen4Moe, &kernels::drafter::kFlashNext})
    for (const auto& v : kernels::drafter::seqs_variants(kernels::drafter::kSeqsRowsWide, false, *s,
        kernels::drafter::kSeqsMost)) all.insert(v);
  // the head split by the cards' vocabulary halves under tp (Flash-Next's and Qwen4-35B-A3B's drafters): each half's
  // rerank and the merge of the two halves' lists
  for (unsigned H : {kernels::drafter::kFlashNext.H, kernels::drafter::kQwen4Moe.H})
    for (unsigned rank : {0u, 1u})
      all.insert(kernels::drafter::rerank_half_variant(rank ?
          kernels::drafter::kFlashNext.used - kernels::drafter::kTpVocabHalf : kernels::drafter::kTpVocabHalf,
                                         rank * kernels::drafter::kTpVocabHalf, kernels::drafter::kQwen4MoeCandidates, H));
  all.insert(kernels::drafter::rerank_merge_variant());
  for (bool int4 : {false, true})
    for (const auto& v : kernels::drafter::inkling_dflash2_variants(int4)) all.insert(v);
  for (const auto& v : kernels::drafter::inkling_dflash2_seqs_variants()) all.insert(v);
  for (unsigned rank : {0u, 1u}) {
    all.insert(kernels::drafter::inkling_tp_candidate_variant(rank));
    all.insert(kernels::drafter::inkling_tp_rerank_variant(rank));
    for (unsigned rows : {kernels::drafter::kM,
        kernels::drafter::kSeqsRows}) all.insert(kernels::drafter::merge_variant(kernels::drafter::kInkling.H,
            rows - 1, rank));
    all.insert(kernels::cards::merge_cross_variant(kernels::drafter::kInkling.H, rank));
  }
  all.insert(kernels::drafter::candidate_variant(kernels::drafter::kInklingHeadRows, kernels::drafter::kInkling.used, 64));
  for (unsigned rows : {kernels::drafter::kM,
      kernels::drafter::kSeqsRows}) all.insert(kernels::drafter::embed_norm_variant(kernels::drafter::kInkling.H, rows));
  for (bool int8 : {false, true})
    for (const auto& v : kernels::drafter::dspark_draft_variants(int8)) all.insert(v);
  for (const char* probe : {"drafter_attn_M8_Q32KV8_D128_R2048_W2048_P64_dpas_k4", "drafter_attn_M8_Q32KV8_D128_R2048_W2048_P64_dpas_g256"})
    all.insert(probe);
  // DSpine's scalar and tiled attention: the DPAS part's twins in tests/kernels/dflash_head_kernels_test.cc
  for (unsigned heads : {1u, 4u}) all.insert(kernels::drafter::attn_variant(kernels::drafter::kQwen38Spine, heads, 4));
  // DSpine's DPAS part in the other row-block form a shape does not bind: dflash_head_kernels_test --bench-spine-rb2's
  // sides (one card's grid-z part, a tp card's RB2 twin)
  all.insert(kernels::drafter::attn_dpas_variant(kernels::drafter::kQwen38Spine, kernels::drafter::kSpineAttnKs));
  all.insert("drafter_attn_M16_Q16KV4_D128_R8192_W8192_P128_dpas_k1_g256_blk_rb2");
  for (const auto& v : kernels::sets::kDflash)
    if (!all.count(std::string(v.name))) {
      std::fprintf(stderr, "%.*s is a row of the DFlash kernel table but no drafter's list binds it\n", int(v.name.size()),
                   v.name.data());
      ++bad;
    }
  CHECK_EQ(bad, 0);
  std::printf("dflash_variant_names_test OK: %zu bound names, %zu table rows\n", bound.size(), std::size(kernels::sets::kDflash));
  return 0;
}
