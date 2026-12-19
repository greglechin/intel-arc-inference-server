// host: every binary Qwen3.8-Flash-Next's lists bind with its GDN, QSA and / or shared-expert projections bf16
// (model::Q4Forms; the arms kernels::qwen4exp::dense_bf16_variants, tp_dense_bf16_variants, pf_dense_bf16_variants,
// shared_bf16_variants, pf_shared_bf16_variants) is a name the build makes (the build's kernel_manifest.txt, every
// add_ocloc_kernel name): for each of the seven bf16 combinations, one card's decode, verify at 1..4 rows (both linear
// kinds), the 8-row and 16-row lists, the prompt pass at 2048, 4096 and 8192 rows and its int8 walk; a tensor-parallel
// card's decode, verify, 8- and 16-row lists at both ranks and its prompt pass - each with bf16 and int8 KV, either
// output head form (--lm-head), and the paged twins the several-request lists bind. Then the arms themselves: the
// export's forms bind none of them; a main layer's bf16 q||gate||k||v binds the target's writer at one slice (_S1;
// with the vision tower its M-RoPE twin _MR_S1, the images' positions); a bf16 out_proj under tp crosses through the
// bf16 binary; and with every group bf16 each list holds every arm's names at once. Each with and without the tower.
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <set>
#include <string>
#include <vector>

#include "check.h"
#include "kernels/qwen4exp_kernels.h"
#include "model/qwen4exp.h"

namespace {
namespace kq = kernels::qwen4exp;

// d loaded with its vision tower: the set's kMropeSets form
model::Qwen4ExpDesc with_tower(model::Qwen4ExpDesc d) {
  d.mrope = true;
  return d;
}

// Every name the lists of `d` (its forms, its KV form) bind, one card and tensor parallel.
std::set<std::string> bound(const model::Qwen4ExpDesc& d) {
  const kq::Q4Shapes& sh = kq::shapes(d);
  std::set<std::string> b;
  const auto add = [&](const std::vector<std::string>& v) { b.insert(v.begin(), v.end()); };
  for (bool int8 : {false, true})
    for (bool ple_bf16 : {false, true}) {
      add(kq::decode_variants(d, int8, ple_bf16));
      for (unsigned M = 1; M <= kq::kMtpVerifyRows; ++M) {
        add(kq::verify_variants(d, M, int8, ple_bf16));
        add(kq::verify_variants(d, M, int8, ple_bf16, kernels::LinearKind::Gemv));
      }
      add(kq::wide_variants(d, int8, ple_bf16));
      for (unsigned M = kq::kMtpVerifyRows + 1; M <= kq::kDfRows; ++M) add(kq::wide_variants(d, int8, ple_bf16, M));
      for (unsigned C : {kq::kPfC, kq::kPfCWide, 8192u}) {
        add(kq::kv8_variants(kq::prefill_variants(d, ple_bf16, C), d.kv8));
        add(kq::kv8_variants(kq::tp_prefill_variants(d, ple_bf16, C), d.kv8));
      }
    }
  add(kq::pf_int8_variants(d, sh));
  add(kq::pf_int8_variants(model::q4_tp_card(d, 0), sh));
  for (unsigned rank : {0u, 1u})
    for (bool table : {false, true})
      for (bool int8 : {false, true}) {   // the head's half in each form (--lm-head)
        add(kq::kv8_variants(kq::tp_decode_variants(d, rank, table, 1, false, false, int8), d.kv8));
        for (unsigned M = 1; M <= kq::kMtpVerifyRows; ++M)
          add(kq::kv8_variants(kq::tp_decode_variants(d, rank, table, M, true, false, int8), d.kv8));
        for (unsigned M : {5u, 6u, 7u, 8u, kq::kWideRows})
          add(kq::kv8_variants(kq::tp_wide_variants(model::q4_tp_card(d, rank), rank, table, M, sh, int8), d.kv8));
      }
  const std::vector<std::string> lists(b.begin(), b.end());
  add(kq::paged_twins(lists, sh));   // several requests: the KV binaries' paged twins
  return b;
}
}  // namespace

int main(int argc, char** argv) {
  CHECK(argc == 2);
  std::set<std::string> built;
  std::ifstream f(argv[1]);
  for (std::string line; std::getline(f, line);)
    if (!line.empty()) built.insert(line);
  CHECK(!built.empty());
  const model::Qwen4ExpDesc& d = model::qwen4exp();
  std::set<std::string> arm;   // what the bf16 forms bind that the export's does not
  const std::set<std::string> base = [&] {
    std::set<std::string> s;
    for (const model::Qwen4ExpDesc& t : {d, with_tower(d)})
      for (bool kv8 : {false, true}) {
        model::Qwen4ExpDesc k = t;
        k.kv8 = kv8;
        for (const std::string& v : bound(k)) s.insert(v);
      }
    return s;
  }();
  int bad = 0;
  constexpr model::Q4Form I4 = model::Q4Form::Int4, B16 = model::Q4Form::Bf16;
  for (const bool tower : {false, true})
    for (const model::Q4Form g : {I4, B16})
      for (const model::Q4Form q : {I4, B16})
        for (const model::Q4Form sx : {I4, B16})
          for (bool kv8 : {false, true}) {
            if (g == I4 && q == I4 && sx == I4) continue;
            model::Qwen4ExpDesc f = tower ? with_tower(d) : d;
            f.forms.gdn = g;
            f.forms.qsa = q;
            f.forms.shared = sx;
            f.kv8 = kv8;
            for (const std::string& v : bound(f)) {
              if (!base.count(v)) arm.insert(v);
              if (!built.count(v)) {
                std::fprintf(stderr, "GDN %s / QSA %s / shared %s (%s KV%s): the lists bind %s, which no CMake line "
                             "builds\n", model::q4_form_name(g), model::q4_form_name(q), model::q4_form_name(sx),
                             kv8 ? "int8" : "bf16", tower ? ", the tower" : "", v.c_str());
                ++bad;
              }
            }
          }
  if (bad) return 1;
  // the arm's names: the bf16 GEMVs, the _S1 writers and combines, the bf16 slabs, the bf16 crossing, the shared
  // expert's _SHB MoE and its prompt pass (_SHP, the SiLU GEMM) - nothing else
  for (const std::string& v : arm)
    CHECK(v.rfind("gemv_bf16_", 0) == 0 || v.find("_S1") != std::string::npos ||
          v.rfind("q4_pf_bf16_slab_", 0) == 0 || v.rfind("tp_cross_", 0) == 0 || v.find("_SHB") != std::string::npos ||
          v.find("_SHP") != std::string::npos || v.rfind("pf_gemm_", 0) == 0);
  CHECK(arm.count("gemv_bf16_M1_K2560_N16384") && arm.count("gemv_bf16_M8_K2560_N16384_RGS") &&
        arm.count("q4_pf_bf16_slab_K2560_N16384") && arm.count("gemv_bf16_M1_K2560_N8192") &&
        arm.count("attn_prep_M4_Q12KV1_S1_KV8") && arm.count("attn_prep_M4_Q12KV1_MR_S1_KV8") &&
        arm.count("tp_cross_M1_K2560_G80_S1_X_R1_sum") && arm.count("tp_cross_M16_K2560_G80_S1_X_R0_sum") &&
        arm.count("q4_pf_bf16_slab_K3072_N2560") && arm.count("attn_prep_M1_Q24KV2_MR_S1") &&
        arm.count("attn_prep_M16_Q24KV2_MR_S1_KV8"));
  // a main layer's bf16 q||gate||k||v: the target's writer at one slice, with the tower its M-RoPE twin; the head's
  // bf16 one keeps index positions
  CHECK_EQ(kq::attn_prep_q4_variant(1, 1, kq::kFlashNextMr, true), std::string("attn_prep_M1_Q24KV2_MR_S1"));
  CHECK_EQ(kq::attn_prep_q4_variant(1, 1, kq::kFlashNext, true), std::string("attn_prep_M1_Q24KV2_S1"));
  CHECK_EQ(kq::attn_prep_q4_variant(1, 1, kq::kFlashNextMr), std::string("attn_prep_M1_Q24KV2_S1"));
  CHECK_EQ(kq::tp_attn_prep_variant(2, kq::kFlashNextMr, 1), std::string("attn_prep_M2_Q12KV1_MR_S1"));
  CHECK_EQ(kq::tp_attn_prep_variant(2, kq::kFlashNext, 1), std::string("attn_prep_M2_Q12KV1_S1"));
  // every group bf16: each list holds the GDN / QSA arm's names and the shared expert's swaps together
  {
    model::Qwen4ExpDesc a = d;
    a.forms.gdn = a.forms.qsa = a.forms.shared = model::Q4Form::Bf16;
    const auto has = [](const std::vector<std::string>& v, const std::string& n) {
      return std::find(v.begin(), v.end(), n) != v.end();
    };
    // (a one-card list binds no int4 shared expert but its _HCT finishes, which read the partials only)
    const auto none_sh4 = [](const std::vector<std::string>& v) {
      return std::none_of(v.begin(), v.end(), [](const std::string& n) {
        return n.find("_SH4") != std::string::npos && !n.ends_with("_HCT");
      });
    };
    const auto any_shb = [](const std::vector<std::string>& v) {
      return std::any_of(v.begin(), v.end(), [](const std::string& n) { return n.find("_SHB") != std::string::npos; });
    };
    const std::vector<std::string> one = kq::decode_variants(a, true, true);
    const std::vector<std::string> ver = kq::verify_variants(a, 3, true, true);
    CHECK(has(one, "gemv_bf16_M1_K2560_N16384") && has(one, "attn_prep_M1_Q24KV2_S1") && none_sh4(one));
    CHECK(has(ver, "attn_prep_M3_Q24KV2_S1") && none_sh4(ver));
    CHECK(has(kq::decode_variants(with_tower(a), true, true), "attn_prep_M1_Q24KV2_MR_S1"));
    CHECK(any_shb(one) && any_shb(ver));
    // a tp card's: its per-row binary's finish (q4_moe_finish_mail) stays the int4 build's, the _SHB twin beside it
    const std::vector<std::string> tp = kq::tp_decode_variants(a, 1, true, 1, false, false, false);
    CHECK(has(tp, "attn_prep_M1_Q12KV1_S1") && has(tp, kq::tp_bf16_cross_variant(1, 1)) && any_shb(tp) &&
          has(tp, "gemv_bf16_M1_K2560_N124160"));   // and the head's bf16 half (--lm-head bf16)
    const std::vector<std::string> pf = kq::prefill_variants(a, true, kq::kPfC);
    CHECK(has(pf, "q4_pf_bf16_slab_K2560_N16384") && has(pf, kq::pf_moe_shp_variant()));
  }
  // a bf16 out_proj under tp: the card's list binds the bf16 crossing beside the int4 one o_proj still uses, both at
  // the link's one layout (the wide lists', at every row count)
  {
    model::Qwen4ExpDesc g = d;
    g.forms.gdn = model::Q4Form::Bf16;
    const std::vector<std::string> v = kq::tp_decode_variants(g, 0, true, 1, false);
    const std::set<std::string> s(v.begin(), v.end());
    CHECK(s.count(kq::tp_bf16_cross_variant(0, 1)) && s.count(kq::tp_wide_sum_variant(0, 1)));
    CHECK_EQ(kq::tp_bf16_cross_variant(0, 1), std::string("tp_cross_M1_K2560_G80_S1_X_R0_sum"));
  }
  std::printf("qwen4exp_bf16_names_test OK: %zu names the bf16 forms add, every bound name built\n", arm.size());
  return 0;
}
