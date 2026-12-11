// host: every binary Qwen3.8-Flash-Next's lists bind with its GDN and / or QSA projections bf16 (model::Q4Forms; the
// arms kernels::qwen4exp::dense_bf16_variants, tp_dense_bf16_variants, pf_dense_bf16_variants) is a name the build
// makes (the build's kernel_manifest.txt, every add_ocloc_kernel name): for each of the three bf16 forms (GDN, QSA,
// both), one card's decode, verify at 1..4 rows (both linear kinds), the 8-row and 16-row lists, the prompt pass at 2048,
// 4096 and 8192 rows and its int8 walk; a tensor-parallel card's decode, verify, 8- and 16-row lists at both ranks and
// its prompt pass - each with bf16 and int8 KV, and the paged twins the several-request lists bind. Then the arms
// themselves: the export's forms bind none of them, and a bf16 out_proj under tp crosses through the bf16 binary.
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
  add(kq::pf_int8_variants(d));
  add(kq::pf_int8_variants(model::q4_tp_card(d, 0)));
  for (unsigned rank : {0u, 1u})
    for (bool table : {false, true}) {
      add(kq::kv8_variants(kq::tp_decode_variants(d, rank, table, 1, false), d.kv8));
      for (unsigned M = 1; M <= kq::kMtpVerifyRows; ++M)
        add(kq::kv8_variants(kq::tp_decode_variants(d, rank, table, M, true), d.kv8));
      for (unsigned M : {5u, 6u, 7u, 8u, kq::kWideRows})
        add(kq::kv8_variants(kq::tp_wide_variants(model::q4_tp_card(d, rank), rank, table, M, sh), d.kv8));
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
    std::set<std::string> s = bound(d);
    model::Qwen4ExpDesc k = d;
    k.kv8 = true;
    for (const std::string& v : bound(k)) s.insert(v);
    return s;
  }();
  int bad = 0;
  for (const model::Q4Form g : {model::Q4Form::Int4, model::Q4Form::Bf16})
    for (const model::Q4Form q : {model::Q4Form::Int4, model::Q4Form::Bf16})
      for (bool kv8 : {false, true}) {
        if (g == model::Q4Form::Int4 && q == model::Q4Form::Int4) continue;
        model::Qwen4ExpDesc f = d;
        f.forms.gdn = g;
        f.forms.qsa = q;
        f.kv8 = kv8;
        for (const std::string& v : bound(f)) {
          if (!base.count(v)) arm.insert(v);
          if (!built.count(v)) {
            std::fprintf(stderr, "GDN %s / QSA %s (%s KV): the lists bind %s, which no CMake line builds\n",
                         model::q4_form_name(g), model::q4_form_name(q), kv8 ? "int8" : "bf16", v.c_str());
            ++bad;
          }
        }
      }
  if (bad) return 1;
  // the arm's names: the bf16 GEMVs, the _S1 writers and combines, the bf16 slabs and the bf16 crossing - nothing else
  for (const std::string& v : arm)
    CHECK(v.rfind("gemv_bf16_", 0) == 0 || v.find("_S1") != std::string::npos ||
          v.rfind("q4_pf_bf16_slab_", 0) == 0 || v.rfind("tp_cross_", 0) == 0);
  CHECK(arm.count("gemv_bf16_M1_K2560_N16384") && arm.count("gemv_bf16_M8_K2560_N16384_RGS") &&
        arm.count("q4_pf_bf16_slab_K2560_N16384") && arm.count("gemv_bf16_M1_K2560_N8192") &&
        arm.count("attn_prep_M4_Q12KV1_S1_KV8") && arm.count("tp_cross_M1_K2560_G40_S1_X_R1_sum_MR32") &&
        arm.count("tp_cross_M16_K2560_G80_S1_X_R0_sum") && arm.count("q4_pf_bf16_slab_K3072_N2560"));
  // a bf16 out_proj under tp: the card's list binds the bf16 crossing beside the int4 one o_proj still uses
  {
    model::Qwen4ExpDesc g = d;
    g.forms.gdn = model::Q4Form::Bf16;
    const std::vector<std::string> v = kq::tp_decode_variants(g, 0, true, 1, false);
    const std::set<std::string> s(v.begin(), v.end());
    CHECK(s.count(kq::tp_bf16_cross_variant(0, 1, false)) && s.count(kq::tp_sum_variant(0, 1, true)));
    CHECK_EQ(kq::tp_bf16_cross_variant(0, 1, false), std::string("tp_cross_M1_K2560_G40_S1_X_R0_sum_MR32"));
  }
  std::printf("qwen4exp_bf16_names_test OK: %zu names the bf16 forms add, every bound name built\n", arm.size());
  return 0;
}
