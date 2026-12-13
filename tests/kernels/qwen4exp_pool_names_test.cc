// The paged binaries Qwen3.8-Flash-Next's pool-form lists bind (kernels::qwen4exp::pool_variants - the names
// runtime/qwen4exp/qwen4exp_capture.cc and qwen4exp_prefill.cc form with kernels::kv_paged) against the ones
// src/kernels/CMakeLists.txt's pool block builds (passed as arguments: B70_Q4EXP_POOL_KERNELS, `kernel_<name>`), with
// the build's switches: `--kv8 0|1 --tp 0|1 --mtp 0|1 --m8 0|1`. Host only: every name bound is built, every name built
// is bound, and each is its contiguous twin's name with kernels::kv_paged's suffix. After `--set <name>` a shape set's
// (B70_Q4EXP_POOL_KERNELS_<name>; a MoE set's int8 KV forms too with --kv8 1; `--tp-set` a MoE set with its
// tensor-parallel card): its pool-form names are built by its block or Flash-Next's (a shared name), and every one its
// block lists is bound.
#include <cstdio>
#include <map>
#include <set>
#include <string>

#include "check.h"
#include "kernels/qwen4exp_kernels.h"

int main(int argc, char** argv) {
  namespace kq = kernels::qwen4exp;
  std::set<std::string> built;
  std::map<std::string, std::set<std::string>> sets;
  std::set<std::string> tp_sets;
  std::string set;
  bool kv8 = false, tp = false, mtp = false, m8 = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if ((a == "--set" || a == "--tp-set") && i + 1 < argc) {
      set = argv[++i];
      sets[set];
      if (a == "--tp-set") tp_sets.insert(set);
      continue;
    }
    if (a == "--kv8" || a == "--tp" || a == "--mtp" || a == "--m8") {
      CHECK(i + 1 < argc);
      const bool on = std::string(argv[++i]) == "1";
      (a == "--kv8" ? kv8 : a == "--tp" ? tp : a == "--mtp" ? mtp : m8) = on;
      continue;
    }
    CHECK(a.rfind("kernel_", 0) == 0);
    (set.empty() ? built : sets[set]).insert(a.substr(7));
  }
  CHECK(!built.empty());
  const std::string pg = kernels::kv_paged("");
  CHECK(pg == "_PG2048");
  std::set<std::string> bound;
  for (const std::string& v : kq::pool_variants(kv8, tp, mtp, m8, kq::kFlashNext, true)) {   // the bf16 QSA writers too
    CHECK(v.size() > pg.size() && v.compare(v.size() - pg.size(), pg.size(), pg) == 0);
    CHECK(bound.insert(v).second);   // no name twice
  }
  for (const std::string& v : bound)
    if (!built.count(v)) {
      std::fprintf(stderr, "a Qwen3.8-Flash-Next pool-form list binds %s, which no CMake line builds\n", v.c_str());
      return 1;
    }
  for (const std::string& b : built)
    if (!bound.count(b)) {
      std::fprintf(stderr, "%s is in B70_Q4EXP_POOL_KERNELS but nothing binds it\n", b.c_str());
      return 1;
    }
  // the names the walks form (a few, by hand)
  CHECK(bound.count("attn_prep_M1_Q24KV2_MR_PG2048") && bound.count("q4_qsa_M1_T512_W1024_MR_I4H_PG2048") &&
        bound.count("q4_qsa_attn_M1_T32_PG2048") && bound.count("q4_qsa_M2048_T512_W256_MR_PF_I4H_PG2048") &&
        bound.count("pf_flash_attn_Q24KV2_PG2048") && bound.count("q4_pf_sparse_attn_Q24KV2_PG2048"));
  CHECK(!kv8 || (bound.count("q4_qsa_attn_M1_T32_KV8_PG2048") && bound.count("pf_attn_prep_kv8_Q24KV2_MR_I8S_PG2048") &&
                 bound.count("q4_pf_sparse_attn_Q24KV2_KV8_I8S_PG2048")));
  CHECK(!(mtp && m8) || bound.count("q4_qsa_M16_T512_W1024_MR_PF_I4H_LD640_PG2048"));
  CHECK(!mtp || (bound.count("attn_prep_M2_Q24KV2_S1_PG2048") && bound.count("q4_qsa_M2048_T512_W256_PF_I4H_PG2048") &&
                 bound.count("pf_attn_prep_q16_Q24KV2_KVO_PG2048")));   // the MTP head keeps index positions
  CHECK(!tp || (bound.count("attn_prep_M1_Q12KV1_MR_PG2048") && bound.count("pf_attn_prep_q16_Q12KV1_MR_PG2048")));
  // a main layer's bf16 q||gate||k||v (the bf16 QSA projections): the target's twin at one slice, which the export's
  // forms do not check for at startup, and one card's 16-row list over several requests (its RUNS twin)
  CHECK(kq::pool_variants(kv8, tp, mtp, m8).size() + (1 + tp) * (kv8 ? 2 : 1) * (mtp ? (m8 ? 9 : 4) : 1) +
            (mtp && m8 ? (kv8 ? 2 : 1) : 0) ==
        kq::pool_variants(kv8, tp, mtp, m8, kq::kFlashNext, true).size());
  CHECK(bound.count("attn_prep_M1_Q24KV2_MR_S1_PG2048") && (!tp || bound.count("attn_prep_M1_Q12KV1_MR_S1_PG2048")));
  CHECK(!(mtp && m8) || bound.count("attn_prep_M16_Q24KV2_MR_S1_RUNS4_PG2048"));
  for (const auto& [name, own] : sets) {
    const kq::Q4Shapes* sh = nullptr;
    for (const kq::Q4Shapes* s : kq::kShapeSets)
      if (s != &kq::kFlashNext && name == s->name) sh = s;
    CHECK(sh != nullptr);
    std::set<std::string> sb;
    for (const std::string& v : kq::pool_variants(kv8 && !sh->dense, tp && tp_sets.count(name), mtp, m8, *sh))
      sb.insert(v);
    if (kq::qsa_tag(*sh).empty())   // the 4 x 128 indexer's set (q4m): the bf16 indexer's twins (B70_QSA_BF16=1)
      for (const std::string& v : kq::idx_bf16_variants(kq::pool_variants(kv8, false, mtp, m8, *sh), true))
        if (v.find("_RUNS4") == std::string::npos) sb.insert(v);   // its RUNS indexer is the int4 one's: runs alone
    int bad = 0;
    for (const std::string& v : sb)
      if (!own.count(v) && !built.count(v)) {
        std::fprintf(stderr, "a %s pool-form list binds %s, which no CMake line builds\n", sh->name, v.c_str());
        ++bad;
      }
    for (const std::string& b : own)
      if (!sb.count(b)) {
        std::fprintf(stderr, "%s is in B70_Q4EXP_POOL_KERNELS_%s but nothing binds it\n", b.c_str(), sh->name);
        ++bad;
      }
    if (bad) return 1;
    std::printf("qwen4exp_pool_names_test: %s %zu paged names, %zu its own\n", sh->name, sb.size(), own.size());
  }
  std::printf("qwen4exp_pool_names_test: %zu paged binaries, bound and built\n", bound.size());
  return 0;
}
