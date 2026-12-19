// the binaries a Qwen3.8-Flash-Next decode list binds (kernels::qwen4exp::decode_variants - the
// names runtime/qwen4exp/qwen4exp_capture.cc forms) for every head form, attention form, PLE scale form, card count and
// the GDN / QSA projections' forms (int4 or bf16 each), against the ones src/kernels/CMakeLists.txt's block
// builds (passed as arguments: tests/CMakeLists.txt's B70_Q4EXP_DECODE_KERNELS, `kernel_<name>`; the reused
// binaries other blocks build - Qwen3.8's gdn_step_M1 / argmax, Kolibri's shared shapes - are in the list
// too). Host only: a name the capture would ask for that no CMake line builds fails here on the Mac, not at capture
// on the GPU machine; and nothing in the list is dead.
// The shape sets (after `--set <name>`: src/kernels/CMakeLists.txt's B70_Q4_SET_<name>, `kernel_<name>` or
// `missing_<name>` where no target builds it; after `--gemm-sm` the small-M block's binaries): every name the set's
// one-card lists bind - decode, verify at M 1..4, the 8-row lists (a MoE set's) and the 16-row list, the draft step, the prompt pass and its head pass at
// 2048, 4096 and 8192 rows, the int8 walk - is built, and every binary the set lists is bound. The descriptor is the set's
// config (tools/quantize/qwen4exp/shapes/<name>.config.json). After `--tp-set <name>` (B70_Q4_SET_TP_<name>): every
// name a tensor-parallel card's lists bind - decode, verify at M 1..4 each rank, the prompt pass at 2048, 4096 and 8192 rows,
// the int8 walk - is the set's, the tp block's or the small-M block's, and every binary the tp block lists is bound.
// After `--mr` (before the first `--set`): every `_MR` twin src/kernels/CMakeLists.txt builds at Flash-Next's heads
// (one card and a tp card; decode, verify, the 8- and 16-row lists, the prompt pass at 2048..16384 rows, bf16 and int8
// KV, the int8 walk) - each is bound by a list loaded with the vision tower (Qwen4ExpDesc::mrope), and every `_MR`
// name a list binds is built. Every list of every set, one card and tp: without the tower it binds no M-RoPE build;
// with it, the same names with the target's KV writers swapped for their `_MR` twins.
#include <algorithm>
// After `--shb` (B70_Q4EXP_SHB_KERNELS) and `--shb-reused` (binaries other blocks build): every name Flash-Next's lists
// bind for a checkpoint whose shared expert is bf16, beyond the int4 export's, is built, and the block's all bound.
#include <cctype>
#include <cstdio>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "check.h"
#include "common/json.h"
#include "kernels/qwen4exp_kernels.h"
#include "model/qwen4exp.h"

namespace {
namespace kq = kernels::qwen4exp;

// d loaded with its vision tower: the set's kMropeSets form
model::Qwen4ExpDesc with_tower(model::Qwen4ExpDesc d) {
  d.mrope = true;
  return d;
}

// Where n carries the M-RoPE tag (kq::mr_tag), or npos: "_MR" not followed by a digit (a row count).
size_t mr_at(const std::string& n) {
  for (size_t at = n.find("_MR"); at != std::string::npos; at = n.find("_MR", at + 1))
    if (at + 3 == n.size() || !std::isdigit(static_cast<unsigned char>(n[at + 3]))) return at;
  return std::string::npos;
}

// `off` (no vision tower) binds no M-RoPE build; `on` (the tower) binds the same names with `twins` of them swapped
// for their _MR builds (none for a set without M-RoPE).
int check_twins(const std::string& what, const std::set<std::string>& off, const std::set<std::string>& on,
                bool twins) {
  int bad = 0;
  for (const std::string& n : off)
    if (mr_at(n) != std::string::npos) {
      std::fprintf(stderr, "%s without a vision tower binds %s, an M-RoPE build\n", what.c_str(), n.c_str());
      ++bad;
    }
  std::set<std::string> plain;
  size_t mr = 0;
  for (const std::string& n : on) {
    const size_t at = mr_at(n);
    mr += at != std::string::npos;
    plain.insert(at == std::string::npos ? n : n.substr(0, at) + n.substr(at + 3));
  }
  if (plain != off) {
    std::fprintf(stderr, "%s with a vision tower binds other names than the plain ones' twins\n", what.c_str());
    ++bad;
  }
  if ((mr != 0) != twins) {
    std::fprintf(stderr, "%s with a vision tower binds %zu M-RoPE builds\n", what.c_str(), mr);
    ++bad;
  }
  return bad;
}

// Every name the set's one-card lists bind: bf16 KV, and a MoE set's int8 KV (--kv-cache int8) as well; a MoE set's
// rows list's MoE; at the 4 x 128 indexer (q4m) the bf16 indexer's (B70_QSA_BF16=1) too.
std::set<std::string> set_bound_kv(const model::Qwen4ExpDesc& d);
std::set<std::string> set_bound(const model::Qwen4ExpDesc& d) {
  std::set<std::string> b;
  for (const bool idx_bf16 : {false, true}) {
    if (idx_bf16 && !kq::qsa_tag(kq::shapes(d)).empty()) continue;
    for (const bool kv8 : {false, true}) {
      if (kv8 && d.dense()) continue;
      model::Qwen4ExpDesc k = d;
      k.kv8 = kv8;
      k.idx_bf16 = idx_bf16;
      for (const std::string& v : set_bound_kv(k)) b.insert(v);
    }
  }
  return b;
}
std::set<std::string> set_bound_kv(const model::Qwen4ExpDesc& d) {
  const kq::Q4Shapes& sh = kq::shapes(d);
  std::set<std::string> b;
  const auto add = [&](const std::vector<std::string>& v) { b.insert(v.begin(), v.end()); };
  for (bool int8 : {false, true})
    for (bool ple_bf16 : {false, true}) {
      add(kq::decode_variants(d, int8, ple_bf16));
      for (unsigned M = 1; M <= kq::kMtpVerifyRows; ++M) add(kq::verify_variants(d, M, int8, ple_bf16));
      add(kq::wide_variants(d, int8, ple_bf16));
      if (!d.dense())   // a MoE set's 8-row lists (a DFlash drafter's verify, with the head's KV pass for its check)
        for (unsigned M = kq::kMtpVerifyRows + 1; M <= kq::kDfRows; ++M) add(kq::wide_variants(d, int8, ple_bf16, M));
      add(kq::kv8_variants(kq::idx_bf16_variants(kq::draft_variants(int8, sh), d.idx_bf16), d.kv8));
      for (unsigned C : {kq::kPfC, kq::kPfCWide, 8192u, kq::kPfCMax}) {
        add(kq::kv8_variants(kq::prefill_variants(d, ple_bf16, C), d.kv8));
        add(kq::kv8_variants(kq::idx_bf16_variants(kq::mtp_prefill_variants(C, sh), d.idx_bf16), d.kv8));
        if (d.has_ple()) b.insert(kq::pf_ple_gather_variant(true, C, true, sh));   // --n-gram-location ssd
      }
    }
  add(kq::pf_int8_variants(d, sh));
  if (!d.dense())   // the lists over several requests' verifies (Qwen4ExpEngine::verify_rows): 16 rows, and 8 for two
    for (unsigned M : {kq::kDfRows, kq::kWideRows})   // requests at 4 rows beside the drafter
      for (bool table : {false, true})
        b.insert(kq::rows_moe_variant(M, table, sh, d.forms.shared == model::Q4Form::Bf16));
  if (!d.dense())   // the GDN step over their runs: 4 rows each, or beside the drafter one or two at 8
    for (unsigned M : {kq::kMtpVerifyRows, kq::kDfRows})
      for (unsigned n : {2u, 3u}) b.insert(kq::gdn_defer_runs_variant(M, n, sh));
  if (!d.dense())   // one draft step over several requests (Qwen4ExpEngine::draft_rows): the head layer at a row each
    for (bool int8 : {false, true})
      for (unsigned M = 2; M <= kq::kMtpVerifyRows; ++M) add(kq::draft_rows_variants(M, int8, kernels::gemv_kind(M), sh));
  return b;
}

constexpr char kQ4dConfig[] = {
#embed "../../tools/quantize/qwen4exp/shapes/q4d.config.json" suffix(, 0)
};
constexpr char kQ4mConfig[] = {
#embed "../../tools/quantize/qwen4exp/shapes/q4m.config.json" suffix(, 0)
};

model::Qwen4ExpDesc set_desc(const kq::Q4Shapes& sh) {
  const std::string name = sh.name;
  CHECK(name == "q4d" || name == "q4m");
  return model::qwen4exp_desc(common::json::parse(name == "q4d" ? kQ4dConfig : kQ4mConfig), model::Q4Forms{});
}

// Every name a tensor-parallel card's lists bind (bf16 and int8 KV): both ranks, the expert table or not, either head
// form, the CPU's host-RAM half experts, decode and verify at M 1..4, the 16-row list and (q4m) the drafter's 8-row
// ones and 32-row one, the prompt pass at every chunk width and PLE scale form, the int8 walk.
std::set<std::string> tp_bound_kv(const model::Qwen4ExpDesc& d);
std::set<std::string> tp_bound(const model::Qwen4ExpDesc& d) {
  std::set<std::string> b = tp_bound_kv(d);
  model::Qwen4ExpDesc k = d;
  k.kv8 = true;
  for (const std::string& v : tp_bound_kv(k)) b.insert(v);
  return b;
}
std::set<std::string> tp_bound_kv(const model::Qwen4ExpDesc& d) {
  const kq::Q4Shapes& sh = kq::shapes(d);
  std::set<std::string> b;
  const auto add = [&](const std::vector<std::string>& v) { b.insert(v.begin(), v.end()); };
  for (unsigned rank : {0u, 1u})
    for (bool table : {false, true})
      for (bool int8 : {false, true}) {   // the head's half in each form (--lm-head)
        add(kq::kv8_variants(kq::tp_decode_variants(d, rank, table, 1, false, false, int8), d.kv8));
        for (unsigned M = 1; M <= kq::kMtpVerifyRows; ++M)
          add(kq::kv8_variants(kq::tp_decode_variants(d, rank, table, M, true, false, int8), d.kv8));
      }
  const bool shb = d.forms.shared == model::Q4Form::Bf16;
  for (unsigned M = 1; M <= kq::kMtpVerifyRows; ++M)
    b.insert(kq::tp_moe_mail_variant(true, M, M > 1 || kq::moe_union_one_row(sh), true, sh, shb));
  if (!d.dense()) {   // the 16-row list a card (B70_VERIFY_M8), q4m's 8-row ones, the CPU route's MoE beside
    std::vector<unsigned> rows{kq::kWideRows};
    if (kq::is_set(sh, kq::kQwen4Moe))
      for (unsigned M = kq::kMtpVerifyRows + 1; M <= kq::kDfRows; ++M) rows.push_back(M);
    for (unsigned rank : {0u, 1u})
      for (unsigned M : rows) {
        for (bool table : {false, true})
          for (bool int8 : {false, true})
            add(kq::kv8_variants(kq::tp_wide_variants(model::q4_tp_card(d, rank), rank, table, M, sh, int8), d.kv8));
        b.insert(kq::tp_wide_moe_variant(M, true, true, sh, shb));
        b.insert(kq::hc_combine_norm_variant(M, kq::HcSrc::Slices, 1, true, sh));   // the replicated rows' fold
      }
    for (unsigned M : {kq::kMtpVerifyRows, kq::kDfRows})   // the drafter's list over several requests' runs
      for (unsigned n : {2u, 3u}) b.insert(kq::tp_gdn_defer_runs_variant(M, n, sh));
    if (kq::is_set(sh, kq::kQwen4Moe)) {   // q4m's 32-row list over five to eight requests
      for (unsigned rank : {0u, 1u})
        for (bool table : {false, true})
          for (bool int8 : {false, true})
            add(kq::kv8_variants(kq::tp_wide_variants(model::q4_tp_card(d, rank), rank, table, kq::kTpRows, sh, int8),
                                 d.kv8));
      add(kq::tp_rows_variants(sh));
    }
  }
  for (bool ple_bf16 : {false, true})
    for (unsigned C : {kq::kPfC, kq::kPfCWide, 8192u, kq::kPfCMax}) add(kq::kv8_variants(kq::tp_prefill_variants(d, ple_bf16, C), d.kv8));
  add(kq::pf_int8_variants(model::q4_tp_card(d, 0), sh));
  return b;
}

int check_tp_set(const kq::Q4Shapes& sh, const std::set<std::string>& listed, const std::set<std::string>& missing,
                 const std::set<std::string>& set_listed, const std::set<std::string>& gemm_sm) {
  const model::Qwen4ExpDesc d = set_desc(sh);
  const std::set<std::string> off = tp_bound(d), on = tp_bound(with_tower(d));
  int bad = check_twins(std::string(sh.name) + " tp", off, on, kq::shapes(with_tower(d)).mrope);
  std::set<std::string> bound = off;
  bound.insert(on.begin(), on.end());
  for (const std::string& v : bound)
    if (!listed.count(v) && !set_listed.count(v) && !gemm_sm.count(v)) {
      std::fprintf(stderr, "the %s tensor-parallel lists bind %s, which neither B70_Q4_SET_TP_%s nor B70_Q4_SET_%s lists\n",
                   sh.name, v.c_str(), sh.name, sh.name);
      ++bad;
    }
  for (const std::string& v : missing) {
    std::fprintf(stderr, "B70_Q4_SET_TP_%s lists %s, which no CMake line builds\n", sh.name, v.c_str());
    ++bad;
  }
  for (const std::string& v : listed)
    if (!bound.count(v)) {
      std::fprintf(stderr, "B70_Q4_SET_TP_%s lists %s, which no %s tensor-parallel list binds\n", sh.name, v.c_str(),
                   sh.name);
      ++bad;
    }
  std::printf("%s tp: %zu bound names, %zu tp binaries\n", sh.name, bound.size(), listed.size() + missing.size());
  return bad;
}

// Every name Flash-Next's lists bind with the descriptor's shared form: one card's (set_bound), a tp card's (tp_bound,
// and the 8-row lists Flash-Next's tp block builds), the CPU route's MoE forms, the per-row table MoE at 2..4 rows (the
// union's reference under CaptureOptions::force_per_row_moe).
std::set<std::string> flash_next_bound(const model::Qwen4ExpDesc& d) {
  const kq::Q4Shapes& sh = kq::shapes(d);
  const bool shb = d.forms.shared == model::Q4Form::Bf16;
  std::set<std::string> b = set_bound(d);
  for (const std::string& v : tp_bound(d)) b.insert(v);
  for (unsigned rank : {0u, 1u})
    for (unsigned M = kq::kMtpVerifyRows + 1; M <= kq::kDfRows; ++M) {
      for (bool table : {false, true})
        for (const std::string& v : kq::tp_wide_variants(model::q4_tp_card(d, rank), rank, table, M, sh)) b.insert(v);
      b.insert(kq::tp_wide_moe_variant(M, true, true, sh, shb));
    }
  for (unsigned M = 1; M <= kq::kMtpVerifyRows; ++M) {
    b.insert(kq::moe_variant(M, shb, true, M > 1, true, sh));
    if (M > 1) b.insert(kq::moe_variant(M, shb, true, false, false, sh));
  }
  for (unsigned M : {5u, 6u, 7u, 8u, kq::kWideRows}) b.insert(kq::wide_moe_variant(M, true, true, sh, shb));
  return b;
}
// A checkpoint whose shared expert is bf16 (model::Q4Forms::shared): every name its lists bind beyond the int4 export's
// is the bf16 shared block's (B70_Q4EXP_SHB_KERNELS) or another block's (`reused`), and the block's every binary is
// bound by one of them.
int check_shb(const std::set<std::string>& listed, const std::set<std::string>& reused) {
  model::Qwen4ExpDesc d = model::qwen4exp();
  const std::set<std::string> int4 = flash_next_bound(d);
  d.forms.shared = model::Q4Form::Bf16;
  const std::set<std::string> bound = flash_next_bound(d);
  int bad = 0;
  size_t added = 0;
  for (const std::string& v : bound)
    if (!int4.count(v)) {
      ++added;
      if (!listed.count(v) && !reused.count(v)) {
        std::fprintf(stderr, "the bf16 shared expert's lists bind %s, which B70_Q4EXP_SHB_KERNELS does not list\n",
                     v.c_str());
        ++bad;
      }
    }
  for (const std::string& v : listed)
    if (!bound.count(v)) {
      std::fprintf(stderr, "B70_Q4EXP_SHB_KERNELS lists %s, which no bf16 shared expert's list binds\n", v.c_str());
      ++bad;
    }
  std::printf("bf16 shared expert: %zu names beyond the int4 export's, %zu block binaries\n", added, listed.size());
  return bad;
}

int check_set(const kq::Q4Shapes& sh, const std::set<std::string>& listed, const std::set<std::string>& missing,
              const std::set<std::string>& gemm_sm) {
  const model::Qwen4ExpDesc d = set_desc(sh);
  CHECK(kq::shapes_of(d) == &sh && d.dense() == (sh.dense != 0) && d.has_ple() == (sh.ple_heads != 0));
  const std::set<std::string> off = set_bound(d), on = set_bound(with_tower(d));
  int bad = check_twins(sh.name, off, on, kq::shapes(with_tower(d)).mrope);
  std::set<std::string> bound = off;
  bound.insert(on.begin(), on.end());
  for (const std::string& v : bound)
    if (!listed.count(v) && !gemm_sm.count(v)) {
      std::fprintf(stderr, "the %s lists bind %s, which B70_Q4_SET_%s does not list\n", sh.name, v.c_str(), sh.name);
      ++bad;
    }
  for (const std::string& v : missing) {
    std::fprintf(stderr, "B70_Q4_SET_%s lists %s, which no CMake line builds\n", sh.name, v.c_str());
    ++bad;
  }
  for (const std::string& v : listed)
    if (!bound.count(v)) {
      std::fprintf(stderr, "B70_Q4_SET_%s lists %s, which no %s list binds\n", sh.name, v.c_str(), sh.name);
      ++bad;
    }
  std::printf("%s: %zu bound names, %zu set binaries\n", sh.name, bound.size(), listed.size() + missing.size());
  return bad;
}

// Flash-Next's `_MR` names every list binds with the vision tower: one card and a tp card, bf16 and int8 KV, and the
// prompt pass at every chunk width the walk runs.
// (the export's forms and the bf16 QSA projections', whose main layers bind the one-slice twins _MR_S1)
std::set<std::string> flash_next_mr_bound() {
  std::set<std::string> b;
  const auto mr = [](const std::string& v) { return mr_at(v) != std::string::npos; };
  for (const model::Q4Form qsa : {model::Q4Form::Int4, model::Q4Form::Bf16}) {
    model::Qwen4ExpDesc f = with_tower(model::qwen4exp());
    f.forms.qsa = qsa;
    for (const std::set<std::string>& s : {set_bound(f), tp_bound(f)})
      for (const std::string& v : s)
        if (mr(v)) b.insert(v);
    for (bool kv8 : {false, true})   // a card's 8-row lists (the DFlash drafter's verifies)
      for (unsigned rank : {0u, 1u})
        for (unsigned M = kq::kMtpVerifyRows + 1; M <= kq::kDfRows; ++M) {
          model::Qwen4ExpDesc d = f;
          d.kv8 = kv8;
          for (const std::string& n :
               kq::kv8_variants(kq::tp_wide_variants(model::q4_tp_card(d, rank), rank, false, M, kq::kFlashNextMr),
                                kv8))
            if (mr(n)) b.insert(n);
        }
    for (bool kv8 : {false, true})
      for (bool ple_bf16 : {false, true}) {
        model::Qwen4ExpDesc d = f;
        d.kv8 = kv8;
        for (const std::vector<std::string>& v :
             {kq::prefill_variants(d, ple_bf16, kq::kPfCMax), kq::tp_prefill_variants(d, ple_bf16, kq::kPfCMax)})
          for (const std::string& n : kq::kv8_variants(v, kv8))
            if (mr(n)) b.insert(n);
      }
  }
  return b;
}

int check_flash_next_mr(const std::set<std::string>& mr_built) {
  const std::set<std::string> bound = flash_next_mr_bound();
  // the names q4m's set binds too: its indexer is Flash-Next's (4 x 128), so a q4_qsa _MR name is one binary for both
  std::set<std::string> q4m_bound;
  for (const std::string& v : set_bound(with_tower(set_desc(kq::kQwen4Moe))))
    if (v.find("_MR") != std::string::npos) q4m_bound.insert(v);
  int bad = 0;
  for (const std::string& v : bound)
    if (!mr_built.count(v)) {
      std::fprintf(stderr, "the Qwen3.8-Flash-Next lists bind %s, which no CMake line builds\n", v.c_str());
      ++bad;
    }
  for (const std::string& v : mr_built)
    if (!bound.count(v) && !q4m_bound.count(v)) {
      std::fprintf(stderr, "%s is built (an _MR twin at Flash-Next's heads) but no list binds it\n", v.c_str());
      ++bad;
    }
  std::printf("Flash-Next _MR: %zu bound names, %zu twins built\n", bound.size(), mr_built.size());
  return bad;
}
}  // namespace

int main(int argc, char** argv) {
  // Flash-Next's binaries, then each `--set <name>`'s, then `--gemm-sm` the small-M block's.
  std::set<std::string> built, gemm_sm, shb, shb_reused;
  std::map<std::string, std::set<std::string>> listed, missing, tp_listed, tp_missing;
  std::string set;
  std::set<std::string> mr_built;
  bool sm = false, tp = false, mr = false;
  std::set<std::string>* shb_to = nullptr;   // after `--shb` / `--shb-reused`: the bf16 shared expert's block's
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--shb" || a == "--shb-reused") {
      shb_to = a == "--shb" ? &shb : &shb_reused;
      continue;
    }
    if (shb_to) {
      CHECK(a.rfind("kernel_", 0) == 0);
      shb_to->insert(a.substr(7));
      continue;
    }
    if (a == "--mr") {
      mr = true;
      continue;
    }
    if ((a == "--set" || a == "--tp-set") && i + 1 < argc) {
      mr = false;
      tp = a == "--tp-set";
      set = argv[++i];
      (tp ? tp_listed : listed)[set];
      continue;
    }
    if (a == "--gemm-sm") {
      sm = true;
      continue;
    }
    if (a.rfind("missing_", 0) == 0) {
      CHECK(!set.empty() && !sm);
      (tp ? tp_missing : missing)[set].insert(a.substr(8));
      continue;
    }
    CHECK(a.rfind("kernel_", 0) == 0);
    (sm ? gemm_sm : mr ? mr_built : set.empty() ? built : tp ? tp_listed[set] : listed[set]).insert(a.substr(7));
  }
  CHECK(!built.empty());
  // The descriptor's shapes and PROVISIONAL split-K cells are the names' (qkvz S1, q||gate||k||v S2, out / o S8).
  const model::Qwen4ExpDesc& d = model::qwen4exp();
  CHECK(d.hidden == kq::kHidden && d.hc_n() == kq::kHcN && d.hc_low == kq::kHcLow && d.hc_down_rows() == kq::kHcDownN);
  CHECK(d.q_heads == kq::kQHeads && d.kv_heads == kq::kKvHeads && d.head_dim == kq::kHd && d.qkvg_n() == kq::kQkvgN);
  CHECK(d.idx_n() == kq::kIdxN && d.idx_compress == kq::kBlock && d.block_topk() == kq::kTopBlocks);
  CHECK(d.max_visible() + 1 == kq::kListMax && kq::kListRow >= kq::kListMax + 1 && kq::kListRow * 4 % 64 == 0);
  CHECK(d.experts == kq::kExperts && d.top_k == kq::kTopK && d.moe_inter == kq::kInter && d.router_n() == kq::kRouterN);
  CHECK(d.ple_heads == kq::kPleHeads && d.ple_dim == kq::kPleDim && d.ple_kv_n() == kq::kPleKvN && d.ple_eos == kq::kPleEos);
  CHECK(d.vocab == kq::kVocab && d.vocab_used == kq::kVocabUsed && d.qkvz_n() == kq::kQkvzN);
  CHECK(d.linear(model::Q4LinearId::GdnQkvz).shape.S == 1 && d.qkvg_s == 2 && d.gdn_out_s == 8 && d.o_s == 8);
  std::set<std::string> bound, bound_mr;
  for (const model::Q4Form g : {model::Q4Form::Int4, model::Q4Form::Bf16})   // the projections' forms, each group's
    for (const model::Q4Form q : {model::Q4Form::Int4, model::Q4Form::Bf16}) {
      model::Qwen4ExpDesc f = d;
      f.forms.gdn = g;
      f.forms.qsa = q;
      for (bool int8 : {false, true})
        for (bool ple_bf16 : {false, true}) {
          for (const std::string& v : kq::decode_variants(f, int8, ple_bf16)) bound.insert(v);
          for (const std::string& v : kq::decode_variants(with_tower(f), int8, ple_bf16)) bound_mr.insert(v);
        }
    }
  for (const std::string& v : bound)
    if (!built.count(v)) {
      std::fprintf(stderr, "the Qwen3.8-Flash-Next decode list binds %s, which no CMake line builds\n", v.c_str());
      return 1;
    }
  for (const std::string& b : built)
    if (!bound.count(b)) {
      std::fprintf(stderr, "%s is in B70_Q4EXP_DECODE_KERNELS but nothing binds it\n", b.c_str());
      return 1;
    }
  // The shape sets' binaries.
  int bad = check_twins("the Qwen3.8-Flash-Next decode list", bound, bound_mr, true);
  for (const auto& [name, names] : listed) {
    const kq::Q4Shapes* sh = nullptr;
    for (const kq::Q4Shapes* s : kq::kShapeSets)
      if (s != &kq::kFlashNext && name == s->name) sh = s;
    CHECK(sh != nullptr);
    bad += check_set(*sh, names, missing[name], gemm_sm);
  }
  for (const auto& [name, names] : tp_listed) {
    const kq::Q4Shapes* sh = nullptr;
    for (const kq::Q4Shapes* s : kq::kShapeSets)
      if (s != &kq::kFlashNext && name == s->name) sh = s;
    CHECK(sh != nullptr);
    bad += check_tp_set(*sh, names, tp_missing[name], listed[name], gemm_sm);
  }
  CHECK(!mr_built.empty());
  bad += check_flash_next_mr(mr_built);
  if (!shb.empty()) bad += check_shb(shb, shb_reused);
  if (bad) return 1;
  CHECK(kq::shapes_of(d) == &kq::kFlashNext && kq::qsa_variant(1) == "q4_qsa_M1_T512_W1024_I4H");
  // The shape sets' indexer names: the heads, and the dim off 128.
  CHECK(kq::qsa_variant(1, false, kq::kQwen4Dense) == "q4_qsa_M1_T512_W1024_H16D256_I4H" &&
        kq::qsa_variant(1, false, kq::kQwen4Moe) == "q4_qsa_M1_T512_W1024_I4H");
  // B70_QSA_BF16=1's names: each indexer binary without _I4H, an _MR twin keeping its tag (the head's untagged prompt
  // pass staying untagged), paged too; the lists unchanged with the switch off.
  {
    const kq::Q4Shapes& m = kq::kQwen4Moe;
    const kq::Q4Shapes& mr = kq::kQwen4MoeMr;
    const std::vector<std::string> v = {kq::qsa_variant(2, false, m),
                                        kq::pf_qsa_variant(kq::kPfCWide, false, mr),
                                        kq::wide_qsa_variant(8, m), kq::wide_qsa_variant(16, mr),
                                        kernels::kv_paged(kq::qsa_variant(1, false, m)),
                                        kq::qsa_attn_variant(1),
                                        kq::pf_qsa_variant(kq::kPfC, false, mr, true)};
    CHECK(kq::idx_bf16_variants(v, false) == v);
    const std::vector<std::string> b = kq::idx_bf16_variants(v, true);
    CHECK(b[0] == "q4_qsa_M2_T512_W1024" && b[1] == "q4_qsa_M4096_T512_W256_MR_PF" &&
          b[2] == kq::wide_qsa_variant(8, m, true) && b[3] == "q4_qsa_M16_T512_W1024_MR_PF_LD640" &&
          b[4] == "q4_qsa_M1_T512_W1024_PG2048" && b[5] == v[5] && b[6] == kq::pf_qsa_variant(kq::kPfC, true, m));
    CHECK(kq::idx_bf16_variant(v[0], true) == b[0] && kq::idx_bf16_variant(v[0], false) == v[0]);
  }
  // The GDN gated head by the set's output gate: Flash-Next's sigmoid builds (_SIG), a silu set Qwen3.8's.
  {
    kq::Q4Shapes silu = kq::kFlashNext;
    silu.gate_silu = true;
    CHECK(kq::gated_head_q4_variant(1) == "prep_gated_head_M1_SIG" && kq::gated_head_q4_variant(1, silu) == "prep_gated_head_M1");
    CHECK(kq::pf_gated_head_q4_variant() == "pf_gated_head_SIG_OB" && kq::pf_gated_head_q4_variant(silu) == "pf_gated_head_OB");
    CHECK(kq::tp_gated_head_q4_variant(2) == "prep_gated_head_M2_GK8V24_SIG" &&
          kq::tp_gated_head_q4_variant(2, true) == "prep_gated_head_M2_GK8V24");
    silu.gdn_v_heads = 32;
    CHECK(kq::gated_head_q4_variant(3, silu) == "prep_gated_head_M3_GK16V32");
    CHECK(bound.count("prep_gated_head_M1_SIG") && !bound.count("prep_gated_head_M1"));   // Flash-Next's list unchanged
  }
  {   // the export's forms bind no bf16 projection; GDN bf16 adds qkv||z, out_proj and the _S1 fold, QSA bf16 its own
      // (its writer at one slice, with the vision tower the target's M-RoPE twin)
    const std::vector<std::string> i4 = kq::decode_variants(d, true, true);
    const std::set<std::string> base(i4.begin(), i4.end());
    CHECK(!base.count("gemv_bf16_M1_K2560_N16384") && !base.count("q4_hc_combine_norm_M1_S1"));
    model::Qwen4ExpDesc g = d;
    g.forms.gdn = model::Q4Form::Bf16;
    const std::vector<std::string> gv = kq::decode_variants(g, true, true);
    const std::set<std::string> gs(gv.begin(), gv.end());
    CHECK(gs.count("gemv_bf16_M1_K2560_N16384") && gs.count("gemv_bf16_M1_K6144_N2560") &&
          gs.count("q4_hc_combine_norm_M1_S1") && !gs.count("attn_prep_M1_Q24KV2_MR_S1"));
    model::Qwen4ExpDesc q = d;
    q.forms.qsa = model::Q4Form::Bf16;
    q.kv8 = true;
    const std::vector<std::string> qv = kq::decode_variants(q, true, true);
    const std::set<std::string> qs(qv.begin(), qv.end());
    CHECK(qs.count("gemv_bf16_M1_K2560_N13312") && qs.count("attn_prep_M1_Q24KV2_S1_KV8") &&
          !qs.count("gemv_bf16_M1_K2560_N16384"));
    const std::vector<std::string> qm = kq::decode_variants(with_tower(q), true, true);
    CHECK(std::find(qm.begin(), qm.end(), "attn_prep_M1_Q24KV2_MR_S1_KV8") != qm.end());
  }
  // The names carry their shapes (a host / device disagreement names a binary that does not exist).
  CHECK(kq::hc_combine_norm_variant(1, kq::HcSrc::Slices, 4, true) == "q4_hc_combine_norm_M1_S4");
  CHECK(kq::hc_combine_norm_variant(1, kq::HcSrc::Y, 0, false) == "q4_hc_combine_norm_M1_Y_NN");
  CHECK(kq::qsa_attn_variant(1) == "q4_qsa_attn_M1_T32");
  CHECK(kq::route_variant(1) == "q4_route_M1_E512_T10_N528_L256");
  CHECK(kq::hc_down_variant(true) == "q4_hc_down_i8_M1_N336_KS32_A");   // the gated residual's: it writes the activations
  CHECK(kq::hc_up_mix_variant(1, true, true, kq::kFlashNext, true) == "q4_hc_up_mix_M1_I_Q8_B_A");
  CHECK(kq::hc_down_variant(false) == "q4_hc_down_i8_M1_N320_KS32");
  CHECK(kq::hc_up_mix_variant(1, true) == "q4_hc_up_mix_M1_I_Q8_B");
  CHECK(kq::hc_up_mix_variant(1, true, false) == "q4_hc_up_mix_M1_I_B");   // the kernels test's bf16 comparison
  CHECK(kq::attn_prep_q4_variant(1, 1) == "attn_prep_M1_Q24KV2_S1");
  // Flash-Next's M-RoPE twins (loaded with the vision tower): the target's preps carry _MR, the MTP head's stay plain
  // (index positions); without the tower every one is plain
  {
    const kq::Q4Shapes& f = kq::kFlashNextMr;
    CHECK(kq::shapes_of(with_tower(d)) == &f && kq::is_set(f, kq::kFlashNext) && f.mrope);
    CHECK(!kq::kFlashNext.mrope && !kq::kQwen4Moe.mrope && kq::shapes_of(with_tower(set_desc(kq::kQwen4Dense))) ==
                                                                &kq::kQwen4Dense);
    CHECK(kq::attn_prep_q4_variant(1, 2) == "attn_prep_M1_Q24KV2" &&
          kq::attn_prep_q4_variant(1, 2, f) == "attn_prep_M1_Q24KV2_MR" &&
          kq::kv8_variant(kq::attn_prep_q4_variant(3, 2, f)) == "attn_prep_M3_Q24KV2_MR_KV8");
    CHECK(kq::qsa_variant(1, true, f) == "q4_qsa_M1_T512_W1024" &&
          kq::qsa_variant(1, false, f) == "q4_qsa_M1_T512_W1024_MR_I4H" &&
          kq::wide_qsa_variant() == "q4_qsa_M16_T512_W1024_PF_I4H_LD640" &&
          kq::wide_qsa_variant(kq::kWideRows, f) == "q4_qsa_M16_T512_W1024_MR_PF_I4H_LD640");
    CHECK(kq::tp_attn_prep_variant(2) == "attn_prep_M2_Q12KV1" &&
          kq::tp_attn_prep_variant(2, f) == "attn_prep_M2_Q12KV1_MR" &&
          kq::tp_pf_attn_prep_variant(f) == "pf_attn_prep_q16_Q12KV1_MR");
    CHECK(kq::pf_attn_prep_q4_variant() == "pf_attn_prep_q16_Q24KV2" &&
          kq::pf_attn_prep_q4_variant(f) == "pf_attn_prep_q16_Q24KV2_MR" &&
          kq::kv8_variant(kq::pf_attn_prep_q4_variant(f)) == "pf_attn_prep_kv8_Q24KV2_MR");
    CHECK(kq::pf_attn_prep_q4_variant(f, true) == "pf_attn_prep_q16_Q24KV2" &&
          kq::pf_qsa_variant(kq::kPfC, false, f, true) == "q4_qsa_M2048_T512_W256_PF_I4H");
    CHECK(kq::pf_qsa_variant(kq::kPfCWide) == "q4_qsa_M4096_T512_W256_PF_I4H" &&
          kq::pf_qsa_variant(kq::kPfCWide, false, f) == "q4_qsa_M4096_T512_W256_MR_PF_I4H");
    model::Qwen4ExpDesc k = model::qwen4exp();
    k.kv8 = true;
    const std::vector<std::string> i8 = kq::pf_int8_variants(k, kq::kFlashNext),
                                   i8_mr = kq::pf_int8_variants(k, f);
    CHECK(std::find(i8.begin(), i8.end(), "pf_attn_prep_kv8_Q24KV2_I8S") != i8.end() &&
          std::find(i8_mr.begin(), i8_mr.end(), "pf_attn_prep_kv8_Q24KV2_MR_I8S") != i8_mr.end());
    CHECK(kq::kv8_variant(kq::attn_prep_q4_variant(1, 1, f)) == "attn_prep_M1_Q24KV2_S1_KV8");   // the head's: no twin
  }
  // the sets' HC names carry the hidden width and the low rank off 320 (q4m's down rows: 256 + 4 padded to 272, q4d's
  // 640 + 4 padded to 656)
  CHECK(kq::hc_down_variant(true, kq::kQwen4Moe) == "q4_hc_down_i8_M1_N272_KS32_D2048L256" &&
        kq::hc_down_variant(false, kq::kQwen4Dense) == "q4_hc_down_i8_M1_N640_KS32_D5120L640" &&
        kq::hc_down_variant(true, kq::kQwen4Dense) == "q4_hc_down_i8_M1_N656_KS32_D5120L640");
  std::printf("qwen4exp_variant_names_test OK: %zu bound names, %zu binaries\n", bound.size(), built.size());
  return 0;
}
