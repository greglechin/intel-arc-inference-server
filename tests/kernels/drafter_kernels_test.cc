// host: every drafter repository docs/17-running-models.md and README.md name, in the form the engine loads it - a packed
// export as int4, a bf16 release as int8 - binds only binaries the build's CMake declares: with one request and with
// several, on one card and split over two, beside the target's int8 head and, where a list takes it, its bf16 one. A
// drafter the documents name and this test does not list fails it. Muse Glimmer 1.5's drafter names its kernels where it
// launches them (mqb/speculation/kinds/dflash/) and has no list to hold here. No device.
//
//   drafter_kernels_test <docs/17-running-models.md> <README.md>
#include <cstdio>
#include <fstream>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "check.h"
#include "kernel_manifest.h"
#include "kernels/drafter/kernels.h"
#include "kernels/linear/kernels.h"

namespace {
using Names = std::vector<std::string>;

void add(Names& to, const Names& v) { to.insert(to.end(), v.begin(), v.end()); }

// Qwen3.8's DFlash 2: `fmt` 1 int8, 2 int4
Names qwen38(unsigned fmt) {
  Names v = kernels::drafter::draft_variants(true, fmt, true, 1, 4, true, true, 2);
  add(v, kernels::drafter::draft_variants(true, fmt, false, 1, 4, false, true, 2));   // beside the bf16 head
  v.push_back(kernels::drafter::proj_wide_variant());
  add(v, kernels::drafter::seqs_variants(kernels::drafter::kM, fmt == 2));
  for (unsigned rank : {0u, 1u}) add(v, kernels::drafter::tp_draft_variants(fmt, rank));
  return v;
}

Names dspine() {
  Names v = kernels::drafter::spine_draft_variants();
  for (unsigned rank : {0u, 1u}) add(v, kernels::drafter::tp_spine_draft_variants(rank));
  return v;
}

// Qwen3.8-Flash-Next's and Qwen4-35B-A3B's: the draft, the rows projection of several requests and, on two cards, the
// halves of the head
Names halves(const kernels::drafter::Shape& s, Names v) {
  add(v, kernels::drafter::seqs_variants(kernels::drafter::kM, false, s));
  v.push_back(kernels::drafter::prep_seqs_wide_variant(kernels::drafter::kM, false, s.NH, s.H));
  for (unsigned rank : {0u, 1u})
    v.push_back(kernels::drafter::rerank_half_variant(rank ?
        s.used - kernels::drafter::kTpVocabHalf : kernels::drafter::kTpVocabHalf, rank * kernels::drafter::kTpVocabHalf,
                                        kernels::drafter::kFlashNextCandidates, s.H));
  v.push_back(kernels::drafter::rerank_merge_variant());
  return v;
}
Names flash_next(bool int4) {
  Names v = halves(kernels::drafter::kFlashNext, kernels::drafter::flash_next_draft_variants(int4));
  add(v, kernels::drafter::flash_next_draft_variants(int4, false));   // beside the bf16 head
  return v;
}

Names inkling() {
  Names v = kernels::drafter::inkling_dflash2_variants(true);
  add(v, kernels::drafter::inkling_dflash2_seqs_variants());
  for (unsigned rank : {0u, 1u}) {
    v.push_back(kernels::drafter::inkling_tp_candidate_variant(rank));
    v.push_back(kernels::drafter::inkling_tp_rerank_variant(rank));
  }
  return v;
}
}  // namespace

int main(int argc, char** argv) {
  CHECK(argc == 3);
  const std::map<std::string, Names> drafters = {
      {"urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound", qwen38(2)},
      {"z-lab/Qwen3.8-27B-DFlash2", qwen38(1)},
      {"urakozz/Qwen3.8-27B-DSpine-b16-W4A16-g64-AutoRound", dspine()},
      {"urakozz/Qwen3.8-Flash-Next-DFlash2-W4A16-g64-AutoRound", flash_next(true)},
      {"incoai/Qwen3.8-Flash-Next-DFlash2", flash_next(false)},
      {"urakozz/Qwen4-35B-A3B-DFlash2-W4A16-g64-AutoRound", halves(kernels::drafter::kQwen4Moe,
          kernels::drafter::qwen4_moe_draft_variants(true))},
      {"incoai/Qwen4-35B-A3B-DFlash2", halves(kernels::drafter::kQwen4Moe, kernels::drafter::qwen4_moe_draft_variants())},
      {"urakozz/Inkling-2-Mini-DFlash2-W4A16-g64-AutoRound", inkling()},
      {"meta-models/Muse-Glimmer-1.5-30B-INT4-assistant", {}},
  };
  const std::regex repo("[A-Za-z0-9-]+/[A-Za-z0-9.-]*(DFlash2|DSpine|assistant)[A-Za-z0-9-]*");
  std::set<std::string> named;
  for (int i = 1; i < argc; ++i) {
    std::ifstream f(argv[i]);
    CHECK(f.good());
    std::stringstream text;
    text << f.rdbuf();
    const std::string s = text.str();
    for (std::sregex_iterator it(s.begin(), s.end(), repo), end; it != end; ++it) named.insert(it->str());
  }
  CHECK(!named.empty());
  int bad = 0;
  size_t n = 0;
  for (const std::string& r : named) {
    const auto d = drafters.find(r);
    if (d == drafters.end()) {
      std::fprintf(stderr, "the documents name the drafter %s, which this test does not list\n", r.c_str());
      ++bad;
      continue;
    }
    for (const std::string& v : d->second) {
      ++n;
      // an int8 linear without a kSmallMTuning row reads as linear_step_int8 here, and the capture refuses it
      if (v.starts_with("linear_step_int8_M8_")) {
        std::fprintf(stderr, "%s: no linear_rows_int8 row for the linear of %s\n", r.c_str(), v.c_str());
        ++bad;
      }
      if (kernel_declared(v)) continue;
      std::fprintf(stderr, "%s binds %s, which no CMake line declares\n", r.c_str(), v.c_str());
      ++bad;
    }
  }
  CHECK_EQ(bad, 0);
  std::printf("drafter_kernels_test: %zu drafters, %zu bindings: OK\n", named.size(), n);
  return 0;
}
