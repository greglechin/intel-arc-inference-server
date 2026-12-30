// A model of the registry on the cards against its CPU reference in fp32, whatever the model.
//   family_judge_test <snapshot> {<ids of a prompt> <fp32>[,<bf16>[,<second fp32>]]}... and family_run.h's options
// A reference is a safetensors file of `tokens` [gen], the ids behind the prompt, and `logits` [rows][vocab], whose last
// gen + 1 rows are the prompt's last and one behind each of those ids (tools/oracle, the model's reference script). The
// bf16 one and the second fp32 one (the same arithmetic in another order) are the reference's own spread. One that wrote
// other ids is of other contexts from there on: its spread is taken over as many rows as are graded, the last ones both
// have of the same context, the prompt's among them.
//   read     the prompt by the prompt pass, then the reference's ids one row at a time: each row against the
//            reference's row of the same context
//   stepped  the same with the prompt one row at a time as well, for prompts of up to kStepped ids
// Held: golden::KeepBar (forced_judge.h), for the ids and the median row's cosine. A generated text is graded up to its first
// end-of-turn id.
//   --most-ulp N   how far below fp32's top another id may lie, for a model with a bar of its own
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "check.h"
#include "golden/family_run.h"
#include "golden/forced_judge.h"

namespace {
using namespace family;
constexpr size_t kStepped = 512;

// KL(a || b) of two logits rows, natural log.
double kl_of(const float* a, const float* b, uint32_t n) {
  const double ma = *std::max_element(a, a + n), mb = *std::max_element(b, b + n);
  double za = 0, zb = 0;
  for (uint32_t i = 0; i < n; ++i) za += std::exp(double(a[i]) - ma), zb += std::exp(double(b[i]) - mb);
  const double la = ma + std::log(za), lb = mb + std::log(zb);
  double kl = 0;
  for (uint32_t i = 0; i < n; ++i)
    if (const double p = std::exp(double(a[i]) - la); p > 0) kl += p * ((double(a[i]) - la) - (double(b[i]) - lb));
  return kl;
}

struct Case {
  std::string name;
  Ids prompt, forced;
  uint32_t width = 0;               // the columns a reference has
  std::vector<std::unique_ptr<golden::Golden>> files;   // fp32, bf16, the second fp32
  std::vector<const float*> rows;   // each one's row behind the prompt
  std::vector<uint32_t> before;     // ... the prompt's rows it has in front of that one
  std::vector<uint32_t> shared;     // ... and the ids behind the prompt that are the first one's

  Case(const std::string& ids, std::string refs) : name(ids.substr(ids.rfind('/') + 1)), prompt(read_ids(ids)) {
    for (size_t at = 0; at != std::string::npos;) {
      const size_t end = refs.find(',', at);
      const std::string path = refs.substr(at, end == std::string::npos ? end : end - at);
      at = end == std::string::npos ? end : end + 1;
      if (!golden::exists(path)) std::printf("SKIP: no reference %s\n", path.c_str()), std::exit(77);
      files.push_back(std::make_unique<golden::Golden>(path));
      const golden::Golden& g = *files.back();
      const uint32_t gen = uint32_t(g.dim("tokens", 1, 0)), n = uint32_t(g.dim("logits", 2, 0));
      const int32_t* const tokens = g.i32("tokens", gen);
      const Ids own(tokens, tokens + gen);
      if (forced.empty()) forced = own, width = uint32_t(g.dim("logits", 2, 1));
      CHECK_EQ(own.size(), forced.size());
      shared.push_back(uint32_t(std::ranges::mismatch(own, forced).in1 - own.begin()));
      CHECK_EQ(g.dim("logits", 2, 1), uint64_t(width));
      CHECK(n > gen);
      before.push_back(n - gen - 1);
      rows.push_back(g.f32("logits", size_t(n) * width) + size_t(before.back()) * width);
    }
  }
};

// A run's rows against fp32's.
struct Spread {
  double kl = 0, ulp = 0;   // the mean KL; the most an id that is not fp32's top lies below it
  uint32_t others = 0;      // such ids
  golden::CosRows cos;
};

bool judge(Run& t, const Case& c, const golden::KeepBar& bar, bool stepped) {
  const uint32_t used = std::min(c.width, t.family().info().vocab_used);
  const uint32_t graded = uint32_t(golden::turn_end(c.forced.data(), c.forced.size()));
  std::vector<float> row;
  uint32_t id = 0;
  if (stepped) {
    t.reset(0);
    t.conductor().set_pending(0, c.prompt[0]);
    for (size_t i = 0; i < c.prompt.size(); ++i)
      id = t.one(0, c.prompt[i], i + 1 == c.prompt.size() ? &row : nullptr,
                 i + 1 == c.prompt.size() ? &c.forced[0] : &c.prompt[i + 1]);
  } else {
    id = t.prompt(0, c.prompt);
    row.resize(t.cards().facts().vocab);
    t.conductor().read_head(0, row.data(), row.size());
    t.conductor().set_pending(0, c.forced[0]);
  }
  std::vector<Spread> all(c.files.size() + 1);   // the engine's, then each further reference's
  const auto add = [&](Spread& s, const float* f32, const float* other, uint32_t pick, uint32_t at, uint32_t of,
                       bool say) {
    s.kl += kl_of(f32, other, used) / of;
    s.cos.c.push_back(golden::row_cos(f32, other, used));
    const golden::JudgedRow j = golden::judge_row(f32, c.width, used);
    if (j.d.contains(pick)) return;
    const double below = (double(f32[j.top]) - double(f32[pick])) / j.ulp;
    ++s.others, s.ulp = std::max(s.ulp, below);
    if (say)
      std::printf("  row %u: id %u, fp32's top is %u, its top two %.3f apart, the id %.2f bf16 ulp below\n", at, pick,
                  j.top, j.gap, below);
  };
  for (uint32_t i = 0; i < graded; ++i) {
    CHECK(row.size() >= used);
    const float* const f32 = c.rows[0] + size_t(i) * c.width;
    add(all[0], f32, row.data(), id, i, graded, true);
    if (i + 1 < graded) id = t.one(0, c.forced[i], &row, &c.forced[i + 1]);
  }
  for (size_t k = 1; k < c.rows.size(); ++k) {
    // the row behind n shared ids has the same context in both
    const int64_t last = std::min(c.shared[k], graded - 1);
    const int64_t first = std::max(last + 1 - int64_t(graded), -int64_t(std::min(c.before[0], c.before[k])));
    for (int64_t i = first; i <= last; ++i) {
      const float* const other = c.rows[k] + i * int64_t(c.width);
      add(all[k], c.rows[0] + i * int64_t(c.width), other, uint32_t(std::max_element(other, other + used) - other), 0,
          uint32_t(last - first + 1), false);
    }
  }
  const bool alone = c.files.size() < 2;
  double own_median = 1, own_kl = 0;   // the furthest of the reference's own runs
  for (size_t k = 1; k < c.files.size(); ++k)
    own_median = std::min(own_median, all[k].cos.median()), own_kl = std::max(own_kl, all[k].kl);
  const double median = all[0].cos.median();
  const bool ok = bar.holds(all[0].ulp, median, alone ? nullptr : &own_median);
  std::printf("%s, %s: %u rows, another id in %u, at most %.2f bf16 ulp below the top of %.0f; cosine min / median %s",
              c.name.c_str(), stepped ? "stepped" : "read", graded, all[0].others, all[0].ulp, bar.most_ulp,
              all[0].cos.str().c_str());
  if (!alone)
    std::printf(", the median x%.2f the reference's own distance (%.6f) of x%.1f", golden::cos_dist_ratio(median, own_median),
                own_median, golden::kCosSlack);
  std::printf("; mean KL %.4f", all[0].kl);
  if (!alone) std::printf(", twice the reference's own %.4f", 2 * own_kl);
  std::printf("%s\n", ok ? "" : "  FAIL");
  std::fflush(stdout);
  return ok;
}
}  // namespace

int main(int argc, char** argv) {
  golden::KeepBar bar;
  Args args(argc, argv, [&](int& i) {
    if (std::string(argv[i]) != "--most-ulp" || i + 1 >= argc) return false;
    bar.most_ulp = std::stod(argv[++i]);
    return true;
  });
  CHECK(args.files.size() >= 3 && args.files.size() % 2 == 1);
  std::vector<Case> cases;
  size_t longest = 0;
  for (size_t i = 1; i < args.files.size(); i += 2) {
    cases.emplace_back(args.files[i], args.files[i + 1]);
    longest = std::max(longest, cases.back().prompt.size() + cases.back().forced.size() + 16);
  }
  if (args.requests == 0) args.requests = 1;
  Run t(args, uint32_t(longest), 1);
  golden::load_end_of_turn(args.files[0]);
  bool ok = true;
  for (const Case& c : cases) {
    ok &= judge(t, c, bar, false);
    if (c.prompt.size() <= kStepped) ok &= judge(t, c, bar, true);
  }
  CHECK(ok);
  std::printf("family_judge_test ok: %s of %u layers, %s\n", std::string(t.family().info().name).c_str(), t.facts().layers,
              args.files[0].c_str());
}
