// A chat with a real picture on the cards against the CPU reference, whatever the model: from the image file on the way
// b70-serve goes, its tower on the first card beside the model.
//   family_picture_test <snapshot> <folder> <case>... [--judge FORM] and family_run.h's options
// The folder holds, a case, <case>.bf16.json and <case>.fp32.json (tools/oracle, the model's reference script): the ids
// of the whole prompt with the picture's tokens in it, their positions and the shift behind them, the patch grid, the
// picture's file, and the reference's greedy ids with each one's five best logits. The judge is <case>.<FORM>.json, an
// fp32 run with the weights in the forms the engine has them in; without --judge the fp32 run itself.
//   1  the image processor's grid is the reference's, and so are the ids, positions and shift the server makes
//   2  behind the prompt, and behind each of the judge's ids as long as the three runs agree: over the ids all three
//      have among their five best, a logit lies from the judge's at most kTimes the bf16 run's from the fp32 run's
//   3  the greedy text is the judge's or the bf16 run's, up to the first id those two bars could turn
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "common/json.h"
#include "golden/family_run.h"
#include "mqb/media_tower/start.h"

namespace {
using namespace family;
namespace fs = std::filesystem;
constexpr double kTimes = 4.0;    // our logits from the judge's, against the bf16 run's from the fp32 run's
constexpr double kSlack = 0.25;   // logits
constexpr uint32_t kMaxPixels = 4194304;   // b70-serve's own

struct Step {
  uint32_t id = 0;
  double margin = 0;   // to the second best
  std::vector<std::pair<uint32_t, double>> best;
};
struct Reference {
  Ids ids;
  std::vector<std::array<uint32_t, 3>> pos;
  int32_t shift = 0;
  std::array<uint32_t, 3> grid{};
  fs::path picture;
  std::vector<Step> steps;

  explicit Reference(const fs::path& file) {
    const common::json::Value v = mqb::loader::read_json(file.string());
    for (const auto& x : v.at("ids").arr()) ids.push_back(uint32_t(x.num()));
    pos.resize(ids.size());
    for (size_t a = 0; a < 3; ++a)
      for (size_t t = 0; t < ids.size(); ++t) pos[t][a] = uint32_t(v.at("positions").arr().at(a).arr().at(t).num());
    shift = int32_t(v.at("rope_delta").num());
    CHECK_EQ(v.at("grids").arr().size(), size_t(1));
    for (size_t a = 0; a < 3; ++a) grid[a] = uint32_t(v.at("grids").arr()[0].arr()[a].num());
    picture = file.parent_path() / fs::path(v.at("images").arr()[0].str()).filename();
    for (const auto& s : v.at("steps").arr()) {
      Step& step = steps.emplace_back(Step{uint32_t(s.at("token").num()), s.at("margin").num(), {}});
      for (const auto& t : s.at("top5").arr()) step.best.emplace_back(uint32_t(t.at("id").num()), t.at("logit").num());
    }
    CHECK(!steps.empty());
  }
};

// 1
std::shared_ptr<const mqb::media_tower::Placed> prompt_of(const Reference& ref, const mqb::media_tower::Units& units, mqb::media_tower::Engine& engine) {
  std::ifstream in(ref.picture, std::ios::binary);
  CHECK(in.good());
  const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  const mqb::media_tower::File file{.bytes = bytes};
  const mqb::media_tower::Grid grid = units.prepare(file).grid;
  std::printf("  the picture's grid %u x %u x %u, the reference's %u x %u x %u\n", grid.t, grid.h, grid.w, ref.grid[0],
              ref.grid[1], ref.grid[2]);
  CHECK((std::array{grid.t, grid.h, grid.w} == ref.grid));
  const mqb::media_tower::Rows rows = engine.encode(file, engine.probe(file), [] { return false; });
  const auto [open, close] = units.info().layout.wrap;
  const uint32_t line = units.info().layout.line;
  const uint32_t pad = units.info().layout.pad;
  Ids one;   // the prompt as the chat format writes it: one pad, no wrapper ids
  for (const uint32_t id : ref.ids) {
    const bool wrapper = id != 0 && (id == open || id == close || id == line);
    if (!wrapper && !(id == pad && !one.empty() && one.back() == id)) one.push_back(id);
  }
  auto p = std::make_shared<const mqb::media_tower::Placed>(mqb::media_tower::place(one, {&rows, 1}, engine.layouts()));
  CHECK(p->ids == ref.ids);
  if (p->pos.empty()) {   // a model whose positions are the index
    for (uint32_t t = 0; t < ref.pos.size(); ++t) CHECK((ref.pos[t] == std::array{t, t, t}));
  } else {
    CHECK(p->pos == ref.pos);
  }
  CHECK_EQ(p->shift, ref.shift);
  std::printf("  %zu ids, their positions and the shift %d are the reference's\n", p->ids.size(), ref.shift);
  return p;
}

bool judged(Run& t, const std::shared_ptr<const mqb::media_tower::Placed>& p, const Reference& judge, const Reference& fp32, const Reference& bf16) {
  const auto start = [&](std::vector<float>* row) {
    t.reset(0);
    t.media(0, p);
    const mqb::prefill::Run run{.request = 0, .ids = p->ids, .last = true};
    t.read({&run, 1});
    const uint32_t id = t.head(0);
    if (row) {
      row->resize(t.cards().facts().vocab);
      t.conductor().read_head(0, row->data(), row->size());
    }
    return id;
  };
  // 2
  std::vector<float> row;
  start(&row);
  t.conductor().set_pending(0, judge.steps[0].id);
  const size_t most = std::min({judge.steps.size(), fp32.steps.size(), bf16.steps.size()});
  bool ok = true;
  double first_bar = 0, closest = 1e30;
  size_t forced = 0;
  for (;; ++forced) {
    double ours = 0, own = 0;
    uint32_t common = 0;
    for (const auto& [id, want] : judge.steps[forced].best)
      for (const auto& [ib, b] : bf16.steps[forced].best)
        for (const auto& [i32, f] : fp32.steps[forced].best)
          if (id == ib && id == i32) ours = std::max(ours, std::abs(row[id] - want)), own = std::max(own, std::abs(b - f)), ++common;
    const double bar = kTimes * own + kSlack;
    if (forced == 0) first_bar = bar;
    closest = std::min(closest, bar - ours);
    if (forced == 0 || common == 0 || ours > bar)
      std::printf("  row %zu: %.3f from the judge's logits, the bf16 run %.3f from fp32's, over %u ids%s\n", forced, ours, own,
                  common, common > 0 && ours <= bar ? "" : "  FAIL");
    ok = ok && common > 0 && ours <= bar;
    const uint32_t id = judge.steps[forced].id;
    if (forced + 1 == most || bf16.steps[forced].id != id || fp32.steps[forced].id != id) break;
    t.one(0, id, &row, &judge.steps[forced + 1].id);
  }
  std::printf("  %zu rows on the judge's ids, the closest %.3f under its bar\n", forced + 1, closest);
  // 3
  const Ids text = t.write(0, start(nullptr), uint32_t(judge.steps.size()));
  bool right = false;
  for (const Reference* r : {&judge, &bf16}) {
    size_t n = 0;
    while (n < std::min(text.size(), r->steps.size()) && text[n] == r->steps[n].id) ++n;
    const bool end = n == std::min(text.size(), r->steps.size()), tie = !end && r->steps[n].margin < 2 * first_bar;
    std::printf("  greedy: %zu of %zu ids are the %s's%s\n", n, text.size(), r == &judge ? "judge" : "bf16 run",
                end ? "" : tie ? ", then a near tie" : ", then another text");
    right = right || end || tie;
  }
  if (!right) std::printf("  FAIL: neither run's text\n");
  return ok && right;
}
}  // namespace

int main(int argc, char** argv) {
  std::string judge = "fp32";
  Args args(argc, argv, [&](int& i) {
    if (std::string(argv[i]) != "--judge" || i + 1 >= argc) return false;
    judge = argv[++i];
    return true;
  });
  CHECK(args.files.size() >= 3);
  const fs::path folder = args.files[1];
  struct Case {
    std::string name;
    Reference bf16, fp32, judge;
  };
  std::vector<Case> cases;
  size_t longest = 0;
  for (size_t i = 2; i < args.files.size(); ++i) {
    const std::string& name = args.files[i];
    const auto file = [&](const std::string& form) { return folder / (name + "." + form + ".json"); };
    if (!fs::exists(file("bf16")) || !fs::exists(file("fp32")) || !fs::exists(file(judge))) {
      std::printf("SKIP: no reference of %s in %s\n", name.c_str(), folder.c_str());
      return 77;
    }
    cases.push_back({name, Reference(file("bf16")), Reference(file("fp32")), Reference(file(judge))});
    longest = std::max(longest, cases.back().bf16.ids.size() + cases.back().judge.steps.size());
  }

  const std::string dir = snapshot_of(args);
  const cli::Checkpoint checkpoint(dir);
  mqb::media_tower::Start start(family_of(args, checkpoint), checkpoint.facts(), {.vision = "on", .max_pixels = kMaxPixels});
  CHECK_EQ(start.units().size(), size_t(1));
  std::vector<size_t> free{SIZE_MAX};   // the tower lies on the first card
  start.place(free);
  const size_t planned = start.bytes()[0];
  if (args.requests == 0) args.requests = 1;
  Run t(args, uint32_t(longest) + 16, 1, /*media=*/true, planned);
  const size_t before = t.card(0).held_bytes();
  l0::Context* const first = &t.card(0);
  const std::shared_ptr<mqb::media_tower::Engine> engine = start.open({&first, 1});
  const size_t took = t.card(0).held_bytes() - before;
  std::printf("the tower: %.3f GB planned, %.3f GB taken\n", planned / 1e9, took / 1e9);
  CHECK_EQ(took, planned);
  bool ok = true;
  for (const Case& c : cases) {
    std::printf("%s:\n", c.name.c_str());
    CHECK(c.bf16.ids == c.fp32.ids && c.bf16.pos == c.fp32.pos);
    ok &= judged(t, prompt_of(c.bf16, *start.units()[0], *engine), c.judge, c.fp32, c.bf16);
  }
  CHECK(ok);
  std::printf("family_picture_test ok\n");
}
