// Image rows in the prompt of a model of the registry on the cards, whatever the model.
//   family_media_test <snapshot> <ids of a prompt> [--unit-rows <eps>] and family_run.h's options
// --unit-rows: the model divides an id's row by the root of its mean square + eps before its first layer (Muse Glimmer 1.5)
// The rows stand in for the model's embedding of the prompt's own ids [kAt, kAt + kRows), over chunk ends and the cards'
// parts of a chunk, so no picture and no tower is needed:
//   A  rows that are the ids' own embedding, rounded to bf16, give the text prompt's logits but for that rounding, and
//      random rows of the same size give others: the rows are read, each at its place, with the model's scale
//   B  the same rows as three blocks, and the prompt in two calls cut inside them: the same ids
//   C  two requests in one call, one with rows and one without: each its own ids
//   D  where the model reads positions: those that are the index, without rows, change no bit of the text's logits, and
//      a picture's grid of them does
//   E  without rows again the text prompt's ids and logits, bit for bit; ragged rows and rows out of order are refused
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "check.h"
#include "common/bf16.h"
#include "golden/family_run.h"
#include "l0/cmdlist.h"
#include "mqb/media_tower/media.h"

namespace {
using namespace family;
constexpr uint32_t kAt = 37, kRows = 700, kSaid = 24;
constexpr double kNear = 0.2;   // of the random rows' distance
using Rows = std::vector<uint16_t>;
using Media = std::shared_ptr<const mqb::media_tower::Placed>;

struct Said {
  Ids ids;
  std::vector<float> row;   // the logits behind the prompt
};

class Test {
 public:
  Test(Run& t, Ids prompt) : t_(t), prompt_(std::move(prompt)) {}

  void media(uint32_t request, const Media& m) { t_.media(request, m); }
  // The prompt in calls that end at `cuts` and its end, then kSaid ids.
  Said run(const Media& m, std::vector<uint32_t> cuts = {}) {
    t_.reset(0);
    media(0, m);
    const std::span<const uint32_t> all(prompt_);
    cuts.push_back(uint32_t(all.size()));
    for (uint32_t from = 0; const uint32_t to : cuts) {
      const bool last = to == all.size();
      const mqb::prefill::Run r{.request = 0, .ids = all.subspan(from, to - from), .last = last,
                       .reach = last ? 0 : uint32_t(all.size())};
      t_.read({&r, 1});
      from = to;
    }
    return said(0);
  }
  Said said(uint32_t request) {
    Said s;
    const uint32_t id = t_.head(request);
    s.row.resize(t_.cards().facts().vocab);
    t_.conductor().read_head(request, s.row.data(), s.row.size());
    s.ids = t_.write(request, id, kSaid);
    return s;
  }
  const Ids& prompt() const { return prompt_; }

 private:
  Run& t_;
  Ids prompt_;
};

double apart(const Said& a, const Said& b, uint32_t used) {
  double ab = 0, aa = 0, bb = 0;
  for (uint32_t i = 0; i < used; ++i)
    ab += double(a.row[i]) * b.row[i], aa += double(a.row[i]) * a.row[i], bb += double(b.row[i]) * b.row[i];
  return 1 - ab / std::sqrt(aa * bb);
}

// The model's embedding of `ids` as its first layer reads it, in bf16. `unit`: the model divides a row by the root of its
// mean square and this eps, which a drafter's Embedding does not say.
Rows embedding(Run& t, std::span<const uint32_t> ids, std::optional<float> unit) {
  const mqb::speculation::Embedding e = t.copy().share(0).taps().embedding();
  const mqb::speculation::Weight& w = e.table;
  CHECK(w.bits == 16 || w.bits == 4);
  const uint32_t K = w.K;
  const auto fetch = [&]<class T>(const void* data, size_t first, size_t count, bool host, T) {
    std::vector<T> v(count);
    const T* from = static_cast<const T*>(data) + first;
    if (host) {
      std::memcpy(v.data(), from, count * sizeof(T));
    } else {
      l0::CmdList now = l0::CmdList::immediate(t.card(0));
      now.copy(v.data(), from, count * sizeof(T));
    }
    return v;
  };
  const auto values = [&](size_t id) {
    std::vector<float> row(K);
    if (w.bits == 16) {
      const auto v = fetch(w.data, id * K, K, e.host, uint16_t{});
      std::ranges::transform(v, row.begin(), common::bf16_to_f32);
    } else {   // two codes a byte, the low half first, a scale and an offset (f16) for each group of a row
      const uint32_t groups = K / w.group;
      const auto codes = fetch(w.data, id * (K / 2), K / 2, e.host, uint8_t{});
      const auto scales = fetch(w.scales, id * groups, groups, e.host, uint16_t{});
      const auto offsets = fetch(w.offsets, id * groups, groups, e.host, uint16_t{});
      for (uint32_t i = 0; i < K; ++i)
        row[i] = (float(i % 2 ? codes[i / 2] >> 4 : codes[i / 2] & 15) + common::f16_to_f32(offsets[i / w.group])) *
                 common::f16_to_f32(scales[i / w.group]);
    }
    return row;
  };
  const std::vector<float> norm = e.norm ? fetch(e.norm, 0, K, false, float{}) : std::vector<float>{};
  Rows out;
  for (const uint32_t id : ids) {
    const std::vector<float> row = values(id);
    double sum = 0;
    for (const float v : row) sum += double(v) * v * e.scale * e.scale;
    const double by = norm.empty() && !unit ? e.scale : e.scale / std::sqrt(sum / K + unit.value_or(e.eps));
    for (uint32_t i = 0; i < K; ++i) out.push_back(common::f32_to_bf16(float(row[i] * by * (norm.empty() ? 1.0 : double(norm[i])))));
  }
  return out;
}

// Blocks of the rows, cut behind `ends` of them; `positions`: the prompt's positions that are the index, for a model
// that reads positions (0: none are given).
Media blocks(const Rows& rows, uint32_t K, const std::vector<uint32_t>& ends, uint32_t positions) {
  auto m = std::make_shared<mqb::media_tower::Placed>();
  for (uint32_t p = 0; p < positions; ++p) m->pos.push_back({p, p, p});
  for (uint32_t from = 0; const uint32_t to : ends) {
    m->files.push_back({kAt + from, {.bf16 = std::make_shared<const Rows>(rows.begin() + size_t(from) * K, rows.begin() + size_t(to) * K)}});
    from = to;
  }
  return m;
}
}  // namespace

int main(int argc, char** argv) {
  std::optional<float> unit;
  Args args(argc, argv, [&](int& i) {
    if (std::string_view(argv[i]) != "--unit-rows" || i + 1 >= argc) return false;
    unit = std::stof(argv[++i]);
    return true;
  });
  CHECK_EQ(args.files.size(), size_t(2));
  const Ids prompt = read_ids(args.files[1]);
  CHECK(prompt.size() > kAt + kRows + 64);
  if (args.requests == 0) args.requests = 2;
  Run t(args, uint32_t(prompt.size()) + kSaid + 64, 2, /*media=*/true);
  if (!t.family().info().media) std::printf("SKIP: %s takes no image rows\n", std::string(t.family().info().name).c_str()), std::exit(77);
  const uint32_t used = t.family().info().vocab_used, K = t.copy().share(0).taps().embedding().table.K;
  Test test(t, prompt);

  // A
  auto index = std::make_shared<mqb::media_tower::Placed>();
  for (uint32_t p = 0; p < prompt.size(); ++p) index->pos.push_back({p, p, p});
  uint32_t axes = uint32_t(prompt.size());   // the positions given with rows
  try {
    t.reset(0);
    test.media(0, index);
  } catch (const std::invalid_argument&) {
    axes = 0;
  }
  const Rows own = embedding(t, std::span(prompt).subspan(kAt, kRows), unit);
  double size = 0;
  for (const uint16_t v : own) size += double(common::bf16_to_f32(v)) * common::bf16_to_f32(v);
  std::mt19937 rng(7);
  std::normal_distribution<float> any(0.0f, float(std::sqrt(size / double(own.size()))));
  Rows random(own.size());
  for (uint16_t& v : random) v = common::f32_to_bf16(any(rng));
  const Media identity = blocks(own, K, {kRows}, axes), other = blocks(random, K, {kRows}, axes);
  const Said text = test.run(nullptr), same_rows = test.run(identity), changed = test.run(other);
  const double near = apart(text, same_rows, used), far = apart(text, changed, used);
  std::printf("%-58s %.3g from the text's logits, random rows %.3g\n", "A: the ids' own embedding as rows", near, far);
  std::printf("  the ids alike: %zu of %u\n", size_t(std::ranges::mismatch(text.ids, same_rows.ids).in1 - text.ids.begin()), kSaid);
  CHECK(far > 0 && near < kNear * far);

  // B
  const Said whole = test.run(identity);
  same("B: the rows once more", whole.ids, same_rows.ids);
  same("B: the rows in three blocks", test.run(blocks(own, K, {100, 101, kRows}, axes)).ids, same_rows.ids);
  same("B: the prompt in two calls, cut inside the rows", test.run(identity, {kAt / 64 * 64 + 256}).ids, same_rows.ids);
  same("B: random rows in three blocks", test.run(blocks(random, K, {1, 333, kRows}, axes)).ids, changed.ids);

  // C
  t.reset(0), t.reset(1);
  test.media(0, other), test.media(1, nullptr);
  const std::array<mqb::prefill::Run, 2> both{mqb::prefill::Run{.request = 0, .ids = prompt, .last = true},
                                     mqb::prefill::Run{.request = 1, .ids = prompt, .last = true}};
  t.read(both);
  same("C: with rows beside a text request", test.said(0).ids, changed.ids);
  same("C: the text request beside it", test.said(1).ids, text.ids);

  // D
  if (axes != 0) {
    const Said placed = test.run(index);
    same("D: positions that are the index", placed.ids, text.ids);
    CHECK(std::memcmp(placed.row.data(), text.row.data(), text.row.size() * sizeof(float)) == 0);
    auto grid = std::make_shared<mqb::media_tower::Placed>(*identity);
    for (uint32_t i = 0; i < kRows; ++i) grid->pos[kAt + i] = {kAt, kAt + i / 28, kAt + i % 28};
    const double moved = apart(test.run(grid), same_rows, used);
    std::printf("%-58s %.3g from the index's logits\n", "D: a grid of positions", moved);
    CHECK(moved > 0);
  } else {
    std::printf("D: the model's positions are the index\n");
  }

  // E
  const auto refused = [&](const char* what, const Media& m) {
    try {
      test.media(0, m);
    } catch (const std::invalid_argument&) {
      std::printf("%-58s refused\n", what);
      return;
    }
    std::fprintf(stderr, "%s: not refused\n", what);
    std::exit(1);
  };
  auto ragged = std::make_shared<mqb::media_tower::Placed>(*blocks({}, K, {}, axes));
  ragged->files.push_back({kAt, {.bf16 = std::make_shared<const Rows>(own.begin(), own.begin() + K + 1)}});
  refused("E: ragged rows", ragged);
  auto back = std::make_shared<mqb::media_tower::Placed>(*blocks(own, K, {100, kRows}, axes));
  std::swap(back->files[0], back->files[1]);
  refused("E: rows out of order", back);
  const Said again = test.run(nullptr);
  same("E: text again", again.ids, text.ids);
  CHECK(std::memcmp(again.row.data(), text.row.data(), text.row.size() * sizeof(float)) == 0);
  std::printf("family_media_test ok\n");
}
