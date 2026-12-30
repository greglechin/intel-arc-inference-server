// Media input as a program starts it (mqb/media_tower/start.h), over the small test family, no card and no model file:
//   - each tower lies on the card with the most memory left beside the least the copies take, on 1, 2 and 4 cards and
//     with a copy a card, and the bytes the plan sets aside there are the ones the card then holds for it
//   - a flag the model or its tower does not take is refused by name before a card is touched
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "l0/context.h"
#include "l0/ze_null.h"
#include "model/small_family/small_family.h"
#include "model/small_family/small_media.h"
#include "mqb/media_tower/start.h"
#include "mqb/serve/family_copy.h"

namespace {

constexpr size_t kMB = size_t(1) << 20;
constexpr model::CheckpointFacts kServed{.dir = "/no/such/folder/", .hidden = small::kTapHidden};

// A family without the property, or with its files of another kind.
class Without final : public model::ModelFamily {
 public:
  explicit Without(const model::ModelFamily& of) : of_(of), info_(of.info()) { info_.media = false; }
  const model::FamilyInfo& info() const override { return info_; }
  bool takes(const model::CheckpointFacts& c) const override { return of_.takes(c); }
  model::CrossingAsk crossings(const model::CopyAsk& a, uint32_t n) const override { return of_.crossings(a, n); }
  model::FamilyCard::Memory plan(const model::CheckpointFacts& c, const model::CopyAsk& a, uint32_t r, uint32_t n) const override {
    return of_.plan(c, a, r, n);
  }
  std::vector<std::unique_ptr<model::FamilyCard>> cards(std::span<l0::Context* const> x, const model::CheckpointFacts& c,
                                                        const model::CopyAsk& a, std::span<const model::CardSeat> s) const override {
    return of_.cards(x, c, a, s);
  }

 private:
  const model::ModelFamily& of_;
  model::FamilyInfo info_;
};

// `memory`: the cards' of each copy. The tower lands on card `want`, counted over the copies.
void placed(std::span<l0::Context* const> all, const std::vector<std::vector<size_t>>& memory, uint32_t requests, uint32_t want) {
  constexpr size_t kTower = 40 * kMB, kReserve = 8 * kMB;
  const small::SmallFamily family({.files = {.weights = kTower}});
  mqb::media_tower::Start start(family, kServed, {.vision = "on"});
  const model::CopyAsk ask{.media = true};
  const cli::MaxLenArg len{.is_auto = true};
  const auto drafter = [](const model::CopyAsk& a, uint32_t cards) { return std::vector<size_t>(cards, a.requests * kMB); };
  std::vector<size_t> free = mqb::serve::least_left(family, kServed, ask, requests, memory, drafter, kReserve, len);
  const std::vector<size_t> before = free;
  start.place(free);
  for (uint32_t c = 0; c < free.size(); ++c) {
    CHECK_EQ(start.bytes()[c] != 0, c == want);
    CHECK_EQ(before[c] - free[c], start.bytes()[c]);
  }
  const auto plans = mqb::serve::plan_copies(family, kServed, ask, requests, memory, drafter, start.bytes(), kReserve, len);
  uint32_t card = 0;
  for (size_t c = 0; c < memory.size(); ++c)
    for (uint32_t r = 0; r < memory[c].size(); ++r, ++card) {
      const size_t share = mqb::serve::taken(family.plan(kServed, plans[c].ask, r, uint32_t(memory[c].size())));
      CHECK(share + start.bytes()[card] + drafter(plans[c].ask, uint32_t(memory[c].size()))[r] + kReserve <= memory[c][r]);
    }
  const size_t held = all[want]->held_bytes();
  const std::shared_ptr<mqb::media_tower::Engine> engine = start.open(all.first(free.size()));
  const mqb::media_tower::Tower::Memory m = engine->memory(mqb::media_tower::Kind::Image);
  CHECK_EQ(m.weights + m.scratch, start.bytes()[want]);
  CHECK_EQ(all[want]->held_bytes() - held, start.bytes()[want]);
}

std::string refused(const model::ModelFamily& family, const mqb::media_tower::Asked& asked, const model::CheckpointFacts& served = kServed) {
  const std::string before = ze_null::record();
  try {
    mqb::media_tower::Start start(family, served, asked);
  } catch (const std::runtime_error& e) {
    CHECK(ze_null::record() == before);
    std::printf("  %s\n", e.what());
    return e.what();
  }
  CHECK(!"it started");
  return {};
}

void refusals() {
  const small::SmallFamily family, wide({.files = {.width = 6}}), hears({.files = {.kind = mqb::media_tower::Kind::Audio}});
  const auto has = [](const std::string& why, const char* what) { CHECK(why.find(what) != std::string::npos); };
  has(refused(wide, {.vision = "on"}), "rows 6 wide, and small's hidden size is 2");
  has(refused(Without(family), {.vision = "on"}), "--vision on: small reads no images");
  has(refused(hears, {.vision = "on"}), "holds no image tower of small");
  has(refused(family, {.vision = "/no/such/release"}), "--vision /no/such/release: ");
  has(refused(family, {.vision = "on", .min_pixels = 0}), "--vision-min-pixels 0 is no image size");
  has(refused(family, {.vision = "on", .max_pixels = 10, .min_pixels = 20}), "is above --vision-max-pixels 10");
  has(refused(family, {.vision = "on", .min_pixels = 20}), "scales no small image up");
  has(refused(family, {.min_pixels = 20}), "--vision-min-pixels is the smallest image, and images are off");
  has(refused(family, {.max_pixels = 20}), "--vision-max-pixels is the largest image, and images are off");

  CHECK(mqb::media_tower::Start(family, kServed, {}).units().empty());                  // a start without --vision
  CHECK(mqb::media_tower::Start(family, kServed, {}).open({}) == nullptr);
  CHECK(mqb::media_tower::Start(Without(family), kServed, {}).units().empty());
  const mqb::media_tower::Start clips(hears, kServed, {});                              // sound asks for no flag
  CHECK(clips.units().size() == 1 && clips.units()[0]->info().kind == mqb::media_tower::Kind::Audio && clips.identity() == " audio small");
  const mqb::media_tower::Start fewer(family, kServed, {.vision = "on", .max_pixels = 80});
  CHECK(fewer.units()[0]->info().most_rows == 10 && fewer.identity() == " image small");
}

}  // namespace

int main() {
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens: a machine's card lock is not asked for
  ze_null::cards(4);
  ze_null::whole(true);
  refusals();
  l0::Context first(0);
  std::vector<std::unique_ptr<l0::Context>> views;
  std::vector<l0::Context*> all{&first};
  for (uint32_t r = 1; r < 4; ++r) all.push_back(views.emplace_back(std::make_unique<l0::Context>(first, r)).get());
  const size_t g = 1024 * kMB;
  placed(all, {{g}}, 1, 0);
  placed(all, {{g, g}}, 4, 0);              // cards alike: the first
  placed(all, {{g, 2 * g}}, 4, 1);
  placed(all, {{2 * g, g, 3 * g, 3 * g}}, 16, 2);
  placed(all, {{g}, {g}}, 3, 1);            // a copy a card: the first has a request more
  placed(all, {{g, g}, {g, g}}, 8, 0);
  bool full = false;
  try {
    placed(all, {{44 * kMB}}, 1, 0);
  } catch (const std::runtime_error& e) {
    full = std::string(e.what()).find("the small image tower does not fit") != std::string::npos;
  }
  CHECK(full);
  std::printf("media_start_test ok\n");
  return 0;
}
