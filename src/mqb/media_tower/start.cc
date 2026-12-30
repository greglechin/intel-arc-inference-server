// Media input as a program starts it (mqb/media_tower/start.h).
#include "mqb/media_tower/start.h"

#include <format>
#include <print>
#include <stdexcept>
#include <string_view>

#include "mqb/loader/snapshot.h"
#include "model/model_family.h"
#include "mqb/media_tower/image/decode.h"

namespace mqb::media_tower {

Start::Start(const model::ModelFamily& family, const model::CheckpointFacts& served, const Asked& asked)
    : asked_(asked), dir_(served.dir) {
  const std::string name(family.info().name);
  const auto take = [&](const std::string& what, const Ask& ask) {
    std::unique_ptr<Units> units;
    try {
      units = family.media(ask);
    } catch (const std::exception& e) {
      throw std::runtime_error(what + ": " + e.what());
    }
    if (!units) return false;
    if (const Info& i = units->info(); i.width != served.hidden)
      throw std::runtime_error(std::format("{}: the {} of {} writes rows {} wide, and {}'s hidden size is {}; give the "
                                           "served model's own release, whose tower writes its width",
                                           what, i.name, ask.dir, i.width, name, served.hidden));
    units_.push_back(units.get());
    own_.push_back(std::move(units));
    return true;
  };

  const Bounds pixels{.least = asked.min_pixels.value_or(0), .most = asked.max_pixels.value_or(0)};
  if (asked.every) {
    take(dir_, {.kind = Kind::Image, .dir = dir_, .served = served.dir, .bounds = pixels});
  } else if (asked.vision != "off") {
    const std::string flag = "--vision " + asked.vision;
    if (!family.info().media) throw std::runtime_error(flag + ": " + name + " reads no images");
    if (asked.min_pixels == 0u)
      throw std::runtime_error("--vision-min-pixels 0 is no image size: give the smallest image in pixels, or drop the "
                               "flag for the checkpoint's own");
    if (asked.min_pixels && asked.max_pixels && *asked.min_pixels > *asked.max_pixels)
      throw std::runtime_error(std::format("--vision-min-pixels {} is above --vision-max-pixels {}, the largest image; "
                                           "lower it or raise --vision-max-pixels", *asked.min_pixels, *asked.max_pixels));
    try {
      if (asked.vision != "on") dir_ = mqb::loader::resolve_snapshot(asked.vision);
    } catch (const std::exception& e) {
      throw std::runtime_error(flag + ": " + e.what());
    }
    if (!take(flag, {.kind = Kind::Image, .dir = dir_, .served = served.dir, .bounds = pixels}))
      throw std::runtime_error(std::format("{}: {} holds no image tower of {}; give --vision the served model's own release "
                                           "(its Hugging Face repo id), which does", flag, dir_, name));
    if (asked.min_pixels && !units_.back()->info().scales)
      throw std::runtime_error("--vision-min-pixels: " + name + "'s image processor scales no small image up; drop the flag");
  } else if (asked.max_pixels || asked.min_pixels) {
    throw std::runtime_error(std::format("--vision-{}-pixels is the {} image, and images are off: give --vision on with it",
                                         asked.max_pixels ? "max" : "min", asked.max_pixels ? "largest" : "smallest"));
  }
  if (asked.sidecar_device && asked.sidecar != "on")
    throw std::runtime_error("--vision-device belongs to a sidecar started here (--vision-sidecar on): one named by its "
                             "socket took its card when it started");
  if (family.info().media) take(std::string(served.dir), {.kind = Kind::Audio, .dir = served.dir, .served = served.dir});
  if (!asked.sidecar.empty() && units_.empty()) throw std::runtime_error("--vision-sidecar requires --vision on|RELEASE");
}

std::string Start::identity() const {
  std::string all;
  for (const Units* const u : units_)
    if (const std::string& own = u->info().identity; !own.empty()) all += std::format(" {} {}", word(u->info().kind), own);
  return all;
}

void Start::place(std::span<size_t> free) {
  cards_.clear();
  bytes_.assign(free.size(), 0);
  for (const Units* const u : units_) {
    uint32_t card = tower_card(*u, free);
    if (!asked_.sidecar.empty() && !cards_.empty()) {   // one process, one card
      card = cards_[0];
      (void)tower_card(*u, free.subspan(card, 1));
    }
    const Tower::Memory m = u->memory();
    free[card] -= m.weights + m.scratch;
    bytes_[card] += m.weights + m.scratch;
    cards_.push_back(card);
  }
}

void Start::connect(std::span<const uint32_t> devices) {
  if (asked_.sidecar.empty()) return;
  if (cards_.empty() || devices.size() != bytes_.size()) throw std::logic_error("media: the towers have no card yet");
  remote::ProcessSpec spec{.socket = asked_.sidecar, .device = asked_.sidecar_device, .all_cards = asked_.sidecar_device.has_value()};
  if (!spec.device) spec.device = devices[cards_[0]];
  spec.extra_args = {"--model", dir_};
  if (asked_.max_pixels) spec.extra_args.insert(spec.extra_args.end(), {"--max-pixels", std::to_string(*asked_.max_pixels)});
  if (asked_.min_pixels) spec.extra_args.insert(spec.extra_args.end(), {"--min-pixels", std::to_string(*asked_.min_pixels)});
  try {
    remote_ = std::make_unique<remote::Remote>(spec, units_);
  } catch (const std::exception& e) {
    throw std::runtime_error(std::string("--vision-sidecar: ") + e.what());
  }
  const remote::Handshake& h = remote_->daemon();
  std::print(stderr, "media: the sidecar on {}: card '{}' is its device {} ({:.1f} GB)\n", remote_->socket(), h.device_name,
             h.device_index, double(h.vram_bytes) / 1e9);
}

std::shared_ptr<Engine> Start::open(std::span<l0::Context* const> cards, const Budget& budget) const {
  if (units_.empty()) return nullptr;
  if (cards_.size() != units_.size() || cards.size() != bytes_.size())
    throw std::logic_error("media: the towers are opened on the cards they were placed on");
  if (!asked_.sidecar.empty() && !remote_) throw std::logic_error("media: the towers' process is not connected");
  std::vector<Engine::Seat> seats;
  for (size_t i = 0; i < units_.size(); ++i) {
    if (remote_) seats.push_back({.units = units_[i], .elsewhere = remote_.get()});
    else seats.push_back({.units = units_[i], .card = cards[cards_[i]], .number = cards_[i]});
    if (units_[i]->info().kind == Kind::Image && !mqb::media_tower::image::webp_available())
      std::print(stderr, "media: libwebp7 not found: WebP images will fail, install libwebp7 (libwebp.so.7)\n");
  }
  return std::make_shared<Engine>(seats, budget);
}

}  // namespace mqb::media_tower
