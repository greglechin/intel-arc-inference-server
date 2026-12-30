#pragma once
// Media input as a program starts it: the flags checked against what the model and its checkpoint take before a card is
// opened, each tower's card by what the copies leave, and the encoder the program's requests hold.
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "mqb/media_tower/engine.h"
#include "mqb/media_tower/media.h"
#include "mqb/media_tower/remote/remote.h"
#include "mqb/media_tower/units.h"

namespace model {
class ModelFamily;
struct CheckpointFacts;
}

namespace mqb::media_tower {

// What a user asked, as the flags say it. Sound has none: a model that hears always does.
struct Asked {
  std::string vision = "off";                      // --vision: off, on, or another release that holds the tower
  std::optional<uint64_t> max_pixels{}, min_pixels{};  // --vision-max-pixels, --vision-min-pixels; none: the checkpoint's own
  // --vision-sidecar: the towers in a process of their own: empty, on (this process starts it), or the socket of one that
  // listens. --vision-device: the card of the one started, over every card of the machine; none: the tower's of place().
  std::string sidecar{};
  std::optional<uint32_t> sidecar_device{};
  bool every = false;   // every kind the checkpoint has a tower for, asked for by no flag: b70-visiond's own start
};

class Start {
 public:
  // Throws std::runtime_error naming the flag and what is wrong with it: a model that reads no images, a checkpoint
  // without the tower, a tower whose rows are not as wide as the served model's, sizes its processor does not take.
  // Nothing is loaded. `served`'s texts are read here alone.
  Start(const model::ModelFamily& family, const model::CheckpointFacts& served, const Asked& asked);

  // The kinds it goes on with; none: the model is served without files.
  std::span<Units* const> units() const { return units_; }
  // What a stored chat with files must agree on, of every tower. Empty: nothing.
  std::string identity() const;

  // Puts each tower on the card with the most of `free` left (tower_card) and takes its bytes off there. `free`: the
  // bytes each card has beside the least its copy takes, over every copy's cards.
  void place(std::span<size_t> free);
  // The towers' bytes by card, as many as place() was given: the plan's, wherever the process that holds them is.
  std::span<const size_t> bytes() const { return bytes_; }
  // Where the towers lie in a process of their own (Asked::sidecar), that process, started or greeted: behind place() and
  // before the model loads, so that one that cannot seat itself says so in seconds. `devices`: Level Zero's number of each
  // card place() was given. Nothing where none was asked for.
  void connect(std::span<const uint32_t> devices);
  // The towers onto their cards. Null: no kind. The units stay this object's: it outlives the encoder.
  std::shared_ptr<Engine> open(std::span<l0::Context* const> cards, const Budget& budget = {}) const;

 private:
  Asked asked_;
  std::string dir_;   // the checkpoint the image tower is of
  std::unique_ptr<remote::Remote> remote_;
  std::vector<std::unique_ptr<Units>> own_;
  std::vector<Units*> units_;
  std::vector<uint32_t> cards_;   // of units_, once place() has run
  std::vector<size_t> bytes_;
};

}  // namespace mqb::media_tower
