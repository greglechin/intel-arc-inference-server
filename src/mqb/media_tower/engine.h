#pragma once
// The flow of media input in this process (mqb/media_tower/media.h), for every model's units and any number of cards.
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "mqb/media_tower/media.h"
#include "mqb/media_tower/units.h"

namespace l0 {
class Context;
}

namespace mqb::media_tower {

// The host memory the flow may hold, each with what it guards.
struct Budget {
  // The decodes and preparations in flight, and the files prepared that wait for their run; one waits its turn past it.
  uint64_t preparing = 2'400'000'000;
  uint32_t kept_files = 60;             // files of Info::usual_rows the cache keeps, least recently used out first
  uint32_t live_files = 8 * 64;         // ... and the requests and their chats hold together with it (std::bad_alloc)
  uint32_t run_ms = 120'000;            // a tower run's bound on its card
};

// Where the start's plan puts a tower: the card of `cards` with the most memory left once the copies' shares are
// planned (`free` a card), the first of equals. Throws naming the tower where none holds it.
uint32_t tower_card(const Units& units, std::span<const size_t> free);

// Towers in another process, in a card's place (mqb/media_tower/remote/remote.h).
class Elsewhere {
 public:
  virtual ~Elsewhere() = default;
  struct Made {
    Digest digest{};   // Rows::digest
    double prepare_s = 0, tower_s = 0;   // 0: the rows were kept there
  };
  // The file's rows into `out`, as many as `probed` says. Throws as Encoder::encode does; anything else it throws fails
  // the file's requests (Failed).
  virtual Made encode(const File& file, const Probed& probed, std::span<uint16_t> out) = 0;
};

class Engine final : public Encoder {
 public:
  // A kind of file the model takes (its units outlive the engine) and the card its tower lies on (tower_card), with
  // the card's number for the start's line.
  struct Seat {
    const Units* units = nullptr;
    l0::Context* card = nullptr;
    uint32_t number = 0;
    Elsewhere* elsewhere = nullptr;   // the tower is there, and `card` null
  };
  // The towers are loaded here, each with its line.
  explicit Engine(std::span<const Seat> seats, const Budget& budget = {});
  ~Engine() override;

  const Info* info(Kind kind) const override;
  Probed probe(const File& file) override;
  Rows encode(const File& file, const Probed& probed, const std::function<bool()>& gone) override;
  // The rows kept under a file's key (Probed::key), used now.
  std::optional<Rows> kept(Kind kind, const Digest& key);

  // Each tower's card memory as allocated, for the start's sums (none for a tower elsewhere).
  Tower::Memory memory(Kind kind) const;
  // The files encoded so far, those whose rows were there, the tower's runs, and their seconds: the metrics' counters.
  struct Counts {
    uint64_t files = 0, kept = 0, runs = 0;
    double prepare_s = 0, tower_s = 0;
    // Now: the files of any kind that wait for room to be prepared, and those of this kind that wait for a run.
    uint32_t unprepared = 0, waiting = 0;
  };
  Counts counts(Kind kind) const;

 private:
  struct Side;   // a kind's units, its tower with the tower's list and lock, its files waiting for a run, its cache
  struct Room;   // the host memory of the files being prepared
  Side* side(Kind kind) const;
  Side& of(Kind kind) const;   // throws std::invalid_argument for a kind the model does not take
  Rows fresh(Side& side, const File& file, const Probed& probed, const std::function<bool()>& gone);
  std::unique_ptr<Room> room_;
  std::vector<std::unique_ptr<Side>> sides_;
};

}  // namespace mqb::media_tower
