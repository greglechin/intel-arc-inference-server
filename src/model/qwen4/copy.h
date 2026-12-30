#pragma once
// What the shares of one copy have in common: the loaded checkpoint, whose parts are the cards', and the parts that
// exist once whatever the cards are: the n-gram rows read from the drive and the experts computed on the host.
//
// The shares are asked the same questions one card after the other. A part that exists once acts on the first card's
// call, and the others read what it left.
#include <array>
#include <chrono>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "l0/context.h"
#include "l0/sync_event.h"
#include "model/qwen4/weights.h"
#include "model/model_family.h"
#include "model/flash_next/prompt_rows.h"
#include "model/qwen4/plan.h"
#include "mqb/experts/host.h"
#include "model/flash_next/ple_stage.h"

namespace model::qwen4 {

struct Copy {
  // A copy on `cards`. It shares the n-gram table in host memory, its reader and the embedding with a copy of the same
  // checkpoint that lives in the process, and the experts that are not on a card where both leave the same ones there.
  static std::shared_ptr<Copy> on(std::span<l0::Context* const> cards, const CheckpointFacts& checkpoint,
                                  const CopyAsk& ask, std::span<const CardSeat> seats);
  Copy(std::span<l0::Context* const> cards, const CheckpointFacts& checkpoint, const CopyAsk& ask,
       std::span<const CardSeat> seats, std::span<const std::shared_ptr<const Copy>> alive = {});

  // One request's n-gram rows, read from the drive into host memory every card reads, and the event the lists' gathers
  // wait for: the host signals it once the rows are there, and at once for a request that has no rows in a list.
  struct Rows {
    std::unique_ptr<Q4PleStage> stage;
    std::unique_ptr<l0::SyncEvent> ready;
    bool begun = false;   // a step's reads are out and not waited for
  };
  // A step's rows of `request` at `pos`: their reads start. end(): waited for, no longer than `until` (the driver
  // resets a card whose work waits five seconds), and the event signalled whatever came; throws a read's error.
  void begin(uint32_t request, uint32_t pos, const uint32_t* ids, uint32_t n, std::span<const uint8_t> parent = {});
  void end(uint32_t request, Q4PleStage::Clock::time_point until);
  // The reads of a step that will not run, ended, and the event signalled.
  void give_up(uint32_t request) noexcept;

  Model model;
  std::string dir;
  std::array<size_t, kQ4TpCards> room{};   // the bytes each card's share may take
  Settled settled;                         // and what it does with them
  Q4LoadedModel loaded;
  std::vector<l0::Context*> ctx;
  std::vector<Rows> rows;   // [requests]; empty: the rows are pinned in host memory, or the model has none
  // The experts in host memory computed by the host, a route a request on one pool of threads; empty: none.
  std::vector<std::unique_ptr<mqb::experts::Host>> host_experts;
  std::unique_ptr<flash_next::PromptRows> prompt_rows;   // a prompt's n-gram rows from the drive; null as `rows` is empty
  // The states at a prompt call's snapshot points, two sets in turn, made at the first point of each: every card writes
  // its part into the one image, and a save reads it in equal parts, a card each.
  std::array<std::unique_ptr<l0::Mem>, 2> images;
  // Each card's boxes for the words of a rotated layer, where a prompt's kernel writes the other card's half itself.
  std::vector<uint32_t*> rotation;

 private:
  Q4LoadedModel load(std::span<l0::Context* const> cards, std::span<const CardSeat> seats,
                             std::span<const std::shared_ptr<const Copy>> alive);
};

}  // namespace model::qwen4
