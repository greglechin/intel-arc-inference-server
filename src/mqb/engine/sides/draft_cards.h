#pragma once
// The conductor as SpeculationEngine sees the cards of a copy: its passes as calls of the conductor, a draft held
// behind the next step, a card's immediate list, and the crossings a kind of drafter asks for.
#include "mqb/engine/conductor.h"
#include "mqb/speculation/speculation_engine.h"

namespace mqb::engine {

class DraftCards final : public speculation::Cards {
 public:
  explicit DraftCards(Conductor& conductor) : c_(conductor) {}
  uint32_t count() const override { return c_.cards(); }
  void run(const speculation::Submission& s) override;
  void hold(const speculation::Submission& s) override;
  bool held() const override { return c_.held(); }
  bool orders_paths() const override { return c_.paths_held(); }
  void open() override { c_.open(); }
  void end() override { c_.end_held(); }
  l0::CmdList& now(uint32_t card) override { return c_.now(card); }
  void retap() override;
  void saved(uint32_t card, const void* base, size_t bytes) override;
  std::vector<model::CardSeat> crossings(const model::CrossingAsk& ask) override;

 private:
  Conductor& c_;
};

}  // namespace mqb::engine
