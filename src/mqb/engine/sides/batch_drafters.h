#pragma once
// SpeculationEngine as the rounds see it: its loaded drafters with what the copy's settings measured of them.
#include <cstdint>
#include <span>
#include <vector>

#include "model/settings.h"
#include "mqb/berghain/parts.h"
#include "mqb/speculation/speculation_engine.h"

namespace mqb::engine {

class BatchDrafters final : public berghain::Drafters {
 public:
  // The drafters that are loaded now, for as long as none is loaded or unloaded. `prices`: null: no pass has a time,
  // and none is planned.
  BatchDrafters(speculation::SpeculationEngine& engine, const model::Prices* prices,
                const model::DraftBehind* behind);

  std::span<const berghain::SourceFacts> sources() const override { return sources_; }
  std::span<const double> expect(uint32_t source, berghain::Request r) override {
    return engine_.expect(at_.at(source), r);
  }
  std::span<const berghain::PassRows> passes(uint32_t source, std::span<const berghain::DraftAsk> asks) override;
  void draft(uint32_t source, std::span<const berghain::DraftAsk> asks) override {
    engine_.draft(at_.at(source), told(asks));
  }
  bool draft_behind(uint32_t source, std::span<const berghain::DraftAsk> asks) override {
    return engine_.draft_behind(at_.at(source), told(asks));
  }
  void go(std::span<const berghain::DraftAsk> asks) override { engine_.go(told(asks)); }
  void drop() override { engine_.drop(); }
  draft_tree::DraftTree offer(uint32_t source, berghain::Request r, uint32_t nodes) override;
  draft_tree::Growing* grows(uint32_t source, berghain::Request r, uint32_t nodes) override {
    return engine_.grows(at_.at(source), r, nodes);
  }
  void checked(uint32_t source, berghain::Request r, std::span<const uint8_t> verified,
               std::span<const uint8_t> stood) override {
    engine_.checked(at_.at(source), r, verified, stood);
  }

 private:
  std::span<const speculation::Ask> told(std::span<const berghain::DraftAsk> asks);
  speculation::SpeculationEngine& engine_;
  std::vector<uint32_t> at_;   // sources_[i] is this source of the engine
  std::vector<berghain::SourceFacts> sources_;
  std::vector<speculation::Ask> asks_;
  std::vector<berghain::PassRows> passes_;
};

}  // namespace mqb::engine
