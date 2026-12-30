#include "mqb/engine/sides/batch_drafters.h"

#include "mqb/engine/sides/prices.h"

namespace mqb::engine {

BatchDrafters::BatchDrafters(speculation::SpeculationEngine& engine, const model::Prices* prices,
                             const model::DraftBehind* behind)
    : engine_(engine) {
  for (uint32_t s = 0; s < engine.sources(); ++s) {
    if (!engine.loaded(s)) continue;
    const speculation::Facts& f = engine.facts(s);
    berghain::SourceFacts out;
    out.name = f.name;
    out.most = f.most;
    out.whole_block = f.whole_block;
    out.stepwise = f.stepwise;
    out.samples = f.samples;
    out.window = f.window;
    if (prices) out.pass_ms = pass_ms(*prices, engine.kind(s), f.passes);
    out.held_passes = f.held_passes;
    if (behind && behind->requests) {
      out.behind_least = behind->requests->least;
      out.behind_most = behind->requests->most;
    }
    at_.push_back(s);
    sources_.push_back(std::move(out));
  }
}

std::span<const speculation::Ask> BatchDrafters::told(std::span<const berghain::DraftAsk> asks) {
  asks_.clear();
  for (const berghain::DraftAsk& a : asks)
    asks_.push_back({a.request, a.pos, a.anchor, a.depth, a.stop_below, a.temperature, a.seed});
  return asks_;
}

std::span<const berghain::PassRows> BatchDrafters::passes(uint32_t source,
                                                          std::span<const berghain::DraftAsk> asks) {
  passes_.clear();
  for (const speculation::PassRows& p : engine_.passes(at_.at(source), told(asks)))
    passes_.push_back({p.rows, p.requests, p.depth});
  return passes_;
}

draft_tree::DraftTree BatchDrafters::offer(uint32_t source, berghain::Request r, uint32_t nodes) {
  return engine_.offer(at_.at(source), r, nodes);
}

}  // namespace mqb::engine
