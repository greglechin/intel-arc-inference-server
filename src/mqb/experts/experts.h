#pragma once
// The routed experts that lie in host memory, on one card: read ahead of a prompt's chunks into two buffers on the card
// (mqb/experts/ahead.h), and between prompts copied into the card memory nobody uses then, where the decode lists read
// them (mqb/experts/lend.h). The table the lists read an expert's address from is written only while no list of the copy
// runs.
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "l0/context.h"
#include "l0/sync_event.h"
#include "mqb/experts/ahead.h"
#include "mqb/experts/lend.h"
#include "mqb/experts/part.h"
#include "mqb/experts/settings.h"
#include "mqb/experts/tier.h"
#include "mqb/mnemosyne/mqb_mnemosyne.h"

namespace mqb::experts {

class Experts {
 public:
  using Region = Lend::Region;
  // `part` and `settings` outlive this.
  // `changed`: the table's rows as they are now (the host's experts keep a copy of them).
  Experts(l0::Context& ctx, const Part& part, const Settings& settings,
          std::function<void(const std::vector<uint64_t>&)> changed);

  // What the settings lend of the prompt scratch's regions, of each request's buffers and of the K/V pool's segments
  // (`pool`: null where it does not grow), given once when the scratch is made; every copy lands before this returns.
  // `walks`: the rows of the prompt walks that leave a part of the scratch alone.
  void lend(const Tier& tier, Walks walks, const std::vector<Region>& scratch,
            std::span<const std::vector<std::pair<void*, size_t>>> requests, const mnemosyne::ElasticKv* pool);

  // The read ahead's two buffers, which are lent with the prompt scratch: the first of `scratch`'s regions.
  std::vector<Region> buffers() const;

  // --- while no list of the copy runs -------------------------------------------------------------------------------
  // Whether settle() has something to do; settle(): the copies that landed since are read from the card, the next ones
  // start, and the buffers of requests given back (free()) are lent.
  bool waits() const;
  void settle();
  // A request's buffers are its own again; true: they held experts, and the caller zeroes them.
  bool claim(uint32_t request);
  // A request nobody uses: its buffers are lent at the next settle().
  void free(uint32_t request);
  // Whether a prompt call of chunks up to `walk` rows finds every expert on the card without reading any ahead.
  bool holds_all(uint32_t walk) const { return lend_ && lend_->holds_all(walk); }
  // A prompt call of chunks up to `walk` rows: the scratch it writes is given back. `ahead`: it reads experts ahead.
  void take_scratch(bool ahead, uint32_t walk);
  // The K/V pool takes its next segment from the experts, or has given its last one back.
  void unlend_segment(uint32_t segment);
  void lend_segment(uint32_t segment);

  // The prompt's scratch is free until the next prompt: copies into it start at the next settle().
  void give_scratch();

  // --- a prompt's chunks ----------------------------------------------------------------------------------------------
  // Before a walk whose chunks share each layer's copy, every list idle; the chunks' views of it: `first` starts the
  // copies, `last` lets the buffers go, `defer`: in pieces beside the crossings between the cards.
  void begin_walk();
  View shared(bool first, bool last, bool defer);
  // A chunk that reads ahead for itself, every chunk before it ended.
  View alone();

  size_t bytes() const;   // card memory: the two buffers and the table's rows

 private:
  void moved();
  l0::Context& ctx_;
  const Part& part_;
  const Settings& settings_;
  uint32_t layers_;
  std::function<void(const std::vector<uint64_t>&)> changed_;
  std::unique_ptr<Ahead> ahead_;
  std::unique_ptr<l0::SyncEventPool> events_;   // [2 x layers]
  std::unique_ptr<Lend> lend_;
  struct Request {
    uint32_t group = 0;
    bool lent = false, free = false;
  };
  std::vector<Request> requests_;
};

}  // namespace mqb::experts
