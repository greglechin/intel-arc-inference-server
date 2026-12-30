#pragma once
// The block drafter over a form's recorders (recorder.h): its passes, tables, readbacks, rings, kept rows, snapshot
// images and recordings, written once for every checkpoint, number of requests and placement on the cards.
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "mqb/speculation/kinds/dflash/recorder.h"
#include "mqb/speculation/speculation_engine.h"

namespace mqb::speculation::dflash {

// The card memory the flow holds beside a recorder with `heads` and `places` (Plan): rings, the rows kept aside, tables,
// readbacks.
size_t flow_bytes(const DFlashDesc& d, const Heads& heads, uint32_t places, const Taps& taps,
                  const Load& load);

// The drafter of a copy over its recorders, in rank order.
std::unique_ptr<Drafter> make_drafter(std::span<l0::Context* const> ctx, std::span<Taps* const> taps,
                                      std::vector<std::unique_ptr<Recorder>> cards, const Load& load);

}  // namespace mqb::speculation::dflash
