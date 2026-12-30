#pragma once
// The towers in a process of their own (docs/20-vision-sidecar.md), as mqb::media_tower::Engine calls them: a file no request has
// rows of crosses a Unix socket to b70-visiond, which holds the same flow over the same units, and its rows come back.
#include <span>
#include <vector>

#include "mqb/media_tower/engine.h"
#include "mqb/media_tower/remote/process.h"

namespace mqb::media_tower::remote {

class Remote final : public Elsewhere {
 public:
  // Starts or greets the daemon (ProcessSpec), and refuses one that does not encode `units`' files as they do here:
  // another tower, processor or other bounds.
  Remote(const ProcessSpec& spec, std::span<Units* const> units);
  Made encode(const File& file, const Probed& probed, std::span<uint16_t> out) override;

  const Handshake& daemon() const { return expected_; }   // as it was greeted at the start
  const std::string& socket() const { return process_.socket(); }

 private:
  Process process_;
  Handshake expected_;
};

}  // namespace mqb::media_tower::remote
