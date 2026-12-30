// The towers in a process of their own (mqb/media_tower/remote/remote.h).
#include "mqb/media_tower/remote/remote.h"

#include <algorithm>
#include <format>
#include <stdexcept>

namespace mqb::media_tower::remote {

Remote::Remote(const ProcessSpec& spec, std::span<Units* const> units)
    : process_(Process::open(spec)), expected_(process_.handshake()) {
  for (const Units* const u : units) {
    const Offer own = offer_of(u->info());
    const auto there = std::ranges::find(expected_.files, own.kind, &Offer::kind);
    const auto refuse = [&](const std::string& why) {
      throw std::runtime_error(std::format("the daemon on {} {}", process_.socket(), why));
    };
    if (there == expected_.files.end()) refuse(std::format("encodes no {} files", word(own.kind)));
    if (there->name != own.name || there->width != own.width)
      refuse(std::format("holds the {}, rows {} wide; expected the {}, {} wide", there->name, there->width, own.name, own.width));
    if (there->least != own.least || there->most != own.most || there->most_rows != own.most_rows)
      refuse(std::format("takes {} files from {} to {}, {} tokens at most; expected {} to {}, {} at most: start it with this "
                         "server's bounds", word(own.kind), there->least, there->most, there->most_rows, own.least, own.most,
                         own.most_rows));
    if (there->identity != own.identity) refuse("loaded another release's tower or processor settings");
  }
}

Elsewhere::Made Remote::encode(const File& file, const Probed& probed, std::span<uint16_t> out) {
  // the request that saw the stream break has failed; this one meets the daemon again, or a new one that offers the same
  process_.ensure_connected(expected_);
  return process_.client().encode(file, probed, out);
}

}  // namespace mqb::media_tower::remote
