#pragma once
// Host memory pinned beside the cards: what fits what the machine has free, less a margin.
#include <cstddef>
#include <span>
#include <string_view>

namespace mqb::experts {

// 16 GiB, or B70_HOST_MARGIN_GB (an integer 1..64, GiB; any other value throws).
size_t host_margin();
// The host memory the process may still take (common/host_memory.h: MemAvailable, less under a cgroup limit) in bytes; 0:
// not known, and everything fits.
size_t host_available();
bool host_fits(size_t pinned, size_t available);
// Throws naming each part, their sum and what is free.
struct Pinned {
  std::string_view what;
  size_t bytes = 0;
};
void check_host_fits(std::span<const Pinned> parts, size_t available);

}  // namespace mqb::experts
