#include "mqb/experts/host_room.h"

#include <cstdint>
#include <cstdlib>
#include <format>
#include <stdexcept>
#include <string>

#include "common/host_memory.h"

namespace mqb::experts {

size_t host_margin() {
  const char* v = std::getenv("B70_HOST_MARGIN_GB");
  if (v == nullptr || *v == '\0') return size_t(16) << 30;
  char* end = nullptr;
  const long long gb = std::strtoll(v, &end, 10);
  if (end == v || *end != '\0' || gb < 1 || gb > 64)
    throw std::runtime_error("B70_HOST_MARGIN_GB=" + std::string(v) + ": integer 1..64 (GiB) or unset");
  return size_t(gb) << 30;
}

size_t host_available() {
  const common::HostMemory m = common::host_memory();
  return m.known ? m.available : 0;
}

bool host_fits(size_t pinned, size_t available) { return available == 0 || pinned + host_margin() <= available; }

void check_host_fits(std::span<const Pinned> parts, size_t available) {
  size_t sum = 0;
  std::string list;
  const auto gb = [](size_t b) { return std::format("{} B ({:.3f} GB)", b, b / 1e9); };
  for (const Pinned& p : parts) {
    if (p.bytes == 0) continue;
    sum += p.bytes;
    list += std::format("{}{} {}", list.empty() ? "" : " + ", p.what, gb(p.bytes));
  }
  if (host_fits(sum, available)) return;
  throw std::runtime_error(std::format(
      "pinned host memory does not fit: {} = {}, but MemAvailable is {} and a {} GiB margin is kept - free host memory first "
      "(other jobs), or ask for a smaller --prefix-cache-gb or a shorter --max-len (a shorter context leaves more VRAM for experts)",
      list, gb(sum), gb(available), host_margin() >> 30));
}

}  // namespace mqb::experts
