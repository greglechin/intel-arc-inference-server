#include "mqb/experts/profile.h"

#include <cstdlib>
#include <sys/stat.h>

#include <cstring>
#include <stdexcept>
#include <string_view>

#include "mqb/loader/safetensors.h"
#include "mqb/loader/snapshot.h"

namespace mqb::experts {

std::vector<uint32_t> routing_profile(const std::string& dir, uint32_t layers, uint32_t experts) {
  std::string s = mqb::loader::resolve_snapshot(dir);
  while (!s.empty() && s.back() == '/') s.pop_back();
  struct stat st {};
  std::string path = s + "/expert-profile.safetensors";   // shipped in the model repo
  if (::stat(path.c_str(), &st) != 0) path = s + "-expert-profile.safetensors";
  if (::stat(path.c_str(), &st) != 0) return {};
  const mqb::loader::MappedFile f(path);
  uint64_t hlen = 0;
  if (f.size() >= 8) std::memcpy(&hlen, f.data(), 8);
  if (f.size() < 8 || hlen > f.size() - 8 ||
      std::string_view(reinterpret_cast<const char*>(f.data()) + 8, hlen).find("\"spec22-profile-1\"") ==
          std::string_view::npos)
    throw std::runtime_error(path + " is not a routing profile written by tools/oracle/offload_curve.py profile - "
                             "move it away, or remake it with that command");
  for (const auto& [name, t] : mqb::loader::SafetensorsSet::parse_header(f.data(), f.size())) {
    if (name != "counts") continue;
    const uint64_t n = uint64_t(layers) * experts;
    if (t.dtype != "U32" || t.shape.size() != 2 || t.shape[0] != layers || t.shape[1] != experts ||
        t.end - t.begin != n * 4 || 8 + hlen + t.end > f.size())
      throw std::runtime_error(path + ": 'counts' is not u32 [" + std::to_string(layers) + "][" +
                               std::to_string(experts) + "] - a profile of another model");
    std::vector<uint32_t> c(n);
    std::memcpy(c.data(), f.data() + 8 + hlen + t.begin, n * 4);
    return c;
  }
  throw std::runtime_error(path + " holds no 'counts' tensor (offload_curve.py profile writes it)");
}

std::string placement_given() {
  const char* const env = std::getenv("B70_EXPERTS_RESIDENT");
  return env ? env : "";
}

}  // namespace mqb::experts
