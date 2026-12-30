#include "mqb/loader/checkpoint.h"

#include <array>
#include <filesystem>
#include <map>
#include <mutex>
#include <stdexcept>

#include "mqb/loader/snapshot.h"
#include "mqb/loader/snapshot_layout.h"

namespace mqb::loader {
namespace {
common::json::Value config_of(const std::string& dir) {
  const std::string path = dir + std::string(layout_of(dir).config);
  return std::filesystem::exists(path) ? read_json(path) : common::json::Value();
}
}  // namespace

Checkpoint::Checkpoint(const std::string& dir)
    : dir_(dir), config_(config_of(dir)), files_(dir, SafetensorsSet::Whole{}) {}

std::shared_ptr<const Checkpoint> Checkpoint::open(std::string_view dir) {
  static std::mutex mu;
  static std::map<std::string, std::weak_ptr<const Checkpoint>, std::less<>> kept;
  static std::array<std::shared_ptr<const Checkpoint>, 4> last;   // a start asks again and again, and holds none between
  static size_t next = 0;
  std::string path(dir);
  if (!path.ends_with('/')) path += '/';
  const std::lock_guard lock(mu);
  std::weak_ptr<const Checkpoint>& at = kept[path];
  if (std::shared_ptr<const Checkpoint> have = at.lock()) return have;
  auto made = std::make_shared<const Checkpoint>(path);
  at = made;
  last[next++ % last.size()] = made;
  return made;
}

const uint8_t* Checkpoint::tensor(const std::string& name, std::string_view dtype, uint64_t elements) const {
  const auto it = files_.tensors().find(name);
  if (it == files_.tensors().end()) throw std::runtime_error(dir_ + ": no tensor " + name + files_.missing(name));
  uint64_t n = 1;
  for (const uint64_t d : it->second.shape) n *= d;
  if (it->second.dtype != dtype || n != elements)
    throw std::runtime_error(dir_ + ": " + name + " is " + it->second.dtype + " of " + std::to_string(n) + " elements, not " +
                             std::string(dtype) + " of " + std::to_string(elements));
  return files_.data(it->second);
}

}  // namespace mqb::loader
