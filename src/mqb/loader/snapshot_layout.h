#pragma once
// The names a snapshot gives its files: the Hugging Face layout, or the one of a release that describes itself in a params.json. Host only,
// nothing to link.
#include <filesystem>
#include <string>
#include <string_view>

namespace mqb::loader {

struct SnapshotLayout {
  std::string_view config;      // what the checkpoint says of itself; it makes a snapshot whole
  std::string_view tokenizer;
  std::string_view index;       // which file holds a tensor
  std::string_view weights;     // the one file of a checkpoint without an index
};
inline constexpr SnapshotLayout kHubLayout{"config.json", "tokenizer.json", "model.safetensors.index.json",
                                           "model.safetensors"};
inline constexpr SnapshotLayout kParamsLayout{"params.json", "tekken.json", "consolidated.safetensors.index.json",
                                               "consolidated.safetensors"};

// The layout of the snapshot in `dir`: the second where it has a params.json and no config.json.
inline const SnapshotLayout& layout_of(const std::string& dir) {
  const std::filesystem::path d(dir);
  return !std::filesystem::exists(d / kHubLayout.config) && std::filesystem::exists(d / kParamsLayout.config)
             ? kParamsLayout : kHubLayout;
}

// The path of its tokenizer, a tokenizer.json or a tekken.json.
inline std::string tokenizer_file(const std::string& dir) {
  return (std::filesystem::path(dir) / layout_of(dir).tokenizer).string();
}

}  // namespace mqb::loader
