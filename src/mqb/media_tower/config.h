#pragma once
// A tower's checkpoint, read the same way for every tower: its config.json held to what the kernels are built for, the ids
// its rows stand at in a prompt, and what names it. Its weights are a table of the loader (mqb/loader/line.h).
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/json.h"
#include "mqb/loader/config_check.h"
#include "mqb/media_tower/media.h"

namespace mqb::media_tower {

std::string folder(std::string_view dir);   // with a '/' at its end

// An object of a config.json, or of the params.json of a release that has that one. A key that is not there counts as
// the value the kernels are built for, which in a config.json is transformers' default;
// one that names another value is refused (std::runtime_error naming the file, the key, its value and the built one).
class Config {
 public:
  static Config root(const std::string& dir);
  // its `key`, an object: a tower's own; throws where the checkpoint has none
  static Config of(const std::string& dir, const char* key);

  void number(const char* key, double want) const;
  void text(const char* key, std::string_view want) const;
  void flag(const char* key, bool want) const;
  uint32_t width(const char* key, uint32_t absent) const;   // a positive integer, the model's own
  double value(const char* key, double absent) const;
  std::optional<Config> object(const char* key) const;
  // The kinds its layer_types names for a tower of `layers` layers (mqb/loader/config_check.h).
  template <class K, size_t N>
  std::vector<K> layer_kinds(uint32_t layers, const std::array<loader::LayerName<K>, N>& names) const {
    return loader::layer_kinds(find("layer_types"), name_ + "layer_types", layers, names,
                               [&](const std::string& what) { throw std::runtime_error(path_ + ": " + what); });
  }
  const common::json::Value* find(const char* key) const { return at_.find(key); }
  // Refuses `key` for what is wrong with it.
  [[noreturn]] void refuse(const char* key, const std::string& what) const;

 private:
  Config(std::string path, std::string name, common::json::Value at)
      : path_(std::move(path)), name_(std::move(name)), at_(std::move(at)) {}
  std::string path_, name_;   // the file; the object's name with a '.' behind it, "" for the root
  common::json::Value at_;
};

// The checkpoint's config has an object `key`, whose model_type is `type` (empty: any), and the index (or the one file)
// names a tensor that starts with `prefix`.
bool holds_tower(const std::string& dir, const char* key, std::string_view prefix, std::string_view type = {});

// The ids a prompt holds a file with, from the served model's files.
//   config_id   config.json's `key`, of the first folder that names it
//   token_id    a special token's id by its text, from tokenizer.json's added tokens
// Both throw std::runtime_error naming what is missing where.
uint32_t config_id(const char* key, std::string_view served, std::string_view tower);
uint32_t token_id(std::string_view served, std::string_view text);

// What a stored chat with files of this tower must agree on: a file's rows are keyed by the digest of what the tower saw,
// which names neither the tower nor the sizes its processor ran at. The tower is named by its folder and its files: one
// exported into the same folder again, or an edited processor configuration, is another tower.
std::string identity_of(std::string_view dir, const Bounds& bounds);

}  // namespace mqb::media_tower
