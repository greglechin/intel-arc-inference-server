#pragma once
// A checkpoint's folder, its headers read and no tensor: its config.json (or params.json, snapshot_layout.h), the files its index names (or its one file), and
// beside them any other *.safetensors, whose tensors are named `<file's stem>:<tensor>`. A file the index names that is
// not there is no error until a table asks for one of its tensors: a download may leave out what the engine does not
// read. Kept by folder while somebody holds it, so a start's many questions open it once.
#include <memory>
#include <string>
#include <string_view>

#include "common/json.h"
#include "mqb/loader/safetensors.h"

namespace mqb::loader {

class Checkpoint {
 public:
  // `dir`: a folder, with its trailing slash or without.
  static std::shared_ptr<const Checkpoint> open(std::string_view dir);
  const std::string& dir() const { return dir_; }   // with its trailing slash
  const common::json::Value& config() const { return config_; }   // null in a folder of weights alone
  const SafetensorsSet& files() const { return files_; }
  // One of the file's tensors, held to its type and number of elements; throws naming it.
  const uint8_t* tensor(const std::string& name, std::string_view dtype, uint64_t elements) const;

  explicit Checkpoint(const std::string& dir);

 private:
  std::string dir_;
  common::json::Value config_;
  SafetensorsSet files_;
};

}  // namespace mqb::loader
