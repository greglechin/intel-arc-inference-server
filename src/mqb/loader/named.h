#pragma once
// The tensors a computed weight may read: those its line names (line.h), by the table's names. The loader reads the files
// into the place their bytes are used from, piece by piece, and starts a computed weight once every tensor its line names
// is there; any other tensor could still be empty memory, so asking for one throws.
#include <cstdint>
#include <cstdlib>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace mqb::loader {

class Checkpoint;

class Named {
 public:
  // `line`: as an error names it. `files`: the table's names -> the checkpoint's. `checkpoint` null: every tensor is zeros.
  Named(std::string line, std::map<std::string, std::string, std::less<>> files, std::shared_ptr<const Checkpoint> checkpoint)
      : line_(std::move(line)), files_(std::move(files)), checkpoint_(std::move(checkpoint)) {}

  // Held to its type and number of elements; its bytes stay as long as this object.
  const uint8_t* tensor(std::string_view name, std::string_view dtype, uint64_t elements) const;

 private:
  std::string line_;
  std::map<std::string, std::string, std::less<>> files_;
  std::shared_ptr<const Checkpoint> checkpoint_;
  mutable std::vector<std::unique_ptr<void, decltype(&std::free)>> zeros_;
};

}  // namespace mqb::loader
