#pragma once
// A checkpoint's image processor configuration, read the same way for every processor: its numbers by name, and a
// refusal (std::runtime_error naming the file and the field) of one that is missing, of another processor than the one
// a model's code follows and of a step turned off that the code always runs.
#include <cstdint>
#include <initializer_list>
#include <string>

#include "common/json.h"

namespace mqb::media_tower::image {

class ProcessorFile {
 public:
  // <dir>/<file>; `object`: the member that holds the image processor, null: the file's root.
  ProcessorFile(const std::string& dir, const char* file, const char* object = nullptr);

  void type(std::initializer_list<const char*> names) const;    // image_processor_type is one of these
  void steps(std::initializer_list<const char*> names) const;   // each is on, or not named
  void resample(int filter, const char* name) const;            // PIL's number of the filter, or not named
  uint32_t count(const char* key, const char* inside = nullptr) const;   // a positive integer, in an object `inside`
  void mean_std(float (&mean)[3], float (&std)[3]) const;
  double rescale() const;               // rescale_factor, 1/255 where it is not named
  void rescale_255() const;             // ... held to it
  std::string text(const char* key) const;   // of the file's root

 private:
  [[noreturn]] void bad(const std::string& key, const std::string& what) const;
  const common::json::Value& in() const { return object_ ? *root_.find(object_) : root_; }
  std::string path_;
  common::json::Value root_;
  const char* object_;
};

}  // namespace mqb::media_tower::image
