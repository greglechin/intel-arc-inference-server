#include "mqb/media_tower/image/processor_file.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace mqb::media_tower::image {

ProcessorFile::ProcessorFile(const std::string& dir, const char* file, const char* object)
    : path_(dir + (dir.ends_with('/') ? "" : "/") + file), object_(object) {
  std::ifstream in(path_, std::ios::binary);
  if (!in) throw std::runtime_error(path_ + ": cannot read the image processor's configuration");
  std::stringstream text;
  text << in.rdbuf();
  root_ = common::json::parse(text.str());
  if (!root_.is_object()) throw std::runtime_error(path_ + ": expected a JSON object");
  if (!object_) return;
  if (const auto* v = root_.find(object_); v == nullptr || !v->is_object())
    throw std::runtime_error(path_ + ": field \"" + object_ + "\" is missing or no object");
}

void ProcessorFile::bad(const std::string& key, const std::string& what) const {
  throw std::runtime_error(path_ + ": field \"" + (object_ ? std::string(object_) + "." : "") + key + "\" " + what);
}

void ProcessorFile::type(std::initializer_list<const char*> names) const {
  const auto* v = in().find("image_processor_type");
  if (v == nullptr || !v->is_string() || std::ranges::find(names, v->str()) == names.end())
    bad("image_processor_type", std::string("must be ") + *names.begin() + " (the only image processor this vision "
                                                                           "tower reads)");
}

void ProcessorFile::steps(std::initializer_list<const char*> names) const {
  for (const char* step : names)
    if (const auto* v = in().find(step); v != nullptr && !(v->is_bool() && v->boolean()))
      bad(step, "is off, which this server does not implement");
}

void ProcessorFile::resample(int filter, const char* name) const {
  if (const auto* v = in().find("resample"); v != nullptr && !(v->is_number() && v->num() == filter))
    bad("resample", "must be " + std::to_string(filter) + " (" + name + "), the resampling of this image processor");
}

uint32_t ProcessorFile::count(const char* key, const char* inside) const {
  const std::string name = inside ? std::string(inside) + "." + key : key;
  const common::json::Value* at = &in();
  if (inside) {
    at = at->find(inside);
    if (at == nullptr || !at->is_object()) bad(inside, "must be an object");
  }
  const auto* v = at->find(key);
  if (v == nullptr) bad(name, "is missing");
  if (!v->is_number() || v->num() < 1 || v->num() > 4294967295.0 || v->num() != std::floor(v->num()))
    bad(name, "must be a positive integer");
  return uint32_t(v->num());
}

void ProcessorFile::mean_std(float (&mean)[3], float (&std)[3]) const {
  const auto three = [&](const char* key, float (&to)[3]) {
    const auto* v = in().find(key);
    if (v == nullptr || !v->is_array() || v->arr().size() != 3 ||
        !std::ranges::all_of(v->arr(), &common::json::Value::is_number))
      bad(key, "must be three numbers");
    for (size_t c = 0; c < 3; ++c) to[c] = float(v->arr()[c].num());
  };
  three("image_mean", mean);
  three("image_std", std);
  for (const float s : std)
    if (!(s > 0)) bad("image_std", "must be positive");
}

double ProcessorFile::rescale() const {
  const auto* v = in().find("rescale_factor");
  if (v == nullptr) return 1.0 / 255.0;
  if (!v->is_number() || v->num() <= 0) bad("rescale_factor", "must be positive");
  return v->num();
}

void ProcessorFile::rescale_255() const {
  if (rescale() != 1.0 / 255.0) bad("rescale_factor", "must be 1/255");
}

std::string ProcessorFile::text(const char* key) const {
  const auto* v = root_.find(key);
  if (v == nullptr || !v->is_string() || v->str().empty())
    throw std::runtime_error(path_ + ": field \"" + key + "\" must be a text");
  return v->str();
}

}  // namespace mqb::media_tower::image
