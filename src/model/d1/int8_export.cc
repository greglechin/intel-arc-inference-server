#include "model/d1/int8_export.h"

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string_view>

#include "common/json.h"
#include "mqb/loader/safetensors.h"

namespace model::d1 {

const Int8Source& int8_source(const model::Lfm3Desc& d) {
  for (const Int8Source& s : kInt8Sources)
    if (d.name == s.model) return s;
  throw std::runtime_error("d1: no W8A8 export of " + d.name);
}

void check_int8_export(const std::string& path, const model::Lfm3Desc& d) {
  const mqb::loader::MappedFile file(path);
  const auto bad = [&](const std::string& what) { throw std::runtime_error(path + ": " + what); };
  if (file.size() < 8) bad("no safetensors file");
  uint64_t hlen = 0;
  std::memcpy(&hlen, file.data(), 8);
  if (hlen > file.size() - 8) bad("no safetensors file");
  const common::json::Value header =
      common::json::parse(std::string_view(reinterpret_cast<const char*>(file.data()) + 8, hlen));
  const common::json::Value* meta = header.find("__metadata__");
  const common::json::Value* b70 = meta ? meta->find("b70") : nullptr;
  if (!b70 || !b70->is_string()) bad("no `b70` metadata - not our W8A8 export");
  const common::json::Value m = common::json::parse(b70->str());
  const common::json::Value* fmt = m.find("format");
  const common::json::Value* ver = m.find("version");
  if (!fmt || !fmt->is_string() || fmt->str() != "b70-d1-w8a8" || !ver || !ver->is_number() || ver->num() != 1)
    bad("not format b70-d1-w8a8 version 1");
  const Int8Source& src = int8_source(d);
  const common::json::Value* model = m.find("model");
  const common::json::Value* repo = model ? model->find("repo") : nullptr;
  const common::json::Value* rev = model ? model->find("revision") : nullptr;
  if (!repo || !repo->is_string() || !rev || !rev->is_string() || repo->str() != src.repo || rev->str() != src.revision)
    bad("quantised from " + (repo && repo->is_string() ? repo->str() : std::string("?")) + " at " +
        (rev && rev->is_string() ? rev->str() : std::string("?")) + ", not " + d.name + "'s " + src.repo + " at " +
        src.revision);
  const common::json::Value* types = model->find("layer_types");
  if (!types || !types->is_array() || types->arr().size() != d.layers) bad("its layer types are not the checkpoint's");
  for (uint32_t l = 0; l < d.layers; ++l) {
    const std::string t = types->arr()[l].is_string() ? types->arr()[l].str() : "";
    const model::Lfm3Layer k = d.kinds[l];
    const char* want = k == model::Lfm3Layer::Conv ? "conv" : k == model::Lfm3Layer::Full ? "full_attention"
                                                                                            : "sliding_attention";
    if (t != want)
      bad("layer " + std::to_string(l) + "'s type is not the checkpoint's");
  }
}

}  // namespace model::d1
