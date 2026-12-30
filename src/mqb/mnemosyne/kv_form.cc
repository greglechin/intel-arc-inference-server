#include "mqb/mnemosyne/kv_form.h"

#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace mqb::mnemosyne {

KvCache default_kv_cache() {
  const char* v = std::getenv("B70_KV_CACHE");
  if (v == nullptr || *v == '\0') return kDefaultKvCache;
  return parse_kv_cache(v);
}

KvCache parse_kv_cache(const char* v) {
  if (std::strcmp(v, "bf16") == 0) return KvCache::Bf16;
  if (std::strcmp(v, "int8") == 0) return KvCache::Int8;
  throw std::runtime_error(std::string("--kv-cache / B70_KV_CACHE ") + v +
                           ": expected bf16 or int8");
}

}  // namespace mqb::mnemosyne
