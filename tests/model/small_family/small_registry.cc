// The registry of a test program: the small test family in the place of the build's models (model/registry.h). A
// program that links this object takes it instead of the library's.
#include <array>

#include "model/registry.h"
#include "model/small_family/small_family.h"
#include "mqb/chat/dialects/qwen_xml.h"

namespace model {

std::span<const ModelFamily* const> families() {
  static const small::SmallFamily keeps{{.defers = false}}, defers{{.defers = true}}, last{{.drafts_last = true}};
  static const std::array<const ModelFamily*, 3> all{&keeps, &defers, &last};
  return all;
}

const ModelFamily* family_of(const CheckpointFacts& checkpoint) {
  for (const ModelFamily* f : families())
    if (f->takes(checkpoint)) return f;
  return nullptr;
}

const mqb::chat::Format& chat_format(std::string_view) { return mqb::chat::qwen_xml(); }

}  // namespace model
