#include "model/registry.h"

#include <array>
#include <stdexcept>
#include <string>

#include "model/d1/family.h"
#include "model/inkling2/chat.h"
#include "model/inkling2/family.h"
#include "model/mistral5/chat.h"
#include "model/mistral5/family.h"
#include "model/muse15/chat.h"
#include "model/muse15/family.h"
#include "model/qwen38/family.h"
#include "model/qwen4/chat.h"
#include "model/qwen4/family.h"
#include "mqb/chat/dialects/qwen_xml.h"

namespace model {

std::span<const ModelFamily* const> families() {
  // One line a model.
  static const std::array<const ModelFamily*, 7> all{
      &q38::kFamily,
      &inkling2::family(),
      &muse::kFamily,
      &qwen4::qwen4(),
      &qwen4::flash_next(),
      &mistral5::family(),
      &d1::kFamily,
  };
  return all;
}

const ModelFamily* family_of(const CheckpointFacts& checkpoint) {
  for (const ModelFamily* f : families())
    if (f->takes(checkpoint)) return f;
  return nullptr;
}

const mqb::chat::Format& chat_format(std::string_view name) {
  // One line a format.
  for (const mqb::chat::Format* f : {&mqb::chat::qwen_xml(), &qwen4::chat_format(), &muse::chat_format(),
                                     &inkling2::chat_format(), &mistral5::chat_format()})
    if (f->facts.name == name) return *f;
  throw std::invalid_argument("no chat format is named '" + std::string(name) + "'");
}

}  // namespace model
