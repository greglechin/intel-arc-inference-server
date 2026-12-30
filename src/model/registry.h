#pragma once
// The models a build holds. A model is entered with one line in model/registry.cc; the programs and the components
// find it by its checkpoint and name none.
#include <span>
#include <string_view>

#include "model/model_family.h"
#include "mqb/chat/format.h"

namespace model {

// Every model of the build, in the order they are asked.
std::span<const ModelFamily* const> families();
// The model a checkpoint belongs to; null: none of this build's.
const ModelFamily* family_of(const CheckpointFacts& checkpoint);
// The chat format of that name, as a model's settings give it (Settings::chat_format): a dialect several models write
// (mqb/chat/dialects/) or a plug-in's own. Throws std::invalid_argument for no format's.
const mqb::chat::Format& chat_format(std::string_view name);

}  // namespace model
