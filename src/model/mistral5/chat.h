#pragma once
// Mistral 5 Nano Preview's chat format (mqb/chat/format.h), tokenizer version 15 of a tekken.json: the format's own
// encoder writes the prompt in pieces (chat_mistral.h), no template is shipped. The prompt states the reasoning effort -
// low (the default), high or max, the names other APIs use mapped onto them - and the answer's schema. The model opens
// its reasoning with [THINK] itself; calls are [TOOL_CALLS]NAME[ARGS]JSON with no close (chat_output.h). The markers are
// read by their ids. The format cannot say "no reasoning": with thinking off the server closes the one the model opens.
// EOS 2 (</s>).
#include "mqb/chat/format.h"

namespace model::mistral5 {

const mqb::chat::Format& chat_format();

}  // namespace model::mistral5
