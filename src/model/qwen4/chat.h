#pragma once
// The chat format of Qwen4-35B-A3B and Qwen4-27B (mqb/chat/format.h): the prompt is the release's own
// encoder's (model/qwen4/chat_qwen4.h), not the Jinja template's - in pieces, message data encoded as plain text;
// reasoning effort xhigh | high | low | off and preserve_thinking. It ends in "<think>" (no newline) and the output opens
// with reasoning, or in "<think></think>" with effort off. Calls are the XML dialect's (mqb/chat/dialects/qwen_xml.h).
#include "mqb/chat/format.h"

namespace model::qwen4 {

const mqb::chat::Format& chat_format();

}  // namespace model::qwen4
