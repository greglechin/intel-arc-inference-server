#pragma once
// Inkling 2 Mini's chat format (mqb/chat/format.h): the checkpoint's template with the request's chat_template_kwargs -
// reasoning_effort (none | minimal | low | medium | high | xhigh | max, or a number in [0, 0.99]; the template's default
// 0.9), which it writes into a system message; enable_thinking false (top-level or a kwarg) is effort none unless the
// request names one. The template has no generation prompt and no hard "thinking off": at effort 0 the model still opens a
// thinking block first (and reopens one after an empty, closed one), so with thinking off (enable_thinking false, or
// effort none / 0) the server ends the prompt in an open text block (prompt_end) and the reply is the answer; a call
// block may follow it. Otherwise the model opens its own blocks, so the parser keys reasoning on the output
// (model/inkling2/chat_output.h). Content parts are the template's own.
#include <string>

#include <nlohmann/json.hpp>

#include "mqb/chat/format.h"

namespace model::inkling2 {

const mqb::chat::Format& chat_format();

// The kwargs the template gets for a request: its chat_template_kwargs, with the OpenAI top-level `reasoning_effort`
// (null: absent) as the template's own variable unless the kwargs name it, and `enable_thinking` false (`thinking`, the
// request's) as effort none where neither names an effort. Throws std::invalid_argument naming the field.
nlohmann::json request_kwargs(const nlohmann::json& kwargs, const nlohmann::json& reasoning_effort, bool thinking = true);
// The kwargs' reasoning_effort is one of its seven names, a number in [0, 0.99], or null (std::invalid_argument).
void check_kwargs(const nlohmann::json& kwargs);
// What the server appends to the rendered prompt: with thinking off - `thinking` (the template's enable_thinking) false,
// or `kwargs` (request_kwargs') reasoning_effort none or 0 - an open text block "<|message_model|><|content_text|>", the
// start the template writes for an assistant message without reasoning; otherwise nothing.
std::string prompt_end(const nlohmann::json& kwargs, bool thinking);

}  // namespace model::inkling2
