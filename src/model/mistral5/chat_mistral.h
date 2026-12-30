#pragma once

// Mistral's chat format of tokenizer version 15 (mistralai/NemoChonk-Nano-95B-A7B-Preview: tekken.json), as
// mistral-common encodes it: the checkpoint ships no Jinja template. The prompt is built in pieces - the control ids
// by name, all message data as plain text, so a "[INST]" a user writes stays text:
//
//   <s>
//   [SYSTEM_PROMPT]text[/SYSTEM_PROMPT]                                       each system message, where it stands
//   [AVAILABLE_TOOLS]JSON[/AVAILABLE_TOOLS][MODEL_SETTINGS]JSON[/MODEL_SETTINGS]    before the first user turn only
//   [INST]text[/INST]                                                         a user turn; the model answers after it
//   [THINK]reasoning[/THINK]text[TOOL_CALLS]NAME[ARGS]JSON...</s>             an assistant turn
//   [TOOL_RESULTS]text[/TOOL_RESULTS]                                         each result, in the order of the calls
//
//   model settings     {"json_schema": ..., "reasoning_effort": ...}: the schema of the request's response_format
//                      where it has one, and the effort - low (the default), high or max; the model knows no other.
//                      The efforts other APIs name map onto them (mistral_controls). They stand after the tools, so
//                      chats at different efforts share the ids of one system prompt and tool list.
//   messages           consecutive messages of one role are one turn, their texts parted by an empty line (tool results
//                      stay apart); past reasoning (reasoning_content, else reasoning) is written back; a call's id is
//                      not written, it only orders the results.
//   refused            what mistral-common refuses (std::invalid_argument): a role or an order of roles it does not
//                      know, a last message of the assistant, a result without its call, a call without its result
//                      before the next assistant turn, a function name outside [a-zA-Z0-9_-]{1,64}.
//   images             an image part of a user turn or a tool result is one "[IMG]" pad (the server expands it);
//                      an image after the turn's texts goes before them, as mistral-common puts it.

#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "mqb/chat/tokenizer.h"

namespace model::mistral5 {

struct MistralControls {
  std::string effort = "low";
  // Thinking off: the format has no such switch. The effort is low and the server closes the reasoning as the model
  // opens it (a reasoning budget of 0).
  bool thinking = true;
  nlohmann::ordered_json json_schema;   // null: none
};

// A request's effort - chat_template_kwargs.reasoning_effort, else its top-level reasoning_effort (null: absent) - and
// thinking: none, minimal and low are low (none with thinking off), medium and high are high, xhigh and max are max;
// `enable_thinking` false is low with thinking off. Throws std::invalid_argument naming the field.
MistralControls mistral_controls(const nlohmann::json& kwargs, const nlohmann::json& reasoning_effort,
                                 bool enable_thinking = true);

// The prompt's pieces for `messages` and `tools` (the request's, in their own key order). `images`: the URLs of the
// image parts in the order their pads appear.
std::vector<mqb::chat::PromptPiece> mistral_prompt(const nlohmann::ordered_json& messages, const nlohmann::ordered_json& tools,
                                        const MistralControls& controls, std::vector<std::string>* images = nullptr);

}  // namespace model::mistral5
