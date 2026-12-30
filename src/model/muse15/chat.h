#pragma once
// Muse Glimmer 1.5's chat format (mqb/chat/format.h): a native renderer (model/muse15/chat_muse.h), not the checkpoint's
// template; harmony-like messages ending "<|start|>assistant", with reasoning_effort (low | medium | high | xhigh, default
// xhigh). The model writes " to=self<|message|>...<|eom|>" reasoning, " to=user" / " to=commentary" content, and
// " to=NAME<|message|><atem:function_calls>..." tool calls (model/muse15/chat_output.h). The markers are read as ids: the
// parser, the loop guard and the tool opener get a marker id as a code and never find one in text.
//
// The template has no "thinking off". With enable_thinking false and no tool to call, the prompt ends with
// " to=user<|message|>" so the reply starts in content. With tools the prompt keeps the template's ending - a message to
// the user ends the turn, so a call must come before it - and a row inside a header may not complete the recipient "self"
// (HeaderRules), with a reasoning budget of 0 behind it. tool_choice required writes nothing: until a message to a tool
// has ended no row may end the turn, address the user or close a header without a recipient; with one tool to call it is
// that tool named. The prompt pass stores snapshots on its own grid, so the format names no end of the system prompt.
#include "mqb/chat/format.h"

namespace model::muse {

const mqb::chat::Format& chat_format();

}  // namespace model::muse
