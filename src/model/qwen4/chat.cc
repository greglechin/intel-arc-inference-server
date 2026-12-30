#include "model/qwen4/chat.h"

#include "model/qwen4/chat_qwen4.h"
#include "mqb/chat/dialects/qwen_xml.h"

namespace model::qwen4 {
namespace {

using namespace mqb::chat;

class Chat final : public QwenXml {
 public:
  Chat() : QwenXml({.name = "qwen4", .renders = true, .reasoning_ids = true},
                   "<think>", "") {}   // the encoder writes the answer right after </think>

  Prompt prompt(const Ask& ask, TemplateIface&) const override {
    Prompt out;
    out.pieces = qwen4_prompt(ask.messages, ask.tools, qwen4_controls(ask.kwargs, ask.reasoning_effort), &out.images,
                              ask.reasoning_ids);
    for (const PromptPiece& p : out.pieces) out.text += p.text;
    return out;
  }
};

}  // namespace

const mqb::chat::Format& chat_format() {
  static const Chat chat;
  return chat;
}

}  // namespace model::qwen4
