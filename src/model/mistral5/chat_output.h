#pragma once

// Reasoning and tool calls in the output of Mistral's chat format of tokenizer version 15 (model/mistral5/chat_mistral.h):
//
//   [THINK]reasoning[/THINK]text[TOOL_CALLS]NAME[ARGS]{"key": value}[TOOL_CALLS]NAME[ARGS]{...}</s>
//
// The model opens its reasoning itself, or answers or calls at once. A call has no close: it runs to the next call or
// to the end of the reply. An id between the name and the arguments ([CALL_ID]id, written by earlier tokenizer
// versions) is read past; the server gives each call its own.
//
// The markers are ids, never text: the server hands each one to the parser as a two-byte code (mistral_mark: 0xFF and
// a letter, a byte no text holds) and every other id as its text, so "[TOOL_CALLS]" spelled out in an answer or in an
// argument is text there.
//
// Reasoning and content are passed on byte for byte, no white space dropped: the format adds none, so a turn a client
// sends back is encoded to the same text. A call's arguments are one JSON object (a raw line break inside a string is
// repaired, mqb::chat::escape_raw_controls), none at all is {}. A call that does not read that way is content as written,
// its markers by name, when the model ended it; one the length cut is dropped unless its object is whole. Calls in open
// reasoning follow mqb/chat/parser.h's rule. A [/THINK] outside the reasoning is dropped. Pure host code.

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "mqb/chat/format.h"
#include "mqb/chat/parser.h"

namespace model::mistral5 {

namespace mistral_mark {
inline constexpr char kLead = mqb::chat::Marker::kLead;
inline constexpr std::string_view kThink = "\xFFK", kThinkEnd = "\xFFk", kCall = "\xFFT", kCallId = "\xFFI",
                                  kArgs = "\xFFR", kEnd = "\xFFX";
inline constexpr mqb::chat::Marker kMarkers[] = {{"[THINK]", kThink},   {"[/THINK]", kThinkEnd},
                                                 {"[TOOL_CALLS]", kCall}, {"[CALL_ID]", kCallId},
                                                 {"[ARGS]", kArgs},       {"</s>", kEnd}};
}  // namespace mistral_mark

class MistralOutputStream : public mqb::chat::OutputParser {
 public:
  explicit MistralOutputStream(nlohmann::json tools);

 private:
  enum class State { Body, Think, Call };
  void run(std::vector<mqb::chat::Delta>& out, bool final, bool eos) override;
  Run read_run(const std::string& text, size_t at) const override;
  static void emit(std::vector<mqb::chat::Delta>& out, mqb::chat::Delta::Kind kind, std::string text);

  State state_ = State::Body;
  nlohmann::json tools_;
  uint32_t calls_ = 0;
  uint64_t seed_;
};

}  // namespace model::mistral5
