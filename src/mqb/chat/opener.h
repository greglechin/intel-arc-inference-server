#pragma once
// tool_choice required, or a named tool, without a grammar: the text the server writes where the answer starts, so the
// model goes on inside a call - the format's call opener and, for a named tool, the call up to its arguments, spelled as
// the format's output parser reads a call (Format::call_opening).
//
// The answer starts after the reasoning's close and what a prompt writes after it, or at the first id when there is no
// reasoning: the prompt closed it, or a model that opens its own reasoning wrote something else first. A named call stops
// where the arguments begin, so the model writes their first token as it would. One object per request, fed each
// generated id's text. Pure host code: no engine, no tokenizer.
#include <string>
#include <string_view>
#include <vector>

#include "mqb/chat/format.h"

namespace mqb::chat {

class ToolOpener {
 public:
  // `name`: the named tool, empty for required. `thinking` false: the model writes no reasoning before the answer, where
  // the prompt does not say so.
  ToolOpener(const Format& format, const std::string& prompt, const std::string& name, bool thinking = true)
      : format_(format), opening_(format.call_opening(prompt, name, thinking)),
        state_(opening_.start == CallOpening::Open    ? State::Open
               : opening_.start == CallOpening::Think ? State::Think
                                                      : State::Due) {}
  // the text of the next generated id
  void push(std::string_view piece);
  // the answer starts here (before the first id when the prompt leaves no reasoning)
  bool due() const { return state_ == State::Due; }
  // the text to write now, once; due() is false after
  std::string take();
  // the markers the model may not write from the answer start on (each one id: Sampling::banned)
  const std::vector<std::string>& banned() const { return opening_.banned; }

 private:
  enum class State { Open, Think, Due, Done };
  const Format& format_;
  CallOpening opening_;
  State state_;
  std::string buf_;
};

}  // namespace mqb::chat
