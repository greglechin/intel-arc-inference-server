#pragma once
// A chat format: how a model's chat becomes a prompt, and how reasoning, text and tool calls are read from its output.
// The server asks the format of the served model and names no model itself.
//
// A model names its format in its config.jsonc; the plug-ins' registry (model/registry.h, chat_format) knows them. A
// syntax several models write is a dialect (mqb/chat/dialects/), one a single model writes lies in its plug-in. What a
// format has to answer is the prompt, the parser of an output, the reasoning's and the calls' markers and what a call
// the server opens for the model looks like; everything else has an answer that says "nothing special".
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "mqb/chat/settings.h"
#include "mqb/chat/parser.h"
#include "mqb/chat/seen_ids.h"
#include "mqb/chat/structured_output.h"
#include "mqb/chat/tokenizer.h"

namespace mqb::chat {

class SchemaRules;   // mqb/chat/schema_rules.h

// A chat request as a format reads it.
struct Ask {
  const nlohmann::ordered_json& messages;
  const nlohmann::ordered_json& tools;       // the request's array, or null
  const nlohmann::json& kwargs;              // chat_template_kwargs, or null
  const nlohmann::json& reasoning_effort;    // the top-level field, or null
  bool enable_thinking = true;
  bool calls = true;                         // tool_choice is not none
  const StructuredOutput* structured = nullptr;
  // An assistant message's reasoning as the ids the model wrote, by its index in `messages` (Facts::reasoning_ids).
  const std::map<size_t, std::vector<uint32_t>>* reasoning_ids = nullptr;
  bool may_call() const { return calls && tools.is_array() && !tools.empty(); }
};

struct Prompt {
  std::string text;
  std::vector<PromptPiece> pieces{};   // the same text in pieces, where the format encodes it so
  // the URLs of the image parts in the order their pads stand in the prompt; none though the request has some: every
  // message's parts in their order
  std::vector<std::string> images{};
};

// A span of the output the loop guard keeps its hands off (a call) or counts (the reasoning), opened and closed by a
// marker as the parser reads it.
struct GuardSection {
  enum Kind { Think, Call } kind;
  std::string open, close;
};
struct GuardTags {
  std::vector<GuardSection> sections;
  // The output opens inside the reasoning: the prompt ended in the model's think-open tag.
  bool starts_thinking = false;
  // The text that ends the reasoning when the server writes it for the model (tokenised with the model's own tokenizer).
  std::string close_text;
  // The text of every later close in the same request, where it differs (empty: close_text again).
  std::string close_again{};
};

// What the server writes where the answer starts, so that the model goes on inside a call (tool_choice required or a
// named tool without a grammar), and how it finds that place (mqb/chat/opener.h). The markers it looks for are texts as
// the parser reads them, `after_close`, `call` and `prefix` are written.
struct CallOpening {
  // Open: the model may still open its reasoning; Think: the prompt opened it; Due: the answer starts at once
  enum Start { Open, Think, Due } start = Due;
  std::string think_open{}, think_close{};
  std::string after_close{};             // what a prompt writes between the reasoning's close and the answer
  std::string call{};                    // the call, for a named tool up to its arguments
  std::string prefix{};                  // written in front of it
  std::vector<std::string> banned{};     // the markers the model may not write from there on, each one id
};

// A marker of a format whose markers are read by their ids: the code the parser, the loop guard and the opener read for
// the id, one lead byte no text holds and a letter. The marker's text spelled out in an answer stays text.
struct Marker {
  static constexpr char kLead = '\xFF';
  std::string_view text, code;
};
// `text` with the markers it spells out as their codes (the form of text the server writes itself), and back.
std::string coded(std::span<const Marker> markers, std::string_view text);
std::string spelled(std::span<const Marker> markers, std::string_view text);

// What a format is, for the code that asks.
struct Facts {
  std::string_view name;
  bool renders = false;              // it writes the prompt itself: the checkpoint's template is not read
  bool developer_role = false;       // its prompt has a role "developer" of its own
  bool turn_order = false;           // its prompt joins an assistant's messages: a reply's blocks keep their order
  bool reasoning_ids = false;        // its prompt takes an earlier reasoning as the ids the model wrote
  // its calls are messages to a tool with no marker of one id: they are told by where a message goes (call_messages)
  bool message_calls = false;
  bool open_calls = true;            // a forced call may be one the open reasoning ends in (OutputParser)
};

class Format {
 public:
  explicit Format(Facts f) : facts(f) {}
  virtual ~Format() = default;
  const Facts facts;

  // The prompt of a request; `tmpl`: the checkpoint's template. Throws std::invalid_argument naming the request's field
  // that is wrong.
  virtual Prompt prompt(const Ask& ask, TemplateIface& tmpl) const = 0;
  // The request's prompt leaves the model the choice to reason though it asked for none: a reasoning it opens is closed
  // at once (a reasoning budget of 0).
  virtual bool closes_reasoning(const Ask&) const { return false; }

  // `prompt`: the rendered prompt, whose ending says whether the output opens in the reasoning; `calls`: the request may
  // call a tool.
  virtual GuardTags guard_tags(const std::string& prompt, bool calls) const = 0;
  // The parser of one output; `tools` type the calls' arguments.
  virtual std::unique_ptr<OutputParser> parser(const std::string& prompt, const nlohmann::json& tools) const = 0;

  // `name`: the tool to call, empty for any; `thinking` false: the model writes no reasoning before the answer.
  virtual CallOpening call_opening(const std::string& prompt, const std::string& name, bool thinking) const = 0;
  // The model answered without a reasoning, its text so far is `text`: what is written before the call, and what is left
  // of the call where the model has begun it itself (nothing left: no call is written).
  virtual void answered(std::string_view /*text*/, CallOpening&) const {}
  // The reasoning is closed, `after` stands behind its close: what is written before the call.
  virtual void reasoned(std::string_view after, CallOpening& opening) const;
  // tool_choice none: the calls' markers, masked for the whole request.
  virtual std::vector<std::string> call_markers() const { return {}; }

  // Where the system prompt and tools that open a chat's prompt end: the ids below it are the same in every chat with the
  // same ones. Read from markers of one id each: the first opens every prompt that has such an end. `marks`: their ids.
  // 0: none. A marker spelled out inside a system prompt can only end it early, at ids those chats share as well.
  virtual std::vector<std::string> system_marks() const { return {}; }
  virtual uint32_t system_end(std::span<const uint32_t> /*ids*/, std::span<const uint32_t> /*marks*/) const { return 0; }

  // The markers the server reads by their ids; none: they are read in the text.
  virtual std::span<const Marker> markers() const { return {}; }

  // Facts::message_calls. Whether a prompt ends inside a message's header; the headers that open no call; the fixed part
  // of the rules a header follows (`eos`: the ids that end the turn), and one request's part: the headers its `tools`
  // write, no reasoning message from the first id (`no_self`), a call before the turn may end (`call_first`).
  virtual bool in_header(const std::string& /*prompt*/) const { return false; }
  virtual SeenIds::CallMessages call_messages(TokIface&) const { return {}; }
  virtual HeaderRules header_rules(TokIface&, const std::vector<uint32_t>& /*eos*/) const { return {}; }
  virtual void request_rules(TokIface&, HeaderRules&, const nlohmann::ordered_json& /*tools*/, bool /*no_self*/,
                             bool /*call_first*/) const {}

  // Structured output. The prompt ended inside the message that is the answer; the markers a reply is written with
  // (OutputSpec::marker); the root rule of a reply in `rules`' grammar (mqb/chat/replies.h builds both kinds there are),
  // grammar::Grammar::kNoRule where nothing of the reply is constrained. Throws SchemaError.
  virtual bool in_answer(const std::string& /*prompt*/) const { return false; }
  virtual std::vector<std::string> reply_markers() const = 0;
  virtual uint32_t reply(SchemaRules& rules, const OutputSpec& spec) const = 0;
};

// The built-in loop default: the presence penalty of a sampled request when neither --override-generation-config nor the
// request names presence_penalty (server::with_loop_default). `thinking`: the output opens in the model's reasoning
// (GuardTags::starts_thinking); `presence`: the served model's (mqb/chat/settings.h).
float default_presence_penalty(const Presence& presence, bool thinking);
// b70-serve's startup line for it: the resolved presence default and its source - the override's value when
// `override_presence` (--override-generation-config names presence_penalty), else the model's built-in one.
std::string loop_default_line(const Presence& presence, bool override_presence, float override_value);

// The marker that ends the reasoning, as the model writes it.
std::string reasoning_close(const Format& format);

// The parser of one chat request's output. Tools absent, null or an empty array: no call is parsed, the call markup is
// content (OutputParser::set_parse_calls), as vLLM reads a request without tools.
std::unique_ptr<OutputParser> output_parser(const Format& format, const std::string& prompt, const nlohmann::json& tools);

// Format::system_end over one tokenizer.
class SystemEnd {
 public:
  // Whether a rendered prompt has an end to read.
  static bool opens(const Format& format, std::string_view prompt);
  SystemEnd(const Format& format, TokIface& tok);
  uint32_t operator()(const std::vector<uint32_t>& ids) const {
    return marks_.empty() ? 0 : format_.system_end(ids, marks_);
  }

 private:
  const Format& format_;
  std::vector<uint32_t> marks_;   // empty: a marker is not one id
};

}  // namespace mqb::chat
