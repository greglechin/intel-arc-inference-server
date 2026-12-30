#include "model/inkling2/chat.h"

#include <algorithm>
#include <stdexcept>

#include "model/inkling2/chat_output.h"
#include "mqb/chat/replies.h"

namespace model::inkling2 {
namespace {

using namespace mqb::chat;
using json = nlohmann::json;
using ojson = nlohmann::ordered_json;

bool named_effort(const std::string& e) {
  for (const char* k : {"none", "minimal", "low", "medium", "high", "xhigh", "max"})
    if (e == k) return true;
  return false;
}

// Inkling's template: its seven effort names, or a number in [0, 0.99] (it raises outside), or null.
bool effort_ok(const json& e) {
  if (e.is_null()) return true;
  if (e.is_number()) return e.get<double>() >= 0.0 && e.get<double>() <= 0.99;
  return e.is_string() && named_effort(e.get<std::string>());
}
// Inkling's prompt end with thinking off: the reply starts inside a text block.
const std::string kAnswer = "<|message_model|><|content_text|>";
const char* const kEfforts = "must be one of none, minimal, low, medium, high, xhigh, max, or a number from 0 to 0.99";

// A call written as JSON: {"name": NAME, "args": ARGS}, the arguments held to the tool's schema.
std::vector<grammar::Elem> json_call(SchemaRules& c, const ojson& fn, const std::string& name) {
  grammar::Grammar& g = c.grammar();
  const grammar::Elem ws = grammar::Grammar::ref(c.ws());
  std::vector<grammar::Elem> e = {g.byte('{'), ws};
  for (const std::string& text : {std::string("\"name\""), std::string(":"), ojson(name).dump(), std::string(","),
                                  std::string("\"args\""), std::string(":")}) {
    e.append_range(g.lit(text));
    e.push_back(ws);
  }
  SchemaRules own(g, tool_parameters(fn), true, "tools." + name + ".parameters");
  e.push_back(grammar::Grammar::ref(own.value(tool_parameters(fn), "")));
  e.push_back(ws);
  e.push_back(g.byte('}'));
  return e;
}

class Chat final : public Format {
 public:
  // Calls close the thinking they stand in, and the server then writes the required one: no call the reasoning ends in
  // under a forced one.
  Chat() : Format({.name = "inkling2", .open_calls = false}) {}

  Prompt prompt(const Ask& ask, TemplateIface& tmpl) const override {
    const json kwargs = request_kwargs(ask.kwargs, ask.reasoning_effort, ask.enable_thinking);
    check_kwargs(kwargs);
    // the kwargs after the reasoning_effort mapping may carry the enable_thinking the request did not; the template
    // variable is that one (otherwise the kwargs' value IS the request's)
    const bool thinking = kwargs.is_object() && kwargs.contains("enable_thinking") && kwargs.at("enable_thinking").is_boolean()
                              ? kwargs.at("enable_thinking").get<bool>()
                              : ask.enable_thinking;
    return {.text = tmpl.render_with_kwargs(ask.messages, ask.tools, thinking, kwargs) + prompt_end(kwargs, thinking)};
  }

  // A reply is a list of blocks the model opens itself; the reasoning and a call each run to <|end_message|>.
  GuardTags guard_tags(const std::string&, bool) const override {
    return {.sections = {{GuardSection::Think, "<|content_thinking|>", "<|end_message|>"},
                         {GuardSection::Call, "<|content_invoke_tool_json|>", "<|end_message|>"}},
            .close_text = "<|end_message|>"};
  }
  std::unique_ptr<OutputParser> parser(const std::string& prompt, const json& tools) const override {
    return std::make_unique<Inkling2OutputStream>(tools, prompt.ends_with(kAnswer));
  }

  // <|message_model|>, a text, thinking or error block's marker masked from there on, or for a named tool
  // <|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":
  CallOpening call_opening(const std::string& prompt, const std::string& name, bool) const override {
    // thinking off: the prompt opened a text block, closed empty before the call
    const bool answer = prompt.ends_with(kAnswer);
    CallOpening o{.start = answer ? CallOpening::Due : CallOpening::Open,
                  .think_open = "<|message_model|><|content_thinking|>",
                  .think_close = "<|end_message|>",
                  .call = "<|message_model|>",
                  .prefix = answer ? "<|end_message|>" : ""};
    if (name.empty())
      o.banned = {"<|content_text|>", "<|content_thinking|>", "<|content_tool_error|>", "<|content_invoke_tool_text|>"};
    else
      o.call += name + "<|content_invoke_tool_json|>{\"name\":" + json(name).dump() + ",\"args\":";
    return o;
  }
  // A block the model opened is closed first.
  void answered(std::string_view text, CallOpening& o) const override {
    if (text.starts_with("<|message_model|>")) o.prefix = o.think_close;
  }
  std::vector<std::string> call_markers() const override { return {"<|content_invoke_tool_json|>"}; }

  // The last <|message_system|> before another role's message: the template writes the thinking effort there, after the
  // tools and the system prompt, so chats at different efforts share what is before it.
  std::vector<std::string> system_marks() const override {
    return {"<|message_system|>", "<|message_user|>", "<|message_model|>", "<|message_tool|>"};
  }
  uint32_t system_end(std::span<const uint32_t> ids, std::span<const uint32_t> marks) const override {
    uint32_t effort = 0;
    for (uint32_t i = 0; i < ids.size(); ++i) {
      if (ids[i] == marks[0]) effort = i;
      else if (std::ranges::find(marks, ids[i]) != marks.end()) return effort;
    }
    return 0;
  }

  bool in_answer(const std::string& prompt) const override { return prompt.ends_with("<|content_text|>"); }
  std::vector<std::string> reply_markers() const override {
    return {"<|message_model|>", "<|end_message|>", "<|content_thinking|>", "<|content_text|>",
            "<|content_invoke_tool_json|>"};
  }
  // "<|message_model|><|content_text|>TEXT<|end_message|> ...", a call's name in front of its marker.
  uint32_t reply(SchemaRules& rules, const OutputSpec& spec) const override {
    const auto strict = [&rules](const ojson& fn, const std::string& name) {
      const grammar::Elem ws = grammar::Grammar::ref(rules.ws_bounded(4));
      std::vector<grammar::Elem> e = {ws};
      e.append_range(json_call(rules, fn, name));
      e.push_back(ws);
      return e;
    };
    return message_reply(rules, spec, {.start = "<|message_model|>", .end = "<|end_message|>", .closed = true,
                                       .reasoning = {"", "<|content_thinking|>"}, .answer = {"", "<|content_text|>"},
                                       .call = {"", "<|content_invoke_tool_json|>"}, .strict = strict});
  }
};

}  // namespace

const mqb::chat::Format& chat_format() {
  static const Chat chat;
  return chat;
}

json request_kwargs(const json& kwargs, const json& reasoning_effort, bool thinking) {
  if (!effort_ok(reasoning_effort))
    throw std::invalid_argument(std::string("reasoning_effort ") + kEfforts + " (Inkling 2)");
  json out = kwargs.is_object() ? kwargs : json::object();
  const bool off = !thinking || (out.contains("enable_thinking") && out.at("enable_thinking") == false);
  if (!out.contains("reasoning_effort") || out.at("reasoning_effort").is_null()) {
    if (!reasoning_effort.is_null()) out["reasoning_effort"] = reasoning_effort;
    else if (off) out["reasoning_effort"] = "none";
  }
  return out;
}

void check_kwargs(const json& kwargs) {
  if (kwargs.is_object() && kwargs.contains("reasoning_effort") && !effort_ok(kwargs.at("reasoning_effort")))
    throw std::invalid_argument(std::string("chat_template_kwargs.reasoning_effort ") + kEfforts);
}

std::string prompt_end(const json& kwargs, bool thinking) {
  const json effort = kwargs.is_object() && kwargs.contains("reasoning_effort") ? kwargs.at("reasoning_effort") : json();
  const bool off = !thinking || effort == "none" || (effort.is_number() && effort.get<double>() == 0.0);
  return off ? kAnswer : "";
}

}  // namespace model::inkling2
