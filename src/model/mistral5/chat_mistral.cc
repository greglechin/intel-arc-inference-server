#include "model/mistral5/chat_mistral.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "mqb/chat/json_exact.h"

namespace model::mistral5 {
namespace {

using mqb::chat::PromptPiece;
using mqb::chat::python_dumps;
using json = nlohmann::json;
using ojson = nlohmann::ordered_json;

// A part of a turn: its text, its reasoning, or an image (its URL).
struct Part {
  enum Kind { Text, Think, Image } kind = Text;
  std::string text;
};

struct Pieces {
  std::vector<PromptPiece> out;
  std::vector<std::string> images;
  void sp(const char* marker) { out.push_back({marker, true}); }
  void dt(const std::string& text) {
    if (!text.empty()) out.push_back({text, false});
  }
  void parts(const std::vector<Part>& list) {
    for (const Part& p : list) {
      if (p.kind == Part::Text) {
        dt(p.text);
      } else if (p.kind == Part::Think) {
        sp("[THINK]");
        dt(p.text);
        sp("[/THINK]");
      } else {
        sp("[IMG]");
        images.push_back(p.text);
      }
    }
  }
};

std::string role_of(const ojson& m) { return m.value("role", std::string()); }

// A message's content as parts, an assistant's reasoning first.
std::vector<Part> parts_of(const ojson& m) {
  std::vector<Part> out;
  if (role_of(m) == "assistant")
    for (const char* key : {"reasoning_content", "reasoning"})
      if (const auto r = m.find(key); r != m.end() && r->is_string() && !r->get_ref<const std::string&>().empty()) {
        out.push_back({Part::Think, r->get<std::string>()});
        break;
      }
  const auto c = m.find("content");
  if (c == m.end() || c->is_null()) return out;
  if (c->is_string()) {
    out.push_back({Part::Text, c->get<std::string>()});
    return out;
  }
  for (const ojson& p : *c) {
    if (p.contains("type") && p.at("type") == "image_url") {
      if (const std::string role = role_of(m); role != "user" && role != "tool")
        throw std::invalid_argument("an image in a message of role '" + role +
                                    "' is not supported: send it in a user message or a tool result");
      out.push_back({Part::Image, p.at("image_url").at("url").get<std::string>()});
    } else {
      out.push_back({Part::Text, p.value("text", std::string())});
    }
  }
  return out;
}

// One turn's parts from its messages' (mistral-common's _aggregate_content_chunks): texts beside each other become one,
// those of two messages parted by an empty line, those of one message by nothing; empty ones are left out.
std::vector<Part> joined(const std::vector<std::vector<Part>>& messages) {
  std::vector<Part> out;
  bool open = false;   // the last part is a text that a next one joins
  for (const std::vector<Part>& message : messages) {
    bool apart = open;
    for (const Part& p : message) {
      if (p.kind != Part::Text) {
        out.push_back(p);
        open = false;
      } else if (!p.text.empty()) {
        if (open) out.back().text += (apart ? "\n\n" : "") + p.text;
        else out.push_back(p);
        open = true;
        apart = false;
      }
    }
  }
  return out;
}

// An image behind nothing but texts goes in front of them.
std::vector<Part> image_first(std::vector<Part> parts) {
  const auto is_text = [](const Part& p) { return p.kind == Part::Text; };
  if (parts.size() >= 2 && parts.back().kind == Part::Image && std::all_of(parts.begin(), parts.end() - 1, is_text))
    std::rotate(parts.begin(), parts.end() - 1, parts.end());
  return parts;
}

const std::string& function_name(const ojson& fn) {
  static const std::string kNone;
  const auto it = fn.find("name");
  const std::string& name = it != fn.end() && it->is_string() ? it->get_ref<const std::string&>() : kNone;
  const auto plain = [](unsigned char c) {
    return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_' || c == '-';
  };
  if (name.empty() || name.size() > 64 || !std::ranges::all_of(name, plain))
    throw std::invalid_argument("function name '" + name + "' must be 1 to 64 letters, digits, '_' or '-'");
  return name;
}

const ojson& function_of(const ojson& o, const char* what) {
  if (!o.is_object() || !o.contains("function") || !o.at("function").is_object())
    throw std::invalid_argument(std::string(what) + " must be an object with a function");
  return o.at("function");
}

std::string tools_text(const ojson& tools) {
  ojson out = ojson::array();
  for (const ojson& t : tools) {
    const ojson& fn = function_of(t, "a tool");
    const auto field = [&](const char* key, ojson none) {
      const auto it = fn.find(key);
      return it == fn.end() || it->is_null() ? none : *it;
    };
    ojson function;
    function["name"] = function_name(fn);
    function["description"] = field("description", "");
    function["parameters"] = field("parameters", ojson::object());
    out.push_back({{"type", "function"}, {"function", std::move(function)}});
  }
  return python_dumps(out);
}

}  // namespace

MistralControls mistral_controls(const json& kwargs, const json& reasoning_effort, bool enable_thinking) {
  const bool from_kwargs = kwargs.is_object() && kwargs.contains("reasoning_effort") && !kwargs.at("reasoning_effort").is_null();
  const json& effort = from_kwargs ? kwargs.at("reasoning_effort") : reasoning_effort;
  MistralControls c;
  c.thinking = enable_thinking && effort != "none";
  if (effort.is_null()) return c;
  static const std::pair<const char*, const char*> kEfforts[] = {{"none", "low"},  {"minimal", "low"}, {"low", "low"},
                                                                 {"medium", "high"}, {"high", "high"}, {"xhigh", "max"},
                                                                 {"max", "max"}};
  const auto it = std::ranges::find_if(kEfforts, [&](const auto& e) { return effort == e.first; });
  if (it == std::end(kEfforts))
    throw std::invalid_argument(std::string(from_kwargs ? "chat_template_kwargs." : "") +
                                "reasoning_effort must be one of none, minimal, low, medium, high, xhigh, max");
  if (c.thinking) c.effort = it->second;
  return c;
}

std::vector<PromptPiece> mistral_prompt(const ojson& messages, const ojson& tools, const MistralControls& controls,
                                        std::vector<std::string>* images) {
  Pieces p;
  p.sp("<s>");
  std::string before;               // the role of the turn before
  std::vector<std::string> calls;   // the last assistant turn's call ids that have no result yet
  bool first_user = true;
  for (size_t i = 0; i < messages.size();) {
    const std::string role = role_of(messages[i]);
    if (role != "system" && role != "user" && role != "assistant" && role != "tool")
      throw std::invalid_argument("unsupported message role '" + role + "': system, user, assistant or tool");
    if ((role == "tool" && before != "assistant") || (role == "system" && (before == "assistant" || before == "tool")))
      throw std::invalid_argument("messages[" + std::to_string(i) + "]: a message of role '" + role +
                                  (before.empty() ? "' cannot be the first" : "' cannot follow one of role '" + before + "'") +
                                  (role == "tool" ? " (a tool result comes right after the calls)" : ""));
    size_t end = i + 1;
    while (end < messages.size() && role_of(messages[end]) == role) ++end;
    if (role == "system") {
      for (; i < end; ++i) {
        p.sp("[SYSTEM_PROMPT]");
        p.parts(joined({parts_of(messages[i])}));
        p.sp("[/SYSTEM_PROMPT]");
      }
    } else if (role == "tool") {
      std::vector<const ojson*> results(calls.size());   // by the call they answer
      for (; i < end; ++i) {
        const ojson id = messages[i].value("tool_call_id", ojson());
        const auto call = std::ranges::find_if(calls, [&](const std::string& c) { return id == c; });
        if (call == calls.end() || results[size_t(call - calls.begin())])
          throw std::invalid_argument("messages[" + std::to_string(i) + "]: tool_call_id " + id.dump() +
                                      (call == calls.end() ? " names no call of the assistant turn before it"
                                                           : " has a result already"));
        results[size_t(call - calls.begin())] = &messages[i];
      }
      std::vector<std::string> open;
      for (size_t k = 0; k < calls.size(); ++k) {
        if (!results[k]) {
          open.push_back(calls[k]);
          continue;
        }
        p.sp("[TOOL_RESULTS]");
        p.parts(image_first(joined({parts_of(*results[k])})));
        p.sp("[/TOOL_RESULTS]");
      }
      calls = std::move(open);
    } else {
      std::vector<std::vector<Part>> turn;
      std::vector<const ojson*> made;
      for (; i < end; ++i) {
        turn.push_back(parts_of(messages[i]));
        if (const auto c = messages[i].find("tool_calls"); role == "assistant" && c != messages[i].end() && c->is_array())
          for (const ojson& call : *c) made.push_back(&call);
      }
      if (role == "user") {
        if (std::exchange(first_user, false)) {
          if (tools.is_array() && !tools.empty()) {
            p.sp("[AVAILABLE_TOOLS]");
            p.dt(tools_text(tools));
            p.sp("[/AVAILABLE_TOOLS]");
          }
          ojson settings = ojson::object();
          if (!controls.json_schema.is_null()) settings["json_schema"] = controls.json_schema;
          settings["reasoning_effort"] = controls.effort;
          p.sp("[MODEL_SETTINGS]");
          p.dt(python_dumps(settings));
          p.sp("[/MODEL_SETTINGS]");
        }
        p.sp("[INST]");
        p.parts(image_first(joined(turn)));
        p.sp("[/INST]");
      } else {
        const std::string where = "messages[" + std::to_string(end - 1) + "]: ";
        if (!calls.empty()) throw std::invalid_argument(where + "the call '" + calls[0] + "' before it has no result");
        const std::vector<Part> parts = joined(turn);
        if (parts.empty() && made.empty())
          throw std::invalid_argument(where + "an assistant message must have content or tool_calls");
        p.parts(parts);
        for (const ojson* call : made) {
          const ojson& fn = function_of(*call, "a tool call");
          const ojson id = call->value("id", ojson());
          if (!id.is_string() || id == "" || id == "null" || std::ranges::find(calls, id.get<std::string>()) != calls.end())
            throw std::invalid_argument(where + "a tool call needs an id of its own, not " + id.dump());
          calls.push_back(id.get<std::string>());
          p.sp("[TOOL_CALLS]");
          p.dt(function_name(fn));
          p.sp("[ARGS]");
          const auto args = fn.find("arguments");
          p.dt(args == fn.end() || args->is_null() ? "{}" : python_dumps(*args));
        }
        p.sp("</s>");
      }
    }
    before = role;
  }
  if (before == "assistant")
    throw std::invalid_argument("the last message is the assistant's: it must be a user message or a tool result");
  if (images) *images = std::move(p.images);
  return p.out;
}

}  // namespace model::mistral5
