#include "model/mistral5/chat.h"

#include "model/mistral5/chat_mistral.h"
#include "model/mistral5/chat_output.h"
#include "mqb/chat/replies.h"

namespace model::mistral5 {
namespace {

using namespace mqb::chat;
using json = nlohmann::json;
using ojson = nlohmann::ordered_json;

const std::string kCalls = "[TOOL_CALLS]", kArguments = "[ARGS]";

class Chat final : public Format {
 public:
  Chat() : Format({.name = "mistral", .renders = true}) {}

  Prompt prompt(const Ask& ask, TemplateIface&) const override {
    MistralControls controls = mistral_controls(ask.kwargs, ask.reasoning_effort, ask.enable_thinking);
    if (ask.structured && ask.structured->json)
      controls.json_schema = ask.structured->schema.is_object()
                                 ? ask.structured->schema
                                 : ojson::parse(R"({"anyOf": [{"type": "object"}, {"type": "array"}]})");
    Prompt out;
    out.pieces = mistral_prompt(ask.messages, ask.tools, controls, &out.images);
    for (const PromptPiece& p : out.pieces) out.text += p.text;
    return out;
  }
  bool closes_reasoning(const Ask& ask) const override {
    return !mistral_controls(ask.kwargs, ask.reasoning_effort, ask.enable_thinking).thinking;
  }

  // A call runs to the next one or to the reply's end.
  GuardTags guard_tags(const std::string&, bool) const override {
    return {.sections = {{GuardSection::Think, std::string(mistral_mark::kThink), std::string(mistral_mark::kThinkEnd)},
                         {GuardSection::Call, std::string(mistral_mark::kCall), std::string(mistral_mark::kEnd)}},
            .close_text = "[/THINK]"};
  }
  std::unique_ptr<OutputParser> parser(const std::string&, const json& tools) const override {
    return std::make_unique<MistralOutputStream>(tools);
  }

  // [TOOL_CALLS], for a named tool [TOOL_CALLS]NAME[ARGS]
  CallOpening call_opening(const std::string&, const std::string& name, bool) const override {
    return {.start = CallOpening::Open,
            .think_open = std::string(mistral_mark::kThink),
            .think_close = std::string(mistral_mark::kThinkEnd),
            .call = name.empty() ? kCalls : kCalls + name + kArguments};
  }
  // The model opened the call itself: only its name is due.
  void answered(std::string_view text, CallOpening& o) const override {
    if (text.starts_with(mistral_mark::kCall)) o.call.erase(0, kCalls.size());
  }
  std::vector<std::string> call_markers() const override { return {kCalls}; }

  // The first [MODEL_SETTINGS]: the effort stands behind the system prompt and the tools, so chats at different efforts
  // share what is before it. 0 where neither stands behind <s>.
  std::vector<std::string> system_marks() const override { return {"<s>", "[MODEL_SETTINGS]"}; }
  uint32_t system_end(std::span<const uint32_t> ids, std::span<const uint32_t> marks) const override {
    for (uint32_t i = 0; i < ids.size(); ++i)
      if (ids[i] == marks[1]) return i == 1 ? 0 : i;
    return 0;
  }

  std::span<const Marker> markers() const override { return mistral_mark::kMarkers; }

  std::vector<std::string> reply_markers() const override { return {"[THINK]", "[/THINK]", kCalls, kArguments}; }
  // NAME[ARGS]JSON, up to the next call or the end of the turn
  uint32_t reply(SchemaRules& rules, const OutputSpec& spec) const override {
    const std::optional<uint32_t> args = spec.marker(kArguments);
    if (spec.calls_allowed && !args) throw SchemaError("structured output: the model's [ARGS] is not one token");
    const auto calls = [&](std::span<const ojson* const> fns, uint32_t rule) {
      grammar::Grammar& g = rules.grammar();
      std::vector<uint32_t> stop = spec.eos;
      for (const std::string& marker : reply_markers())
        if (const auto id = spec.marker(marker)) stop.push_back(*id);
      for (const ojson* fn : fns) {
        const std::string name = fn->at("name").get<std::string>();
        std::vector<grammar::Elem> e = g.lit(name);
        e.push_back(g.marker({*args}));
        if (spec.strict(*fn)) {
          SchemaRules own(g, tool_parameters(*fn), true, "tools." + name + ".parameters");
          e.push_back(grammar::Grammar::ref(own.value(tool_parameters(*fn), "")));
        } else {
          e.push_back(g.free(stop));
        }
        g.alt(rule, e);
      }
    };
    return marked_reply(rules, spec, {.think_open = "[THINK]", .think_close = "[/THINK]", .call_open = kCalls,
                                      .opens_thinking = true, .calls = calls});
  }
};

}  // namespace

const mqb::chat::Format& chat_format() {
  static const Chat chat;
  return chat;
}

}  // namespace model::mistral5
