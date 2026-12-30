#include "model/muse15/chat.h"

#include <algorithm>
#include <map>
#include <optional>
#include <utility>

#include "model/muse15/chat_muse.h"
#include "model/muse15/chat_output.h"
#include "mqb/chat/replies.h"

namespace model::muse {
namespace {

using namespace mqb::chat;
using json = nlohmann::json;
using ojson = nlohmann::ordered_json;

// The prompt's end with thinking off and no tool to call: the reply starts inside a user message. kStart: the template's
// generation prompt, an open header.
const std::string kAnswer = " to=user<|message|>";
const std::string kStart = "<|start|>assistant";
const std::string kClose = "<|eom|>";
const ParamSyntax kParam = {"<atem:parameter name=\"", "\">", "</atem:parameter>", true};

class Chat final : public Format {
 public:
  Chat() : Format({.name = "muse_glimmer", .renders = true, .developer_role = true, .turn_order = true,
                   .message_calls = true}) {}

  Prompt prompt(const Ask& ask, TemplateIface&) const override {
    MuseControls controls = muse_controls(ask.kwargs, ask.reasoning_effort, ask.enable_thinking);
    controls.calls = ask.calls;
    // the template states the answer's schema
    if (ask.structured && ask.structured->json && ask.structured->schema.is_object() && controls.response_format.is_null())
      controls.response_format = {{"type", "json_schema"}, {"json_schema", {{"schema", ask.structured->schema}}}};
    Prompt out;
    out.text = muse_prompt(ask.messages, ask.tools, controls, &out.images);
    return out;
  }
  // Thinking off and tools to call: the prompt ends as with thinking on.
  bool closes_reasoning(const Ask& ask) const override {
    return ask.may_call() && !muse_controls(ask.kwargs, ask.reasoning_effort, ask.enable_thinking).enable_thinking;
  }

  GuardTags guard_tags(const std::string&, bool calls) const override {
    // A message to the user ends the turn, so no call could follow a close that opens one: where the request may
    // call a tool the close leaves the next header to the model, and only a second close opens the answer.
    const std::string open = kClose + kStart, answer = open + kAnswer;
    return {.sections = {{GuardSection::Think, "to=self" + std::string(muse_mark::kMessage), std::string(muse_mark::kEom)},
                         {GuardSection::Call, "<atem:function_calls>", "</atem:function_calls>"}},
            .close_text = calls ? open : answer,
            .close_again = answer};
  }
  std::unique_ptr<OutputParser> parser(const std::string& prompt, const json& tools) const override {
    return std::make_unique<MuseOutputStream>(tools, in_answer(prompt));
  }

  // The prompt left the header open after "<|start|>assistant": with thinking off the call's header goes on from there;
  // otherwise a header the model began for another message is closed as an empty one. An open answer message is closed
  // empty before the call.
  CallOpening call_opening(const std::string& prompt, const std::string& name, bool thinking) const override {
    const bool answer = in_answer(prompt);
    return {.start = thinking && !answer ? CallOpening::Open : CallOpening::Due,
            .think_open = "to=self" + std::string(muse_mark::kMessage),
            .think_close = std::string(muse_mark::kEom),
            .call = " to=" + name + "<|message|><atem:function_calls>\n<atem:invoke name=" + json(name).dump() + ">\n",
            .prefix = answer ? kClose + kStart : ""};
  }
  // The header the model began is closed as an empty message (one it closed itself needs no <|message|>).
  void answered(std::string_view text, CallOpening& o) const override {
    o.prefix = (text.find(muse_mark::kMessage) == std::string_view::npos ? "<|message|>" : "") + kClose + kStart;
  }
  // The call's header follows "<|start|>assistant", which a close the server wrote may hold already - or an answer
  // message it opened, closed empty first.
  void reasoned(std::string_view after, CallOpening& o) const override {
    o.prefix = after.ends_with(muse_marked(kStart)) ? "" : after.ends_with(muse_marked(kStart + kAnswer)) ? kClose + kStart
                                                                                                          : kStart;
  }

  std::span<const Marker> markers() const override { return muse_mark::kMarkers; }
  bool in_header(const std::string& prompt) const override { return prompt.ends_with(kStart); }
  SeenIds::CallMessages call_messages(TokIface& tok) const override;
  HeaderRules header_rules(TokIface& tok, const std::vector<uint32_t>& eos) const override;
  void request_rules(TokIface& tok, HeaderRules& rules, const ojson& tools, bool no_self, bool call_first) const override;

  bool in_answer(const std::string& prompt) const override { return prompt.ends_with(kAnswer); }
  std::vector<std::string> reply_markers() const override { return {"<|start|>", "<|eom|>", "<|message|>"}; }
  // " to=RECIPIENT<|message|>BODY<|eom|><|start|>assistant ..."; an <|eot|> may stand in the place of the last <|eom|>.
  uint32_t reply(SchemaRules& rules, const OutputSpec& spec) const override {
    const auto strict = [&rules](const ojson& fn, const std::string& name) {
      grammar::Grammar& g = rules.grammar();
      SchemaRules own(g, tool_parameters(fn), true, "tools." + name + ".parameters");
      std::vector<grammar::Elem> e = g.lit("<atem:function_calls>\n<atem:invoke name=\"" + attribute(name) + "\">\n");
      e.push_back(grammar::Grammar::ref(call_params(own, tool_parameters(fn), "", kParam, name)));
      e.append_range(g.lit("</atem:invoke>\n</atem:function_calls>"));
      e.push_back(grammar::Grammar::ref(rules.ws_bounded(4)));
      return e;
    };
    return message_reply(rules, spec, {.start = "<|start|>", .role = "assistant", .end = "<|eom|>", .opened = true,
                                       .reasoning = {" to=self", "<|message|>"}, .answer = {" to=user", "<|message|>"},
                                       .commentary = MessageReply::Head{" to=commentary", "<|message|>"},
                                       .call = {" to=", "<|message|>"}, .namespaces = true, .strict = strict});
  }
};

uint32_t one_id(TokIface& tok, const char* marker) {
  const std::vector<uint32_t> ids = tok.encode(marker);
  return ids.empty() ? 0u : ids[0];
}

SeenIds::CallMessages Chat::call_messages(TokIface& tok) const {
  SeenIds::CallMessages m;
  m.start = one_id(tok, "<|start|>");
  m.message = one_id(tok, "<|message|>");
  m.ends = {one_id(tok, "<|eom|>"), one_id(tok, "<|eot|>"), one_id(tok, "<|end_of_text|>")};
  // a header as the template writes it, and what the model writes of it after a prompt that ends in the role
  m.plain = {{}, tok.encode("assistant")};
  for (const char* recipient : {" to=self", " to=user", " to=commentary"}) {
    m.plain.push_back(tok.encode(recipient));
    m.plain.push_back(tok.encode(std::string("assistant") + recipient));
  }
  return m;
}

HeaderRules Chat::header_rules(TokIface& tok, const std::vector<uint32_t>& eos) const {
  HeaderRules rules;
  rules.role = tok.encode("assistant");
  rules.message = one_id(tok, "<|message|>");
  rules.ends = eos;
  rules.tokens = std::make_shared<std::map<std::string, std::optional<uint32_t>>>();
  return rules;
}

void Chat::request_rules(TokIface& tok, HeaderRules& rules, const ojson& tools, bool no_self, bool call_first) const {
  rules.no_self = no_self;
  rules.call_first = call_first;
  std::vector<std::pair<std::string, uint8_t>> headers = {{" to=self", HeaderRules::kSelf},
                                                          {" to=user", HeaderRules::kUser},
                                                          {" to=commentary", HeaderRules::kCommentary}};
  const auto name_of = [](const ojson& tool) -> const std::string* {
    const ojson& fn = tool.is_object() && tool.contains("function") ? tool.at("function") : tool;
    if (!fn.is_object() || !fn.contains("name") || !fn.at("name").is_string()) return nullptr;
    return &fn.at("name").get_ref<const std::string&>();
  };
  if (tools.is_array())
    for (const ojson& tool : tools) {
      const std::string* name = name_of(tool);
      if (!name) continue;
      const bool space = tool.contains("type") && tool.at("type") == "namespace";
      if (!space) headers.emplace_back(" to=" + *name, HeaderRules::kTool);
      if (space && tool.contains("tools") && tool.at("tools").is_array())
        for (const ojson& member : tool.at("tools"))
          if (const std::string* inner = name_of(member))
            headers.emplace_back(" to=" + *name + "." + *inner, HeaderRules::kTool);
    }
  // the tree: a node a text the headers begin with, an edge every whole token that writes the next part of one
  constexpr size_t kPiece = 24;   // the longest part tried as one token
  rules.nodes.assign(1, {});
  std::map<std::string, uint32_t> node_of = {{"", 0}};
  if (!rules.tokens) rules.tokens = std::make_shared<std::map<std::string, std::optional<uint32_t>>>();
  auto& token = *rules.tokens;
  for (const auto& [header, kind] : headers) {
    std::vector<uint8_t> reaches(header.size() + 1, 0);   // from this offset on the header is written to its end
    reaches[header.size()] = 1;
    std::vector<std::vector<std::pair<size_t, uint32_t>>> steps(header.size());   // per offset: the end and the id
    for (size_t at = header.size(); at-- > 0;)
      for (size_t end = at + 1; end <= std::min(header.size(), at + kPiece); ++end) {
        if (!reaches[end]) continue;
        const std::string part = header.substr(at, end - at);
        auto it = token.find(part);
        if (it == token.end()) {
          const std::vector<uint32_t> ids = tok.encode(part);
          it = token.emplace(part, ids.size() == 1 && tok.decode(ids) == part ? std::optional(ids[0]) : std::nullopt).first;
        }
        if (!it->second) continue;
        steps[at].emplace_back(end, *it->second);
        reaches[at] = 1;
      }
    if (!reaches[0]) continue;
    for (size_t at = 0; at <= header.size(); ++at) {
      const auto here = node_of.find(header.substr(0, at));
      if (here == node_of.end() || !reaches[at]) continue;
      rules.nodes[here->second].leads |= kind;
      if (at == header.size()) rules.nodes[here->second].closes |= kind;
      if (at == header.size()) break;
      for (const auto& [end, id] : steps[at]) {
        const auto [to, added] = node_of.emplace(header.substr(0, end), uint32_t(rules.nodes.size()));
        if (added) rules.nodes.emplace_back();
        auto& next = rules.nodes[here->second].next;
        if (std::ranges::find(next, std::pair(id, to->second)) == next.end()) next.emplace_back(id, to->second);
      }
    }
  }
}

}  // namespace

const mqb::chat::Format& chat_format() {
  static const Chat chat;
  return chat;
}

}  // namespace model::muse
