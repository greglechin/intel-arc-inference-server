#include "mqb/chat/structured_output.h"

#include <algorithm>
#include <memory>

#include "mqb/chat/dialects/qwen_xml.h"
#include "mqb/chat/format.h"
#include "mqb/chat/replies.h"
#include "mqb/chat/schema_rules.h"

namespace mqb::chat {
namespace {

using json = nlohmann::json;
using ojson = nlohmann::ordered_json;
using grammar::Grammar;

// `g` laid out; a grammar nothing can follow to its end, and one that may begin in more ways than the matcher keeps, is
// the schema's fault (SchemaError naming `where`).
void finish(const std::shared_ptr<Grammar>& g, const std::string& where, size_t most = kMaxChoices) {
  try {
    g->finish();
  } catch (const grammar::GrammarError& e) {
    throw SchemaError(where + " allows no value that can be written: " + e.what() +
                      " (a schema that refers to itself needs a way out that does not)");
  }
  const grammar::Matcher m(g);
  if (m.start() == grammar::Matcher::kDead || m.stacks(m.start()) > most)
    throw SchemaError(where + " may begin in more than " + std::to_string(most) + " ways");
}

}  // namespace

void check_schema(const ojson& schema, bool strict, const std::string& where) {
  const auto g = std::make_shared<Grammar>();
  SchemaRules c(*g, schema, strict, where);
  g->set_root(c.value(schema, ""));
  finish(g, where);
}

void read_response_format(const ojson& rf, StructuredOutput& out) {
  if (rf.is_null()) return;
  if (!rf.is_object() || !rf.contains("type") || !rf.at("type").is_string())
    throw SchemaError("response_format must be an object with a type");
  const std::string type = rf.at("type").get<std::string>();
  if (type == "text") return;
  if (type == "json_object") {
    out.json = true;
    out.schema = nullptr;
    return;
  }
  if (type != "json_schema") throw SchemaError("response_format.type must be text, json_object or json_schema");
  const auto js = rf.find("json_schema");
  if (js == rf.end() || !js->is_object()) throw SchemaError("response_format.json_schema must be an object");
  out.json = true;
  out.strict = js->contains("strict") && js->at("strict").is_boolean() && js->at("strict").get<bool>();
  out.schema = js->contains("schema") ? js->at("schema") : ojson(nullptr);
  if (!out.schema.is_null()) check_schema(out.schema, out.strict, "response_format.json_schema.schema");
}

void read_output_format(const ojson& f, StructuredOutput& out) {
  if (f.is_null()) return;
  if (!f.is_object() || f.value("type", "") != "json_schema" || !f.contains("schema"))
    throw SchemaError("output_config.format must be {\"type\": \"json_schema\", \"schema\": ...}");
  out.json = true;
  out.strict = true;
  out.schema = f.at("schema");
  check_schema(out.schema, true, "output_config.format.schema");
}

void read_strict_tools(const ojson& tools, StructuredOutput& out) {
  if (!tools.is_array()) return;
  for (size_t i = 0; i < tools.size(); ++i) {
    const ojson* fn = tool_function(tools[i]);
    if (!fn || !fn->contains("strict") || !fn->at("strict").is_boolean() || !fn->at("strict").get<bool>()) continue;
    const std::string where = "tool " + fn->at("name").get<std::string>() + "'s parameters";
    const ojson& params = tool_parameters(*fn);
    // the arguments as the call syntaxes write them: a JSON object, and parameters of text between tags
    check_schema(params, true, where);
    const auto g = std::make_shared<Grammar>();
    SchemaRules c(*g, params, true, where);
    g->set_root(call_params(c, params, "", kQwenParam));
    finish(g, where);
    out.strict_tools.push_back(fn->at("name").get<std::string>());
  }
}

std::optional<uint32_t> OutputSpec::marker(const std::string& text) const {
  const auto it = markers.find(text);
  return it == markers.end() ? std::nullopt : std::optional(it->second);
}
bool OutputSpec::strict(const ojson& fn) const {
  return std::ranges::find(out.strict_tools, fn.at("name").get<std::string>()) != out.strict_tools.end();
}

std::string output_grammar_key(const OutputSpec& s) {
  ojson k = {{"json", s.out.json},
             {"schema", s.out.schema},
             {"strict", s.out.strict},
             {"strict_tools", s.out.strict_tools},
             {"format", s.format ? std::string(s.format->facts.name) : ""},
             {"calls_allowed", s.calls_allowed},
             {"call_required", s.call_required},
             {"starts_thinking", s.starts_thinking},
             {"in_answer", s.in_answer},
             {"eos", s.eos},
             {"markers", s.markers}};
  // the strict tools' names and schemas (the rest of the tools only by name)
  ojson tools = ojson::array();
  if (s.tools.is_array())
    for (const ojson& t : s.tools)
      if (const ojson* fn = tool_function(t)) {
        const std::string name = fn->at("name").get<std::string>();
        const bool strict = std::ranges::find(s.out.strict_tools, name) != s.out.strict_tools.end();
        tools.push_back({name, strict ? tool_parameters(*fn) : ojson(nullptr)});
      }
  k["tools"] = tools;
  return k.dump();
}

std::shared_ptr<const Grammar> output_grammar(const OutputSpec& spec) {
  auto g = std::make_shared<Grammar>();
  const ojson kNull;
  const ojson& root_schema = spec.out.json && !spec.out.schema.is_null() ? spec.out.schema : kNull;
  SchemaRules rules(*g, root_schema, spec.out.strict, "response_format.json_schema.schema");
  const uint32_t root = spec.format ? spec.format->reply(rules, spec) : marked_reply(rules, spec, {});
  if (root == Grammar::kNoRule) return nullptr;
  g->set_root(root);
  finish(g, "the request's schemas", grammar::Matcher::kMaxStacks);
  return g;
}

}  // namespace mqb::chat
