#pragma once
// What a tool's schema says of a call's arguments: the types a value written as text may have, the texts a string may
// be, and the tools' names. Pure host code.
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace mqb::chat {

// The text a model wrote for parameter `key` of `function` as its JSON value, typed by what the tool's schema allows
// there - its "type" (a name or a list), "enum", "const", "anyOf" / "oneOf" / "allOf", a "$ref" into the tool's
// parameters, "nullable" (a JSON value keeps its key order, an integer its digits). A string only: the text as
// written. A string or null: `null` is null, anything else the text. A string beside other types: a whole JSON value
// of an allowed type, else the text. The rule is written out at the definition. A parameter a call writes twice holds
// its last value, at its first place. Exposed for tests.
nlohmann::ordered_json convert_value(const std::string& value, const std::string& function,
                             const std::string& key, const nlohmann::json& tools);

// The same reading for a strict tool's grammar (mqb/chat/schema_rules.h), so that it writes what convert_value
// reads. A parameter whose schema (`root`: the tool's parameters its "$ref" points into) allows a string and at most
// null beside it is raw text, and this is what the text may be; nullopt: any other parameter, a JSON literal.
struct TextForm {
  bool null = false;   // the schema allows null: the text `null` is read as null
  // the string's minLength and maxLength, in characters, from the schema that says what the string is (through
  // "$ref", an "allOf" of one, the one string among "anyOf" / "oneOf" branches)
  uint32_t min_chars = 0, max_chars = UINT32_MAX;
  // the texts it may hold where the schema lists them - "enum" and "const" values, through "$ref", "anyOf" /
  // "oneOf" and an "allOf" of one, a null as `null` where null is allowed
  std::optional<std::vector<std::string>> listed;
};
std::optional<TextForm> text_form(const nlohmann::json& schema, const nlohmann::json& root);

// The arguments of a call written as JSON, `args` an object: a value that is no string where the schema allows a string
// only becomes its JSON text; a null stays null wherever the schema allows null.
void type_arguments(nlohmann::ordered_json& args, const std::string& function, const nlohmann::json& tools);
// `name` is one of the tools' names, or (`whole` false) the start of one.
bool names_tool(const nlohmann::json& tools, const std::string& name, bool whole = true);
}  // namespace mqb::chat
