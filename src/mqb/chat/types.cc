#include "mqb/chat/types.h"

#include <algorithm>
#include <set>
#include <utility>

#include "mqb/chat/json_exact.h"
#include "mqb/chat/parser.h"
#include "mqb/chat/text.h"

namespace mqb::chat {
namespace {

using json = nlohmann::json;
using ojson = nlohmann::ordered_json;   // tool-call arguments keep the model's key order

// The JSON types a parameter's schema allows, as bits; kAny where it says nothing about the type.
// A number is an integer (kInteger) or one with a fraction or an exponent (kFraction): "integer" allows the first,
// "number" both.
enum : unsigned { kString = 1, kInteger = 2, kBoolean = 4, kNull = 8, kArray = 16, kObject = 32, kFraction = 64, kAny = 127 };

// (an integer of more than 64 bits, mqb/chat/json_exact.h, is a number)
unsigned type_of_value(const auto& v) {
  if (v.is_string()) return kString;
  if (v.is_number_float()) return kFraction;
  if (v.is_number() || v.is_binary()) return kInteger;
  if (v.is_boolean()) return kBoolean;
  if (v.is_null()) return kNull;
  return v.is_array() ? kArray : kObject;
}

// "type": a name or a list of names. A name outside JSON Schema's says nothing.
unsigned named_types(const json& type) {
  const auto one = [](const json& name) -> unsigned {
    if (name == "string") return kString;
    if (name == "number") return kInteger | kFraction;
    if (name == "integer") return kInteger;
    if (name == "boolean") return kBoolean;
    if (name == "null") return kNull;
    if (name == "array") return kArray;
    if (name == "object") return kObject;
    return kAny;
  };
  if (!type.is_array()) return one(type);
  unsigned allowed = 0;
  for (const json& name : type) allowed |= one(name);
  return allowed;
}

// One reading of a parameter's schema: the tool's parameters, where a "$ref" points ("#/$defs/Name"), the references
// being followed (one that leads back to itself says nothing) and the schemas it may still visit (a schema wider
// than that says nothing past it).
struct SchemaWalk {
  explicit SchemaWalk(const json& parameters) : root(parameters) {}
  const json& root;
  std::set<std::string> refs;
  int left = 512;
  // the schema `schema`'s "$ref" names, while it is being read; null: none, or one already being followed
  const json* follow(const json& schema, std::string& path) {
    const auto ref = schema.find("$ref");
    if (ref == schema.end() || !ref->is_string()) return nullptr;
    path = ref->get<std::string>();
    if (!path.starts_with("#/") || refs.contains(path)) return nullptr;
    try {
      const json& target = root.at(json::json_pointer(path.substr(1)));
      refs.insert(path);
      return &target;
    } catch (const json::exception&) {   // it points at nothing
      return nullptr;
    }
  }
};

// The types `schema` allows: its "type", the types of its "enum" values and its "const", the union of its "anyOf" /
// "oneOf" branches, every "allOf" branch, what its "$ref" allows, and null beside them where "nullable" is true.
// Where the keywords contradict each other "type" decides (a string with an enum of numbers is a string); without
// one they say nothing.
unsigned allowed_types(const json& schema, SchemaWalk& walk) {
  if (!schema.is_object() || --walk.left < 0) return kAny;
  unsigned allowed = kAny;
  std::string path;
  if (const json* target = walk.follow(schema, path)) {
    allowed &= allowed_types(*target, walk);
    walk.refs.erase(path);
  }
  if (const auto values = schema.find("enum"); values != schema.end() && values->is_array() && !values->empty()) {
    unsigned listed = 0;
    for (const json& v : *values) listed |= type_of_value(v);
    allowed &= listed;
  }
  if (const auto value = schema.find("const"); value != schema.end()) allowed &= type_of_value(*value);
  for (const char* key : {"anyOf", "oneOf"}) {
    const auto branches = schema.find(key);
    if (branches == schema.end() || !branches->is_array() || branches->empty()) continue;
    unsigned any = 0;
    for (const json& branch : *branches) any |= allowed_types(branch, walk);
    allowed &= any;
  }
  if (const auto all = schema.find("allOf"); all != schema.end() && all->is_array())
    for (const json& branch : *all) allowed &= allowed_types(branch, walk);
  unsigned typed = kAny;
  if (const auto type = schema.find("type"); type != schema.end()) typed = named_types(*type);
  allowed = (allowed & typed) != 0 ? allowed & typed : typed;
  if (const auto nullable = schema.find("nullable"); nullable != schema.end() && *nullable == true) allowed |= kNull;
  return allowed == 0 ? kAny : allowed;
}

// The schema of `key` of `function` and the tool's parameters it sits in; null when the tools hold no such tool or
// parameter.
const json* parameter_schema(const std::string& function, const std::string& key, const json& tools, const json*& root) {
  if (!tools.is_array()) return nullptr;
  for (const json& tool : tools) {
    if (!tool.is_object()) continue;
    const json& fn = tool.contains("function") ? tool.at("function") : tool;
    if (!fn.is_object() || !fn.contains("name") || fn.at("name") != function) continue;
    if (!fn.contains("parameters") || !fn.at("parameters").is_object()) return nullptr;
    root = &fn.at("parameters");
    const auto props = root->find("properties");
    if (props == root->end() || !props->is_object() || !props->contains(key)) return nullptr;
    return &props->at(key);
  }
  return nullptr;
}

// The types the tool's schema allows for `key` of `function`; kAny when it holds no such tool or parameter.
unsigned parameter_types(const std::string& function, const std::string& key, const json& tools) {
  const json* root = nullptr;
  const json* schema = parameter_schema(function, key, tools, root);
  if (schema == nullptr) return kAny;
  SchemaWalk walk(*root);
  return allowed_types(*schema, walk);
}

bool string_only(unsigned allowed) { return allowed == kString || allowed == (kString | kNull); }

// TextForm::listed's walk: false where the schema lists no finite set of values. `null`: the schema allows null,
// so a listed null is the text `null`.
bool collect_texts(const json& schema, SchemaWalk& walk, bool null, std::vector<std::string>& out) {
  if (!schema.is_object() || --walk.left < 0) return false;
  const auto add = [&](const json& v) {
    if (v.is_string()) out.push_back(v.get<std::string>());
    else if (v.is_null() && null) out.push_back("null");
  };
  if (const auto values = schema.find("enum"); values != schema.end() && values->is_array()) {
    for (const json& v : *values) add(v);
    return true;
  }
  if (const auto value = schema.find("const"); value != schema.end()) return add(*value), true;
  for (const char* key : {"anyOf", "oneOf", "allOf"}) {
    const auto branches = schema.find(key);
    if (branches == schema.end() || !branches->is_array() || branches->empty()) continue;
    if (key == std::string("allOf") && branches->size() != 1) return false;
    for (const json& branch : *branches)
      if (!collect_texts(branch, walk, null, out)) return false;
    return true;
  }
  std::string path;
  if (const json* target = walk.follow(schema, path)) {
    const bool listed = collect_texts(*target, walk, null, out);
    walk.refs.erase(path);
    return listed;
  }
  if (const auto type = schema.find("type"); type != schema.end() && named_types(*type) == kNull) return add(nullptr), true;
  return false;
}

// Whether the schema of `key` of `function` lists `text` among its values.
bool lists_text(const std::string& text, const std::string& function, const std::string& key, const json& tools) {
  const json* root = nullptr;
  const json* schema = parameter_schema(function, key, tools, root);
  if (schema == nullptr) return false;
  SchemaWalk walk(*root);
  std::vector<std::string> texts;
  return collect_texts(*schema, walk, true, texts) && std::ranges::find(texts, text) != texts.end();
}

// TextForm's length bounds: the minLength / maxLength of the one schema that says what the string is - this one,
// or the one its "$ref", its "allOf" of one or the only string among its "anyOf" / "oneOf" branches leads to.
void string_bounds(const json& schema, SchemaWalk& walk, TextForm& form) {
  if (!schema.is_object() || --walk.left < 0) return;
  const auto bound = [&schema](const char* key, uint32_t& to) {
    const auto it = schema.find(key);
    if (it == schema.end() || !it->is_number_integer() || it->get<int64_t>() < 0) return false;
    to = static_cast<uint32_t>(std::min<int64_t>(it->get<int64_t>(), UINT32_MAX));
    return true;
  };
  const bool min = bound("minLength", form.min_chars), max = bound("maxLength", form.max_chars);
  if (min || max) return;
  for (const char* key : {"anyOf", "oneOf"}) {
    const auto branches = schema.find(key);
    if (branches == schema.end() || !branches->is_array()) continue;
    const json* string = nullptr;
    size_t strings = 0;
    for (const json& branch : *branches) {
      SchemaWalk inner(walk.root);
      if (allowed_types(branch, inner) & kString) {
        string = &branch;
        ++strings;
      }
    }
    if (strings == 1) string_bounds(*string, walk, form);
    return;
  }
  if (const auto all = schema.find("allOf"); all != schema.end() && all->is_array() && all->size() == 1)
    return string_bounds((*all)[0], walk, form);
  std::string path;
  if (const json* target = walk.follow(schema, path)) {
    string_bounds(*target, walk, form);
    walk.refs.erase(path);
  }
}

}  // namespace

// How the text a model wrote for a parameter becomes its JSON value. The formats that write a call as tagged parameters
// give every value as bare text, so "123" may be the string or the number and only the tool's schema can tell. By the
// types the schema allows, in whatever form it says so:
//   - a string only: the text as written - null, true, 123 and JSON included;
//   - a string or null: exactly `null` is null, everything else the text as written;
//   - a string beside other types, or nothing said about the type (no such tool or parameter, no keyword that types
//     it): the text's JSON value when the text is one whole value of a type the schema allows - a number, a boolean,
//     null, an array, an object, and a string in quotes without them - else the text as written. Beside "integer"
//     without "number" only an integer written as one is a number: 1.10 and 1e5 stay the text;
//   - no string: the text's JSON value when it parses, Python's True / False where a boolean is allowed and None
//     where null is, else the text as it is, for the client's own validation to name.
// Python's None, which models write for an absent Optional[...], is null wherever the schema types the parameter and
// allows null, unless it lists that very text.
// The grammar of a strict tool writes a parameter the same way (text_form: raw text for the first two, a JSON
// literal for the others). An integer keeps its digits whatever its length (mqb/chat/json_exact.h).
ojson convert_value(const std::string& value, const std::string& function, const std::string& key,
                    const json& tools) {
  const unsigned allowed = parameter_types(function, key, tools);
  if (allowed == kString) return value;
  if (value == "None" && (allowed & kNull) && allowed != kAny && !lists_text(value, function, key, tools)) return nullptr;
  if (allowed == (kString | kNull)) return value == "null" ? ojson(nullptr) : ojson(value);
  if (json_nests_past(value)) return value;   // too deep to hold as a JSON value: the text
  ojson parsed = parse_exact(value);
  if (allowed & kString) return !parsed.is_discarded() && (type_of_value(parsed) & allowed) ? parsed : ojson(value);
  if (!parsed.is_discarded()) return parsed;
  const std::string word = trim(value);
  if ((allowed & kBoolean) && (word == "True" || word == "False")) return word == "True";
  if ((allowed & kNull) && word == "None") return nullptr;
  return value;
}

std::optional<TextForm> text_form(const json& schema, const json& root) {
  SchemaWalk types(root);
  const unsigned allowed = allowed_types(schema, types);
  if (!string_only(allowed)) return std::nullopt;
  TextForm form;
  form.null = (allowed & kNull) != 0;
  SchemaWalk values(root);
  std::vector<std::string> texts;
  if (collect_texts(schema, values, form.null, texts)) form.listed = std::move(texts);
  SchemaWalk bounds(root);
  string_bounds(schema, bounds, form);
  return form;
}

void type_arguments(ojson& args, const std::string& function, const json& tools) {
  for (auto& [key, value] : args.items()) {
    const unsigned allowed = parameter_types(function, key, tools);
    if (!value.is_string() && string_only(allowed) && !(value.is_null() && (allowed & kNull))) value = dump_exact(value);
  }
}

bool names_tool(const json& tools, const std::string& name, bool whole) {
  if (!tools.is_array()) return false;
  return std::ranges::any_of(tools, [&](const json& tool) {
    if (!tool.is_object()) return false;
    const json& fn = tool.contains("function") ? tool.at("function") : tool;
    if (!fn.is_object() || !fn.contains("name") || !fn.at("name").is_string()) return false;
    const std::string known = fn.at("name").get<std::string>();
    return whole ? known == name : known.starts_with(name);
  });
}

}  // namespace mqb::chat
