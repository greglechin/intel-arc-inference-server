#pragma once
// JSON Schema as the rules of a grammar (mqb/chat/grammar.h): the JSON values, and a call's parameters written as text
// between tags. What the keywords do is at mqb/chat/structured_output.h.
#include <cstdint>
#include <map>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "mqb/chat/grammar.h"
#include "mqb/chat/structured_output.h"

namespace mqb::chat {

inline constexpr uint32_t kInf = UINT32_MAX;
// The longest bounded repetition built out (minLength, maxItems, ...): a larger bound in a strict schema is refused, in
// one that is not strict it is read as no bound.
inline constexpr uint32_t kMaxBound = 10000;
// The values, branches or members a schema may let the answer choose from at one place: each is an open stack of the
// matcher, which keeps no state of more than kMaxStacks (the room left is for what may stand beside the value).
inline constexpr size_t kMaxChoices = grammar::Matcher::kMaxStacks - 1024;

// The JSON pieces and the schema compiler over one grammar.
class SchemaRules {
 public:
  SchemaRules(grammar::Grammar& g, const nlohmann::ordered_json& root, bool strict, std::string where)
      : g_(g), root_(root), strict_(strict), where_(std::move(where)) {}

  grammar::Grammar& grammar() { return g_; }

  uint32_t value(const nlohmann::ordered_json& s, const std::string& at);
  uint32_t any_value();
  uint32_t any_object();
  // `item` min..max times (max kInf: no bound), each after the first preceded by `sep`
  uint32_t repeat(const std::vector<grammar::Elem>& item, uint32_t min, uint32_t max, const std::vector<grammar::Elem>& sep);
  uint32_t ws();
  uint32_t ws_bounded(uint32_t n);   // [ \t\n\r]{0,n}
  uint32_t literal_alts(const std::vector<std::string>& texts);
  // Bytes up to and including `stop` (which they never hold before it).
  uint32_t until(const std::string& stop);
  // The same, the text before `stop` being `min`..`max` characters (max kInf: no upper bound); kNoRule where that would
  // take the grammar past kRawRules.
  uint32_t until_bounded(const std::string& stop, uint32_t min, uint32_t max);
  [[noreturn]] void refuse(const std::string& at, const std::string& what) const {
    throw SchemaError(where_ + (at.empty() ? "" : at) + ": " + what);
  }
  bool strict() const { return strict_; }
  // A strict schema's keyword the grammar does not enforce: refused; read past otherwise.
  void unsupported(const std::string& at, const std::string& keyword) const {
    if (strict_)
      refuse(at, "\"" + keyword + "\" is not enforced by structured output (a strict schema may use type, properties, "
                 "required, additionalProperties, items, prefixItems, minItems, maxItems, minLength, maxLength, enum, "
                 "const, anyOf, $ref and $defs)");
  }
  // minLength / minItems (`upper` false, default 0) and maxLength / maxItems (`upper`, default no bound)
  uint32_t bound(const nlohmann::ordered_json& s, const char* key, bool upper, const std::string& at) const {
    const auto it = s.find(key);
    if (it == s.end()) return upper ? kInf : 0;
    if (!it->is_number_integer() || it->get<int64_t>() < 0) refuse(at, std::string("\"") + key + "\" must be a non-negative integer");
    const int64_t v = it->get<int64_t>();
    if (v > kMaxBound) {
      if (strict_) refuse(at, std::string("\"") + key + "\" above " + std::to_string(kMaxBound) + " is not enforced");
      return upper ? kInf : kMaxBound;
    }
    return static_cast<uint32_t>(v);
  }

 private:
  uint32_t build(const nlohmann::ordered_json& s, const std::string& at);   // value() inside its limits
  void choices(size_t n, const std::string& at, const char* what) const {
    if (n > kMaxChoices)
      refuse(at, std::string("\"") + what + "\" holds more than " + std::to_string(kMaxChoices) + " entries");
  }
  uint32_t string_rule(uint32_t min, uint32_t max);
  uint32_t chr();
  uint32_t number();
  uint32_t integer();
  uint32_t object(const nlohmann::ordered_json& s, const std::string& at);
  uint32_t array(const nlohmann::ordered_json& s, const std::string& at);
  uint32_t typed(const std::string& type, const nlohmann::ordered_json& s, const std::string& at);
  uint32_t ref(const std::string& ref, const std::string& at);
  uint32_t opt_chain(const std::vector<grammar::Elem>& later, uint32_t count);

  grammar::Grammar& g_;
  const nlohmann::ordered_json& root_;
  bool strict_;
  std::string where_;
  uint32_t depth_ = 0;   // the schemas value() is inside of
  uint32_t ws_ = grammar::Grammar::kNoRule, chr_ = grammar::Grammar::kNoRule, number_ = grammar::Grammar::kNoRule,
           integer_ = grammar::Grammar::kNoRule, any_ = grammar::Grammar::kNoRule, any_object_ = grammar::Grammar::kNoRule;
  std::map<std::string, uint32_t> refs_;
  std::map<std::pair<uint32_t, uint32_t>, uint32_t> strings_;   // by (minLength, maxLength)
  std::map<std::tuple<std::string, uint32_t, uint32_t>, uint32_t> raw_;   // until_bounded's, by its arguments
  std::map<uint32_t, uint32_t> ws_n_;
};

// A tool of the request's list: its function's object, null where it has no name; and that function's parameter schema.
const nlohmann::ordered_json* tool_function(const nlohmann::ordered_json& tool);
const nlohmann::ordered_json& tool_parameters(const nlohmann::ordered_json& fn);

// How a call writes a parameter: the texts around its name, and the one that closes its value.
struct ParamSyntax {
  std::string open, named, close;
  bool escaped = false;   // the name's & < > " ' as entities
};
// A name as an attribute's text: & < > " ' as entities.
std::string attribute(const std::string& name);
// One strict tool's parameters, each written as `syntax` has it and a newline, in the schema's order. With `tool` (its
// name) the log names each parameter with a length limit that is not enforced.
uint32_t call_params(SchemaRules& c, const nlohmann::ordered_json& params, const std::string& at,
                     const ParamSyntax& syntax, const std::string& tool = "");

}  // namespace mqb::chat
