#include "mqb/chat/schema_rules.h"

#include <algorithm>
#include <cstdio>
#include <print>
#include <set>

#include "mqb/chat/types.h"

namespace mqb::chat {

using json = nlohmann::json;
using ojson = nlohmann::ordered_json;
using grammar::ByteSet;
using grammar::Elem;
using grammar::Grammar;

namespace {

// A strict tool's raw text parameter (Qwen XML) with a length limit takes a rule for every character and every byte
// of the text that closes it, shared by a tool's parameters of the same limits: limits up to this many characters are
// enforced, while the grammar is below kRawRules.
constexpr uint32_t kRawBound = 1024;
constexpr size_t kRawRules = 100000;
// A schema from a client is bounded, strict or not. Schemas inside schemas, a "$ref"'s target inside the schema that
// names it, are read this deep on the call stack.
constexpr uint32_t kMaxDepth = 512;
// The size of the grammar: its rules (a string or array with an upper bound costs one a character or item, strings of
// the same bounds share theirs) and the elements of their alternatives (a string's lower bound costs one a character).
constexpr size_t kMaxRules = 250000;
constexpr size_t kMaxElements = 2000000;

// Keywords that constrain a value which the grammar does not enforce.
const std::set<std::string> kUnsupported = {
    "pattern", "format", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
    "patternProperties", "propertyNames", "minProperties", "maxProperties", "uniqueItems", "contains", "minContains",
    "maxContains", "not", "if", "then", "else", "dependentRequired", "dependentSchemas", "dependencies",
    "unevaluatedProperties", "unevaluatedItems", "contentEncoding", "contentMediaType", "contentSchema", "oneOf",
    "$dynamicRef", "$recursiveRef"};

ByteSet range(unsigned lo, unsigned hi) {
  ByteSet s;
  for (unsigned b = lo; b <= hi; ++b) s.set(b);
  return s;
}

}  // namespace

uint32_t SchemaRules::ws() {
  if (ws_ != Grammar::kNoRule) return ws_;
  // "", a space, or a newline and up to 40 spaces or tabs of indent (llama.cpp's bounded space rule)
  const uint32_t indent = repeat({g_.bytes(ByteSet().set(' ').set('\t'))}, 0, 40, {});
  ws_ = g_.add_rule();
  g_.alt(ws_, {});
  g_.alt(ws_, {g_.byte(' ')});
  g_.alt(ws_, {g_.byte('\n'), Grammar::ref(indent)});
  return ws_;
}

uint32_t SchemaRules::ws_bounded(uint32_t n) {
  if (const auto it = ws_n_.find(n); it != ws_n_.end()) return it->second;
  ByteSet s;
  s.set(' ').set('\t').set('\n').set('\r');
  const uint32_t r = repeat({g_.bytes(s)}, 0, n, {});
  ws_n_[n] = r;
  return r;
}

uint32_t SchemaRules::opt_chain(const std::vector<Elem>& later, uint32_t count) {
  if (count == kInf) {   // later*
    const uint32_t star = g_.add_rule();
    std::vector<Elem> loop = later;
    loop.push_back(Grammar::ref(star));
    g_.alt(star, loop);
    g_.alt(star, {});
    return star;
  }
  uint32_t prev = g_.seq({});   // nothing more
  for (uint32_t i = 0; i < count; ++i) {
    const uint32_t r = g_.add_rule();
    std::vector<Elem> one = later;
    one.push_back(Grammar::ref(prev));
    g_.alt(r, one);
    g_.alt(r, {});
    prev = r;
  }
  return prev;
}

uint32_t SchemaRules::repeat(const std::vector<Elem>& item, uint32_t min, uint32_t max, const std::vector<Elem>& sep) {
  if (max == 0) return g_.seq({});
  std::vector<Elem> later = sep;
  later.insert(later.end(), item.begin(), item.end());
  const uint32_t rest = opt_chain(later, max == kInf ? kInf : max - std::max<uint32_t>(min, 1));
  std::vector<Elem> first = item;
  for (uint32_t i = 1; i < min; ++i) first.insert(first.end(), later.begin(), later.end());
  first.push_back(Grammar::ref(rest));
  const uint32_t r = g_.add_rule();
  g_.alt(r, first);
  if (min == 0) g_.alt(r, {});
  return r;
}

uint32_t SchemaRules::chr() {
  if (chr_ != Grammar::kNoRule) return chr_;
  ByteSet plain = range(0x20, 0x7F);
  plain.reset('"').reset('\\');
  const Elem hex = g_.bytes(range('0', '9') | range('a', 'f') | range('A', 'F'));
  const Elem cont = g_.bytes(range(0x80, 0xBF));
  ByteSet esc;
  for (const char c : std::string("\"\\/bfnrt")) esc.set(static_cast<unsigned char>(c));
  chr_ = g_.add_rule();
  g_.alt(chr_, {g_.bytes(plain)});
  g_.alt(chr_, {g_.byte('\\'), g_.bytes(esc)});
  g_.alt(chr_, {g_.byte('\\'), g_.byte('u'), hex, hex, hex, hex});
  // one UTF-8 character of 2, 3 or 4 bytes (a character counts once for minLength / maxLength)
  g_.alt(chr_, {g_.bytes(range(0xC2, 0xDF)), cont});
  g_.alt(chr_, {g_.bytes(range(0xE0, 0xEF)), cont, cont});
  g_.alt(chr_, {g_.bytes(range(0xF0, 0xF4)), cont, cont, cont});
  return chr_;
}

uint32_t SchemaRules::string_rule(uint32_t min, uint32_t max) {
  if (const auto it = strings_.find({min, max}); it != strings_.end()) return it->second;
  const uint32_t chars = repeat({Grammar::ref(chr())}, min, max, {});
  const uint32_t r = g_.seq({g_.byte('"'), Grammar::ref(chars), g_.byte('"')});
  strings_[{min, max}] = r;
  return r;
}

uint32_t SchemaRules::integer() {
  if (integer_ != Grammar::kNoRule) return integer_;
  const uint32_t digits = repeat({g_.bytes(range('0', '9'))}, 0, 19, {});
  const uint32_t body = g_.add_rule();
  g_.alt(body, {g_.byte('0')});
  g_.alt(body, {g_.bytes(range('1', '9')), Grammar::ref(digits)});
  integer_ = g_.add_rule();
  g_.alt(integer_, {Grammar::ref(body)});
  g_.alt(integer_, {g_.byte('-'), Grammar::ref(body)});
  return integer_;
}

uint32_t SchemaRules::number() {
  if (number_ != Grammar::kNoRule) return number_;
  const uint32_t frac_digits = repeat({g_.bytes(range('0', '9'))}, 1, 20, {});
  const uint32_t frac = g_.add_rule();
  g_.alt(frac, {});
  g_.alt(frac, {g_.byte('.'), Grammar::ref(frac_digits)});
  const uint32_t exp_digits = repeat({g_.bytes(range('0', '9'))}, 1, 3, {});
  const uint32_t sign = g_.add_rule();
  g_.alt(sign, {});
  g_.alt(sign, {g_.bytes(ByteSet().set('+').set('-'))});
  const uint32_t exp = g_.add_rule();
  g_.alt(exp, {});
  g_.alt(exp, {g_.bytes(ByteSet().set('e').set('E')), Grammar::ref(sign), Grammar::ref(exp_digits)});
  number_ = g_.seq({Grammar::ref(integer()), Grammar::ref(frac), Grammar::ref(exp)});
  return number_;
}

uint32_t SchemaRules::literal_alts(const std::vector<std::string>& texts) {
  const uint32_t r = g_.add_rule();
  for (const std::string& t : texts) g_.alt(r, g_.lit(t));
  return r;
}

uint32_t SchemaRules::until(const std::string& stop) {
  // KMP over `stop`: rule k = `k` of its bytes matched; the stop's distinct bytes step on, any other byte back to 0
  const size_t m = stop.size();
  std::vector<size_t> fail(m + 1, 0);
  for (size_t i = 1, k = 0; i < m; ++i) {
    while (k > 0 && stop[i] != stop[k]) k = fail[k];
    if (stop[i] == stop[k]) ++k;
    fail[i + 1] = k;
  }
  const auto delta = [&](size_t k, char c) {
    while (k > 0 && (k == m || stop[k] != c)) k = fail[k];
    return stop[k] == c ? k + 1 : 0;
  };
  ByteSet in_stop;
  for (const char c : stop) in_stop.set(static_cast<unsigned char>(c));
  std::vector<uint32_t> rules(m);
  for (size_t k = 0; k < m; ++k) rules[k] = g_.add_rule();
  for (size_t k = 0; k < m; ++k) {
    g_.alt(rules[k], {g_.bytes(~in_stop), Grammar::ref(rules[0])});
    for (size_t b = 0; b < 256; ++b) {
      if (!in_stop.test(b)) continue;
      const size_t next = delta(k, static_cast<char>(b));
      if (next == m) g_.alt(rules[k], {g_.byte(static_cast<unsigned char>(b))});
      else g_.alt(rules[k], {g_.byte(static_cast<unsigned char>(b)), Grammar::ref(rules[next])});
    }
  }
  return rules[0];
}

uint32_t SchemaRules::until_bounded(const std::string& stop, uint32_t min, uint32_t max) {
  if (const auto it = raw_.find({stop, min, max}); it != raw_.end()) return it->second;
  // until()'s KMP over `stop`, with the characters counted: rule (i, k) is `i` characters read (past `top` they are
  // no longer counted), the last `k` of them the stop's first k bytes - text only if the stop does not follow, so the
  // text so far is i - k characters and, once the stop is whole, i - m. A character is one UTF-8 character.
  const size_t m = stop.size();
  std::vector<size_t> fail(m + 1, 0);
  for (size_t i = 1, k = 0; i < m; ++i) {
    while (k > 0 && stop[i] != stop[k]) k = fail[k];
    if (stop[i] == stop[k]) ++k;
    fail[i + 1] = k;
  }
  const auto delta = [&](size_t k, char c) {
    while (k > 0 && (k == m || stop[k] != c)) k = fail[k];
    return stop[k] == c ? k + 1 : 0;
  };
  const uint32_t top = (max == kInf ? min : max) + static_cast<uint32_t>(m);
  if (g_.rules() + (m + 1) * (size_t(top) + 1) > kRawRules) return Grammar::kNoRule;
  std::map<std::pair<uint32_t, size_t>, uint32_t> rules;
  std::vector<std::pair<uint32_t, size_t>> todo;
  const auto rule = [&](uint32_t i, size_t k) {
    const auto [it, fresh] = rules.try_emplace({i, k}, 0);
    if (fresh) {
      it->second = g_.add_rule();
      todo.emplace_back(i, k);
    }
    return it->second;
  };
  const uint32_t first = rule(0, 0);
  const Elem cont = g_.bytes(range(0x80, 0xBF));
  while (!todo.empty()) {
    const auto [i, k] = todo.back();
    todo.pop_back();
    const uint32_t r = rules.at({i, k});
    const uint32_t read = std::min(i + 1, top);
    const auto fits = [&](size_t pending) { return max == kInf || read - pending <= max; };   // the text so far
    // (a state that can neither end - its text is short of `min` - nor take its pending bytes as text - they would
    // pass `max` - is not opened)
    const auto open = [&](size_t pending) {
      return fits(pending) && (read - pending >= min || max == kInf || read <= max);
    };
    // the ASCII bytes by the stop's state each leads to
    std::map<size_t, ByteSet> by_next;
    for (int b = 0; b < 0x80; ++b) by_next[delta(k, static_cast<char>(b))].set(static_cast<size_t>(b));
    for (const auto& [next, set] : by_next) {
      if (next == m) {
        if (read >= m + min && fits(m)) g_.alt(r, {g_.bytes(set)});
      } else if (open(next)) {
        g_.alt(r, {g_.bytes(set), Grammar::ref(rule(read, next))});
      }
    }
    if (!open(0)) continue;
    const Elem on = Grammar::ref(rule(read, 0));
    g_.alt(r, {g_.bytes(range(0xC2, 0xDF)), cont, on});
    g_.alt(r, {g_.bytes(range(0xE0, 0xEF)), cont, cont, on});
    g_.alt(r, {g_.bytes(range(0xF0, 0xF4)), cont, cont, cont, on});
  }
  raw_[{stop, min, max}] = first;
  return first;
}

uint32_t SchemaRules::any_value() {
  if (any_ != Grammar::kNoRule) return any_;
  any_ = g_.add_rule();
  const uint32_t arr = g_.add_rule();
  const uint32_t items = repeat({Grammar::ref(any_)}, 0, kInf, {Grammar::ref(ws()), g_.byte(','), Grammar::ref(ws())});
  g_.alt(arr, {g_.byte('['), Grammar::ref(ws()), Grammar::ref(items), Grammar::ref(ws()), g_.byte(']')});
  g_.alt(any_, {Grammar::ref(any_object())});
  g_.alt(any_, {Grammar::ref(arr)});
  g_.alt(any_, {Grammar::ref(string_rule(0, kInf))});
  g_.alt(any_, {Grammar::ref(number())});
  g_.alt(any_, g_.lit("true"));
  g_.alt(any_, g_.lit("false"));
  g_.alt(any_, g_.lit("null"));
  return any_;
}

uint32_t SchemaRules::any_object() {
  if (any_object_ != Grammar::kNoRule) return any_object_;
  any_object_ = g_.add_rule();
  const uint32_t member = g_.seq({Grammar::ref(string_rule(0, kInf)), Grammar::ref(ws()), g_.byte(':'),
                                  Grammar::ref(ws()), Grammar::ref(any_value())});
  const uint32_t members =
      repeat({Grammar::ref(member)}, 0, kInf, {Grammar::ref(ws()), g_.byte(','), Grammar::ref(ws())});
  g_.alt(any_object_, {g_.byte('{'), Grammar::ref(ws()), Grammar::ref(members), Grammar::ref(ws()), g_.byte('}')});
  return any_object_;
}

uint32_t SchemaRules::ref(const std::string& r, const std::string& at) {
  if (const auto it = refs_.find(r); it != refs_.end()) return it->second;
  if (r.empty() || r[0] != '#') refuse(at, "\"$ref\" " + r + " is not a pointer into the schema");
  const ojson* target = nullptr;
  try {
    target = &root_.at(nlohmann::ordered_json::json_pointer(r.substr(1)));
  } catch (const std::exception&) {
    refuse(at, "\"$ref\" " + r + " points at nothing in the schema");
  }
  // the rule is named before it is built: a schema that refers to itself refers to this rule
  const uint32_t rule = g_.add_rule();
  refs_[r] = rule;
  g_.alt(rule, {Grammar::ref(value(*target, r.substr(1)))});
  return rule;
}

uint32_t SchemaRules::value(const ojson& s, const std::string& at) {
  struct Inside {
    explicit Inside(uint32_t& d) : depth(d) { ++depth; }
    ~Inside() { --depth; }
    uint32_t& depth;
  } inside(depth_);
  if (depth_ > kMaxDepth) refuse(at, "the schema nests more than " + std::to_string(kMaxDepth) + " schemas deep");
  const uint32_t rule = build(s, at);
  if (g_.rules() > kMaxRules || g_.elements() > kMaxElements)
    refuse(at, "the schema is too large: its grammar has more than " + std::to_string(kMaxRules) + " rules or " +
               std::to_string(kMaxElements) + " elements (a bounded string or array takes one for each character or "
               "item of its bounds)");
  return rule;
}

uint32_t SchemaRules::build(const ojson& s, const std::string& at) {
  if (s.is_boolean()) {
    if (!s.get<bool>()) {
      if (strict_) refuse(at, "the schema false allows no value");
    }
    return any_value();
  }
  if (!s.is_object()) refuse(at, "a schema must be an object or a boolean");
  for (const auto& [key, v] : s.items())
    if (kUnsupported.contains(key)) {
      unsupported(at, key);
      if (key == "oneOf" && v.is_array()) {   // not strict: read as anyOf
        choices(v.size(), at, "oneOf");
        const uint32_t r = g_.add_rule();
        for (size_t i = 0; i < v.size(); ++i) g_.alt(r, {Grammar::ref(value(v[i], at + "/oneOf/" + std::to_string(i)))});
        return r;
      }
    }
  if (const auto it = s.find("$ref"); it != s.end()) {
    if (!it->is_string()) refuse(at, "\"$ref\" must be a string");
    return ref(it->get<std::string>(), at);
  }
  if (const auto it = s.find("const"); it != s.end()) return literal_alts({it->dump()});
  if (const auto it = s.find("enum"); it != s.end()) {
    if (!it->is_array() || it->empty()) refuse(at, "\"enum\" must be a non-empty array");
    choices(it->size(), at, "enum");
    std::vector<std::string> texts;
    for (const ojson& v : *it) texts.push_back(v.dump());
    return literal_alts(texts);
  }
  if (const auto it = s.find("anyOf"); it != s.end()) {
    if (!it->is_array() || it->empty()) refuse(at, "\"anyOf\" must be a non-empty array");
    choices(it->size(), at, "anyOf");
    const uint32_t r = g_.add_rule();
    for (size_t i = 0; i < it->size(); ++i)
      g_.alt(r, {Grammar::ref(value((*it)[i], at + "/anyOf/" + std::to_string(i)))});
    return r;
  }
  if (const auto it = s.find("allOf"); it != s.end()) {
    if (!it->is_array() || it->empty()) refuse(at, "\"allOf\" must be a non-empty array");
    if (it->size() == 1) return value((*it)[0], at + "/allOf/0");
    unsupported(at, "allOf");   // of more than one schema
    return any_value();
  }
  std::vector<std::string> types;
  if (const auto it = s.find("type"); it != s.end()) {
    if (it->is_string()) types.push_back(it->get<std::string>());
    else if (it->is_array())
      for (const ojson& t : *it) {
        if (!t.is_string()) refuse(at, "\"type\" must be a string or a list of strings");
        types.push_back(t.get<std::string>());
      }
    else refuse(at, "\"type\" must be a string or a list of strings");
  } else if (s.contains("properties") || s.contains("additionalProperties") || s.contains("required")) {
    types.push_back("object");
  } else if (s.contains("items") || s.contains("prefixItems") || s.contains("minItems") || s.contains("maxItems")) {
    types.push_back("array");
  } else if (s.contains("minLength") || s.contains("maxLength")) {
    types.push_back("string");
  }
  if (s.value("nullable", false) && std::ranges::find(types, std::string("null")) == types.end() && !types.empty())
    types.push_back("null");
  if (types.empty()) return any_value();
  if (types.size() == 1) return typed(types[0], s, at);
  const uint32_t r = g_.add_rule();
  for (const std::string& t : types) g_.alt(r, {Grammar::ref(typed(t, s, at))});
  return r;
}

uint32_t SchemaRules::typed(const std::string& type, const ojson& s, const std::string& at) {
  if (type == "string") return string_rule(bound(s, "minLength", false, at), bound(s, "maxLength", true, at));
  if (type == "number") return number();
  if (type == "integer") return integer();
  if (type == "boolean") return literal_alts({"true", "false"});
  if (type == "null") return literal_alts({"null"});
  if (type == "object") return object(s, at);
  if (type == "array") return array(s, at);
  refuse(at, "unknown type \"" + type + "\"");
}

uint32_t SchemaRules::object(const ojson& s, const std::string& at) {
  struct Member {
    std::string key;
    uint32_t value;
    bool required;
  };
  std::set<std::string> required;
  if (const auto it = s.find("required"); it != s.end()) {
    if (!it->is_array()) refuse(at, "\"required\" must be an array of strings");
    for (const ojson& k : *it) {
      if (!k.is_string()) refuse(at, "\"required\" must be an array of strings");
      required.insert(k.get<std::string>());
    }
  }
  std::vector<Member> members;
  if (const auto it = s.find("properties"); it != s.end()) {
    if (!it->is_object()) refuse(at, "\"properties\" must be an object");
    choices(it->size(), at, "properties");
    for (const auto& [key, sub] : it->items())
      members.push_back({key, value(sub, at + "/properties/" + key), required.contains(key)});
  }
  for (const std::string& k : required)   // named as required but given no schema: any value
    if (std::ranges::none_of(members, [&](const Member& m) { return m.key == k; }))
      members.push_back({k, any_value(), true});
  // the members beside the properties: none, any, or values of a schema
  uint32_t extra = Grammar::kNoRule;
  if (const auto it = s.find("additionalProperties"); it != s.end()) {
    if (it->is_boolean()) {
      if (it->get<bool>()) extra = any_value();
    } else {
      extra = value(*it, at + "/additionalProperties");
    }
  } else if (members.empty()) {
    extra = any_value();
  }
  const std::vector<Elem> sep = {Grammar::ref(ws()), g_.byte(','), Grammar::ref(ws())};
  // rest[i][c]: members i.. with a separator before the first written when c (one has been written)
  std::vector<std::array<uint32_t, 2>> rest(members.size() + 1);
  for (int c = 0; c < 2; ++c) {
    const uint32_t r = g_.add_rule();
    g_.alt(r, {});
    if (extra != Grammar::kNoRule) {
      const uint32_t kv = g_.seq({Grammar::ref(string_rule(0, kInf)), Grammar::ref(ws()), g_.byte(':'),
                                  Grammar::ref(ws()), Grammar::ref(extra)});
      std::vector<Elem> one;
      if (c) one = sep;
      one.push_back(Grammar::ref(kv));
      // after the first extra member, the others each after a separator
      const uint32_t tail = opt_chain({sep[0], sep[1], sep[2], Grammar::ref(kv)}, kInf);
      one.push_back(Grammar::ref(tail));
      g_.alt(r, one);
    }
    rest[members.size()][c] = r;
  }
  for (size_t i = members.size(); i-- > 0;) {
    const Member& m = members[i];
    std::string key = ojson(m.key).dump();
    const uint32_t kv = g_.seq([&] {
      std::vector<Elem> e = g_.lit(key);
      e.push_back(Grammar::ref(ws()));
      e.push_back(g_.byte(':'));
      e.push_back(Grammar::ref(ws()));
      e.push_back(Grammar::ref(m.value));
      return e;
    }());
    for (int c = 0; c < 2; ++c) {
      const uint32_t r = g_.add_rule();
      std::vector<Elem> with;
      if (c) with = sep;
      with.push_back(Grammar::ref(kv));
      with.push_back(Grammar::ref(rest[i + 1][1]));
      g_.alt(r, with);
      if (!m.required) g_.alt(r, {Grammar::ref(rest[i + 1][c])});
      rest[i][c] = r;
    }
  }
  return g_.seq({g_.byte('{'), Grammar::ref(ws()), Grammar::ref(rest[0][0]), Grammar::ref(ws()), g_.byte('}')});
}

uint32_t SchemaRules::array(const ojson& s, const std::string& at) {
  std::vector<uint32_t> prefix;
  if (const auto it = s.find("prefixItems"); it != s.end()) {
    if (!it->is_array()) refuse(at, "\"prefixItems\" must be an array");
    for (size_t i = 0; i < it->size(); ++i) prefix.push_back(value((*it)[i], at + "/prefixItems/" + std::to_string(i)));
  }
  uint32_t min = bound(s, "minItems", false, at), max = bound(s, "maxItems", true, at);
  uint32_t item = Grammar::kNoRule;
  if (const auto it = s.find("items"); it != s.end()) {
    if (it->is_boolean() && !it->get<bool>()) max = std::min<uint32_t>(max, static_cast<uint32_t>(prefix.size()));
    else item = value(*it, at + "/items");
  } else {
    item = any_value();
  }
  if (item == Grammar::kNoRule && min > prefix.size()) refuse(at, "\"minItems\" is more than the items allowed");
  const std::vector<Elem> sep = {Grammar::ref(ws()), g_.byte(','), Grammar::ref(ws())};
  // body: elements j.. (1-based), element j after a separator when j > 1, built from the last one back
  const uint32_t p = static_cast<uint32_t>(prefix.size());
  const uint32_t last = item == Grammar::kNoRule ? std::min(max, p) : max == kInf ? std::max({p, min, 1u}) : max;
  // past the last: nothing, or without an upper bound (sep item)*
  uint32_t body = item != Grammar::kNoRule && max == kInf
                      ? opt_chain({sep[0], sep[1], sep[2], Grammar::ref(item)}, kInf)
                      : g_.seq({});
  for (uint32_t j = last; j > 0; --j) {
    std::vector<Elem> e;
    if (j > 1) e = sep;
    e.push_back(Grammar::ref(j <= p ? prefix[j - 1] : item));
    e.push_back(Grammar::ref(body));
    body = g_.add_rule();
    g_.alt(body, e);
    if (j > min) g_.alt(body, {});
  }
  return g_.seq({g_.byte('['), Grammar::ref(ws()), Grammar::ref(body), Grammar::ref(ws()), g_.byte(']')});
}

const ojson* tool_function(const ojson& tool) {
  if (!tool.is_object()) return nullptr;
  const ojson& fn = tool.contains("function") ? tool.at("function") : tool;
  if (!fn.is_object() || !fn.contains("name") || !fn.at("name").is_string()) return nullptr;
  return &fn;
}

const ojson& tool_parameters(const ojson& fn) {
  static const ojson kEmpty = ojson::object();
  return fn.contains("parameters") ? fn.at("parameters") : kEmpty;
}

std::string attribute(const std::string& name) {
  std::string out;
  for (const char ch : name) {
    switch (ch) {
      case '&': out += "&amp;"; break;
      case '<': out += "&lt;"; break;
      case '>': out += "&gt;"; break;
      case '"': out += "&quot;"; break;
      case '\'': out += "&#39;"; break;
      default: out += ch;
    }
  }
  return out;
}

uint32_t call_params(SchemaRules& c, const ojson& params, const std::string& at, const ParamSyntax& syntax,
                     const std::string& tool) {
  Grammar& g = c.grammar();
  if (!params.is_object()) c.refuse(at, "a tool's parameters must be an object schema");
  std::set<std::string> required;
  if (const auto it = params.find("required"); it != params.end() && it->is_array())
    for (const ojson& k : *it)
      if (k.is_string()) required.insert(k.get<std::string>());
  std::vector<Elem> seq;
  const json root = params;   // where a parameter's "$ref" points
  if (const auto it = params.find("properties"); it != params.end() && it->is_object()) {
    for (const auto& [key, sub] : it->items()) {
      const std::string where = at + "/properties/" + key;
      std::vector<Elem> p = g.lit(syntax.open + (syntax.escaped ? attribute(key) : key) + syntax.named);
      // A parameter the call parser reads as text (convert_value: its schema allows a string and at most
      // null, by "type", "enum", "const", "anyOf", "$ref" ...) is written as raw text; any other as a JSON literal,
      // which the parser reads as JSON.
      if (const auto form = text_form(json(sub), root)) {
        // raw text up to the close: the values the schema lists as their raw texts (a null as `null`), else any text
        // of the string's minLength to maxLength characters, or `null` where the schema allows null
        const std::string& stop = syntax.close;
        std::vector<std::string> raw;
        if (form->listed)
          for (const std::string& text : *form->listed) raw.push_back(text + stop);
        for (const auto& [k, v] : sub.items())
          if (kUnsupported.contains(k)) c.unsupported(where, k);
        uint32_t text;
        if (!raw.empty()) {
          text = c.literal_alts(raw);
        } else {
          // A limit of more than kRawBound characters, and one the grammar has no room left for, is not enforced.
          uint32_t min = form->min_chars > kRawBound ? 0 : form->min_chars;
          const uint32_t max = form->max_chars > kRawBound ? kInf : form->max_chars;
          if (min > max) c.refuse(where, "\"minLength\" is more than \"maxLength\"");
          const bool limited = min != 0 || max != kInf;
          text = limited ? c.until_bounded(stop, min, max) : Grammar::kNoRule;
          if (!tool.empty() && (min != form->min_chars || max != form->max_chars || (limited && text == Grammar::kNoRule)))
            std::print(stderr, "structured output: a length limit of tool {}'s parameter {} is not enforced (limits of up "
                               "to {} characters are, while the request's grammar is below {} rules)\n",
                       tool, key, kRawBound, kRawRules);
          if (text == Grammar::kNoRule) {
            text = c.until(stop);
          } else if (form->null) {
            const uint32_t either = g.add_rule();
            g.alt(either, {Grammar::ref(text)});
            g.alt(either, g.lit("null" + stop));
            text = either;
          }
        }
        p.push_back(Grammar::ref(text));
        p.push_back(g.byte('\n'));
      } else {
        p.push_back(Grammar::ref(c.value(sub, where)));
        const std::vector<Elem> close = g.lit(syntax.close + "\n");
        p.insert(p.end(), close.begin(), close.end());
      }
      const uint32_t r = g.add_rule();
      g.alt(r, p);
      if (!required.contains(key)) g.alt(r, {});
      seq.push_back(Grammar::ref(r));
    }
  }
  return g.seq(seq);
}

}  // namespace mqb::chat
