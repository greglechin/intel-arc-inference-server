#pragma once
// A settings file read into a struct while the program is compiled, by static reflection (C++26 P2996 + P3394
// annotations, -freflection). The file is JSON with `//` comments to the end of a line; its text comes in with #embed
// and `read` fills the struct in a constant expression, so a file the struct does not take stops the build with the
// file, the line, the field and the reason:
//   src/model/qwen4/config.jsonc:21: field 'choices.draft_behind_verify.2.requests.most' is 80, outside 1 to 64
//
// The struct mirrors the file: one member per field, named as the field. A member's type says what the field takes:
//   bool                        true or false
//   uint32_t, uint64_t          a non-negative integer; a Range annotation holds it to its least and most
//   double                      a plain decimal number (no exponent, 15 digits at most)
//   std::string_view            a string, kept as a view of the file's text (no escapes)
//   an enum                     one of its spellings (common/enum_reflect.h)
//   std::optional<V>            a V, or null
//   List<V, N>                  an array of up to N values
//   a keyed struct              an object whose field names are numbers of a fixed set: a struct with a static
//                               `kKeys` array and a member `v`, one std::optional a key (model::BySplit). A key that
//                               is absent stays empty; a key outside the set is refused
//   a struct                    an object, read by the same rules
// A member without an initializer is a required field: a file without it is refused. A member with an initializer may
// be absent and keeps it. A field no member is named after is refused with the object's fields listed, and so is a
// field that stands twice. A struct with a `refusal()` member (a std::string_view, empty when the values fit) has its
// say once its fields are read.
//
// The text: `//` comments only, no comma after an object's or array's last entry, and no "//" inside a string, so
// that a reader that drops comments by pattern (the build's) reads the same values. `read` returns the struct, whether
// it holds, and the refusal's text in a form static_assert takes as its message.
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <meta>
#include <optional>
#include <string_view>
#include <type_traits>

#include "common/enum_reflect.h"

namespace common::jsonc {

// An integer member's least and most value.
struct Range {
  uint64_t least, most;
};

// Up to N values of an array, in the file's order.
template <class V, size_t N>
struct List {
  std::array<V, N> v{};
  size_t n = 0;
  constexpr const V* begin() const { return v.data(); }
  constexpr const V* end() const { return v.data() + n; }
  constexpr size_t size() const { return n; }
  constexpr const V& operator[](size_t i) const { return v[i]; }
};

// A refusal's text; what does not fit is cut.
struct Text {
  char s[320]{};
  size_t n = 0;
  constexpr void add(std::string_view t) {
    for (char c : t)
      if (n + 1 < sizeof s) s[n++] = c;
  }
  constexpr void add(uint64_t x) {
    char d[20]{};
    size_t k = 0;
    do d[k++] = char('0' + x % 10);
    while ((x /= 10) != 0);
    while (k > 0) add(std::string_view(&d[--k], 1));
  }
  constexpr const char* data() const { return s; }
  constexpr size_t size() const { return n; }
  constexpr std::string_view view() const { return {s, n}; }
};

template <class T>
struct Read {
  T value{};
  bool ok = false;
  Text error;
};

template <class T>
inline constexpr bool is_optional = false;
template <class V>
inline constexpr bool is_optional<std::optional<V>> = true;
template <class T>
inline constexpr bool is_list = false;
template <class V, size_t N>
inline constexpr bool is_list<List<V, N>> = true;
template <class T>
concept Keyed = requires(T t) {
  T::kKeys.size();
  t.v[0].reset();
};

template <class T>
consteval auto members() {
  return std::define_static_array(std::meta::nonstatic_data_members_of(^^T, std::meta::access_context::unchecked()));
}
template <class A>
consteval std::optional<A> annotation(std::meta::info m) {
  for (std::meta::info a : std::meta::annotations_of_with_type(m, ^^A)) return std::meta::extract<A>(a);
  return std::nullopt;
}

// A keyed struct's keys, or a struct's members.
template <class T>
consteval size_t field_count() {
  if constexpr (Keyed<T>) return T::kKeys.size();
  else return members<T>().size();
}

// The text, where the reading stands, the field being read and the first refusal.
struct Reader {
  std::string_view file, text;
  size_t at = 0;
  bool failed = false;
  Text path, error;

  constexpr uint32_t line() const {
    uint32_t l = 1;
    for (size_t i = 0; i < at && i < text.size(); ++i) l += text[i] == '\n';
    return l;
  }
  constexpr void start() {
    error.add(file);
    error.add(":");
    error.add(uint64_t(line()));
    error.add(": ");
  }
  // "<file>:<line>: field '<path>' <reason>": the first refusal stands
  constexpr Text* refuse() {
    if (failed) return nullptr;
    failed = true;
    start();
    if (path.n == 0) {
      error.add("the file ");
    } else {
      error.add("field '");
      error.add(path.view());
      error.add("' ");
    }
    return &error;
  }
  constexpr void fail(std::string_view reason) {
    if (Text* e = refuse()) e->add(reason);
  }
  // "<file>:<line>: <what is wrong with the text>"
  constexpr void bad_text(std::string_view what) {
    if (failed) return;
    failed = true;
    start();
    error.add(what);
  }

  constexpr size_t enter(std::string_view name) {
    const size_t before = path.n;
    if (before > 0) path.add(".");
    path.add(name);
    return before;
  }
  constexpr void leave(size_t before) { path.n = before; }

  constexpr bool more() const { return at < text.size(); }
  constexpr char peek() const { return more() ? text[at] : '\0'; }
  // past spaces, line ends and `//` comments
  constexpr void skip() {
    while (more() && !failed) {
      const char c = text[at];
      if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
        ++at;
      } else if (c == '/' && at + 1 < text.size() && text[at + 1] == '/') {
        while (more() && text[at] != '\n') ++at;
      } else if (c == '/') {
        bad_text("a comment starts with // and runs to the end of its line");
      } else {
        break;
      }
    }
  }
  // the next value's text as a refusal shows it: a string with its quotes, else up to the next delimiter
  constexpr std::string_view found() const {
    size_t e = at;
    if (peek() == '"') {
      ++e;
      while (e < text.size() && text[e] != '"' && text[e] != '\n') ++e;
      if (e < text.size() && text[e] == '"') ++e;
    } else if (peek() == '{' || peek() == '[') {
      ++e;
    } else {
      while (e < text.size() && text[e] != ',' && text[e] != '}' && text[e] != ']' && text[e] != ' ' &&
             text[e] != '\t' && text[e] != '\n' && text[e] != '\r' && text[e] != '/' && text[e] != ':')
        ++e;
    }
    return text.substr(at, e - at > 40 ? 40 : e - at);
  }
  // "is <found>, not <kind>"
  constexpr void not_a(std::string_view kind) {
    if (Text* e = refuse()) {
      e->add("is ");
      e->add(more() ? found() : std::string_view("cut off at the file's end"));
      if (peek() == '{') e->add("...}");
      if (peek() == '[') e->add("...]");
      e->add(", not ");
      e->add(kind);
    }
  }
  // a scalar's text (true, 12, 0.25, null), taken
  constexpr std::string_view word() {
    const std::string_view w = peek() == '"' || peek() == '{' || peek() == '[' ? std::string_view() : found();
    at += w.size();
    return w;
  }
  // a string's contents, taken with its quotes; false (nothing taken) where the next value is no string
  constexpr bool string(std::string_view& out) {
    if (peek() != '"') return false;
    size_t e = at + 1;
    while (e < text.size() && text[e] != '"' && text[e] != '\n') {
      if (text[e] == '\\') {
        at = e;
        bad_text("a string holds a backslash; strings are read as written, without escapes");
        return true;
      }
      if (text[e] == '/' && e + 1 < text.size() && text[e + 1] == '/') {
        at = e;
        bad_text("a string holds //, which starts a comment for a reader that drops comments by pattern");
        return true;
      }
      ++e;
    }
    if (e >= text.size() || text[e] != '"') {
      bad_text("a string is not closed on its line");
      return true;
    }
    out = text.substr(at + 1, e - at - 1);
    at = e + 1;
    return true;
  }
};

constexpr bool digits(std::string_view w) {
  if (w.empty()) return false;
  for (char c : w)
    if (c < '0' || c > '9') return false;
  return true;
}

template <class T>
constexpr void object(Reader& r, T& out);

// One value into `out`; `range` an integer member's annotation.
template <class M>
constexpr void value(Reader& r, M& out, std::optional<Range> range = std::nullopt) {
  r.skip();
  if (r.failed) return;
  if constexpr (std::is_same_v<M, bool>) {
    const size_t at = r.at;
    const std::string_view w = r.word();
    if (w == "true" || w == "false") {
      out = w == "true";
    } else {
      r.at = at;
      r.not_a("true or false");
    }
  } else if constexpr (std::is_same_v<M, uint32_t> || std::is_same_v<M, uint64_t>) {
    const size_t at = r.at;
    const std::string_view w = r.word();
    uint64_t x = 0;
    bool fits = digits(w) && w.size() <= 19 && (w.size() == 1 || w[0] != '0');
    if (fits) {
      for (char c : w) x = x * 10 + uint64_t(c - '0');
      fits = x <= std::numeric_limits<M>::max();
    }
    if (!fits) {
      r.at = at;
      r.not_a(std::is_same_v<M, uint32_t> ? "a non-negative integer below 2^32"
                                          : "a non-negative integer of 19 digits at most");
    } else if (range && (x < range->least || x > range->most)) {
      r.at = at;
      if (Text* e = r.refuse()) {
        e->add("is ");
        e->add(x);
        e->add(", outside ");
        e->add(range->least);
        e->add(" to ");
        e->add(range->most);
      }
    } else {
      out = M(x);
    }
  } else if constexpr (std::is_same_v<M, double>) {
    const size_t at = r.at;
    std::string_view w = r.word();
    const bool minus = !w.empty() && w[0] == '-';
    if (minus) w.remove_prefix(1);
    const size_t dot = w.find('.');
    const std::string_view whole = w.substr(0, dot), part = dot == w.npos ? std::string_view() : w.substr(dot + 1);
    // mantissa and power of ten are both exact doubles, so their quotient is the nearest double to the decimal
    if (!digits(whole) || (dot != w.npos && !digits(part)) || whole.size() + part.size() > 15) {
      r.at = at;
      r.not_a("a plain decimal number of 15 digits at most");
    } else {
      double mant = 0, ten = 1;
      for (char c : whole) mant = mant * 10 + double(c - '0');
      for (char c : part) {
        mant = mant * 10 + double(c - '0');
        ten *= 10;
      }
      out = (minus ? -mant : mant) / ten;
    }
  } else if constexpr (std::is_same_v<M, std::string_view>) {
    if (!r.string(out)) r.not_a("a string");
  } else if constexpr (std::is_enum_v<M>) {
    const size_t at = r.at;
    std::string_view s;
    if (!r.string(s)) {
      r.not_a("a string");
    } else if (const std::optional<M> e = enum_parse<M>(s); e) {
      out = *e;
    } else {
      r.at = at;
      if (Text* t = r.refuse()) {
        t->add("is \"");
        t->add(s);
        t->add("\", not one of:");
        template for (constexpr std::meta::info m : enumerators<M>()) {
          t->add(" ");
          t->add(std::string_view(enum_annotation(m).text));
        }
      }
    }
  } else if constexpr (is_optional<M>) {
    if (r.found() == "null") {
      r.at += 4;
      out.reset();
    } else {
      value(r, out.emplace(), range);
    }
  } else if constexpr (is_list<M>) {
    if (r.peek() != '[') {
      r.not_a("an array");
      return;
    }
    ++r.at;
    r.skip();
    if (r.peek() == ']') {
      ++r.at;
      return;
    }
    while (!r.failed) {
      if (out.n == out.v.size()) {
        if (Text* e = r.refuse()) {
          e->add("holds more than ");
          e->add(uint64_t(out.v.size()));
          e->add(" values");
        }
        return;
      }
      Text index;
      index.add(uint64_t(out.n));
      const size_t before = r.enter(index.view());
      value(r, out.v[out.n], range);
      r.leave(before);
      ++out.n;
      r.skip();
      if (r.failed) return;
      if (r.peek() == ',') {
        ++r.at;
        r.skip();
        if (r.peek() == ']') r.bad_text("a comma stands after the array's last value");
      } else if (r.peek() == ']') {
        ++r.at;
        return;
      } else {
        r.bad_text("an array's values are parted by ',' and closed by ']'");
      }
    }
  } else {
    static_assert(std::is_class_v<M>, "jsonc: a member is bool, uint32_t, uint64_t, double, std::string_view, an "
                                      "enum, a std::optional, a List, a keyed struct or a struct");
    object(r, out);
  }
}

// What follows a field's value: true when another field follows.
constexpr bool next_field(Reader& r) {
  r.skip();
  if (r.failed) return false;
  if (r.peek() == ',') {
    ++r.at;
    r.skip();
    if (r.peek() == '}') r.bad_text("a comma stands after the object's last field");
    return !r.failed;
  }
  if (r.peek() == '}') {
    ++r.at;
    return false;
  }
  r.bad_text("an object's fields are parted by ',' and closed by '}'");
  return false;
}

template <class T>
constexpr void object(Reader& r, T& out) {
  r.skip();
  if (r.failed) return;
  if (r.peek() != '{') {
    r.not_a("an object");
    return;
  }
  ++r.at;
  r.skip();
  constexpr size_t count = field_count<T>();
  std::array<bool, count + 1> seen{};
  bool another = r.peek() != '}';
  if (!another && !r.failed) ++r.at;
  while (another && !r.failed) {
    std::string_view key;
    if (!r.string(key)) {
      r.bad_text("a field's name is a string in double quotes");
      return;
    }
    if (r.failed) return;
    const size_t before = r.enter(key);
    r.skip();
    if (r.peek() != ':') {
      r.bad_text("a ':' stands between a field's name and its value");
      return;
    }
    ++r.at;
    bool known = false;
    if constexpr (Keyed<T>) {
      for (size_t i = 0; i < count; ++i) {
        Text name;
        name.add(uint64_t(T::kKeys[i]));
        if (key != name.view()) continue;
        known = true;
        if (seen[i]) r.fail("stands twice");
        else value(r, out.v[i].emplace());
        seen[i] = true;
      }
    } else {
      size_t i = 0;
      template for (constexpr std::meta::info m : members<T>()) {
        if (!known && key == std::meta::identifier_of(m)) {
          known = true;
          if (seen[i]) r.fail("stands twice");
          else value(r, out.[:m:], annotation<Range>(m));
          seen[i] = true;
        }
        ++i;
      }
    }
    if (!known) {
      if (Text* e = r.refuse()) {
        e->add("is not a field of this object; its fields:");
        if constexpr (Keyed<T>) {
          for (size_t i = 0; i < count; ++i) {
            e->add(" ");
            e->add(uint64_t(T::kKeys[i]));
          }
        } else {
          template for (constexpr std::meta::info m : members<T>()) {
            e->add(" ");
            e->add(std::meta::identifier_of(m));
          }
        }
      }
    }
    r.leave(before);
    another = next_field(r);
  }
  if (r.failed) return;
  if constexpr (!Keyed<T>) {
    size_t i = 0;
    template for (constexpr std::meta::info m : members<T>()) {
      constexpr bool may_be_absent = std::meta::has_default_member_initializer(m);
      if (!seen[i] && !may_be_absent) {
        const size_t before = r.enter(std::meta::identifier_of(m));
        r.fail("is missing");
        r.leave(before);
      }
      ++i;
    }
  }
  if constexpr (requires { std::string_view(out.refusal()); }) {
    if (!r.failed)
      if (const std::string_view why = out.refusal(); !why.empty()) r.fail(why);
  }
}

// `text` (the file's bytes; `file` names it in a refusal) into a T.
template <class T>
constexpr Read<T> read(std::string_view file, std::string_view text) {
  Reader r;
  r.file = file;
  r.text = text;
  Read<T> out;
  object(r, out.value);
  r.skip();
  if (!r.failed && r.more()) r.bad_text("text stands after the file's closing '}'");
  out.ok = !r.failed;
  out.error = r.error;
  return out;
}

}  // namespace common::jsonc
