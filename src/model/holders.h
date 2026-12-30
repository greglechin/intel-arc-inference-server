#pragma once
// Who holds a field of a model's settings (model/settings.h). Every field names one holder as an annotation, beside the
// reader's Range (common/jsonc_reflect.h):
//   Takes   a limit of the model's plug-in: the value is one its buffers and lists are built for (model/limits.h)
//   Rule    a rule of its own: the field's Range, or the refusal() of its struct or of one that holds it
//   Free    the shared code takes every value
//   Told    it is told to the user, nothing is computed from it
// A field that is one of the settings' structs, or a keyed struct, an optional or a List of one, may name none: its own
// fields do. `held` walks the types while the program is compiled and names the first field that says nothing.
#include <meta>
#include <optional>
#include <string_view>
#include <type_traits>

#include "common/jsonc_reflect.h"

namespace model {

enum class Limit {
  Rows, RowsInt8, Lanes, Runs, Requests, Waits, SumsL0, SumsL0Int8, SplitL0, SplitL0Int8, Tile, Back, Last,
  Joined, Trees, Drafters,
};
struct Takes {
  Limit limit;
};
struct Rule {};
struct Free {};
struct Told {};

// The answer of a check made while the program is compiled; `error` is what static_assert takes as its message.
struct Check {
  bool ok = true;
  common::jsonc::Text error{};
};

// What a field holds under its optionals, lists and keys.
template <class T>
struct Under {
  using type = T;
};
template <class V>
struct Under<std::optional<V>> : Under<V> {};
template <class V, size_t N>
struct Under<common::jsonc::List<V, N>> : Under<V> {};
template <common::jsonc::Keyed T>
struct Under<T> : Under<typename decltype(T::v)::value_type> {};
// One of the settings' structs: its fields have holders of their own.
template <class T>
concept Group = std::is_class_v<T> && !std::is_same_v<T, std::string_view>;

template <class T>
consteval void holders(Check& out, std::string_view file, bool refuses) {
  refuses = refuses || requires(const T& t) { std::string_view(t.refusal()); };
  template for (constexpr std::meta::info m : common::jsonc::members<T>()) {
    using M = Under<typename[:std::meta::type_of(m):]>::type;
    const auto fail = [&](std::string_view what) {
      if (!out.ok) return;
      out.ok = false;
      for (const std::string_view t : {file, std::string_view(": field '"), std::meta::identifier_of(^^T),
                                       std::string_view("::"), std::meta::identifier_of(m), std::string_view("' "), what})
        out.error.add(t);
    };
    constexpr bool rule = common::jsonc::annotation<Rule>(m).has_value();
    constexpr int named = common::jsonc::annotation<Takes>(m).has_value() + rule +
                          common::jsonc::annotation<Free>(m).has_value() + common::jsonc::annotation<Told>(m).has_value();
    if (named > 1) fail("names more than one holder (Takes, Rule, Free or Told)");
    if (named == 0 && !Group<M>) fail("names no holder (Takes, Rule, Free or Told)");
    if (rule && !refuses && !common::jsonc::annotation<common::jsonc::Range>(m))
      fail("names a rule, and no Range or refusal() states one");
    if constexpr (Group<M>) holders<M>(out, file, refuses);
  }
}
// Whether every field under T names its holder; `file` is where T stands.
template <class T>
consteval Check held(std::string_view file) {
  Check out;
  holders<T>(out, file, false);
  return out;
}

}  // namespace model
