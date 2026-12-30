// common/jsonc_reflect.h: a settings text read into a struct in a constant expression. Every check here is a
// static_assert: a file the struct takes, with comments, and each kind of refusal with its whole text - a missing
// field, an unknown one, a field twice, a value of the wrong kind, an integer outside its range, a spelling an enum
// does not have, a struct's own refusal, a comma after the last entry, a comment in another form. Host only.
#include <array>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <string_view>

#include "common/enum_reflect.h"
#include "common/jsonc_reflect.h"

namespace {
using common::jsonc::List;
using common::jsonc::Range;

enum class Shape { Chain [[=common::Name("chain")]], Tree [[=common::Name("tree")]] };
template <class T>
struct ByCount {
  static constexpr std::array<uint32_t, 2> kKeys{1, 2};
  std::array<std::optional<T>, 2> v{};
};
struct Rows {
  [[=Range{1, 16}]] uint32_t rows;
  Shape shape;
  constexpr std::string_view refusal() const { return shape == Shape::Tree && rows < 2 ? "is a tree of one row" : ""; }
};
struct Top {
  std::string_view name;
  bool on;
  double ms;
  uint64_t bytes = 7;
  std::optional<uint32_t> window;
  List<uint32_t, 3> depths;
  ByCount<Rows> lists;
};

constexpr auto read(std::string_view text) { return common::jsonc::read<Top>("f.jsonc", text); }

// a file the struct takes: comments, a field left to its initializer, null, a key left out
constexpr auto kGood = read(R"(// what the file is
{
  "name": "x",   // after a value
  "on": true,
  "ms": 0.25,
  // between fields
  "window": null,
  "depths": [4096, 24000],
  "lists": { "2": { "rows": 16, "shape": "tree" } }
}
)");
static_assert(kGood.ok, kGood.error);
static_assert(kGood.value.name == "x" && kGood.value.on && kGood.value.ms == 0.25 && kGood.value.bytes == 7);
static_assert(!kGood.value.window && kGood.value.depths.size() == 2 && kGood.value.depths[1] == 24000);
static_assert(!kGood.value.lists.v[0] && kGood.value.lists.v[1]->rows == 16 &&
              kGood.value.lists.v[1]->shape == Shape::Tree);
constexpr auto kGiven = read(R"({"name":"","on":false,"ms":12,"bytes":34359738368,"window":64,"depths":[],"lists":{}})");
static_assert(kGiven.ok, kGiven.error);
static_assert(kGiven.value.ms == 12.0 && kGiven.value.bytes == 34359738368ull && *kGiven.value.window == 64 &&
              kGiven.value.depths.size() == 0);

// `text` is refused with exactly `why`
consteval bool refused(std::string_view text, std::string_view why) {
  const auto r = read(text);
  return !r.ok && r.error.view() == why;
}
// the fields before `lists`, then `rest`
#define HEAD R"({"name":"x","on":true,"ms":1,"window":null,"depths":[1],)"
#define LISTS(inner) HEAD R"("lists":{"1":{)" inner R"(}}})"

// a missing field, at the top and inside
static_assert(refused(R"({"name":"x","on":true,"ms":1,"window":null,"depths":[]})", "f.jsonc:1: field 'lists' is missing"));
static_assert(refused(R"({"name":"x","on":true,"ms":1,"depths":[],"lists":{}})", "f.jsonc:1: field 'window' is missing"));
static_assert(refused(LISTS(R"("rows":2)"), "f.jsonc:1: field 'lists.1.shape' is missing"));
// an unknown field, and a key outside a keyed struct's set
static_assert(refused(HEAD R"("colour":1,"lists":{}})",
                      "f.jsonc:1: field 'colour' is not a field of this object; its fields: name on ms bytes window "
                      "depths lists"));
static_assert(refused(HEAD R"("lists":{"3":{"rows":2,"shape":"chain"}}})",
                      "f.jsonc:1: field 'lists.3' is not a field of this object; its fields: 1 2"));
// a field twice
static_assert(refused(R"({"on":true,"on":false})", "f.jsonc:1: field 'on' stands twice"));
static_assert(refused(HEAD R"("lists":{"1":{"rows":2,"shape":"chain"},"1":{"rows":2,"shape":"chain"}}})",
                      "f.jsonc:1: field 'lists.1' stands twice"));
// a value of the wrong kind
static_assert(refused(R"({"on":"yes"})", "f.jsonc:1: field 'on' is \"yes\", not true or false"));
static_assert(refused(R"({"name":5})", "f.jsonc:1: field 'name' is 5, not a string"));
static_assert(refused(R"({"ms":"a"})", "f.jsonc:1: field 'ms' is \"a\", not a plain decimal number of 15 digits at most"));
static_assert(refused(R"({"ms":1e3})", "f.jsonc:1: field 'ms' is 1e3, not a plain decimal number of 15 digits at most"));
static_assert(refused(R"({"depths":5})", "f.jsonc:1: field 'depths' is 5, not an array"));
static_assert(refused(R"({"depths":[1,"a"]})",
                      "f.jsonc:1: field 'depths.1' is \"a\", not a non-negative integer below 2^32"));
static_assert(refused(R"({"lists":[]})", "f.jsonc:1: field 'lists' is [...], not an object"));
static_assert(refused(R"({"window":true})", "f.jsonc:1: field 'window' is true, not a non-negative integer below 2^32"));
static_assert(refused(LISTS(R"("rows":-1)"), "f.jsonc:1: field 'lists.1.rows' is -1, not a non-negative integer below 2^32"));
static_assert(refused(LISTS(R"("rows":1.5)"),
                      "f.jsonc:1: field 'lists.1.rows' is 1.5, not a non-negative integer below 2^32"));
static_assert(refused(R"({"window":4294967296})",
                      "f.jsonc:1: field 'window' is 4294967296, not a non-negative integer below 2^32"));
static_assert(refused("[1]", "f.jsonc:1: the file is [...], not an object"));
// an integer outside its range, a spelling the enum does not have, the struct's own refusal
static_assert(refused(LISTS(R"("rows":40)"), "f.jsonc:1: field 'lists.1.rows' is 40, outside 1 to 16"));
static_assert(refused(LISTS(R"("rows":2,"shape":"bush")"),
                      "f.jsonc:1: field 'lists.1.shape' is \"bush\", not one of: chain tree"));
static_assert(refused(LISTS(R"("rows":1,"shape":"tree")"), "f.jsonc:1: field 'lists.1' is a tree of one row"));
static_assert(refused(R"({"depths":[1,2,3,4]})", "f.jsonc:1: field 'depths' holds more than 3 values"));
// the text: a comma after the last entry, other comments, strings, what follows the file
static_assert(refused(R"({"name":"x",})", "f.jsonc:1: a comma stands after the object's last field"));
static_assert(refused(R"({"depths":[1,]})", "f.jsonc:1: a comma stands after the array's last value"));
static_assert(refused("/* x */ {}", "f.jsonc:1: a comment starts with // and runs to the end of its line"));
static_assert(refused(R"({"name":"a//b"})",
                      "f.jsonc:1: a string holds //, which starts a comment for a reader that drops comments by pattern"));
static_assert(refused(R"({"name":"a\"b"})",
                      "f.jsonc:1: a string holds a backslash; strings are read as written, without escapes"));
static_assert(refused("{\"name\":\"a\n\"}", "f.jsonc:1: a string is not closed on its line"));
static_assert(refused(R"({name:1})", "f.jsonc:1: a field's name is a string in double quotes"));
static_assert(refused(R"({"name" "x"})", "f.jsonc:1: a ':' stands between a field's name and its value"));
static_assert(refused(R"({"on":true "ms":1})", "f.jsonc:1: an object's fields are parted by ',' and closed by '}'"));
static_assert(refused(LISTS(R"("rows":2,"shape":"chain")") " x", "f.jsonc:1: text stands after the file's closing '}'"));
// the line a refusal names
static_assert(refused("// first\n{\n  \"name\": \"x\",\n  \"on\": 1\n}\n", "f.jsonc:4: field 'on' is 1, not true or false"));
}  // namespace

int main() {
  std::printf("jsonc_reflect_test OK\n");
  return 0;
}
