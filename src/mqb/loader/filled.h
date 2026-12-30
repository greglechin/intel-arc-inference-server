#pragma once
// Whether a table opens every slot of its group: each Slot member of G is the `to` of a line that is not behind another,
// of one alone unless each of them asks a condition, and no slot of a line's `aside` is opened. Beside a plug-in's table:
//   static_assert(loader::filled(kLayer, "src/model/<model>/tensors.h").ok, ...)
#include <array>
#include <meta>
#include <string_view>
#include <type_traits>

#include "model/holders.h"
#include "mqb/loader/line.h"

namespace mqb::loader {

template <class G, class D, size_t n>
consteval model::Check filled(const std::array<Line<G, D>, n>& lines, std::string_view file) {
  model::Check out;
  template for (constexpr std::meta::info m :
                std::define_static_array(std::meta::nonstatic_data_members_of(^^G, std::meta::access_context::unchecked()))) {
    if constexpr (std::is_same_v<typename[:std::meta::type_of(m):], Slot>) {
      const auto fail = [&](std::string_view what) {
        if (!out.ok) return;
        out.ok = false;
        for (const std::string_view t : {file, std::string_view(": '"), std::meta::identifier_of(^^G),
                                         std::string_view("::"), std::meta::identifier_of(m), std::string_view("' "), what})
          out.error.add(t);
      };
      uint32_t opens = 0, always = 0;
      bool aside = false;
      for (const Line<G, D>& l : lines) {
        aside = aside || l.aside == &[:m:];
        if (l.to != &[:m:]) continue;
        if (l.behind && opens == 0) fail("has a line behind none");
        if (l.ways.empty() && l.made == nullptr) fail("has a line with no way");
        if (!l.behind) ++opens, always += l.when == nullptr;
      }
      if (aside && opens != 0) fail("is another line's `aside` and has a line of its own");
      if (!aside && opens == 0) fail("has no line");
      if (opens > 1 && always != 0) fail("is opened twice");
    }
  }
  return out;
}

}  // namespace mqb::loader
