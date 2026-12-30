#pragma once
// White space at the ends of a model's text, as the call parsers read it.
#include <string>

namespace mqb::chat {

inline bool is_ws(char c) { return c == ' ' || c == '\n' || c == '\t' || c == '\r'; }

inline std::string rtrim(const std::string& s) {
  size_t n = s.size();
  while (n > 0 && is_ws(s[n - 1])) --n;
  return s.substr(0, n);
}

inline std::string trim(const std::string& s) {
  size_t b = 0;
  while (b < s.size() && is_ws(s[b])) ++b;
  return rtrim(s.substr(b));
}

}  // namespace mqb::chat
