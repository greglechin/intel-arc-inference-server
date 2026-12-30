#pragma once
// `--spec auto|off|mtp|dflash`: who drafts for a request, shared by b70-serve and b70-decode. What auto takes, and the
// most drafts a verify step, are the model's (mqb/serve/family_drafter.h).
#include <stdexcept>
#include <string>

namespace cli {

// "auto" | "off" | "mtp" | "dflash"; anything else throws naming them.
inline std::string parse_spec(const std::string& v) {
  if (v == "auto" || v == "off" || v == "mtp" || v == "dflash") return v;
  throw std::runtime_error("--spec expects auto, off, mtp or dflash, got '" + v + "'");
}

}  // namespace cli
