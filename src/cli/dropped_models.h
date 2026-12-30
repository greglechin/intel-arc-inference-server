#pragma once
// b70-serve's and b70-decode's first check of the model argument: a model the engine does not serve is refused at
// startup with one line (kDropped), by its name or by its config.json's
// architectures[0], before any flag check, download or device. The name is the repo id, or a directory's own name (a Hugging Face cache snapshot's
// models--<org>--<name> folder); the folders above it are not read, so a checkout path naming the model refuses nothing.
#include <algorithm>
#include <cctype>
#include <filesystem>
#include <stdexcept>
#include <string>

#include "mqb/loader/snapshot.h"

namespace cli {

inline constexpr const char* kDropped = "Ornith 1.5 35B-A3B is not supported (release 1.4.2 runs it)";

inline void refuse_dropped_model(const std::string& path) {
  std::string name = path;
  while (name.size() > 1 && name.back() == '/') name.pop_back();
  if (const size_t s = name.find("/snapshots/"); s != std::string::npos) name.resize(s);
  if (std::filesystem::is_directory(name)) name = std::filesystem::path(name).filename().string();
  std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return std::tolower(c); });
  if (name.find("ornith") != std::string::npos) throw std::runtime_error(kDropped);
  common::json::Value config;
  try {
    config = mqb::loader::read_json(mqb::loader::resolve_snapshot(path) + "config.json");
  } catch (const std::exception&) {
    return;   // the chosen loader reports a bad path or config
  }
  const common::json::Value* archs = config.find("architectures");
  if (archs && archs->is_array() && !archs->arr().empty() && archs->arr()[0].is_string() &&
      archs->arr()[0].str() == "Qwen3_5MoeForConditionalGeneration")
    throw std::runtime_error(kDropped);
}

}  // namespace cli
