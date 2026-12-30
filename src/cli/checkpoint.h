#pragma once
// What a checkpoint says of itself, as the registry asks it (model/registry.h).
#include <cstdint>
#include <string>
#include <utility>

#include "common/json.h"
#include "mqb/loader/snapshot.h"
#include "mqb/loader/snapshot_layout.h"
#include "model/model_family.h"

namespace cli {

// What a snapshot's config.json says of itself, or the params.json of Mistral's layout (it names no kind: its model_type
// reads "mistral"), and the texts the facts point into.
class Checkpoint {
 public:
  // `dir`: a resolved snapshot (mqb::loader::resolve_snapshot).
  explicit Checkpoint(std::string dir) : dir_(std::move(dir)) {
    const mqb::loader::SnapshotLayout& layout = mqb::loader::layout_of(dir_);
    const bool mistral = &layout == &mqb::loader::kParamsLayout;
    const common::json::Value config = mqb::loader::read_json(dir_ + std::string(layout.config));
    const common::json::Value* const text = config.find("text_config");
    const auto number = [&](const char* key) -> uint32_t {
      const common::json::Value* v = text ? text->find(key) : nullptr;
      if (!v) v = config.find(key);
      return v && v->is_number() ? uint32_t(v->num()) : 0;
    };
    if (const auto* v = config.find("model_type"); v && v->is_string()) type_ = v->str();
    else if (mistral) type_ = "mistral";
    if (const auto* v = config.find("architectures"); v && v->is_array() && !v->arr().empty()) arch_ = v->arr()[0].str();
    std::string trimmed = dir_;
    while (trimmed.size() > 1 && trimmed.back() == '/') trimmed.pop_back();
    name_ = trimmed.substr(trimmed.rfind('/') + 1);
    hidden_ = number(mistral ? "dim" : "hidden_size"), layers_ = number(mistral ? "n_layers" : "num_hidden_layers");
    vocab_ = number("vocab_size");
  }
  model::CheckpointFacts facts() const {
    return {.dir = dir_, .name = name_, .architecture = arch_, .model_type = type_, .hidden = hidden_,
            .layers = layers_, .vocab = vocab_};
  }

 private:
  std::string dir_, name_, arch_, type_;
  uint32_t hidden_ = 0, layers_ = 0, vocab_ = 0;
};

}  // namespace cli
