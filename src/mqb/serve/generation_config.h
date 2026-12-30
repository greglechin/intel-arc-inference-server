#pragma once
// What a model's answers end with and are sampled with where a request names nothing: the snapshot's
// generation_config.json, or, for a release without one, what the model's settings state ("sampling.release") as such a
// file. Host only.
#include <fstream>
#include <stdexcept>
#include <string>

#include <nlohmann/json.hpp>

#include "mqb/chat/settings.h"

namespace mqb::serve {

struct GenerationConfig {
  nlohmann::json values;
  std::string source;   // as the start's lines name it
};

inline GenerationConfig generation_config(const std::string& snapshot_dir, const mqb::chat::Sampling& model) {
  std::ifstream input(snapshot_dir + "generation_config.json");
  if (const auto& r = model.release; !input && r)
    return {.values = {{"eos_token_id", r->end_id}, {"do_sample", true}, {"temperature", r->temperature},
                       {"top_p", r->top_p}, {"top_k", r->top_k}, {"min_p", r->min_p}},
            .source = "the model's settings"};
  if (!input) throw std::runtime_error("cannot open '" + snapshot_dir + "generation_config.json'");
  GenerationConfig out{.values = {}, .source = "generation_config.json"};
  input >> out.values;
  return out;
}

}  // namespace mqb::serve
