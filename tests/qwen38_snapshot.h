#pragma once
// Qwen3.8-27B's checkpoint in the Hugging Face cache ($HF_HOME, else $HOME/.cache/huggingface): what the tests read its
// tokenizer and chat template from where no path is given.
#include <cstdlib>
#include <string>

inline std::string qwen38_snapshot() {
  std::string root = ".cache/huggingface";
  if (const char* const hf = std::getenv("HF_HOME")) root = hf;
  else if (const char* const home = std::getenv("HOME")) root = std::string(home) + "/.cache/huggingface";
  return root + "/hub/models--urakozz--Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ/snapshots/84575a18f209992ef96d819b31f924b489e3d55d";
}
inline std::string qwen38_tokenizer() { return qwen38_snapshot() + "/tokenizer.json"; }
