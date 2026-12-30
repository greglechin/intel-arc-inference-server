#pragma once
// `--max-len auto|N`, shared by b70-serve and b70-decode
// - parse: before the device, "auto" or a positive integer
// - check_before_load: config.json's max_position_embeddings bounds an explicit N (and the 256 grid); auto needs it
// The start then holds the length against the cards' memory (mqb/serve/family_copy.h fit; a model outside the registry its
// own planner).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <fstream>
#include <optional>
#include <print>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "kernels/kernels.h"
#include "l0/context.h"
#include "model/settings.h"
#include "mqb/mnemosyne/kv_form.h"
#include "mqb/prefill/prefill_backend.h"
#include "mqb/serve/memory_plan.h"
#include "mqb/serve/vram_bars.h"

namespace cli {

struct MaxLenArg {
  bool is_auto = true;
  uint32_t value = 0;   // the explicit N; 0 with is_auto
};

inline MaxLenArg parse_max_len(const std::string& v) {
  if (v == "auto") return {true, 0};
  if (v.empty() || v.find_first_not_of("0123456789") != std::string::npos || v.size() > 10)
    throw std::runtime_error("--max-len expects auto or a positive integer, got '" + v + "'");
  const unsigned long long n = std::stoull(v);
  if (n > 0xFFFFFFFFull) throw std::runtime_error("--max-len is out of range: " + v);
  if (n == 0) throw std::runtime_error("--max-len 0 is not a model length");
  return {false, static_cast<uint32_t>(n)};
}

// `trained` is mqb::loader::trained_context(snapshot) (0 = not declared).
// `require_quantum`: the CLI prefills, and the L0 prefill backends need max_len % 256
// - refused here rather than at the first request.
inline void check_before_load(const MaxLenArg& a, uint32_t trained, bool require_quantum) {
  if (a.is_auto) {
    if (trained == 0)
      throw std::runtime_error("--max-len auto plans under config.json's max_position_embeddings,"
                               " and this checkpoint declares none: give --max-len N");
    return;
  }
  if (trained != 0 && a.value > trained)
    throw std::runtime_error("--max-len " + std::to_string(a.value) + " exceeds the trained context " +
                             std::to_string(trained) + " (config.json max_position_embeddings)");
  if (require_quantum && a.value % mqb::serve::kMaxLenQuantum != 0)
    throw std::runtime_error("--max-len " + std::to_string(a.value) + " is not a multiple of " +
                             std::to_string(mqb::serve::kMaxLenQuantum) +
                             " (the L0 prefill backends' grid)");
}

// The startup line while the int8 prompt pass is on: its speed against the bf16 pass and what it changes, the model's
// settings' (`prompt.int8`). The copies: 12 tool calls a model that write about 500 ids of a file back from prompts of 3k
// to 32k ids, on two cards, counted over the ids the bf16 pass copies right. The line ranges: 48 calls more on prompts of
// 8k ids, read to the end of the first line they copy.
inline std::string int8_prefill_text(const model::Settings& model) {
  const std::optional<model::Int8Line>& at = model.prompt.int8;
  const std::string_view faster = at ? at->faster : "";
  return std::format("the int8 prompt pass is on: it reads prompts {}{}faster than the bf16 pass and is less exact. On {} {}. "
                     "For full quality, use the default bf16 pass (--prefill-backend l0)", faster,
                     faster.empty() ? "" : " ", model.name, at ? at->copies : "what it changes is not measured");
}
// `--kv-cache bf16|int8` (default mqb::mnemosyne::default_kv_cache(): B70_KV_CACHE, unset
// = bf16). int8 decodes through attention v2's kv8 twin and prefills through the flash
// attention.
inline mqb::mnemosyne::KvCache parse_kv_cache_arg(const std::string& v) {
  return mqb::mnemosyne::parse_kv_cache(v.c_str());
}

}  // namespace cli
