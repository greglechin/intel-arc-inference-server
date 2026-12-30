#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

#include "mqb/chat/seen_ids.h"
#include "mqb/chat/tokenizer.h"
#include "mqb/media_tower/media.h"

namespace mqb::chat::grammar {
class Constraint;
}

namespace server {
using namespace mqb::chat;   // what a chat is written and read with, by its plain names

struct Sampling {
  bool greedy = true;
  float temperature = 1.0f;
  uint32_t top_k = 20;
  float top_p = 0.95f;
  uint64_t seed = 0;
  bool has_seed = false;
  // a model's logit transform before temperature / top-k / top-p, applied on the host
  // inside mqb::speculation::filter_probs (so sampling and every acceptance path see the same p): z' = logit_mult x z, then
  // with softcap > 0, softcap x tanh(z' / softcap) - fp32, monotone (greedy, the device argmax over the raw row, is
  // unchanged). No served model sets it (1 and 0: filter_probs untransformed).
  // Model properties, set with the server's sampling defaults - never request fields.
  float logit_mult = 1.0f;
  float softcap = 0.0f;
  // HF's repetition penalty (1.0: none), applied to the host logits row before temperature, top-k and top-p over `seen` -
  // the distinct ids of the request's prompt and of every id the server has consumed so far (null when the penalty is 1) -
  // and, in a step or a speculative iteration, the pending id and drafts not yet consumed (mqb::speculation::filter_probs' `tail`).
  float repetition_penalty = 1.0f;
  // OpenAI's presence and frequency penalties (0: none), applied to the same host row after the repetition penalty and
  // before temperature: logit[t] -= presence_penalty * (count[t] > 0) + frequency_penalty * count[t], count over the ids
  // the request generated (SeenIds::output_count, plus the pending id and drafts in `tail`), never its prompt.
  float presence_penalty = 0.0f;
  float frequency_penalty = 0.0f;
  // vLLM's min_p (0: off): after temperature, a candidate whose probability is below min_p x the top candidate's is
  // dropped, before top-p. It never drops the top candidate, so it does not make a greedy request sampled.
  float min_p = 0.0f;
  // The presence / frequency penalty is the server's (the built-in loop default or --override-generation-config, the
  // request naming none: server::with_loop_default): ids inside a tool-call block are exempt from it
  // (SeenIds::exempt_calls). A penalty the request sends is applied everywhere, as vLLM does.
  bool presence_exempt = false, frequency_exempt = false;
  const SeenIds* seen = nullptr;
  bool penalised() const { return repetition_penalty != 1.0f || presence_penalty != 0.0f || frequency_penalty != 0.0f; }
  // Ids the sampler never picks: their logits are -inf in mqb::speculation::filter_probs, so greedy and seeded requests stay
  // reproducible. The server points it at the request's own list (tool_choice none's call opener, and Inkling's
  // non-call block markers from the answer start of a forced call: mqb/chat/opener.h) and makes a greedy
  // request the same choice taken on the host (top-k 1), as penalise() does. The list grows only where the server
  // writes ids itself, so every row of one speculative step sees the same list.
  const std::vector<uint32_t>* banned = nullptr;
  // Muse's rules by a row's place among the messages (null: none); they read `seen`, which then holds every id the
  // request consumed whether or not a penalty counts them.
  const HeaderRules* header_rules = nullptr;
  bool banning() const { return (banned && !banned->empty()) || header_rules; }
  void rule(const HeaderRules& rules, const SeenIds& ids) {
    header_rules = &rules;
    seen = &ids;
    if (greedy) {
      greedy = false;
      top_k = 1;
    }
  }
  void ban(const std::vector<uint32_t>& ids) {
    banned = &ids;
    if (greedy) {
      greedy = false;
      top_k = 1;
    }
  }
  // Structured output (mqb/chat/grammar.h): a row's ids outside the grammar's next ones are masked in
  // mqb::speculation::filter_probs and the candidate filters, the row's grammar state read after the request's consumed ids and
  // the row's tail (the pending id and the drafts before it), so the acceptance checks every draft against it. Null:
  // none.
  const grammar::Constraint* grammar = nullptr;
  // A request with a grammar: a greedy one becomes the same choice taken on the host (top-k 1 over the masked row), as
  // penalise() does.
  void constrain(const grammar::Constraint& c) {
    grammar = &c;
    if (greedy) {
      greedy = false;
      top_k = 1;
    }
  }
  // A request with a penalty: `ids` are its seen ids, and a greedy one becomes the same choice taken on the host - top-k
  // 1 over the penalised row - since the device argmax knows nothing of the penalty.
  void penalise(const SeenIds& ids) {
    seen = &ids;
    if (greedy) {
      greedy = false;
      top_k = 1;
    }
  }
};

struct Deps {
  TokIface& tok;
  TemplateIface& tmpl;
};

}  // namespace server
