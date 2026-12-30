#pragma once
// The times of a model's settings (model::Prices) as the rounds read them: points of a list, a drafter's pass and a
// prompt call.
#include <cstdint>
#include <vector>

#include "model/model_family.h"
#include "mqb/berghain/parts.h"
#include "mqb/speculation/speculation_engine.h"

namespace mqb::engine {

// A step in a list of `rows` rows: by requests and depth. A number of requests whose entries do not reach `rows` from
// both sides says nothing of it.
std::vector<berghain::Timed> step_ms(const model::Prices& prices, uint32_t rows, bool trees, model::KvForm kv);
// The passes of the drafter `kind` in each of its lists; past the entry with the most rows that entry's time stands.
std::vector<berghain::Timed> pass_ms(const model::Prices& prices, uint32_t kind, const speculation::PassTable& table);
// The prompt pass's calls.
std::vector<berghain::Timed> call_ms(const model::Prices& prices, model::PromptPass pass);

}  // namespace mqb::engine
