#pragma once
// d1's own routes (model/routes.h): the decisions, POST /v1/decisions and /v1/systemone (decide.h: the questions in, the
// answers out), and POST /v1/d1/slots, one sequence whose rows go back as they are to a client with d1's own host code:
//   {"ids": [...], "state_len": S, "question": [...] (-1 on the state), "slot_rows": [...], "head_rows": [...],
//    "head_ids": [[...], ...] (optional, one list a head row), "state_rows": R, "media": [clip, ...] (optional)}
// answered with {"slot_hidden", "logits", "state_hidden": base64 of little-endian bf16, "ms"}, and "audio_ms" where it
// has clips: they lie in the order of the ids' <|audio|> runs, each run as long as its clip's encoder rows.
#include <memory>
#include <string>

#include "model/routes.h"

namespace model::d1 {

std::unique_ptr<Routes> make_routes(const std::string& snapshot);

}  // namespace model::d1
