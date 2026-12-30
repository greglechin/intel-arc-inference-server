#pragma once
// The kernels of Qwen3.8's lists by name: every one a card of two binds, from the shapes of its part of the model
// (model::tp_card_desc, the drafting head at model::qwen38()'s), for its decode lists (record.cc) and the prompt pass
// (step.cc); and what the lists of draft trees need, on any card. tests/kernels/qwen38_tp_names_test.cc holds the sets to
// the binaries the tp kernel table builds.
#include <cstdint>
#include <set>
#include <string>
#include <vector>

#include "model/qwen38/desc.h"
#include "model/qwen38/verify_attn.h"

namespace model::q38 {

// The most sequences a tensor-parallel row draft list drafts for at once: every request of a pair's eight (the MTP
// head's row binaries at M = 2..8).
inline constexpr uint32_t kTpDraftRows = 8;
// The row lists' attention: the key blocks a run, the pool's one form's as on one card.
inline constexpr uint32_t kTpRowsAttnBlocks = kPoolAttnBlocks;

// The union over every list recorded on either card: the decode list (both crossings), the MTP verify lists
// at M = 1..MtpDims::kVerifyRows, the draft lists (with and without the draft probability) and the tap verify lists at
// M = 1..TapVerifyDims::kRows, bf16 and int8 KV, each verify width's attention as v2 and as DPAS where it is built;
// and with sequence slots every slot's own lists over its KV pages, the row lists at M = 2..DecodeScratchDims::kM, 16
// and 32 with the head's KV fill (and the flush of a sequence's pending delta-net rows), and the row draft lists at
// M = 2..kTpDraftRows. `mrope`: a vision tower is loaded (model::q38::Weights::mrope), so the target's KV writers are
// their M-RoPE builds (`_MR`); without one every name is a plain build.
const std::set<std::string>& tp_decode_names(bool mrope);

// The prompt pass's kernels at the card's heads and shapes (step_tp_unit's units on both backends, the tp fold, the
// head's KV, the card's head and argmax), bf16 and int8 KV. The shared linear_prompt_bf16 forms the linears tile with carry no
// shape and are not listed. `mrope` as tp_decode_names': the target's writers' `_MR` builds.
const std::set<std::string>& tp_prefill_names(bool mrope);

// What a binary over a draft tree's rows adds to the chain's name.
inline constexpr const char* kTreeForm = "_TREE";
// The binaries of the lists of several requests' trees on a card of these shapes, and whether the build has them.
std::vector<std::string> rows_tree_names(const model::ModelDesc& card, bool kv8);
bool rows_trees_built(const model::ModelDesc& card, bool kv8);

}  // namespace model::q38
