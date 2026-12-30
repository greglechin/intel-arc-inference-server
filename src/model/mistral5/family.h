#pragma once
// Mistral 5 Nano Preview (mistralai/NemoChonk-Nano-95B-A7B-Preview) as the registry holds it (family.cc). The folder's
// other files are the share: its weights as a table (tensors.h), its memory (share.h, plan.h), its lists (record.h), its
// prompt units (prompt.h), its answers to the card engine (card.h), its drafting layer (taps.h), its settings (config.jsonc).
#include <memory>
#include <span>
#include <vector>

#include "model/mistral5/plan.h"
#include "model/model_family.h"

namespace model::mistral5 {

class Card;

// The shares of a copy on its cards, a seat each in rank order, their weights loaded. `load` false: buffers alone, for a
// driver that computes nothing.
std::vector<std::unique_ptr<Card>> shares(std::span<l0::Context* const> ctx, Model m, std::span<const CardSeat> seats, bool load = true);

const ModelFamily& family();

}  // namespace model::mistral5
