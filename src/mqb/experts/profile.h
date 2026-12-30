#pragma once
// How often a model's router chose each expert over recorded texts: a file beside the snapshot, by which the experts that
// stay on the cards are chosen (Tier's fill).
#include <cstdint>
#include <string>
#include <vector>

namespace mqb::experts {

// u32 [layers][experts] of <snapshot>/expert-profile.safetensors, else <snapshot>-expert-profile.safetensors; empty: there is
// none. Throws where the file is another model's or no profile.
std::vector<uint32_t> routing_profile(const std::string& dir, uint32_t layers, uint32_t experts);

// The placement a test gives in B70_EXPERTS_RESIDENT (Tier's fill reads it); empty: the planner's.
std::string placement_given();

}  // namespace mqb::experts
