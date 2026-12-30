#pragma once
// What a prompt may be made of, for every model: ids the embedding has rows for, and text behind its last image. Asked
// before a request waits for its place (its sender is told), and again by XMXCaesar before a call touches anything.
// Also what a run may ask of a model that reads rows in sets and hands rows back.
#include <cstdint>
#include <span>
#include <string>

#include "mqb/media_tower/media.h"
#include "mqb/prefill/call.h"
#include "mqb/prefill/cut.h"

namespace mqb::prefill {

// What a model reads its ids from.
struct Embedding {
  uint32_t vocab = 0;    // the embedding's rows
  uint32_t hidden = 0;   // the values of one
};

// What is wrong with a prompt's ids from position `pos` on, `media` its images (null: none); empty where they are read.
// `last`: they end the prompt. A decode step takes the embedding's row and the text's rotary position for every id, and
// the group of four an id lies in may be roped as one, so an image reaches neither the last id nor its group.
std::string refused(std::span<const uint32_t> ids, uint32_t pos, bool last, const media_tower::Placed* media,
                    const Embedding& embedding);
// What is wrong with a run's sets and with the rows it asks for (Run::sets, Run::reads); empty where the units take them.
std::string refused(const Run& run, const Room& room, uint32_t vocab);

}  // namespace mqb::prefill
