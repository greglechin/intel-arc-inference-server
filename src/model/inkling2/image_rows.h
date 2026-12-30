#pragma once
#include <cstdint>
#include <stdexcept>
#include <string>

#include "mqb/media_tower/media.h"

// A request's images (mqb::media_tower::Placed) as Inkling's prompt walks read them. Device-free.
//
// Inkling's text attention takes position_ids = arange (a relative-distance bias, no rotary axes), and the processor
// writes an image as image-token ids in the ordinary position stream: the images change the embedding rows and
// nothing else. Tokens [at, at + n) of each mqb::media_tower::Placed::At take its bf16 rows (the tower's features, already the
// width of the embedding norm's output) instead of the embedding gather's rows; Placed::pos and shift (the Qwen
// family's rotary axes) have no meaning here, so a media that sets them is refused rather than ignored.
namespace model::inkling2 {

// what a request that sets media must keep true; throws naming what is wrong
inline void check_media(const mqb::media_tower::Placed& m, uint32_t hidden) {
  const std::string who = "Inkling 2 Mini: the image rows: ";
  if (!m.pos.empty() || m.shift != 0)
    throw std::invalid_argument(who + "Inkling's positions are the token index: pos and shift must be empty");
  mqb::media_tower::check_rows(m, hidden, who);
}

}  // namespace model::inkling2
