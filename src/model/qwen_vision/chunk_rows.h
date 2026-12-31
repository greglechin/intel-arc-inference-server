#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "l0/context.h"
#include "l0/memory.h"
#include "mqb/blocks/control.h"
#include "mqb/media_tower/media.h"
#include "mqb/prefill/context.h"

// A request's pictures (mqb::media_tower::Placed) as the prompt walks and decode lists of the Qwen family read them.
//
// **Positions.** Token t's three rotary positions: media->pos[t] inside the table, else t + shift on every axis; no
// media: t. The prompt pass reads them from host memory beside the chunk's ids - u32 [pos % kMediaBlock + C][3], the
// tokens from pos - pos % kMediaBlock (the indexer's group start before the chunk) to pos + C - 1 - and a decode list
// reads t + Control::rope_shift. A decode list's token is therefore roped right only where the token's positions are
// t + shift (decodable below); a compressed key is roped at its group's first token, so the group a decode starts in
// counts too.
//
// **Rows.** Tokens [at, at + n) of each mqb::media_tower::Placed::At take its bf16 rows instead of the embedding table's: XMXCaesar
// stages those a chunk holds (mqb/prefill/inputs.h) and the walk copies them over the gathered x.
namespace model::qwen_vision {

inline constexpr uint32_t kMediaBlock = 4;   // the indexer's compressed block (Qwen4's indexer: kernels::sparse_attention::kBlock)

// what a request that sets media must keep true; throws naming what is wrong
inline void check_media(const mqb::media_tower::Placed& m, uint32_t hidden) {
  const std::string who = "a request's pictures: ";
  if (mqb::media_tower::check_rows(m, hidden, who) > m.pos.size())
    throw std::invalid_argument(who + "a row block reaches past the positions' " + std::to_string(m.pos.size()) + " tokens");
}

// A request takes its pictures, or none (null): `media` keeps them and its decode lists' words turn by their shift. A
// copy that does not hold image rows (`holds`) refuses them, in the words of the model `who`.
inline void set_media(std::shared_ptr<const mqb::media_tower::Placed>& media, mqb::blocks::Control& words,
                      std::shared_ptr<const mqb::media_tower::Placed> rows, uint32_t hidden, bool holds,
                      const std::string& who = "") {
  if (rows && !holds) throw std::invalid_argument(who + "this copy was loaded without image rows");
  if (rows) check_media(*rows, hidden);
  media = std::move(rows);
  words.rope_shift = media ? media->shift : 0;
}

// token t's three rotary positions
inline std::array<uint32_t, 3> media_position(const mqb::media_tower::Placed* m, uint32_t t) {
  if (!m) return {t, t, t};
  if (t < m->pos.size()) return m->pos[t];
  const uint32_t p = t + uint32_t(m->shift);
  return {p, p, p};
}

// a decode list (ingest, a prompt's last id fed through a step, a step past the prompt) ropes token t at t + shift and
// takes the embedding table's row: true when that is right for tokens [from, to) and for the group before `from`
inline bool media_decodable(const mqb::media_tower::Placed* m, uint32_t from, uint32_t to, uint32_t hidden) {
  if (!m) return true;
  const uint32_t lo = from / kMediaBlock * kMediaBlock;
  for (uint32_t t = lo; t < std::min<uint32_t>(to, uint32_t(m->pos.size())); ++t) {
    const uint32_t p = t + uint32_t(m->shift);
    if (m->pos[t] != std::array<uint32_t, 3>{p, p, p}) return false;
  }
  for (const mqb::media_tower::Placed::At& r : m->files)
    if (from < r.at + r.values(hidden).size() / hidden && r.at < to) return false;
  return true;
}

// The rotary positions of C tokens at `pos` into pos3 (u32 [pos % kMediaBlock + C][3]).
inline void fill_positions(const mqb::media_tower::Placed* m, uint32_t pos, uint32_t C, uint32_t* pos3) {
  const uint32_t lo = pos - pos % kMediaBlock;
  for (uint32_t t = lo; t < pos + C; ++t) {
    const std::array<uint32_t, 3> p = media_position(m, t);
    std::memcpy(pos3 + size_t(t - lo) * 3, p.data(), sizeof(p));
  }
}

// What one chunk stages its rotary positions in, those of its parts back to back: written in host memory and copied to the
// card once, as every attention writer of every layer reads them. Staged anew once the list that read it has ended.
class RowStage {
 public:
  // The rows of positions a chunk of at most `rows` rows in `parts` parts has.
  static size_t positions(uint32_t rows, uint32_t parts) { return size_t(rows) + kMediaBlock * parts; }

  RowStage(l0::Context& ctx, uint32_t rows, uint32_t parts) : host_(ctx, l0::MemKind::Host, positions(rows, parts) * 12) {}

  // A chunk begins: its positions go to `card`, u32 [positions(rows, parts)][3] on the card.
  void begin(uint32_t* card) { card_ = card, at_ = 0; }
  // The part of C tokens at `pos`; `m` null: a text request (index positions). Where the card has them, u32
  // [pos % kMediaBlock + C][3]: (t, h, w) of tokens pos - pos % kMediaBlock .. pos + C - 1.
  const uint32_t* stage(const mqb::media_tower::Placed* m, uint32_t pos, uint32_t C) {
    const size_t at = size_t(at_) * 3;
    fill_positions(m, pos, C, host_.as<uint32_t>() + at);
    at_ += pos % kMediaBlock + C;
    return card_ + at;
  }
  // The positions staged since begin() to the card, before the chunk's first launch reads them.
  void upload(mqb::prefill::Context& cx) { cx.copy(card_, host_.ptr(), size_t(at_) * 12); }

 private:
  uint32_t* card_ = nullptr;
  l0::Mem host_;
  uint32_t at_ = 0;
};

}  // namespace model::qwen_vision
