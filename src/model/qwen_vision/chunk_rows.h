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
// **Rows.** Tokens [at, at + n) of each mqb::media_tower::Placed::At take its bf16 rows instead of the embedding table's: a chunk
// stages the rows it overlaps (its row r at staging row row0 + r) and the walk copies them over the gathered x.
namespace model::qwen_vision {

inline constexpr uint32_t kMediaBlock = 4;   // the indexer's compressed block (Qwen4's indexer: kernels::sparse_attention::kBlock)

// One chunk's rows taken from the media: {first row, count}, ascending, in chunk rows.
using MediaRuns = std::vector<std::array<uint32_t, 2>>;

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
    if (from < r.at + r.rows.bf16->size() / hidden && r.at < to) return false;
  return true;
}

// The chunk of C tokens at `pos`: its rotary positions into pos3 (u32 [pos % kMediaBlock + C][3]) and, where the media
// has rows over it, those rows into `stage` (bf16, the chunk's row r at row0 + r; null: the media has no rows) with
// their chunk rows in `runs`.
inline void fill_chunk_media(const mqb::media_tower::Placed* m, uint32_t pos, uint32_t C, uint32_t hidden, uint32_t* pos3,
                             uint16_t* stage, uint32_t row0, MediaRuns& runs) {
  const uint32_t lo = pos - pos % kMediaBlock;
  for (uint32_t t = lo; t < pos + C; ++t) {
    const std::array<uint32_t, 3> p = media_position(m, t);
    std::memcpy(pos3 + size_t(t - lo) * 3, p.data(), sizeof(p));
  }
  runs.clear();
  if (!m) return;
  for (const mqb::media_tower::Placed::At& r : m->files) {
    const uint32_t n = uint32_t(r.rows.bf16->size() / hidden);
    const uint32_t a = std::max(r.at, pos), b = std::min(r.at + n, pos + C);
    if (a >= b) continue;
    std::memcpy(stage + size_t(row0 + a - pos) * hidden, r.rows.bf16->data() + size_t(a - r.at) * hidden,
                size_t(b - a) * hidden * 2);
    runs.push_back({a - pos, b - a});
  }
}

// A part's pictures as its walk reads them: `pos3` goes to the attention's writers, `rows` over the embedding's.
struct ChunkRows {
  // u32 [pos % kMediaBlock + C][3]: (t, h, w) of tokens pos - pos % kMediaBlock .. pos + C - 1, on the card
  const uint32_t* pos3 = nullptr;
  const uint16_t* rows = nullptr;   // bf16 [C][hidden], host memory: the part's row r at r, valid in `runs`; null: none
  std::span<const std::array<uint32_t, 2>> runs{};   // the part's rows they replace: {first, count}, ascending

  // Those among the part's rows [lo, hi) over the embedding's, the part's first row at `x`.
  void over(mqb::prefill::Context& cx, void* x, uint32_t hidden, uint32_t lo = 0, uint32_t hi = UINT32_MAX) const {
    const size_t row = size_t(hidden) * 2;
    for (const std::array<uint32_t, 2>& run : runs) {
      const uint32_t a = std::max(run[0], lo), b = std::min(run[0] + run[1], hi);
      if (a < b) cx.copy(static_cast<uint8_t*>(x) + a * row, reinterpret_cast<const uint8_t*>(rows) + a * row, (b - a) * row);
    }
  }
};

// What one chunk stages its pictures in: the positions of its parts back to back, written in host memory and copied to
// the card once (every attention writer of every layer reads them), and, made at the first chunk with pictures, their
// rows in host memory (copied once over the embedding's). Staged anew once the list that read it has ended, as the
// chunk's ids are.
class RowStage {
 public:
  // The rows of positions a chunk of at most `rows` rows in `parts` parts has.
  static size_t positions(uint32_t rows, uint32_t parts) { return size_t(rows) + kMediaBlock * parts; }

  RowStage(l0::Context& ctx, uint32_t rows, uint32_t parts, uint32_t hidden)
      : ctx_(ctx), most_(rows), hidden_(hidden),
        host_(ctx, l0::MemKind::Host, positions(rows, parts) * 12), runs_(parts) {}

  // A chunk begins: its positions go to `card`, u32 [positions(rows, parts)][3] on the card.
  void begin(uint32_t* card) { card_ = card, at_ = 0, parts_ = 0; }
  // The part of C tokens at `pos`, rows [row0, row0 + C) of the chunk; `m` null: a text request (index positions).
  ChunkRows stage(const mqb::media_tower::Placed* m, uint32_t pos, uint32_t C, uint32_t row0) {
    const bool pictures = m && !m->files.empty();
    if (pictures && !rows_) rows_ = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Host, size_t(most_) * hidden_ * 2);
    uint16_t* const to = pictures ? rows_->as<uint16_t>() : nullptr;
    const size_t at = size_t(at_) * 3;
    MediaRuns& runs = runs_.at(parts_++);
    fill_chunk_media(m, pos, C, hidden_, host_.as<uint32_t>() + at, to, row0, runs);
    at_ += pos % kMediaBlock + C;
    return {card_ + at, to ? to + size_t(row0) * hidden_ : nullptr, runs};
  }
  // The positions staged since begin() to the card, before the chunk's first launch reads them.
  void upload(mqb::prefill::Context& cx) { cx.copy(card_, host_.ptr(), size_t(at_) * 12); }

 private:
  l0::Context& ctx_;
  uint32_t most_, hidden_;
  uint32_t* card_ = nullptr;
  l0::Mem host_;
  std::unique_ptr<l0::Mem> rows_;
  std::vector<MediaRuns> runs_;
  uint32_t at_ = 0, parts_ = 0;
};

}  // namespace model::qwen_vision
