#pragma once
// A chat's bytes on one card of Inkling 2 Mini, as pieces: the window visits' rings and the convolutions' histories
// (its state), and the full visits' rows of the pool's pages. Where they lie, on the card and in the stored image; the
// copies are the copier's.
//
// The image has one layout whatever the cards: a row is every head's part side by side in rank order. The rings lie by
// position, rows [pos - 1023, pos) of each window visit, the last one last; the attention's and the
// experts' histories are the same on every card and stand there once.
#include <cstdint>
#include <span>
#include <vector>

#include "l0/cmdlist.h"
#include "model/inkling2/share.h"
#include "mqb/mnemosyne/mqb_copier.h"

namespace model::inkling2 {

// The state of a request that stands at `pos`. `image` not null: the card's own copy of it at a snapshot point.
void state_pieces(const Share& share, uint32_t request, uint32_t pos, bool load, const std::byte* image,
                  std::vector<mqb::mnemosyne::CopyPiece>& out);
size_t state_bytes(const Share& share);

// A visit's part of that state copied into `image`, the card's own copy (StateLayout for one card).
void snapshot_visit(const Share& share, l0::CmdList& list, uint32_t request, uint32_t pos, uint32_t visit,
                    std::byte* image);

// Positions [begin, end) of every full visit's keys and values; `pages`: the request's from `begin`'s page on.
void kv_pieces(const Share& share, uint32_t begin, uint32_t end, std::span<const uint32_t> pages,
               bool load, std::vector<mqb::mnemosyne::CopyPiece>& out);
// Rows [0, rows) of one page of the pool in every full visit's keys and values.
void page_pieces(const Share& share, uint32_t page, uint32_t rows, std::vector<mqb::mnemosyne::CopyPiece>& out);
size_t kv_row_bytes(const Share& share);

}  // namespace model::inkling2
