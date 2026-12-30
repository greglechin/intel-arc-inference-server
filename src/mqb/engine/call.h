#pragma once
// What MQBEngine asks of the cards of a copy, as data: one ask is read by every card's engine and names no card.
#include <cstdint>
#include <span>

namespace mqb::engine {

// The rows of one request in a step: its pending id, then its drafts; `parent` where they are a tree (row r follows
// row parent[r]; empty: a chain).
struct Run {
  uint32_t request = 0;
  std::span<const uint32_t> ids{};
  std::span<const uint8_t> parent{};
};
// What a request keeps of its run: `rows` of them (the row at each depth in `path` where the run was a tree), then
// its next pending id. `defer`: its drafter's stores ride in front of the next call.
struct Keep {
  uint32_t request = 0, rows = 0, next = 0;
  std::span<const uint8_t> path{};
  bool defer = false;
};

// Where an ask's candidates lie on a card once its lists have ended, in memory the host reads: `width` a row, best
// first (a step's id: one). `rows` 0: the ask has none (a commit, a store, a flush). A card holds a share of them
// (`values`: what it ranks them by), holds them whole (no values: every such card agrees), or takes the copy's
// (`takes`: it holds none). The conductor joins the cards' and writes the result to each.
struct Candidates {
  uint32_t rows = 0;
  uint32_t* ids = nullptr;      // [rows][width]: read, then overwritten with the copy's
  uint32_t* values = nullptr;   // [rows][width] fp32 bits; a share of more than one a row gets the copy's back too
  uint32_t width = 1;
  uint32_t* with = nullptr;     // [rows][width]: a column that travels with its candidate (a drafter's base logit)
  uint32_t real = UINT32_MAX;   // ids from here on stand for no candidate: a real one goes before them
  bool takes = false;
  const Candidates* more = nullptr;   // further rows that lie elsewhere (a second pass's), joined the same way
};

}  // namespace mqb::engine
