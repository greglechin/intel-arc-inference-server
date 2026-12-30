// The prefix cache over the server's allocator of fixed pieces. Host only.
//
// A store with room left in its budget whose free memory lies in pieces: a new prompt end with its head image may
// cost one entry, the one whose room it takes, and no more. Then the sizes and the shape of a served run of 16 chats,
// over four rounds and over sixty with chats that come and go: how many entries go for the new ones.
// The sizes are the server's of Qwen3.8-27B on two cards in units of 1 KiB for 1 MiB: a KV block 128, a state 214,
// the head image 1, a piece 2,048.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "check.h"
#include "mqb/mnemosyne/host_pieces.h"
#include "mqb/mnemosyne/prefix_cache.h"

namespace {

using mqb::mnemosyne::PrefixCache;

// `pieces` pieces of `piece` bytes, laid out as the server's pinned pieces are.
struct PieceAlloc : mqb::mnemosyne::HostPieces {
  PieceAlloc(size_t pieces, size_t piece, size_t unit) : mqb::mnemosyne::HostPieces(unit), bytes_(pieces * piece) {
    for (size_t i = 0; i < pieces; ++i) {
      mem_.push_back(static_cast<uint8_t*>(std::malloc(piece)));
      add_piece(mem_.back(), piece);
    }
  }
  ~PieceAlloc() override {
    for (uint8_t* p : mem_) std::free(p);
  }
  size_t held_bytes() const override { return bytes_; }

 private:
  size_t bytes_;
  std::vector<uint8_t*> mem_;
};

constexpr size_t kUnit = 1024;
constexpr uint32_t kBlock = 8;                                   // positions
constexpr size_t kKvPos = 16 * kUnit;                            // a block: 128 units
constexpr size_t kState = 214 * kUnit, kHead = kUnit;
constexpr size_t kPair = kBlock * kKvPos + kState;               // a chat's block and the state at its end: 342 units
constexpr size_t kPiece = 6 * kPair + 100 * kUnit;               // six chats and 100 units over
constexpr size_t kPieces = 3;

std::vector<uint32_t> chat(uint32_t i) {
  std::vector<uint32_t> ids;
  for (uint32_t k = 0; k < kBlock; ++k) ids.push_back(1000 * (i + 1) + k);
  return ids;
}

void fill(const PrefixCache::Slot& slot) {
  if (slot.state) std::memset(slot.state, 0x5A, kState);
  if (slot.head) std::memset(slot.head, 0x3C, kHead);
  for (const PrefixCache::Piece& p : slot.kv) std::memset(p.host, 0x77, (p.end - p.begin) * kKvPos);
}

void test_one_drop_for_one_allocation() {
  PieceAlloc alloc(kPieces, kPiece, kUnit);
  PrefixCache cache(kPieces * kPiece, kState, [](uint32_t n) { return size_t(n) * kKvPos; }, kBlock, alloc, {}, 0,
                    kHead);
  // 18 chats of one block each, a snapshot at the block's end: every piece holds six of them and 100 units
  const uint32_t chats = uint32_t(kPieces * 6);
  for (uint32_t i = 0; i < chats; ++i) {
    const PrefixCache::Slot slot = cache.reserve(chat(i), kBlock, /*is_block_end=*/true);
    CHECK_EQ(slot.entries.size(), size_t{2});
    fill(slot);
    cache.commit(slot);
    cache.release();
  }
  CHECK_EQ(cache.entries(), size_t{2} * chats);
  CHECK_EQ(cache.bytes_used(), chats * kPair);
  // chat 0 goes on by one id; its prompt end is stored with the head image: 214 units of state, 1 of head and 16 of
  // KV. The budget holds them (300 units are free), no free run holds the state.
  std::vector<uint32_t> ids = chat(0);
  ids.push_back(77);
  const size_t before = cache.entries();
  CHECK(cache.bytes_used() + kState + kHead + kKvPos <= cache.budget());
  const PrefixCache::Slot slot = cache.reserve(ids, kBlock + 1, /*is_block_end=*/false, /*head=*/true);
  CHECK(slot.state != nullptr && slot.head != nullptr);
  CHECK_EQ(slot.kv.size(), size_t{1});
  fill(slot);
  cache.commit(slot);
  cache.release();
  const size_t dropped = before + 1 - cache.entries();
  std::printf("prefix cache holes: a prompt end with its head image, 300 units free in pieces: %zu entries dropped "
              "for it\n", dropped);
  CHECK(dropped <= 1);   // the one whose room it takes
}

// A served run's shape: 16 chats of 15,766 to 26,627 ids (here a 64th of the positions: a block is 32, the grid 64),
// a store of 16 pieces. Every round each chat's prompt stores its grid points and its end with the head image, the
// request its end; the next round's prompt is the chat and a new message. The chats' stores alternate, as their
// chunks do in a round.
void test_served_shape(uint32_t kRounds, uint32_t renew, size_t most) {
  constexpr uint32_t kBlk = 32, kGrid = 64, kChats = 16;
  constexpr size_t kPos = 4 * kUnit, kPieceBytes = 2048 * kUnit, kStorePieces = 16;
  PieceAlloc alloc(kStorePieces, kPieceBytes, 64);
  PrefixCache cache(kStorePieces * kPieceBytes, kState, [](uint32_t n) { return size_t(n) * kPos; }, kBlk, alloc, {},
                    0, kHead, kGrid);
  std::vector<std::vector<uint32_t>> ids(kChats);
  std::vector<uint32_t> len(kChats), stored(kChats, 0), born(kChats, 0);
  for (uint32_t c = 0; c < kChats; ++c) len[c] = 246 + c * (416 - 246) / (kChats - 1);
  size_t dropped = 0, for_room = 0, stores = 0, refused = 0;
  const auto store = [&](uint32_t c, uint32_t end, bool head) {
    while (ids[c].size() < end) ids[c].push_back(100000 * (c + 1 + kChats * born[c]) + uint32_t(ids[c].size()));
    const size_t before = cache.entries(), used = cache.bytes_used();
    const size_t blocks = end / kBlk - std::min(end / kBlk, stored[c] / kBlk);
    const size_t need = blocks * kBlk * kPos + kState + (head ? kHead : 0) + (end % kBlk) * kPos;
    const PrefixCache::Slot slot = cache.reserve(ids[c], end, end % kBlk == 0, head);
    if (slot.state) std::memset(slot.state, 0x5A, kState);
    if (slot.head) std::memset(slot.head, 0x3C, kHead);
    for (const PrefixCache::Piece& p : slot.kv) std::memset(p.host, 0x77, (p.end - p.begin) * kPos);
    cache.commit(slot);
    cache.release();
    const size_t gone = before + slot.entries.size() - cache.entries();
    ++stores;
    refused += slot.state == nullptr;
    dropped += gone;
    if (used + need <= cache.budget()) for_room += gone;   // the budget held it
    stored[c] = std::max(stored[c], end);
  };
  for (uint32_t round = 0; round < kRounds; ++round) {
    const size_t dropped0 = dropped, for_room0 = for_room;
    for (uint32_t i = 0; round != 0 && i < renew; ++i) {   // new chats take the place of old ones
      const uint32_t c = (round * renew + i) % kChats;
      ids[c].clear();
      stored[c] = 0;
      ++born[c];
      len[c] = 246 + (c * 7 + round * 13) % (416 - 246);
    }
    for (uint32_t g = kGrid;; g += kGrid) {   // the prompts' grid points, chat after chat
      bool any = false;
      for (uint32_t c = 0; c < kChats; ++c)
        if (g < len[c]) {
          any = true;
          if (g > stored[c]) store(c, g, false);
        }
      if (!any) break;
    }
    for (uint32_t c = 0; c < kChats; ++c) store(c, len[c], true);    // the prompts' ends
    for (uint32_t c = 0; c < kChats; ++c) {                          // the requests' ends, then the next message
      len[c] += 6;
      store(c, len[c], false);
      len[c] += 3;
    }
    if (round < 4 || round + 1 == kRounds)
      std::printf("prefix cache holes: round %u: %zu entries dropped, %zu of them with room in the budget; %.2f of "
                  "%.2f MB used\n", round + 1, dropped - dropped0, for_room - for_room0, cache.bytes_used() / 1e6,
                cache.budget() / 1e6);
  }
  std::printf("prefix cache holes: %u rounds: %zu stores, %zu not stored, %zu entries dropped, %llu of them for room "
              "in the pieces\n", kRounds, stores, refused, dropped,
              static_cast<unsigned long long>(cache.room_drops()));
  CHECK(dropped <= most);
}

}  // namespace

int main() {
  test_one_drop_for_one_allocation();
  test_served_shape(4, 0, 190);     // sixteen chats over four rounds
  test_served_shape(60, 3, 5400);   // sixty rounds, three new chats a round in the place of old ones
  std::printf("prefix_cache_holes_test: ok\n");
  return 0;
}
