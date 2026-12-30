#pragma once
// The prefix cache's host memory as pieces: an allocation lies in a row inside one piece, at the first free run
// that holds it, and a free joins the free runs beside it. The layout also answers whether an allocation would find
// room once some others were freed (fits_without), so that the cache drops the one entry whose room serves and not
// entry after entry until a run is long enough.
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <map>
#include <span>
#include <utility>
#include <vector>

#include "mqb/mnemosyne/prefix_cache.h"

namespace mqb::mnemosyne {

// Offsets only: which bytes of which piece an allocation takes.
class PieceLayout {
 public:
  static constexpr size_t kNone = SIZE_MAX;
  struct At {
    size_t piece = kNone, off = 0;
  };
  explicit PieceLayout(size_t unit) : unit_(unit) {}
  size_t add(size_t bytes) {
    pieces_.push_back({true, {{0, bytes}}, 0});
    return pieces_.size() - 1;
  }
  void remove(size_t piece) { pieces_.at(piece).present = false; }   // one without allocations
  void restore(size_t piece) { pieces_.at(piece).present = true; }
  size_t live(size_t piece) const { return pieces_.at(piece).live; }

  At alloc(size_t bytes) {
    const size_t n = round(bytes);
    for (size_t i = 0; i < pieces_.size(); ++i) {
      Piece& p = pieces_[i];
      if (!p.present) continue;
      for (auto run = p.free.begin(); run != p.free.end(); ++run) {
        if (run->second < n) continue;
        const size_t off = run->first, len = run->second;
        p.free.erase(run);
        if (len > n) p.free[off + n] = len - n;
        ++p.live;
        return {i, off};
      }
    }
    return {};
  }
  void free(At at, size_t bytes) {
    Piece& p = pieces_.at(at.piece);
    size_t off = at.off, len = round(bytes);
    auto next = p.free.lower_bound(off);
    if (next != p.free.end() && next->first == off + len) {
      len += next->second;
      next = p.free.erase(next);
    }
    if (next != p.free.begin()) {
      const auto prev = std::prev(next);
      if (prev->first + prev->second == off) {
        off = prev->first;
        len += prev->second;
        p.free.erase(prev);
      }
    }
    p.free[off] = len;
    --p.live;
  }
  // Whether alloc(bytes) finds room once the allocations `gone` (place, size) are freed.
  bool fits_without(size_t bytes, std::span<const std::pair<At, size_t>> gone) const {
    PieceLayout then = *this;
    for (const auto& [at, n] : gone) then.free(at, n);
    return then.alloc(bytes).piece != kNone;
  }

 private:
  struct Piece {
    bool present = true;
    std::map<size_t, size_t> free;   // offset -> length, runs that touch joined
    size_t live = 0;                 // its allocations
  };
  size_t round(size_t bytes) const { return (bytes + unit_ - 1) / unit_ * unit_; }
  size_t unit_;
  std::vector<Piece> pieces_;
};

// A HostAlloc over pieces of memory its owner brings, laid out by PieceLayout.
class HostPieces : public HostAlloc {
 public:
  explicit HostPieces(size_t unit) : layout_(unit) {}
  void* alloc(size_t bytes) override {
    const PieceLayout::At at = layout_.alloc(bytes);
    return at.piece == PieceLayout::kNone ? nullptr : base_[at.piece].first + at.off;
  }
  void free(void* p, size_t bytes) override { layout_.free(at(p), bytes); }
  bool fits_without(size_t bytes, std::span<const Held> gone) override {
    std::vector<std::pair<PieceLayout::At, size_t>> places;
    for (const Held& h : gone) places.emplace_back(at(h.p), h.bytes);
    return layout_.fits_without(bytes, places);
  }
  size_t regions() const override { return base_.size(); }
  size_t region_of(const void* p) const override { return at(p).piece; }
  size_t region_live(size_t r) const override { return layout_.live(r); }
  size_t region_bytes(size_t r) const override { return base_[r].first ? base_[r].second : 0; }

 protected:
  void add_piece(uint8_t* base, size_t bytes) {
    base_.emplace_back(base, bytes);
    layout_.add(bytes);
  }
  void drop_piece(size_t r) {   // one without allocations: its memory leaves
    base_[r].first = nullptr;
    layout_.remove(r);
  }
  void put_piece(size_t r, uint8_t* base) {
    base_[r].first = base;
    layout_.restore(r);
  }

 private:
  PieceLayout::At at(const void* p) const {
    const auto* q = static_cast<const uint8_t*>(p);
    size_t i = 0;
    while (!base_[i].first || q < base_[i].first || q >= base_[i].first + base_[i].second) ++i;
    return {i, size_t(q - base_[i].first)};
  }
  PieceLayout layout_;
  std::vector<std::pair<uint8_t*, size_t>> base_;   // a piece's memory (null: given back) and its size
};

}  // namespace mqb::mnemosyne
