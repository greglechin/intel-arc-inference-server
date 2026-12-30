#pragma once
// --weights-cache DIR: a load's packed buffers kept on disk, so a later load of the same checkpoint on as many cards reads
// them instead of packing. An entry is a folder `<DIR>/<checkpoint>-<cards>-<16 hex digits>`: `key.txt` (all its bytes
// follow from, as text; the digits are its hash), a file a card (`card-<r>.bin`, each buffer's planes in the table's
// order, an item at its number whatever lies on the card) and `complete`, written last. Not kept: what is computed for
// this start (a rotary table). An entry of the same checkpoint and number of cards with another key is removed.
#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <vector>

#include "mqb/loader/table.h"

namespace mqb::loader {

class Cache {
 public:
  Cache(const std::string& dir, std::span<Table* const> cards);   // `dir` empty: off
  ~Cache();
  Cache(const Cache&) = delete("owns the entry's files");
  Cache& operator=(const Cache&) = delete("owns the entry's files");

  bool hit() const { return hit_; }
  bool writes() const { return !path_.empty() && !hit_; }
  const std::string& path() const { return path_; }
  size_t bytes() const { return bytes_; }
  const std::string& note() const { return note_; }    // why nothing is written, where nothing is

  // Any thread. `at` counts from the start of the fill's plane, items one behind the other.
  void write(uint32_t card, const Fill& fill, uint32_t plane, size_t at, const void* from, size_t bytes);
  void read(uint32_t card, const Fill& fill, uint32_t plane, size_t at, void* to, size_t bytes) const;
  void finish();   // everything is written: the entry counts from now on

 private:
  std::string path_, note_;
  bool hit_ = false;
  size_t bytes_ = 0;
  std::vector<int> files_;                                // a card each
  std::vector<std::map<const Fill*, Planes>> places_;     // by card
};

}  // namespace mqb::loader
