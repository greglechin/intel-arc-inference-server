#pragma once
// One card's lines resolved against a checkpoint: every buffer's size, its part of every tensor and where each lies. A
// plan makes the table and asks it for bytes; the start makes the same one and loads it (load.h). Making it reads the
// files' headers only, and a checkpoint that does not fit it is refused here, by the tensor's name.
#include <array>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "mqb/loader/checkpoint.h"
#include "mqb/loader/line.h"
#include "mqb/loader/pack.h"

namespace mqb::loader {

// By a group's number and an item's: 1 where the item lies on the card.
struct Residence {
  std::span<const uint8_t> on_card;
  uint32_t items = 0;
  bool here(uint32_t number, uint32_t item) const { return on_card[size_t(number) * items + item] != 0; }
};

// A line of one card: what fills one part of one slot.
struct Fill {
  struct Part {   // of one item: its tensors, null where the encoding has none there
    std::array<const TensorInfo*, 3> tensor{};
    std::array<size_t, 3> at{};   // bytes into each
    Source shape;                 // all but the addresses
  };
  Slot* slot = nullptr;
  Slot* aside = nullptr;
  std::string name;                   // the tensors, as the table has them
  const Packer* packer = nullptr;     // null: made
  Way way{};
  std::vector<Part> parts;            // [items][parts]
  uint32_t parts_each = 1;
  std::vector<Row> rows;
  uint32_t k0 = 0, K = 0;
  std::array<size_t, 3> bytes{};      // an item's planes
  std::array<size_t, 3> at{}, aside_at{};   // where the planes lie in the slot's allocation of `plane`
  bool stacked = false;               // every plane lies in the slot's first allocation, one behind the other
  uint32_t items = 1;
  std::vector<uint32_t> on_card, off_card;  // the items' numbers, in order
  const Fill* of = nullptr;           // a head's packed bytes it is made of
  bool kept = false;                  // another line is made of its bytes
  std::function<void(std::span<std::byte>)> made;
  std::vector<const TensorInfo*> reads;     // the tensors `made` reads

  uint32_t N() const { return uint32_t(rows.size()); }
  std::span<const Part> of_item(uint32_t item) const { return {parts.data() + size_t(item) * parts_each, parts_each}; }
  size_t plane_bytes() const { return bytes[0] + bytes[1] + bytes[2]; }
  std::string key() const;            // everything its bytes follow from, as text
};

class Table {
 public:
  // `checkpoint` null: a table of sizes alone, each line in the first way it takes.
  Table(std::shared_ptr<const Checkpoint> checkpoint, Share share);
  // A release's names to the table's, before any line.
  void rename(const std::function<std::string(std::string_view)>& canon);
  // Tensors no line takes, by a pattern with '*'s over the table's names, and why (a line of the start's report).
  void skip(std::string pattern, std::string why);

  template <class G, class D, size_t n>
  void add(G& group, const std::array<Line<G, D>, n>& lines, const D& d, uint32_t number = 0,
           const Residence* residence = nullptr) {
    for (const Line<G, D>& l : lines) {
      if (l.when && !l.when(d)) continue;
      Ask a{.slot = &(group.*l.to), .behind = l.behind, .from = l.from, .ways = l.ways, .split = l.split, .fuse = l.fuse,
            .place = l.place, .align = l.align, .number = number, .residence = l.aside ? residence : nullptr};
      if (l.aside) a.aside = &(group.*l.aside);
      if (l.of) a.of = &(group.*l.of);
      if (l.dims) a.dims = l.dims(d);
      if (l.cut) a.cut = l.cut(d, share_, number);
      if (l.made) {
        a.made_bytes = l.bytes_of(d);
        a.made = [d, made = l.made](const Named& of, std::span<std::byte> to) { made(d, of, to); };
        if (l.reads) a.reads = l.reads(d);
      }
      put(std::move(a));
    }
  }
  // Throws unless every tensor of the checkpoint is a line's or skipped, and none a computed weight reads is skipped.
  void close();
  static inline std::function<void(Table&)> closed;   // a test's look at every table a plan makes

  size_t bytes(Place place) const;
  // Every line's own place in its slot, by the first tensor it names; once the slots have their memory.
  struct Placed {
    void* at = nullptr;
    void* scales = nullptr;
    size_t bytes = 0;
    uint32_t K = 0, N = 0;
    Way way{};
  };
  std::map<std::string, Placed> places() const;

  bool has_files() const { return checkpoint_ != nullptr; }
  const Checkpoint& checkpoint() const { return *checkpoint_; }
  Share share() const { return share_; }
  std::deque<Fill>& fills() { return fills_; }
  const std::deque<Fill>& fills() const { return fills_; }
  const std::vector<Slot*>& slots() const { return slots_; }   // in the lines' order
  struct Skipped {
    std::string why;
    size_t tensors = 0;
  };
  const std::map<std::string, Skipped>& skipped() const { return skipped_; }   // by pattern
  size_t taken() const { return taken_.size(); }

 private:
  struct Ask {
    Slot* slot = nullptr;
    Slot* aside = nullptr;
    Slot* of = nullptr;
    bool behind = false;
    std::string_view from{};
    std::span<const Way> ways{};
    Split split{};
    Fuse fuse{};
    Place place{};
    uint32_t align = 4, number = 0;
    const Residence* residence = nullptr;
    Dims dims{};
    std::optional<Cut> cut{};
    size_t made_bytes = 0;
    std::function<void(const Named&, std::span<std::byte>)> made{};
    std::vector<std::string> reads{};
  };
  void put(Ask ask);
  void place(Fill& f, const Ask& ask);
  const TensorInfo* find(const std::string& name);              // marks it taken
  const TensorInfo& need(const std::string& name);
  bool has(const Way& way, const std::string& base, uint32_t K) const;
  Fill::Part part(const Way& way, const std::string& base, uint32_t K, uint32_t N, uint32_t items);
  [[noreturn]] void refuse(const std::string& what) const;

  std::shared_ptr<const Checkpoint> checkpoint_;
  Share share_;
  std::map<std::string, std::pair<std::string, const TensorInfo*>, std::less<>> names_;   // the table's -> the file's
  std::set<std::string, std::less<>> taken_;
  std::set<std::string, std::less<>> computed_from_;   // what the computed weights read
  std::map<std::string, Skipped> skipped_;
  std::deque<Fill> fills_;   // a line made of another points at it
  std::vector<Slot*> slots_;
};

}  // namespace mqb::loader
