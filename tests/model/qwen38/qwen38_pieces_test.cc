// What a save and a restore of one block of 2,048 positions cost the copier on Qwen3.8 with two cards: the commands
// its lists are given for the K/V tensors of model/qwen38/qwen38_pieces.h, at a K/V pool of 278 pages a card (18.66 GB of K/V,
// 9.3 GB a tensor, so that over half of the layers lie past the strided copy's reach). A layer's rows take one
// strided copy below the reach and a plain copy plus a strided one through the slices past it, never one a row;
// one card takes one plain copy a layer. Host only: the lists count, nothing is copied.
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

#include "check.h"
#include "model/qwen38/desc.h"
#include "model/qwen38/qwen38_pieces.h"
#include "model/qwen38/buffer_sizes.h"
#include "mqb/mnemosyne/kv_form.h"
#include "mqb/mnemosyne/mqb_copier.h"
#include "mqb/mnemosyne/mqb_mnemosyne.h"

namespace {

struct Counts {
  size_t plain = 0, strided = 0, waits = 0;
};
struct CountList final : mqb::mnemosyne::CopyList {
  Counts& n;
  explicit CountList(Counts& counts) : n(counts) {}
  void copy(void*, const void*, size_t) override { ++n.plain; }
  void copy_rows(void*, size_t, const void*, size_t, size_t, size_t) override { ++n.strided; }
  void zero(void*, size_t) override {}
  bool done() override { return true; }
  void wait() override { ++n.waits; }
  using mqb::mnemosyne::CopyList::wait;
  uint8_t* slices() override { return reinterpret_cast<uint8_t*>(uintptr_t(1) << 40); }
  size_t slice_bytes() override { return size_t(8) << 20; }
};

Counts block(uint32_t cards, bool load) {
  constexpr uint32_t kPages = 278;
  const model::ModelDesc& one = model::qwen38();
  const model::ModelDesc& d = cards == 1 ? one : model::tp_card_desc(one);
  const model::q38::KvLayout lay = model::q38::kv_layout(kPages * mqb::mnemosyne::kKvPage, d, d.fa_layers, mqb::mnemosyne::KvCache::Bf16);
  // the pool's last page: every layer's rows there lie furthest into the allocation
  const std::vector<uint32_t> pages{kPages - 1};
  std::vector<mqb::mnemosyne::CopyPiece> pieces;
  for (uint32_t r = 0; r < cards; ++r) {   // addresses only: the lists count
    const model::q38::pieces::KvMemory main{reinterpret_cast<uint8_t*>(uintptr_t(1 + 4 * r) << 36),
                                         reinterpret_cast<uint8_t*>(uintptr_t(3 + 4 * r) << 36), &lay};
    mqb::speculation::kv_pieces({r, cards}, model::q38::pieces::kv_tensors(main, {}), 0, mqb::mnemosyne::kKvPage, pages, load, pieces);
  }
  Counts n;
  mqb::mnemosyne::MQBCopier copier(cards, 1, [&](uint32_t, mqb::mnemosyne::MQBCopier::Kind) {
    return std::unique_ptr<mqb::mnemosyne::CopyList>(std::make_unique<CountList>(n));
  });
  copier.save_beside(true);
  copier.restore_beside(true);
  static uint8_t host;   // never read: the lists count
  if (load) copier.restore(0, pieces, &host);
  else copier.save(0, /*state=*/false, pieces, &host);
  CHECK_EQ(n.waits, size_t(0));   // nothing stops the caller
  return n;
}

}  // namespace

int main() {
  const uint32_t layers = model::qwen38().fa_layers;
  for (const bool load : {false, true}) {
    const Counts one = block(1, load), two = block(2, load);
    // one card: a layer's rows are one run of bytes, K and V
    CHECK_EQ(one.plain, size_t(2) * layers);
    CHECK_EQ(one.strided, size_t(0));
    // two cards: each card's half rows of a layer are one strided copy, K and V, on both cards; the layers past the
    // reach add one plain copy between the card and its slices (2,048 rows of 1,024 bytes are one slice)
    CHECK_EQ(two.strided, size_t(2) * 2 * layers);
    CHECK(two.plain > 0 && two.plain < size_t(2) * 2 * layers);
    std::printf("qwen38 pieces: a block of 2,048 positions %s host memory: one card %zu copies, two cards %zu strided "
                "and %zu plain (%zu a card)\n",
                load ? "from" : "to", one.plain, two.strided, two.plain, (two.strided + two.plain) / 2);
  }
  std::printf("qwen38_pieces_test: ok\n");
  return 0;
}
