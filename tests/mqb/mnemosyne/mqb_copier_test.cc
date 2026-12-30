// mqb::mnemosyne::MQBCopier over lists that record what they are asked and copy only when they are waited for or asked often
// enough: a restore's bytes arrive beside the steps and its `after` runs once, when all of them have; no byte is read
// on a card before it has arrived; a save's image is not complete before its copies have ended; the strides of two
// cards interleave in one image; a save's `after` runs once, behind its own copies; rows past a strided copy's reach pass through the card's slices, a slice a copy
// where they lie together, with no wait for another list; a prompt pass's hook takes the rows on its own list and
// its stagings keep their states; a failed copy leaves the slot not restored, with no `after`. Host only.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "mqb/mnemosyne/mqb_copier.h"

namespace {

using mqb::mnemosyne::CopyList;
using mqb::mnemosyne::CopyPiece;
using mqb::mnemosyne::MQBCopier;

// A list that runs its copies in order when waited for, or at the `asks`-th done() since the last one. A mark is the
// count of copies appended when it was closed: asked for, the list runs up to it and no further.
struct MockList final : CopyList {
  std::vector<std::function<void()>> pending;
  uint64_t ran = 0;   // copies run so far
  std::vector<std::string>* log = nullptr;
  std::string name;
  uint32_t asked = 0, asks = 3, waits = 0;
  bool fails = false;
  std::vector<uint8_t> via;
  void add(std::function<void()> f, const char* what) {
    pending.push_back(std::move(f));
    if (log) log->push_back(name + " " + what);
  }
  void copy(void* dst, const void* src, size_t bytes) override {
    add([=] { std::memcpy(dst, src, bytes); }, "copy");
  }
  void copy_rows(void* dst, size_t dst_pitch, const void* src, size_t src_pitch, size_t width, size_t rows) override {
    add([=] {
      auto* to = static_cast<uint8_t*>(dst);
      const auto* from = static_cast<const uint8_t*>(src);
      for (size_t r = 0; r < rows; ++r) std::memcpy(to + r * dst_pitch, from + r * src_pitch, width);
    }, "rows");
  }
  void zero(void* dst, size_t bytes) override {
    add([=] { std::memset(dst, 0, bytes); }, "zero");
  }
  void run(uint64_t upto = CopyList::kWhole) {
    asked = 0;
    const size_t n = size_t(std::min<uint64_t>(upto - std::min(upto, ran), pending.size()));
    const std::vector<std::function<void()>> now(pending.begin(), pending.begin() + n);
    pending.erase(pending.begin(), pending.begin() + n);
    ran += n;
    for (const auto& f : now) f();
    if (std::exchange(fails, false)) throw std::runtime_error("mock: a copy failed");
  }
  uint64_t mark_close() override { return ran + pending.size(); }
  bool reached(uint64_t mark) override {
    if (mark > ran && ++asked < asks) return false;
    run(mark);
    return true;
  }
  void wait_mark(uint64_t mark) override {
    waits += mark > ran;
    run(mark);
  }
  bool done() override {
    if (!pending.empty() && ++asked < asks) return false;
    run();
    return true;
  }
  void wait() override {
    waits += !pending.empty();
    run();
  }
  using CopyList::wait;
  uint8_t* slices() override { return via.empty() ? nullptr : via.data(); }
  size_t slice_bytes() override { return via.size(); }
};

struct Rig {
  std::vector<std::string> log;
  std::vector<MockList*> lists;   // [card x kind], as the copier made them
  std::unique_ptr<MQBCopier> copier;
  Rig(uint32_t cards, uint32_t slots, size_t slice_bytes = 0) : lists(size_t(cards) * MQBCopier::kKinds, nullptr) {
    copier = std::make_unique<MQBCopier>(cards, slots, [this, slice_bytes](uint32_t card, MQBCopier::Kind k) {
      auto l = std::make_unique<MockList>();
      l->log = &log;
      l->name = std::to_string(card) + "/" + std::to_string(int(k));
      l->via.resize(slice_bytes);
      lists[size_t(card) * MQBCopier::kKinds + size_t(k)] = l.get();
      return std::unique_ptr<CopyList>(std::move(l));
    });
    copier->save_beside(true);
    copier->restore_beside(true);
  }
  MockList* list(uint32_t card, MQBCopier::Kind k) { return lists[size_t(card) * MQBCopier::kKinds + size_t(k)]; }
};

std::vector<uint8_t> bytes(size_t n, uint8_t from) {
  std::vector<uint8_t> v(n);
  std::iota(v.begin(), v.end(), from);
  return v;
}

// A state of two runs and a zeroed range, then a run of rows: nothing is on the card before the lists have run, and
// the `after`s run once, after the last byte.
void test_restore() {
  Rig r(1, 2);
  std::vector<uint8_t> card(256, 0xEE), image = bytes(96, 1);
  int after = 0;
  const std::vector<CopyPiece> state = {{0, card.data(), 0, 32}, {0, card.data() + 64, 32, 16},
                                        {.card = 0, .dev = card.data() + 100, .row_bytes = 20, .zero = true}};
  r.copier->restore(1, state, image.data(), [&] {
    CHECK(card[0] == 1 && card[64] == 33 && card[100] == 0 && card[200] == 81);   // every copy of the restore landed
    ++after;
  });
  const std::vector<CopyPiece> rows = {{0, card.data() + 200, 80, 16}};
  r.copier->restore(1, rows, image.data());
  CHECK(r.copier->restoring(1) && !r.copier->restoring(0));
  CHECK(r.copier->restored(0));    // another slot is not held up
  CHECK(card[0] == 0xEE);          // nothing arrived yet: the copies run beside
  CHECK(!r.copier->restored(1));
  CHECK(!r.copier->restored(1));
  CHECK_EQ(after, 0);
  CHECK(r.copier->restored(1));    // the list's third ask: the copies have ended
  CHECK_EQ(after, 1);
  CHECK(card[31] == 32 && card[32] == 0xEE && card[79] == 48 && card[119] == 0 && card[120] == 0xEE && card[215] == 96);
  CHECK(r.copier->restored(1) && !r.copier->restoring(1));
  CHECK_EQ(after, 1);
  // waited for: the same, at once
  std::fill(card.begin(), card.end(), 0xEE);
  r.copier->restore(0, state, image.data(), [&] { ++after; });
  r.copier->restore_wait(0);
  CHECK_EQ(after, 2);
  CHECK(card[0] == 1 && !r.copier->restoring(0));
  CHECK_EQ(r.list(0, MQBCopier::Kind::Restore)->waits, 1u);
  // not beside (a tool's way): the call returns with the copies ended and the after run
  r.copier->save_beside(false);
  r.copier->restore_beside(false);
  std::fill(card.begin(), card.end(), 0xEE);
  r.copier->restore(0, state, image.data(), [&] { ++after; });
  CHECK(card[0] == 1 && after == 3 && !r.copier->restoring(0));
  std::vector<uint8_t> out(96, 0);
  r.copier->save(0, true, state, out.data());
  CHECK(out[0] == 1 && out[47] == 48 && !r.copier->saving(0));
  std::printf("restore: the copies ran beside, nothing was on the card before them, the after ran once\n");
}

// Two slots' restores on one card's list: each has ended when its own copies have, whatever stands behind them, and
// a mark adds no copy to the list.
void test_marks() {
  Rig r(1, 2);
  std::vector<uint8_t> card(64, 0xEE), image = bytes(48, 1);
  int after0 = 0, after1 = 0;
  const std::vector<CopyPiece> first{{.card = 0, .dev = card.data(), .at = 0, .row_bytes = 16},
                                     {.card = 0, .dev = card.data() + 16, .at = 16, .row_bytes = 16}};
  const std::vector<CopyPiece> second{{.card = 0, .dev = card.data() + 32, .at = 32, .row_bytes = 16}};
  r.copier->restore(0, first, image.data(), [&] { ++after0; });
  r.copier->restore(1, second, image.data(), [&] { ++after1; });
  MockList& l = *r.list(0, MQBCopier::Kind::Restore);
  CHECK_EQ(l.pending.size(), size_t(3));
  CHECK_EQ(r.log.size(), size_t(3));
  r.copier->restore_wait(0);   // the first slot's two copies, not the second's
  CHECK_EQ(after0, 1);
  CHECK_EQ(after1, 0);
  CHECK_EQ(l.pending.size(), size_t(1));
  CHECK(std::memcmp(card.data(), image.data(), 32) == 0);
  CHECK_EQ(card[32], uint8_t(0xEE));
  CHECK(!r.copier->restoring(0) && r.copier->restoring(1));
  // the second slot's turn: a restore of the first behind it is not waited for
  r.copier->restore(0, first, image.data(), [&] { ++after0; });
  l.asks = 1;
  CHECK(r.copier->restored(1));
  CHECK_EQ(after1, 1);
  CHECK_EQ(l.pending.size(), size_t(2));
  CHECK_EQ(card[32], image[32]);
  CHECK_EQ(after0, 1);
  r.copier->restore_wait(0);
  CHECK_EQ(after0, 2);
  CHECK(l.pending.empty());
}

// Two cards whose halves of a row interleave in the image: saved and restored through strides, and the rows past the
// strided copy's reach through each card's slices, a few rows a slice.
void test_strides_and_slices() {
  constexpr size_t kRows = 10, kHalf = 6, kPitch = 16;   // on a card a row every 16 bytes, 6 of them the row's half
  Rig r(2, 1, /*slice_bytes=*/3 * kHalf);
  std::vector<uint8_t> dev[2] = {std::vector<uint8_t>(kRows * kPitch), std::vector<uint8_t>(kRows * kPitch)};
  for (size_t c = 0; c < 2; ++c)
    for (size_t i = 0; i < dev[c].size(); ++i) dev[c][i] = uint8_t(17 * (c + 1) + i);
  for (const bool far : {false, true}) {   // the second time as rows that end past the strided copy's reach
    std::vector<uint8_t> image(kRows * 2 * kHalf, 0);
    std::vector<CopyPiece> pieces;
    for (uint32_t c = 0; c < 2; ++c)
      pieces.push_back({.card = c, .dev = dev[c].data(), .at = c * kHalf, .row_bytes = kHalf, .count = kRows,
                        .dev_pitch = kPitch, .host_pitch = 2 * kHalf,
                        .dev_end = far ? mqb::mnemosyne::kCopyRowsReach + 1 : 0});
    r.copier->save(0, /*state=*/false, pieces, image.data());
    CHECK(r.copier->saving(0));
    CHECK(image[0] == 0);   // the image is not complete before the copies have ended
    r.copier->save_wait();
    CHECK(!r.copier->saving(0));
    for (size_t row = 0; row < kRows; ++row)
      for (size_t c = 0; c < 2; ++c)
        CHECK(std::memcmp(&image[row * 2 * kHalf + c * kHalf], &dev[c][row * kPitch], kHalf) == 0);
    const std::vector<uint8_t> blank(kRows * kPitch, 0xEE);
    std::vector<uint8_t> back[2] = {blank, blank};
    for (uint32_t c = 0; c < 2; ++c) pieces[c].dev = back[c].data();
    r.copier->restore(0, pieces, image.data());
    r.copier->restore_wait(0);
    for (size_t row = 0; row < kRows; ++row)
      for (size_t c = 0; c < 2; ++c) {
        CHECK(std::memcmp(&back[c][row * kPitch], &dev[c][row * kPitch], kHalf) == 0);
        CHECK(back[c][row * kPitch + kHalf] == 0xEE);   // between the rows nothing was written
      }
  }
  std::printf("strides: two cards' halves interleave in one image both ways, directly and through the cards' slices\n");
}

// A slot's state is waited for by itself; the rows run on until every save is asked for. Inside a hook the saves go
// to the pass's list; a state saved in a hook has left its staging when the hook closes, unless the pass keeps it.
void test_saves() {
  Rig r(1, 2);
  std::vector<uint8_t> card = bytes(64, 5), image(64, 0);
  const std::vector<CopyPiece> state = {{0, card.data(), 0, 16}}, rows = {{0, card.data() + 16, 16, 32}};
  r.copier->save(0, true, state, image.data());
  r.copier->save(0, false, rows, image.data());
  r.copier->state_wait(1);   // another slot's call waits for nothing
  CHECK(image[0] == 0);
  r.copier->state_wait(0);   // the slot's next call: its state's copy has ended, its rows' runs on
  CHECK(image[0] == 5 && image[16] == 0);
  CHECK(!r.copier->saved());
  while (!r.copier->saved()) {
  }
  CHECK(image[16] == 21 && image[47] == 52);
  CHECK(!r.copier->saving(0));

  // a hook with the pass's own list: the rows go there and the pass waits for them; the state is read as it lies on
  // the card, which the pass's next chunk rewrites, so its copies have ended when the hook closes
  MockList pass;
  pass.name = "pass";
  std::fill(image.begin(), image.end(), 0);
  r.copier->hook_open(0, &pass);
  CHECK(r.copier->in_hook(0));
  r.copier->save(1, true, state, image.data());
  r.copier->save(1, false, rows, image.data());
  CHECK(image[0] == 0 && image[16] == 0);
  r.copier->hook_close(0);
  CHECK(!r.copier->in_hook(0) && !r.copier->saving(1));
  CHECK(image[0] == 5 && image[16] == 0);
  CHECK_EQ(pass.pending.size(), size_t(1));
  pass.wait();
  CHECK(image[16] == 21 && image[47] == 52 && r.copier->saved());
  // a hook without one: the rows on the copier's list for hooks, beside the next chunks
  std::fill(image.begin(), image.end(), 0);
  r.copier->hook_open(0);
  r.copier->save(1, false, rows, image.data());
  r.copier->hook_close(0);
  CHECK(image[16] == 0 && !r.copier->saving(1) && !r.copier->saved());
  r.copier->hook_wait();
  CHECK(image[16] == 21 && image[47] == 52 && r.copier->saved());
  // a caller that has not asked for saves beside reads the image right after the call, in a hook as outside one
  r.copier->save_beside(false);
  for (const bool hook : {false, true}) {
    std::fill(image.begin(), image.end(), 0);
    if (hook) r.copier->hook_open(0);
    r.copier->save(1, true, state, image.data());
    CHECK(image[0] == 5);
    r.copier->save(1, false, rows, image.data());
    CHECK(image[16] == 21 && image[47] == 52);
    if (hook) r.copier->hook_close(0);
  }
  r.copier->save_beside(true);
  std::printf("saves: a state waited for alone, rows until every save is asked for, a hook's saves on the pass's list "
              "or the copier's own for hooks\n");
}

// Saves by number: those asked about have ended while others run, started before them or behind.
void test_save_numbers() {
  Rig r(2, 2);
  std::vector<uint8_t> card = bytes(64, 5), image(64, 0);
  const std::vector<CopyPiece> first = {{0, card.data(), 0, 16}}, second = {{1, card.data() + 16, 16, 16}};
  const auto rows = [&](uint32_t c) { return r.list(c, MQBCopier::Kind::Rows); };
  for (const uint32_t runs : {1u, 0u}) {   // the card whose copies go on
    std::ranges::fill(image, 0);
    const uint64_t before = r.copier->saves();
    CHECK(r.copier->saved(0, before));
    r.copier->save(0, false, first, image.data());
    const uint64_t one = r.copier->saves();
    r.copier->save(1, false, second, image.data());
    const uint64_t two = r.copier->saves();
    CHECK(before < one && one < two);
    rows(runs)->asks = 100;
    rows(1 - runs)->wait();
    CHECK_EQ(r.copier->saved(before, one), runs == 1);
    CHECK_EQ(r.copier->saved(one, two), runs == 0);
    CHECK(!r.copier->saved(before, two) && !r.copier->saved());
    r.copier->save_wait();
    CHECK(r.copier->saved(before, two) && image[0] == 5 && image[16] == 21);
    rows(runs)->asks = 3;
  }
  std::printf("saves by number: some have ended while others run, started before them or behind\n");
}

// A save's `after`: once, after its last byte, in the slot's next state_wait, in the ask that says every save has
// ended, or before the call returns where saves do not run beside; it may write the image. Never after a failed copy.
void test_save_after() {
  Rig r(2, 2);
  std::vector<uint8_t> card = bytes(64, 5), image(64, 0), other(16, 0);
  int state_after = 0, rows_after = 0;
  const std::vector<CopyPiece> state = {{0, card.data(), 0, 16}, {1, card.data() + 16, 16, 16}},
                               rows = {{0, card.data() + 32, 0, 16}};
  r.copier->save(0, true, state, image.data(), [&] {
    CHECK(image[0] == 5 && image[31] == 36);   // both cards' parts have landed
    image[31] = 0;                             // a word no card has
    ++state_after;
  });
  r.copier->save(1, false, rows, other.data(), [&] {
    CHECK(other[0] == 37);
    ++rows_after;
  });
  CHECK(!r.copier->saved());
  CHECK(state_after == 0 && rows_after == 0);
  r.copier->state_wait(0);   // the state's; the other slot's rows run on
  CHECK(state_after == 1 && rows_after == 0 && image[31] == 0);
  while (!r.copier->saved()) {
  }
  CHECK(state_after == 1 && rows_after == 1);
  r.copier->save_wait();
  CHECK(state_after == 1 && rows_after == 1);
  // in a hook, a state as it lies on the cards: when both cards' hooks have closed
  r.copier->hook_open(0);
  r.copier->hook_open(1);
  r.copier->save(0, true, state, image.data(), [&] { ++state_after; });
  r.copier->hook_close(0);
  CHECK_EQ(state_after, 1);
  r.copier->hook_close(1);
  CHECK_EQ(state_after, 2);
  r.copier->save_beside(false);
  r.copier->save(0, true, state, image.data(), [&] { ++state_after; });
  CHECK_EQ(state_after, 3);
  r.copier->save_beside(true);
  r.copier->save(0, true, state, image.data(), [&] { ++state_after; });
  r.list(1, MQBCopier::Kind::State)->fails = true;
  bool threw = false;
  try {
    r.copier->save_wait();
  } catch (const std::runtime_error&) {
    threw = true;
  }
  r.copier->save_wait();
  CHECK(threw && state_after == 3);
  std::printf("a save's after: once, behind its own copies, never behind a failed one\n");
}

// A pass with three snapshot points and two stagings it writes in turn, the copies landing late: each point's image
// holds its own position, because the copier gives a staging out again only when its last save has read it - and the
// saves still ran beside the pass. An image of a point inside a pass is held back the same way, and only it.
void test_stagings() {
  Rig r(1, 2);
  std::vector<uint8_t> shadow[2] = {std::vector<uint8_t>(32), std::vector<uint8_t>(32)}, image[3];
  for (uint32_t h = 0; h < 3; ++h) {
    uint8_t* const sh = r.copier->staging(shadow[h % 2].data(), 32);
    if (h == 2) CHECK(image[0][0] == 10);   // point 0's image has landed before its staging is written again
    std::fill(sh, sh + 32, uint8_t(10 + h));   // the pass writes the point's state into its staging
    image[h].assign(32, 0);
    const std::vector<CopyPiece> state = {{0, sh, 0, 32}};
    r.copier->hook_open(0);
    r.copier->save(0, true, state, image[h].data());
    r.copier->hook_close(0);
    if (h < 2) CHECK(image[h][0] == 0);   // beside the pass's next chunk
  }
  r.copier->hook_wait();
  for (uint32_t h = 0; h < 3; ++h)
    CHECK(std::ranges::all_of(image[h], [&](uint8_t b) { return b == 10 + h; }));

  std::vector<uint8_t> card = bytes(64, 5), rows_image(64, 0), point(16, 0), at_point(16, 3);
  const std::vector<CopyPiece> rows = {{0, card.data() + 16, 16, 32}};
  r.copier->save(1, false, rows, rows_image.data());   // a leaving chat's rows run
  uint8_t* const img = r.copier->staging(at_point.data(), 16);   // nothing reads the image: nothing is waited for
  CHECK(rows_image[16] == 0);
  CHECK_EQ(r.list(0, MQBCopier::Kind::Rows)->waits, 0u);
  const std::vector<CopyPiece> pieces = {{0, img, 0, 16}};
  r.copier->save_image(0, pieces, point.data());
  CHECK(point[0] == 0);
  (void)r.copier->staging(at_point.data(), 16);   // before the pass writes the slot's next image
  CHECK(point[0] == 3 && r.list(0, MQBCopier::Kind::Rows)->waits == 1);
  // the part of a point's image that still lies in the slot's state: the slot's next call waits for it, and so does the
  // pass before it writes there; the slot's other pieces of the image hold nothing up
  std::vector<uint8_t> state(16, 6), split(32, 0);
  const std::vector<CopyPiece> both = {{0, img, 0, 16},
                                       {.card = 0, .dev = state.data(), .at = 16, .row_bytes = 16, .rewritten = true}};
  r.copier->save_image(0, both, split.data());
  CHECK(split[0] == 0 && split[16] == 0);
  r.copier->state_wait(0);
  CHECK(split[0] == 0 && split[16] == 6);
  r.copier->save_image(0, both, split.data());
  split[16] = 0;
  (void)r.copier->staging(state.data(), 16);
  CHECK(split[16] == 6);
  // rows a pass copied aside in a hook (a head's last row) are held back the same way, on the hooks' list for rows
  std::vector<uint8_t> aside(8, 1), row_image[2] = {std::vector<uint8_t>(8, 0), std::vector<uint8_t>(8, 0)};
  for (uint32_t h = 0; h < 2; ++h) {
    uint8_t* const st = r.copier->staging(aside.data(), 8);
    if (h == 1) CHECK(row_image[0][0] == 20);   // landed before the staging is written again
    std::fill(st, st + 8, uint8_t(20 + h));
    const std::vector<CopyPiece> row = {{0, st, 0, 8}};
    r.copier->hook_open(0);
    r.copier->save(0, false, row, row_image[h].data());
    r.copier->hook_close(0);
    CHECK(row_image[h][0] == 0);   // beside the next chunk
  }
  r.copier->hook_wait();
  CHECK(row_image[0][0] == 20 && row_image[1][0] == 21);
  std::printf("stagings: three points over two stagings each kept their own state beside the pass; an image is held "
              "back until its save has read it\n");
}

// Rows past the strided copy's reach that lie together on the card: one copy a slice between the card and the slices,
// on the card's list for rows, and a restore of them beside a running save waits for nothing.
void test_far_rows() {
  constexpr size_t kRows = 10, kRow = 4, kSlice = 3;
  Rig r(1, 2, /*slice_bytes=*/kSlice * kRow);
  std::vector<uint8_t> card = bytes(kRows * kRow, 1), image(kRows * 2 * kRow, 0), other(16, 7), other_image(16, 0);
  const std::vector<CopyPiece> far = {{.card = 0, .dev = card.data(), .row_bytes = kRow, .count = kRows,
                                       .host_pitch = 2 * kRow, .dev_end = mqb::mnemosyne::kCopyRowsReach + 1}};
  const std::vector<CopyPiece> plain = {{0, other.data(), 0, 16}};
  r.copier->save(1, false, plain, other_image.data());   // a leaving chat's rows, still running
  r.log.clear();
  r.copier->save(0, false, far, image.data());
  const size_t slices = (kRows + kSlice - 1) / kSlice;
  CHECK_EQ(size_t(std::ranges::count(r.log, std::string("0/2 copy"))), slices);   // not one a row
  CHECK_EQ(size_t(std::ranges::count(r.log, std::string("0/2 rows"))), slices);
  CHECK_EQ(r.log.size(), 2 * slices);
  r.copier->save_wait();
  for (size_t row = 0; row < kRows; ++row) CHECK(std::memcmp(&image[row * 2 * kRow], &card[row * kRow], kRow) == 0);

  std::vector<uint8_t> back(kRows * kRow, 0xEE);
  std::vector<CopyPiece> in = far;
  in[0].dev = back.data();
  r.copier->save(1, false, plain, other_image.data());
  r.log.clear();
  MockList* rows = r.list(0, MQBCopier::Kind::Rows);
  const uint32_t waits = rows->waits;
  r.copier->restore(0, in, image.data());
  CHECK_EQ(rows->waits, waits);            // the restore stopped for no other list
  CHECK_EQ(r.log.size(), 2 * slices);      // and went on the rows' list, behind the save
  CHECK(back[0] == 0xEE && r.copier->restoring(0));
  CHECK(!r.copier->restored(0));
  r.copier->restore_wait(0);
  CHECK(back == card && !r.copier->restoring(0));
  std::printf("far rows: %zu rows lying together took %zu copies a way through the slices, a restore of them waited "
              "for no save\n", kRows, slices);
}

// A copy that fails: the wait that meets it throws, the slot is not restoring any more, and its after never runs.
void test_failed() {
  for (const bool wait : {false, true}) {
    Rig r(1, 1);
    std::vector<uint8_t> card(32, 0), image = bytes(32, 1);
    int after = 0;
    const std::vector<CopyPiece> state = {{0, card.data(), 0, 32}};
    r.copier->restore(0, state, image.data(), [&] { ++after; });
    MockList* l = r.list(0, MQBCopier::Kind::Restore);
    l->fails = true;
    l->asks = 1;
    bool threw = false;
    try {
      if (wait) r.copier->restore_wait(0);
      else (void)r.copier->restored(0);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    CHECK(threw);
    CHECK_EQ(after, 0);
    CHECK(!r.copier->restoring(0));
    CHECK(r.copier->restored(0));
    CHECK_EQ(after, 0);
  }
  std::printf("a failed copy: thrown by the wait or the ask that met it, the slot given up, no after\n");
}

// Two pieces of one call on the same bytes are refused (a fill and a copy may run in either order: builds with
// assertions check every call); rows past the strided copy's reach on a card without slices are refused always.
void test_refused() {
  Rig r(1, 1);
  std::vector<uint8_t> card(64, 0), image(64, 0);
  bool overlap = false;
  try {
    const std::vector<CopyPiece> twice = {{.card = 0, .dev = card.data(), .row_bytes = 32, .zero = true},
                                          {0, card.data() + 16, 0, 16}};
    MQBCopier::check_apart(twice);
  } catch (const std::logic_error&) {
    overlap = true;
  }
  CHECK(overlap);
  const std::vector<CopyPiece> apart = {{.card = 0, .dev = card.data(), .row_bytes = 16, .zero = true},
                                        {0, card.data() + 16, 0, 16}, {1, card.data(), 0, 32}};
  MQBCopier::check_apart(apart);   // next to each other, and the same bytes of another card
  bool no_slices = false;
  try {
    const std::vector<CopyPiece> far = {{.card = 0, .dev = card.data(), .row_bytes = 4, .count = 4, .dev_pitch = 8,
                                         .host_pitch = 4, .dev_end = mqb::mnemosyne::kCopyRowsReach + 1}};
    r.copier->save(0, false, far, image.data());
  } catch (const std::logic_error&) {
    no_slices = true;
  }
  CHECK(no_slices);
  std::printf("refused: overlapping pieces of one call, far rows on a card without slices\n");
}

}  // namespace

int main() {
  test_restore();
  test_marks();
  test_strides_and_slices();
  test_saves();
  test_save_numbers();
  test_save_after();
  test_stagings();
  test_far_rows();
  test_failed();
  test_refused();
  std::printf("mqb_copier_test: ok\n");
  return 0;
}
