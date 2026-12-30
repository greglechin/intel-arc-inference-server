#pragma once
// MQBCopier: every copy of a chat's state and KV rows between the cards and host memory, both ways, for any number of
// cards and slots. A model's adapter says where a slot's things lie, as pieces; the copier owns the lists the copies
// run on, their order, the waits, and what has ended or failed.
//
// - A restore (host memory to the cards) runs beside the cards' steps. The slot it fills gets no other call until
//   restored(slot) says the copies have ended, or restore_wait(slot) has waited for them; what a model must do then
//   (a history it keeps in host memory) is the `after` the restore was given, called once, on the thread that asks.
// - A save (the cards to host memory) runs beside the steps too. A slot's state is rewritten by its next call, so that
//   call asks state_wait(slot) first; rows are kept as they are by the page pool (MQBMnemosyne::reading) until
//   saved() says every save has ended, or save_wait() has waited.
// - Inside a prompt pass's hook (hook_open .. hook_close) the saves of rows go to one list for the time of the hook:
//   the pass's own, where it gives one (they then run in the pass's order and the pass waits for them), else the
//   copier's list for hooks, beside the next chunks.
// - A state's image that a pass copies on a card first (a staging, a shadow, a slot's image of a point inside the
//   pass) is memory the pass writes again. The pass gets it from staging() each time it is about to write it, and
//   the copier gives it out once the last save has read it; so its copies to host memory run beside the next chunks
//   and no pass keeps a list or an event for them. A state saved in a hook as it lies on the card has ended when the
//   hook closes.
// - Strided rows past the reach of the driver's 2D copy in their allocation (kCopyRowsReach) go through a small
//   allocation on their card, in slices, on the card's list for rows whatever they belong to: one after the other
//   there, with no wait. That holds for every model.
// - A copy that failed throws from the call that appended it or from the wait that met it. The slot's session is then
//   unknown: nothing of it is stored, and its request reads its prompt again (PrefixSlots).
// - A caller that reads a save's image or steps a restored slot right after the call (a tool, a test) leaves
//   save_beside and restore_beside off: the calls then return with their copies ended, in a hook too. The server
//   turns them on.
//
// The prompt's head image (PlaceEngine::load_head) is no card buffer and does not pass through here.
//
// Threads: any thread may call; a call holds the copier until it returns (a card's thread asks state_wait before its
// step while the scheduler's thread asks saved). An engine of several cards has one copier for all of them; each card
// of --parallel replica has its engine's own.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mqb::mnemosyne {

// Where a part of a slot's state or KV rows lies: `count` rows of `row_bytes` bytes on card `card` from `dev` on, the
// rows `dev_pitch` bytes apart, and in the host image from offset `at` on, the rows `host_pitch` apart (a pitch of 0:
// the rows lie one after the other, row_bytes apart). The pieces of one call do not overlap on the cards. A row's
// bytes, its count and its pitches have the names of the piece that crosses between cards
// (mqb/fiber/ubers_meer_fiber.h).
struct CopyPiece {
  uint32_t card = 0;
  uint8_t* dev = nullptr;
  size_t at = 0;
  size_t row_bytes = 0;
  size_t count = 1, dev_pitch = 0, host_pitch = 0;
  // a restore writes zeros there and reads nothing of the image; a save writes zeros at its place in the image
  bool zero = false;
  size_t dev_end = 0;   // where the piece ends inside its device allocation, in bytes (strided pieces say it)
  // rows the slot's next call may rewrite (a drafting head's last K/V row, the part of a point's image that still lies
  // in the slot's state): a save of them is waited for as the state's is
  bool rewritten = false;
  size_t dev_step() const { return dev_pitch ? dev_pitch : row_bytes; }
  size_t host_step() const { return host_pitch ? host_pitch : row_bytes; }
  bool plain() const { return dev_step() == row_bytes && host_step() == row_bytes; }   // one run of bytes on both sides
  size_t dev_bytes() const { return (count - 1) * dev_step() + row_bytes; }
};

// The driver's 2D copies read and write the right bytes only below 4 GiB into a device allocation.
inline constexpr size_t kCopyRowsReach = size_t(1) << 32;
inline constexpr bool far(const CopyPiece& p) { return !p.plain() && p.dev_end > kCopyRowsReach; }

// The bytes [dev, dev + bytes) of card `card`, which lie inside one of `pieces` that is a plain run, are taken from
// `from` instead (a staging that holds them as they were): the piece is cut around them. False: no piece holds them.
inline bool take_from(std::vector<CopyPiece>& pieces, uint32_t card, const uint8_t* dev, size_t bytes, uint8_t* from) {
  for (size_t i = 0; i < pieces.size(); ++i) {
    const CopyPiece p = pieces[i];
    const size_t len = p.count * p.row_bytes;
    if (p.card != card || p.zero || !p.plain() || dev < p.dev || dev + bytes > p.dev + len) continue;
    const size_t before = size_t(dev - p.dev), after = len - before - bytes;
    pieces[i] = {.card = card, .dev = from, .at = p.at + before, .row_bytes = bytes};
    if (before)
      pieces.push_back({.card = card, .dev = p.dev, .at = p.at, .row_bytes = before, .rewritten = p.rewritten});
    if (after)
      pieces.push_back({.card = card, .dev = p.dev + before + bytes, .at = p.at + before + bytes, .row_bytes = after,
                        .rewritten = p.rewritten});
    return true;
  }
  return false;
}

// One list of copies on a card, appended in order and run beside the card's compute work.
struct CopyList {
  virtual ~CopyList() = default;
  virtual void copy(void* dst, const void* src, size_t bytes) = 0;
  // `rows` rows of `width` bytes, the source's `src_pitch` apart, the destination's `dst_pitch` apart
  virtual void copy_rows(void* dst, size_t dst_pitch, const void* src, size_t src_pitch, size_t width, size_t rows) = 0;
  virtual void zero(void* dst, size_t bytes) = 0;
  virtual bool done() = 0;   // every copy appended so far has ended; throws where one failed
  virtual void wait() = 0;   // ... waited for
  // ... waited for at most `timeout_ns`: false when they still run
  virtual bool wait(uint64_t /*timeout_ns*/) {
    wait();
    return true;
  }
  // A mark: the point of the list where the last copy appended between mark_open() and mark_close() ends. reached()
  // says that everything up to it has ended and wait_mark() waits for that, whatever was appended behind it. 0 is a
  // mark already reached (nothing was appended); kWhole stands for the list's end as it is when it is asked, which a
  // list without marks gives.
  static constexpr uint64_t kWhole = ~uint64_t{0};
  virtual void mark_open() {}
  virtual uint64_t mark_close() { return kWhole; }
  virtual bool reached(uint64_t /*mark*/) { return done(); }
  virtual void wait_mark(uint64_t /*mark*/) { wait(); }
  // the card's small allocation the far rows pass through (null: the card has none, and no piece may be far)
  virtual uint8_t* slices() { return nullptr; }
  virtual size_t slice_bytes() { return 0; }
};

// A prompt pass's own list as a CopyList: anything with copy(dst, src, bytes) and
// copy_2d(dst, dst_pitch, src, src_pitch, width, rows). The pass executes it and waits for it.
template <class L>
struct PassList final : CopyList {
  explicit PassList(L& list) : list_(list) {}
  void copy(void* dst, const void* src, size_t bytes) override { list_.copy(dst, src, bytes); }
  void copy_rows(void* dst, size_t dst_pitch, const void* src, size_t src_pitch, size_t width, size_t rows) override {
    list_.copy_2d(dst, dst_pitch, src, src_pitch, width, rows);
  }
  void zero(void*, size_t) override {}   // a save writes no zeros
  bool done() override { return true; }
  void wait() override {}
  using CopyList::wait;

 private:
  L& list_;
};

class MQBCopier {
 public:
  // The copier's own lists on a card: restores, the saves of states, the saves of rows, and inside a prompt pass's
  // hook the saves of rows and those of a state or an image. A wait for one kind does not wait for the others.
  enum class Kind : uint8_t { Restore, State, Rows, Hook, HookState };
  static constexpr size_t kKinds = 5;
  using Lists = std::function<std::unique_ptr<CopyList>(uint32_t card, Kind kind)>;

  MQBCopier(uint32_t cards, uint32_t slots, Lists lists)
      : cards_(cards), lists_(std::move(lists)), own_(size_t(cards) * kKinds), slots_(slots), hooks_(cards) {}
  MQBCopier(const MQBCopier&) = delete("engines hold a pointer to it");
  MQBCopier& operator=(const MQBCopier&) = delete("engines hold a pointer to it");

  uint32_t cards() const { return cards_; }
  // Whether save, and whether restore, return with their copies still running (the server's way); off, they wait.
  void save_beside(bool on) {
    const std::lock_guard lock(mu_);
    save_beside_ = on;
  }
  bool save_beside() const {
    const std::lock_guard lock(mu_);
    return save_beside_;
  }
  void restore_beside(bool on) {
    const std::lock_guard lock(mu_);
    restore_beside_ = on;
  }

  // ---- restore ----------------------------------------------------------------------------------------------------
  // `host` holds the image the pieces name; it stays as it is until the restore has ended. Several calls for a slot
  // add up to one restore (a state, then runs of rows); `after` runs when all of it has ended, inside the call that
  // finds it so: it calls nothing of the copier. A slot's restore has ended when its own copies have: each call
  // leaves a mark on the lists it used, so another slot's copies behind them are not waited for.
  void restore(uint32_t slot, std::span<const CopyPiece> pieces, const void* host, std::function<void()> after = {}) {
    check(pieces);
    const std::lock_guard lock(mu_);
    Slot& s = at(slot);
    s.filling = true;
    s.mark.resize(cards_, 0);
    if (after) s.after.push_back(std::move(after));
    const auto* h = static_cast<const uint8_t*>(host);
    std::vector<uint8_t> open(cards_, 0);
    const auto close = [&] {   // the copy a list held back for its mark is appended here, on a failure too
      for (uint32_t c = 0; c < cards_; ++c)
        if (std::exchange(open[c], 0)) s.mark[c] = own(c, Kind::Restore).mark_close();
    };
    try {
      for (const CopyPiece& p : pieces) {
        CopyList& l = own(p.card, Kind::Restore);
        if (!std::exchange(open[p.card], 1)) l.mark_open();
        if (p.zero) {
          if (!p.plain()) throw std::logic_error("MQBCopier: a piece of zeros with a stride");
          l.zero(p.dev, p.count * p.row_bytes);
        } else if (p.plain()) {
          l.copy(p.dev, h + p.at, p.count * p.row_bytes);
        } else if (!far(p)) {
          l.copy_rows(p.dev, p.dev_step(), h + p.at, p.host_step(), p.row_bytes, p.count);
        } else {   // the strided copy ends in the card's slices, plain copies take them on: behind the rows' saves
          s.far = true;
          for_slices(p, [&](CopyList& rows, size_t i, size_t n, uint8_t* via) {
            rows.copy_rows(via, p.row_bytes, h + p.at + i * p.host_step(), p.host_step(), p.row_bytes, n);
            from_slices(rows, p, i, n, via, /*to_card=*/true);
          });
        }
      }
      close();
      if (!restore_beside_) {
        restore_ended(s, true);
        finish(s);
      }
    } catch (...) {
      try {
        close();
      } catch (const std::exception&) {   // the first error is the one that is thrown on
      }
      failed(slot);
      throw;
    }
  }
  // True once the slot's restore has ended (or none runs): its `after`s have run. Throws where a copy failed.
  bool restored(uint32_t slot) {
    const std::lock_guard lock(mu_);
    Slot& s = at(slot);
    if (!s.filling) return true;
    try {
      if (!restore_ended(s, false)) return false;
    } catch (...) {
      failed(slot);
      throw;
    }
    finish(s);
    return true;
  }
  void restore_wait(uint32_t slot) {
    const std::lock_guard lock(mu_);
    Slot& s = at(slot);
    if (!s.filling) return;
    try {
      restore_ended(s, true);
    } catch (...) {
      failed(slot);
      throw;
    }
    finish(s);
  }
  bool restoring(uint32_t slot) const {
    const std::lock_guard lock(mu_);
    return slot < slots_.size() && slots_[slot].filling;
  }

  // ---- save -------------------------------------------------------------------------------------------------------
  // A prompt pass's hook on `card` starts: until hook_close(card) the card's saves of rows go to `pass` (the pass's
  // own list, which it executes and waits for) or, without one, to the copier's list for hooks; they read positions
  // that are final and run beside the pass's next chunks. A save of a state or an image in the hook that reads a
  // staging (staging()) runs beside them too: the copier holds the staging back until it has been read. One that
  // reads anything else - a state as it lies on the card - has ended when hook_close returns.
  void hook_open(uint32_t card, CopyList* pass = nullptr) {
    const std::lock_guard lock(mu_);
    hooks_.at(card) = {true, pass};
  }
  void hook_close(uint32_t card) {
    const std::lock_guard lock(mu_);
    hooks_.at(card) = {};
    if (std::ranges::any_of(reads_, [&](const Read& r) { return r.card == card && !r.staged; }))
      ending([&] { drain(card, Kind::HookState); });
  }
  // The memory a prompt pass is about to write a state's image into (a staging on a card, a shadow, a slot's image of
  // a point inside the pass): `base` again, once no save still reads any of its `bytes`. A pass writes such memory
  // only through this call, so an image is never written while its last copy to host memory runs.
  uint8_t* staging(void* base, size_t bytes) {
    const std::lock_guard lock(mu_);
    auto* const b = static_cast<uint8_t*>(base);
    if (std::ranges::none_of(stagings_, [&](const auto& x) { return x.first <= b && b + bytes <= x.first + x.second; }))
      stagings_.emplace_back(b, bytes);
    for (bool again = true; again;) {
      again = false;
      for (const Read& r : reads_)
        if (r.dev < b + bytes && b < r.dev + r.bytes) {
          drain(r.card, r.kind);   // erases it
          again = true;
          break;
        }
    }
    return b;
  }
  bool in_hook(uint32_t card) const {
    const std::lock_guard lock(mu_);
    return hooks_.at(card).open;
  }
  // The saves of earlier hooks on the copier's own lists have ended; with a bound (0: asked, not waited for), false
  // when they still run.
  void hook_wait() {
    const std::lock_guard lock(mu_);
    ending([&] {
      for (uint32_t c = 0; c < cards_; ++c)
        for (const Kind k : {Kind::Hook, Kind::HookState}) drain(c, k);
    });
  }
  bool hook_wait(uint64_t timeout_ns) {
    const std::lock_guard lock(mu_);
    for (uint32_t c = 0; c < cards_; ++c)
      for (const Kind k : {Kind::Hook, Kind::HookState})
        if (CopyList* l = have(c, k); l && !l->wait(timeout_ns)) return false;
    return true;
  }

  // A prompt pass's copy of pieces into a staging of its own (card memory, or host memory the card sees), on a list
  // the pass owns and waits for: the image a later save reads. Nothing of it is the copier's to wait for.
  static void stage(CopyList& pass, std::span<const CopyPiece> pieces, void* staging) {
    auto* h = static_cast<uint8_t*>(staging);
    for (const CopyPiece& p : pieces) {
      if (p.zero) continue;
      if (p.plain()) pass.copy(h + p.at, p.dev, p.count * p.row_bytes);
      else if (!far(p)) pass.copy_rows(h + p.at, p.host_step(), p.dev, p.dev_step(), p.row_bytes, p.count);
      else   // a row a copy: the pass's list has no slices
        for (size_t r = 0; r < p.count; ++r)
          pass.copy(h + p.at + r * p.host_step(), p.dev + r * p.dev_step(), p.row_bytes);
    }
  }

  // The pieces go to the image at `host`, which nothing else writes until the save has ended. `state`: the slot's
  // state, which its next call rewrites (state_wait); else rows, which the page pool keeps. Without save_beside the
  // save has ended when the call returns, inside a prompt pass's hook too (but for rows given to a pass's own list,
  // which end with the pass); with it the caller asks saved() or save_wait() before it reads the image or gives its
  // memory back. `after` runs once, when the save's copies on the copier's own lists have ended, inside the call that
  // finds it so: at the latest the one that says every save has ended or the slot's next state_wait. It may write the
  // image (words no card has) and calls nothing of the copier. A failed copy leaves no save known to be whole: the
  // `after`s still to come never run.
  void save(uint32_t slot, bool state, std::span<const CopyPiece> pieces, void* host, std::function<void()> after = {}) {
    put(slot, state ? What::State : What::Rows, pieces, host, std::move(after));
  }
  // A save of the slot's image of a point inside a prompt pass (memory the pass got from staging()): no step rewrites
  // it, so no call of the slot waits for it, but for the pieces that say so (CopyPiece::rewritten). The pass itself
  // writes neither before staging() has waited for the save.
  void save_image(uint32_t slot, std::span<const CopyPiece> pieces, void* host, std::function<void()> after = {}) {
    put(slot, What::Image, pieces, host, std::move(after));
  }
  // Before a call that rewrites the slot's state: the saves of it, and of rows it may rewrite, have ended.
  void state_wait(uint32_t slot) {
    const std::lock_guard lock(mu_);
    Slot& s = at(slot);
    if (!s.state) return;
    ending([&] {
      for (uint32_t c = 0; c < cards_; ++c)
        if (CopyList* l = have(c, Kind::State)) l->wait();
    });
    for (Slot& x : slots_) x.state = false;
  }
  // Whether every save on the copier's own lists has ended, a hook's too; save_wait waits for them.
  bool saved() {
    const std::lock_guard lock(mu_);
    return all_saved();
  }
  void save_wait() {
    const std::lock_guard lock(mu_);
    drain_saves();
  }
  // The number of the last save, and whether the saves behind number `after` up to `upto` have ended, whatever others do.
  uint64_t saves() const {
    const std::lock_guard lock(mu_);
    return saves_;
  }
  bool saved(uint64_t after, uint64_t upto) {
    const std::lock_guard lock(mu_);
    if (after < failed_) return all_saved();
    ending([] {});
    return std::ranges::none_of(saved_, [&](const Saved& v) { return v.number > after && v.number <= upto; });
  }
  bool saving(uint32_t slot) const {
    const std::lock_guard lock(mu_);
    return slot < slots_.size() && (slots_[slot].state || slots_[slot].rows);
  }

 private:
  struct Slot {
    bool filling = false;   // a restore runs
    bool state = false;     // a save of its state may still run, on the copier's own lists
    bool rows = false;      // ... of its rows
    bool far = false;       // its restore has copies on the rows' lists (through the slices)
    std::vector<uint64_t> mark;   // [card] its restore's last copy on the card's restore list (0: none there)
    std::vector<std::function<void()>> after;
  };
  mutable std::mutex mu_;
  bool save_beside_ = false, restore_beside_ = false;
  uint32_t cards_;
  Lists lists_;
  std::vector<std::unique_ptr<CopyList>> own_;   // [card x kind], made at their first use
  std::vector<Slot> slots_;
  struct Hook {
    bool open = false;
    CopyList* pass = nullptr;
  };
  std::vector<Hook> hooks_;   // by card
  // What a save of a state or an image that may still run reads, and on which list; `staged`: memory a pass writes
  // only through staging().
  struct Read {
    const uint8_t* dev;
    size_t bytes;
    uint32_t card;
    Kind kind;
    bool staged;
  };
  std::vector<Read> reads_;
  std::vector<std::pair<const uint8_t*, size_t>> stagings_;
  // The list's copies have ended, waited for: nothing reads through it any more.
  void drain(uint32_t card, Kind k) {
    if (CopyList* l = have(card, k)) l->wait();
    std::erase_if(reads_, [&](const Read& r) { return r.card == card && r.kind == k; });
  }

  bool all_saved() {
    bool ended = true;
    ending([&] {
      for (uint32_t c = 0; c < cards_ && ended; ++c)
        for (const Kind k : {Kind::State, Kind::Rows, Kind::Hook, Kind::HookState})
          if (CopyList* l = have(c, k); ended && l && !l->done()) ended = false;
    });
    if (!ended) return false;
    for (Slot& x : slots_) x.state = x.rows = false;
    reads_.clear();
    return true;
  }
  void drain_saves() {
    ending([&] {
      for (uint32_t c = 0; c < cards_; ++c)
        for (const Kind k : {Kind::State, Kind::Rows, Kind::Hook, Kind::HookState}) drain(c, k);
    });
    for (Slot& x : slots_) x.state = x.rows = false;
  }
  struct Saved {
    uint64_t number = 0;
    std::vector<uint64_t> mark;   // [card x kind] the save's last copy on that list (0: none there)
    std::function<void()> after;   // may be empty
  };
  std::vector<Saved> saved_;   // the saves not known to have ended, in their order
  uint64_t saves_ = 0;         // started so far
  uint64_t failed_ = 0;        // the last one when a copy failed: up to there the lists themselves are asked
  // `find` waits for saves' lists or asks them; then every save whose own copies have ended gets its `after`.
  template <class F>
  void ending(F&& find) {
    try {
      find();
      for (size_t i = 0; i < saved_.size();) {
        bool ended = true;
        for (size_t l = 0; l < own_.size() && ended; ++l)
          ended = saved_[i].mark[l] == 0 || own_[l]->reached(saved_[i].mark[l]);
        if (!ended) {
          ++i;
          continue;
        }
        const std::function<void()> run = std::move(saved_[i].after);
        saved_.erase(saved_.begin() + ptrdiff_t(i));
        if (run) run();
      }
    } catch (...) {
      saved_.clear();
      failed_ = saves_;
      throw;
    }
  }

  Slot& at(uint32_t slot) {   // an engine's slots are added while it runs
    if (slot >= slots_.size()) slots_.resize(slot + 1);
    return slots_[slot];
  }
  CopyList* have(uint32_t card, Kind k) { return own_.at(size_t(card) * kKinds + size_t(k)).get(); }
  CopyList& own(uint32_t card, Kind k) {
    std::unique_ptr<CopyList>& l = own_.at(size_t(card) * kKinds + size_t(k));
    if (!l) l = lists_(card, k);
    return *l;
  }
  // the lists a slot's restore runs on
  template <class F>
  void for_restore(const Slot& s, F&& f) {
    for (uint32_t c = 0; c < cards_; ++c) {
      if (CopyList* l = have(c, Kind::Restore)) f(*l);
      if (CopyList* l = s.far ? have(c, Kind::Rows) : nullptr) f(*l);
    }
  }
  // Whether the slot's own restore copies have ended, waiting for them with `wait`: each card's restore list up to
  // the slot's mark there, and the rows' lists whole where its far rows went through the slices.
  bool restore_ended(const Slot& s, bool wait) {
    bool ended = true;
    for (uint32_t c = 0; c < cards_; ++c) {
      CopyList* const l = have(c, Kind::Restore);
      if (l && c < s.mark.size() && s.mark[c] != 0) {
        if (wait) l->wait_mark(s.mark[c]);
        else ended = l->reached(s.mark[c]) && ended;
      }
      if (CopyList* const rows = s.far ? have(c, Kind::Rows) : nullptr) {
        if (wait) rows->wait();
        else ended = rows->done() && ended;
      }
    }
    return ended;
  }
  enum class What : uint8_t { State, Rows, Image };
  void put(uint32_t slot, What of, std::span<const CopyPiece> pieces, void* host, std::function<void()> after) {
    check(pieces);
    const std::lock_guard lock(mu_);
    Slot& s = at(slot);
    auto* h = static_cast<uint8_t*>(host);
    std::vector<uint8_t> open(own_.size(), 0);
    const auto close = [&] {   // the copy a list held back for its mark is appended here, on a failure too
      Saved v{++saves_, std::vector<uint64_t>(own_.size(), 0), std::move(after)};
      for (size_t i = 0; i < own_.size(); ++i)
        if (std::exchange(open[i], 0)) v.mark[i] = own_[i]->mark_close();
      saved_.push_back(std::move(v));
    };
    const auto marked = [&](uint32_t card, Kind k) {   // the save's last copy on that list carries its mark
      if (!std::exchange(open[size_t(card) * kKinds + size_t(k)], 1)) own(card, k).mark_open();
    };
    try {
      for (const CopyPiece& p : pieces) {
        const What what = p.rewritten ? What::State : of;
        if (p.zero) {   // never read on a card: zeros in the image, so that it is the same whatever lay there
          for (size_t r = 0; r < p.count; ++r) std::memset(h + p.at + r * p.host_step(), 0, p.row_bytes);
          continue;
        }
        if (far(p)) {   // plain copies into the card's slices, the strided copy starts there: on the rows' list
          s.rows = true;
          marked(p.card, Kind::Rows);
          for_slices(p, [&](CopyList& rows, size_t i, size_t n, uint8_t* via) {
            from_slices(rows, p, i, n, via, /*to_card=*/false);
            rows.copy_rows(h + p.at + i * p.host_step(), p.host_step(), via, p.row_bytes, p.row_bytes, n);
          });
          continue;
        }
        const Hook& hook = hooks_.at(p.card);
        Kind kind = what == What::State ? Kind::State : Kind::Rows;
        if (hook.open) kind = what == What::Rows ? Kind::Hook : Kind::HookState;
        // a pass's own list carries the rows, in the pass's order
        const bool on_pass = hook.pass && what == What::Rows;
        CopyList& l = on_pass ? *hook.pass : own(p.card, kind);
        if (!on_pass) marked(p.card, kind);
        if (what != What::Image && !hook.open) (what == What::State ? s.state : s.rows) = true;
        // what reads a staging is noted whatever it is (rows a pass copied aside too), and so is every state or image
        // saved in a hook; a pass's own list is the pass's to wait for
        const bool staged = std::ranges::any_of(stagings_, [&](const auto& x) {
          return x.first <= p.dev && p.dev + p.dev_bytes() <= x.first + x.second;
        });
        if (&l == own_.at(size_t(p.card) * kKinds + size_t(kind)).get() &&
            (staged || p.rewritten || of == What::Image || kind == Kind::HookState))
          reads_.push_back({p.dev, p.dev_bytes(), p.card, kind, staged});
        if (p.plain()) l.copy(h + p.at, p.dev, p.count * p.row_bytes);
        else l.copy_rows(h + p.at, p.host_step(), p.dev, p.dev_step(), p.row_bytes, p.count);
      }
    } catch (...) {
      after = {};   // a copy is missing: nothing is to be done behind it
      try {
        close();
      } catch (const std::exception&) {   // the first error is the one that is thrown on
      }
      throw;
    }
    close();
    if (!save_beside_) drain_saves();
  }
  void finish(Slot& s) {
    s.filling = s.far = false;
    s.mark.clear();
    for (const auto& f : std::exchange(s.after, {})) f();
  }
  // The slot's restore is given up: its copies are waited for (they may still write), its `after`s never run.
  void failed(uint32_t slot) {
    Slot& s = at(slot);
    s.after.clear();
    for_restore(s, [](CopyList& l) {
      try {
        l.wait();
      } catch (const std::exception&) {   // the first error is the one that is thrown on
      }
    });
    s.filling = s.far = false;
    s.mark.clear();
  }
  // A card's slices are its rows' list's: every piece that needs them runs there, in order behind what the list
  // holds, so nothing is waited for. each(the rows' list, the first row, the rows, the slices) a slice.
  template <class F>
  void for_slices(const CopyPiece& p, F&& each) {
    CopyList& rows = own(p.card, Kind::Rows);
    uint8_t* const via = rows.slices();
    const size_t most = via ? rows.slice_bytes() / p.row_bytes : 0;
    if (most == 0)
      throw std::logic_error("MQBCopier: rows past the strided copy's reach on card " + std::to_string(p.card) +
                             ", which has no allocation for their slices");
    for (size_t i = 0; i < p.count; i += most) each(rows, i, std::min(most, p.count - i), via);
  }
  // Rows i .. i + n - 1 of `p` between the card and the slices: one copy where they lie together on the card, else
  // one a row.
  static void from_slices(CopyList& l, const CopyPiece& p, size_t i, size_t n, uint8_t* via, bool to_card) {
    const size_t step = p.dev_step(), copies = step == p.row_bytes ? 1 : n, bytes = n * p.row_bytes / copies;
    for (size_t r = 0; r < copies; ++r) {
      uint8_t* const dev = p.dev + (i + r) * step;
      uint8_t* const at = via + r * p.row_bytes;
      if (to_card) l.copy(dev, at, bytes);
      else l.copy(at, dev, bytes);
    }
  }
  // The pieces of one call do not overlap on a card, so a fill and a copy of one restore may run in either order. Two
  // strided pieces may interleave (the halves of a row on two cards do, in the image): their rows are not compared.
  static void check([[maybe_unused]] std::span<const CopyPiece> pieces) {
#ifndef NDEBUG
    check_apart(pieces);
#endif
  }

 public:
  // Throws where two pieces of one call overlap on a card (restore and save ask it in builds with assertions).
  static void check_apart(std::span<const CopyPiece> pieces) {
    std::vector<const CopyPiece*> by(pieces.size());
    for (size_t i = 0; i < pieces.size(); ++i) by[i] = &pieces[i];
    std::ranges::sort(by, [](const CopyPiece* a, const CopyPiece* b) {
      return a->card != b->card ? a->card < b->card : a->dev < b->dev;
    });
    for (size_t i = 1; i < by.size(); ++i)
      if (by[i - 1]->card == by[i]->card && by[i - 1]->dev + by[i - 1]->dev_bytes() > by[i]->dev &&
          !(by[i - 1]->count > 1 && by[i]->count > 1))
        throw std::logic_error("MQBCopier: two pieces of one call overlap on card " + std::to_string(by[i]->card));
  }
};

}  // namespace mqb::mnemosyne
