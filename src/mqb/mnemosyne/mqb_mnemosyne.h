#pragma once
// MQBMnemosyne: the paged KV memory every engine shares, on one card or a pair: the page pool (mqb::mnemosyne::KvPool),
// every request's table as the cards hold it, each request's written bound, and the rules of a page's life in one
// place. Device-free and header-only; an engine gives it what only the engine knows, a Card for each card that holds
// the pages: how rows of a page are zeroed, how rows are copied from one page to another, how table entries are
// written.
//
// A page's life:
//   free      on the pool's free list, every row zero
//   held      in one request's table: the request writes it
//   shared    in several tables (a common start): read-only; a request that is about to write there gets a page of its
//             own first, with the rows below its position copied (take)
//   leaving   out of every table while a copy to host memory still reads it (reading): not zeroed and not handed out
//             until the copy has ended (settle), then zeroed and free. A request counts it as free: take waits for
//             the copy only when the free pages alone do not cover it
// A copy reads rows of pages (reading); until it has ended those rows stay as they are, whoever holds the page then:
// a request about to write one of them gets a fresh page first, as for a shared page, and the old one is leaving.
//
// take is all or nothing: the new pages and a fresh page for each shared page the write reaches, or nothing changes.
// Pages go back at a cut (the pages behind a position, or all): each page no table holds any more is zeroed below the
// request's written bound - whole, if it was ever shared - before it is free again, so a page handed out is as zero
// as a fresh one.
//
// A request's rows lie in order when its pages follow each other in the pool, p, p + 1, p + 2, ... (in_order): its
// position q is pool row p x kKvPage + q, so its rows can be read without its table, by the contiguous binaries over
// the same bytes as the paged ones read. The pool hands pages out so that this holds whenever it can (KvPool: the
// page behind a request's last one, else the longest free run). A pool of one request keeps it from page 0 for its
// life (keeps_order): no other request takes a page between its pages, and where a copy reads rows it would have to
// move, it waits for the copy instead of moving them. With several requests it is a fact of the moment: a list that
// reads without the table asks before each use, and going over to the paged lists copies nothing.
//
// One thread calls it at a time (an engine that answers several threads locks around its calls). The figures
// free_now(), total_now() and held_now() are read from any thread without a lock.
//
// This header is the only one of the folder that anything outside it includes. kv_pool.h (which page belongs to
// whom), kv_elastic.h (growing the pool) and prefix_cache.h (the chats in host memory and on disk) are its inside.
// Below the pool: the chats' side, which knows where a chat lies and gives a chat's place away.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "mqb/mnemosyne/kv_form.h"
#include "mqb/mnemosyne/kv_elastic.h"
#include "mqb/mnemosyne/kv_pool.h"
#include "mqb/mnemosyne/mqb_copier.h"
#include "mqb/mnemosyne/prefix_cache.h"

namespace mqb::mnemosyne {

class MQBMnemosyne {
 public:
  // One card's part (a pair: one for each card, or one that does both).
  struct Card {
    // Rows [0, rows) of each page named, in every KV tensor, zeroed.
    std::function<void(std::span<const KvPool::Zero>)> zero;
    // Rows [0, rows) of page `from` copied to page `to`, in every KV tensor.
    std::function<void(uint32_t from, uint32_t to, uint32_t rows)> copy;
    // `seq`'s table entries [index, index + entries.size()) written before the next submit; an entry past the pages
    // the request holds is 0, which no kernel reads.
    std::function<void(uint32_t seq, uint32_t index, std::span<const uint32_t> entries)> table;
  };
  // The copies to host memory that read pages (snapshots, a session's rows on their way to the store): whether all of
  // them have ended, and the wait for them.
  struct Copies {
    std::function<bool()> ended;
    std::function<void()> wait;
  };

  // `max_pages`: the longest table a request may hold (the cap of one request, in pages).
  MQBMnemosyne(uint32_t pages, uint32_t seqs, uint32_t max_pages)
      : pool_(pages, seqs, max_pages), written_(seqs, 0), read_(pages, 0),
        held_now_(std::make_unique<std::atomic<uint32_t>[]>(seqs)) {
    publish();
  }
  MQBMnemosyne(const MQBMnemosyne&) = delete("an engine's cards hold a pointer to it");
  MQBMnemosyne& operator=(const MQBMnemosyne&) = delete("an engine's cards hold a pointer to it");

  void add_card(Card c) { cards_.push_back(std::move(c)); }
  void add_copies(Copies c) { copies_.push_back(std::move(c)); }
  // An engine nobody grows from outside (no scheduler over it): need() asks for more pages before it refuses. True
  // when pages joined (the engine called grow).
  void set_borrow(std::function<bool()> borrow) { borrow_ = std::move(borrow); }

  // Pages until `seq`'s table covers positions [0, upto), and every page of positions [from, upto) the request's own
  // to write: a shared one there, or one whose rows from `from` on a copy still reads, is replaced by a fresh page
  // with its rows below `below` copied (the request's position: what it holds there; `from` may lie under it where a
  // step rewrites a row behind the position). False, and nothing changed, when the pool cannot cover all of it or
  // `upto` is past the cap of one request.
  bool take(uint32_t seq, uint32_t upto, uint32_t from, uint32_t below) {
    const uint32_t before = held(seq), want = kv_pages(upto);
    if (want > pool_.max_pages()) return false;
    const uint32_t reach = std::min(before, want);
    const auto fresh_pages = [&] {
      uint32_t n = want > before ? want - before : 0;
      for (uint32_t i = from / kKvPage; i < reach; ++i) n += pool_.refs(pool_.pages_of(seq)[i]) > 1 || read_from(seq, i, from);
      return n;
    };
    uint32_t need = fresh_pages();
    if (need == 0) return true;
    if (reads_ != 0) {   // copies that have ended keep no row from a write
      settle();
      need = fresh_pages();
      if (need == 0) return true;
    }
    if (keeps_order() && need > (want > before ? want - before : 0)) {   // no page of the one request moves: the copies first
      settle_now();
      need = fresh_pages();
    }
    if (need > pool_.pages_free()) {
      settle();
      need = fresh_pages();
    }
    if (need > pool_.pages_free() && reads_ != 0) {   // the copies' pages: leaving ones, and those they keep from a write
      settle_now();
      need = fresh_pages();
    }
    if (need > pool_.pages_free()) return false;
    const bool took = pool_.take(seq, upto);
    contract_assert(took);
    if (want > before) write_table(seq, before, want - before);
    for (uint32_t i = from / kKvPage; i < reach; ++i) {
      uint32_t old = 0, fresh = 0;
      if (pool_.refs(pool_.pages_of(seq)[i]) > 1) {
        const bool made = pool_.make_private(seq, i, &old, &fresh);
        contract_assert(made);
      } else if (read_from(seq, i, from)) {
        const uint32_t bound = written_[seq] > i * kKvPage ? std::min(written_[seq] - i * kKvPage, kKvPage) : 0;
        const bool whole = pool_.was_shared(pool_.pages_of(seq)[i]);
        const bool made = pool_.replace(seq, i, &old, &fresh);
        contract_assert(made);
        leaving_.push_back({old, whole ? kKvPage : bound});
      } else {
        continue;
      }
      const uint32_t rows = below > i * kKvPage ? std::min(below - i * kKvPage, kKvPage) : 0;
      if (rows != 0) {
        for (const Card& c : cards_) c.copy(old, fresh, rows);
        wrote(seq, i * kKvPage + rows);
      }
      write_table(seq, i, 1);
    }
    publish();
    contract_assert(!keeps_order() || (in_order(seq) && (held(seq) == 0 || pool_.pages_of(seq)[0] == 0)));
    return true;
  }
  bool take(uint32_t seq, uint32_t upto, uint32_t from) { return take(seq, upto, from, from); }
  // take before a call named `what` of engine `who` writes; throws, with nothing written, where take says false.
  void need(uint32_t seq, uint32_t upto, uint32_t from, uint32_t below, const char* who, const char* what) {
    do {
      if (take(seq, upto, from, below)) return;
    } while (borrow_ && borrow_());
    throw std::runtime_error(std::string(who) + ": " + what + ": the KV pool has no free page for request " +
                             std::to_string(seq) + "'s positions up to " + std::to_string(upto) + " (" +
                             std::to_string(pages_total()) + " pages, " + std::to_string(pages_free()) +
                             " free) - nothing was written");
  }

  // `seq`'s next page becomes `from`'s page `index`, read-only while both hold it. The caller vouches that both hold
  // the same KV there (the same ids, the page whole, the donor's rows final). False, and nothing changed, unless `seq`
  // holds exactly `index` pages and `from` more.
  bool share(uint32_t seq, uint32_t index, uint32_t from) {
    if (from == seq || held(seq) != index || held(from) <= index || index >= pool_.max_pages()) return false;
    pool_.share(seq, index, from);
    write_table(seq, index, 1);
    publish();
    return true;
  }

  // The written bound: `seq`'s positions [0, written(seq)) may hold KV. An engine raises it for every row it writes,
  // before the write.
  void wrote(uint32_t seq, uint32_t end) { written_.at(seq) = std::max(written_.at(seq), end); }
  uint32_t written(uint32_t seq) const { return written_.at(seq); }

  // A copy to host memory that reads `seq`'s positions [0, end) was started: until the copies have ended those rows
  // stay as they are (a write there goes to a fresh page, a page that leaves its tables is leaving).
  void reading(uint32_t seq, uint32_t end) {
    const std::vector<uint32_t>& t = pool_.pages_of(seq);
    for (uint32_t i = 0; i < t.size() && i * kKvPage < end; ++i) {
      reads_ += read_[t[i]] == 0;
      read_[t[i]] = std::max(read_[t[i]], std::min(end - i * kKvPage, kKvPage));
    }
  }
  // Once the copies have ended, the leaving pages are zeroed and free and no row is kept for a copy; no wait.
  void settle() {
    if (reads_ == 0 && leaving_.empty()) return;
    for (const Copies& c : copies_)
      if (!c.ended()) return;
    free_leaving();
  }

  // Before an engine zeroes a request's rows itself (one request's buffers at its reset): the copies that read rows
  // have ended.
  void finish_copies() {
    if (reads_ != 0 || !leaving_.empty()) settle_now();
  }

  // `seq` keeps the pages of positions [0, upto) and gives the rest back (upto 0: all of them). A page no table holds
  // any more is zeroed below the written bound and free, or leaving while a copy reads it.
  void cut(uint32_t seq, uint32_t upto) {
    const uint32_t have = held(seq), keep = kv_pages(upto);
    const uint32_t bound = uint32_t(std::min<uint64_t>(written_.at(seq), uint64_t(have) * kKvPage));
    if (keep >= have) return void(written_[seq] = bound);
    if (keeps_order() && reads_ != 0) settle_now();   // its pages go back in order: the copies first
    settle();
    std::vector<KvPool::Zero> now;
    for (const KvPool::Zero& z : pool_.release(seq, bound, keep, true)) {
      if (read_[z.page] != 0) {
        leaving_.push_back(z);
        continue;
      }
      pool_.free_held(z.page);
      now.push_back(z);
    }
    write_table(seq, keep, have - keep);
    zero(now);
    written_[seq] = std::min(bound, keep * kKvPage);
    publish();
  }
  void give_back(uint32_t seq) { cut(seq, 0); }

  // `n` more pages join, all zero (the engine mapped a segment for them); the last `n` leave when every one of them
  // is free (false, and nothing changed, otherwise).
  void grow(uint32_t n) {
    pool_.grow(n);
    read_.resize(pool_.pages_total(), 0);
    publish();
  }
  bool shrink(uint32_t n) {
    settle();
    if (!pool_.shrink(n)) return false;
    read_.resize(pool_.pages_total());
    publish();
    return true;
  }

  // Positions [0, end) of `seq` lie on pages it holds; throws for the call `what` of engine `who` otherwise (a copy
  // of rows that asks after the request's pages were cut).
  void holds(uint32_t seq, uint32_t end, const char* who, const char* what) const {
    if (uint64_t(end) <= uint64_t(held(seq)) * kKvPage) return;
    throw std::out_of_range(std::string(who) + ": " + what + ": positions up to " + std::to_string(end) + " of request " +
                            std::to_string(seq) + ", which holds " + std::to_string(held(seq)) + " pages");
  }

  // `seq`'s pages follow each other from page *first on (0 while it holds none): its position q is pool row
  // *first x kKvPage + q.
  bool in_order(uint32_t seq, uint32_t* first = nullptr) const {
    const std::vector<uint32_t>& t = pool_.pages_of(seq);
    if (first) *first = t.empty() ? 0 : t[0];
    for (uint32_t i = 1; i < t.size(); ++i)
      if (t[i] != t[i - 1] + 1) return false;
    return true;
  }
  // in_order holds from page 0 for every request for the pool's life: a pool of one request.
  bool keeps_order() const { return pool_.seqs() == 1; }

  uint32_t seqs() const { return pool_.seqs(); }
  uint32_t max_pages() const { return pool_.max_pages(); }
  uint32_t pages_total() const { return pool_.pages_total(); }
  uint32_t pages_base() const { return pool_.pages_base(); }
  // The pages a request can take: the free ones and those leaving.
  uint32_t pages_free() const { return pool_.pages_free() + uint32_t(leaving_.size()); }
  uint32_t pages_leaving() const { return uint32_t(leaving_.size()); }
  uint32_t held(uint32_t seq) const { return uint32_t(pool_.pages_of(seq).size()); }
  const std::vector<uint32_t>& pages_of(uint32_t seq) const { return pool_.pages_of(seq); }
  uint32_t refs(uint32_t page) const { return pool_.refs(page); }
  uint32_t held_from(uint32_t seq, uint32_t first) const { return pool_.held_from(seq, first); }
  // The positions `seq` could hold: its pages and the free ones, at most the cap of one request.
  uint64_t room(uint32_t seq) const {
    return std::min<uint64_t>(uint64_t(held(seq)) + pages_free(), pool_.max_pages()) * kKvPage;
  }
  // The pool row of `seq`'s position `p`, on a page it holds.
  uint32_t row(uint32_t seq, uint32_t p) const { return pool_.pages_of(seq).at(p / kKvPage) * kKvPage + p % kKvPage; }
  // Positions [begin, end) of `seq` as runs of pool rows (first row, rows), pages that follow each other merged.
  std::vector<std::pair<uint32_t, uint32_t>> runs(uint32_t seq, uint32_t begin, uint32_t end) const {
    std::vector<std::pair<uint32_t, uint32_t>> r;
    for (uint32_t p = begin; p < end;) {
      const uint32_t n = std::min(end, (p / kKvPage + 1) * kKvPage) - p;
      const uint32_t at = row(seq, p);
      if (!r.empty() && r.back().first + r.back().second == at) r.back().second += n;
      else r.push_back({at, n});
      p += n;
    }
    return r;
  }

  // The same figures for any thread, as of the last call that changed them.
  uint32_t free_now() const { return free_now_.load(std::memory_order_relaxed); }
  uint32_t total_now() const { return total_now_.load(std::memory_order_relaxed); }
  uint32_t held_now(uint32_t seq) const { return held_now_[seq].load(std::memory_order_relaxed); }
  uint32_t borrowed_now() const { return total_now() - pool_.pages_base(); }   // the pages past those it was made with

 private:
  void write_table(uint32_t seq, uint32_t index, uint32_t n) {
    const std::vector<uint32_t>& t = pool_.pages_of(seq);
    entries_.assign(n, 0u);
    for (uint32_t i = 0; i < n && index + i < t.size(); ++i) entries_[i] = t[index + i];
    for (const Card& c : cards_) c.table(seq, index, entries_);
  }
  void zero(const std::vector<KvPool::Zero>& pages) {
    rows_.clear();
    for (const KvPool::Zero& z : pages)
      if (z.rows != 0) rows_.push_back(z);
    if (rows_.empty()) return;
    for (const Card& c : cards_) c.zero(rows_);
  }
  // a copy reads rows of `seq`'s page `index` that a write from position `from` on would change
  bool read_from(uint32_t seq, uint32_t index, uint32_t from) const {
    return read_[pool_.pages_of(seq)[index]] > (from > index * kKvPage ? from - index * kKvPage : 0);
  }
  void settle_now() {
    for (const Copies& c : copies_) c.wait();
    free_leaving();
  }
  void free_leaving() {
    zero(leaving_);
    for (const KvPool::Zero& z : leaving_) pool_.free_held(z.page);
    leaving_.clear();
    std::fill(read_.begin(), read_.end(), 0u);
    reads_ = 0;
    publish();
  }
  void publish() {
    free_now_.store(pages_free(), std::memory_order_relaxed);
    total_now_.store(pool_.pages_total(), std::memory_order_relaxed);
    for (uint32_t s = 0; s < pool_.seqs(); ++s) held_now_[s].store(held(s), std::memory_order_relaxed);
  }

  KvPool pool_;
  std::vector<Card> cards_;
  std::vector<Copies> copies_;
  std::function<bool()> borrow_;
  std::vector<uint32_t> written_;       // per request
  std::vector<uint32_t> read_;          // per page: its rows [0, n) a copy to host memory may still read
  uint32_t reads_ = 0;                  // the pages with such rows
  std::vector<KvPool::Zero> leaving_;   // of them those out of every table, and their rows to zero
  std::vector<uint32_t> entries_;
  std::vector<KvPool::Zero> rows_;
  std::atomic<uint32_t> free_now_{0}, total_now_{0};
  std::unique_ptr<std::atomic<uint32_t>[]> held_now_;
};

}  // namespace mqb::mnemosyne

// ---- the chats' side: where a chat lies and how its place is given away ------------------------------------------
//
// The pool above belongs to one copy of the model; the store of chats (PrefixCache: host memory and disk) belongs to
// the whole server. One PrefixSlots serves every copy: it knows each place on the cards by its number, the engine
// says which cards a place is on (card_of), and pages are mapped only between places of the same cards. Device-free:
// the cards are behind PlaceEngine, which the request engines and the tests' stand-in implement.
namespace mqb::mnemosyne {

// The cards as the chats' side sees them: the places (one a request), their rows saved and loaded, their pages cut,
// mapped and freed. One copy of the model numbers its places from 0 (mqb::serve::ServedCopy); mqb::serve::Places numbers those
// of every copy through.
struct PlaceEngine {
  virtual ~PlaceEngine() = default;
  virtual uint32_t slots() = 0;
  // The copy a place is on: pages are shared between places of one copy only.
  virtual uint32_t copy_of(uint32_t /*slot*/) { return 0; }
  virtual uint32_t pos(uint32_t slot) = 0;
  virtual void reset(uint32_t slot) = 0;
  // The positions of a page, which are a block of the store, and the grid a kept state may lie on.
  virtual uint32_t block() = 0;
  virtual uint32_t restore_grid() = 0;
  virtual size_t state_bytes() = 0;
  virtual size_t kv_bytes(uint32_t) = 0;
  // What a stored chat must agree on with the cards that take it up again: the form of its rows, the drafters' memory.
  virtual uint64_t kv_form() = 0;
  virtual uint64_t drafter_key() = 0;
  // A prompt's end is stored with its head image where head_bytes() is not 0: the logits its first id is chosen from.
  // load_head(), behind load_state and load_kv at that position, hands the image back.
  virtual size_t head_bytes() = 0;
  virtual void load_head(uint32_t slot, const void* host) = 0;
  // A save starts its copies and returns: they run beside the cards' next work, and what they read stays as it is until
  // they end. saved(): whether all of them have; save_wait(): waits for them. Both throw where one failed.
  virtual void save_state(uint32_t slot, void*) = 0;
  // ... of the state a prompt call that runs kept at its snapshot point `at`.
  virtual void save_snapshot(uint32_t slot, uint32_t at, void*) = 0;
  virtual void save_kv(uint32_t slot, uint32_t, uint32_t, void*) = 0;
  virtual bool saved() = 0;
  virtual void save_wait() = 0;
  // The number of the last save on the cards of `slot`, and whether the saves there behind number `after` up to `upto`
  // have ended, while others may still run. An engine that does not number them answers for all.
  virtual uint64_t saves(uint32_t /*slot*/) { return 0; }
  virtual bool saves_ended(uint32_t /*slot*/, uint64_t /*after*/, uint64_t /*upto*/) { return saved(); }
  virtual void load_state(uint32_t slot, const void*, uint32_t pos) = 0;
  virtual void load_kv(uint32_t slot, uint32_t, uint32_t, const void*) = 0;
  // Between restore_beside(slot, true) and restore_beside(slot, false) load_state and load_kv return with their copies
  // still running, beside the other places' steps. The place they fill gets no other call until restore_done(slot) says
  // they have ended, or restore_wait(slot) has waited for them; the host memory stays as it is until then. Both throw
  // where a copy failed.
  virtual void restore_beside(uint32_t slot, bool on) = 0;
  virtual bool restore_done(uint32_t slot) = 0;
  virtual void restore_wait(uint32_t slot) = 0;
  // The place keeps the rows below `upto` and gives the pages behind them back; its state is unknown until one is
  // loaded. share_page: page `index` of the place is the one of place `from`, read-only until one of them writes there.
  virtual void keep_pages(uint32_t slot, uint32_t upto) = 0;
  virtual bool share_page(uint32_t slot, uint32_t index, uint32_t from) = 0;
};

// Per slot: the scheduler's prefix-cache calls. PrefixSlots is the implementation
// over PrefixCache; a null cache means reset() and a full prefill per request.
struct SlotCacheIface {
  virtual ~SlotCacheIface() = default;
  // Positions of `prompt` the slot's resident session already holds (slot affinity).
  virtual uint32_t match(uint32_t slot, const std::vector<uint32_t>& prompt) = 0;
  // Where the chat of `prompt` lies, wherever that is, asked for a request that would start in `slot`: on that place,
  // on its cards in another session (whose whole pages the request maps and takes no free page for), and in the store,
  // in host memory or on disk. Nothing is pinned or read; what begin() then restores may be less.
  struct Known {
    uint32_t here = 0;        // the ids of the prompt the place's own session holds (match)
    uint32_t on_cards = 0;    // the ids another session on the place's cards holds
    int donor = -1;           // ... and that session's place
    uint32_t in_store = 0;    // the position the store restores the prompt at (0: none)
    bool from_disk = false;   // ... with entries only its files hold
  };
  virtual Known known(uint32_t slot, const std::vector<uint32_t>& prompt) {
    return {.here = match(slot, prompt)};
  }
  // At the slot grant: plan `prompt` against the slot's resident session and the host
  // store, restore into the slot; returns the positions reused: fewer than prompt.size(), or with `whole` all of them
  // where the prompt's end is in the store - its head image is then handed over (PlaceEngine::load_head) and no pass
  // runs. `beside`: what is restored may still be on its way from host memory when begin returns
  // (PlaceEngine::restore_beside); the slot gets no call before filling(slot) says false.
  // kFromDisk: what it is to restore lies in files alone, which are read into host memory first, whatever `beside`
  // says. The slot is as it was, and begin is called again once reading(slot) says false. It may return kFromDisk
  // again: its files are read behind those of a request that asked before it, and a file that is gone or damaged
  // sends it to an earlier point. Until then the slot gets no call but that one and fail().
  static constexpr uint32_t kFromDisk = UINT32_MAX;
  virtual uint32_t begin(uint32_t slot, const std::vector<uint32_t>& prompt, bool whole = false,
                         bool beside = false) = 0;
  // True while the files begin() returned kFromDisk for are read or wait their turn; `wait`: waits a few ms at most
  // for one of them.
  virtual bool reading(uint32_t /*slot*/, bool /*wait*/ = false) { return false; }
  // True while the restore begin() started for the slot still runs; `wait`: waits for it. Throws where it failed: the
  // slot's session is then unknown.
  virtual bool filling(uint32_t /*slot*/, bool /*wait*/ = false) { return false; }
  // Before the prompt call that ends the slot's prompt: host memory for the prompt's head image
  // (PlaceEngine::head_bytes) where prefilled() is to store the prompt's end whatever its position, so that the
  // same prompt sent again needs no pass. Null: not. `alone`: no other request holds a slot. The slot's next step waits
  // for the copy of its state, and a step is every decoding request's, so beside others only a prompt seen before is
  // stored so; the points a longer prompt restores from are stored either way.
  virtual void* prompt_end(uint32_t /*slot*/, bool /*alone*/) { return nullptr; }
  // After begin(): the prompt's first `system` ids are its chat's system prompt and tools. Returns the snapshot point
  // at their end that the prompt pass stops at (mqb::prefill::system_point; 0: none, also when no earlier request had them),
  // where prefilled() stores a snapshot;
  // one the store already has counts as used.
  virtual uint32_t system_point(uint32_t /*slot*/, uint32_t /*system*/, uint32_t /*pass_end*/) { return 0; }
  // After a prefill call: the slot holds prompt[0:end); `last` when the prompt is in. `pass_end`: where the prompt
  // pass ends (len, or len - 1 under --prefix-split-last), whose grid point is a snapshot point.
  virtual void prefilled(uint32_t slot, uint32_t end, bool last, uint32_t pass_end) = 0;
  virtual void fed(uint32_t slot, uint32_t id) = 0;   // every id a step consumed
  // prefilled() at a snapshot point inside a prompt call that runs, whose later rows run on beside the copies.
  virtual void passing(uint32_t slot, uint32_t end, uint32_t pass_end) { prefilled(slot, end, false, pass_end); }
  virtual void end(uint32_t slot) = 0;   // request end: snapshot the slot's final state
  // The snapshots whose copies run beside the cards' next work are waited for and become restorable; settle_ended: only once they have ended, no wait. The scheduler calls that after each step and
  // prompt call, settle() before it sleeps.
  virtual void settle() {}
  virtual void settle_ended() { settle(); }
  virtual void fail(uint32_t slot) = 0;  // the slot's session is unknown after an error
  // positions the slot's resident session holds (what a grant there would evict);
  // the grant prefers, among equal matches, the slot that holds least.
  virtual uint32_t held(uint32_t /*slot*/) { return 0; }
  // positions of it a prompt must share to be that session's next turn: up to the restore point near its last prompt's
  // end. Such a prompt drops the answer alone (a turn without the thinking, the same prompt again), whose rows no other
  // prompt goes on from.
  virtual uint32_t turn_from(uint32_t slot) { return held(slot); }
  // A request that continues the first `upto` ids of the slot's session is about to take the slot, before any of the
  // session's rows leave the card: what the cache still needs of them it copies now.
  virtual void leaving(uint32_t /*slot*/, uint32_t /*upto*/) {}
  // Asked before the slot is given to a request that continues the first `upto` ids of its session, while other
  // requests can step meanwhile: what the store still needs of the session's rows starts on its way now (as leaving
  // does), beside the engine's work. True while copies that read the slot's state or rows still run: given away now,
  // the slot's next call and the pages its session gives back would wait for them.
  virtual bool vacating(uint32_t /*slot*/, uint32_t /*upto*/) { return false; }
  // the slot's idle session leaves the card (its KV pages went back to the pool). Its entries in the host
  // store - stored when its request ended - stay until it comes back (as many held sessions as slots, the oldest let
  // go first). Returns the positions its next turn can restore from them (0: none - it prefills again). Given up for
  // a request that continues only its first `upto` ids, it holds nothing: that request restores at once.
  virtual uint32_t evict(uint32_t slot, uint32_t /*upto*/) {
    fail(slot);
    return 0;
  }
  // The slot's request pauses: its state and every KV row as the card holds them now go to host memory, whoever wrote
  // them, until unpark() puts them back into a slot - the next step there computes what it would have here - or drop()
  // gives them up. Returns the handle (0: no memory for it; the slot is as it was).
  virtual uint64_t park(uint32_t /*slot*/) { return 0; }
  virtual void unpark(uint32_t /*slot*/, uint64_t /*handle*/) {}
  virtual void drop(uint64_t /*handle*/) {}
  // Between two calls of the engine: parts of the store go back to a machine short of host memory (PrefixCache::ease).
  virtual void ease() {}
};

// The one way a chat's place on the cards is given away, whoever asks (a new request's grant, an eviction for pages,
// a segment on its way back, a request put back in the queue). The order loses nothing: the store first copies what
// it still needs of the rows, then the rows leave the card and their pages are free. `continues`: the ids of the
// session the request that takes the place goes on from (UINT32_MAX: none does). `grant`: that request is being
// granted - its next turn keeps every row, and with `rows_stay` the rows below `continues` stay and those behind are cut
// behind them (PlaceEngine::keep_pages). `cache` null: no store, the rows are dropped.
struct GivenAway {
  bool left = false;          // the session left the card whole
  uint32_t restorable = 0;    // then: the positions its next turn restores from the store (0: it prefills again)
};
GivenAway give_away(PlaceEngine& engine, SlotCacheIface* cache, uint32_t slot, uint32_t continues,
                    bool grant = false, bool rows_stay = false);

// The prefix cache per slot: one host store (PrefixCache) shared by the slots, one resident
// session per slot. Blocks and a snapshot are stored after the prefill call that reaches a
// block end, the prompt pass's grid point or the end of the chat's system prompt and tools
// (the engine's cut, or the scheduler's, ends a call there; no in-prefill
// hook: a chunk that is not a block multiple stores its crossed blocks at the next such call).
// The prompt's end is stored on the grid, and wherever it sits with its head image (prompt_end). `--prefix-split-last`
//: the scheduler calls prefilled(slot, len - 1, true, len - 1) after the prefill to len - 1
// (the prompt-end snapshot there) and fed(slot, last id) after the replay.
class PrefixSlots : public SlotCacheIface {
 public:
  // `disk`: the disk tier's directory and cap (null: no disk tier).
  // `recompute_answers`: a hit never resumes from state decode wrote (a slot's session, a request end,
  // a page another slot's answer wrote), so the prompt pass computes an earlier answer's ids again.
  PrefixSlots(PlaceEngine& engine, size_t budget_bytes, HostAlloc& alloc, const DiskConfig* disk = nullptr,
              bool recompute_answers = false);
  ~PrefixSlots() override;
  uint32_t match(uint32_t slot, const std::vector<uint32_t>& prompt) override;
  Known known(uint32_t slot, const std::vector<uint32_t>& prompt) override;
  uint32_t begin(uint32_t slot, const std::vector<uint32_t>& prompt, bool whole = false, bool beside = false) override;
  void* prompt_end(uint32_t slot, bool alone) override;
  uint32_t system_point(uint32_t slot, uint32_t system, uint32_t pass_end) override;
  void prefilled(uint32_t slot, uint32_t end, bool last, uint32_t pass_end) override;
  void passing(uint32_t slot, uint32_t end, uint32_t pass_end) override;
  void fed(uint32_t slot, uint32_t id) override;
  void end(uint32_t slot) override;
  void settle() override;   // never throws: a copy that failed is said, its slot's session given up
  void settle_ended() override;
  void fail(uint32_t slot) override;
  uint32_t held(uint32_t slot) override;
  uint32_t turn_from(uint32_t slot) override;
  uint32_t evict(uint32_t slot, uint32_t upto) override;
  void leaving(uint32_t slot, uint32_t upto) override;
  bool vacating(uint32_t slot, uint32_t upto) override;
  bool reading(uint32_t slot, bool wait = false) override;
  bool filling(uint32_t slot, bool wait = false) override;
  uint64_t park(uint32_t slot) override;
  void unpark(uint32_t slot, uint64_t handle) override;
  void drop(uint64_t handle) override;
  void ease() override;

  PrefixCache& cache() { return cache_; }
  PrefixCache::Plan::Kind last_kind(uint32_t slot) const { return slots_.at(slot).report.kind; }
  // the slot's last begin(), and the time its snapshots took since
  const PrefixReport& report(uint32_t slot) const { return slots_.at(slot).report; }

 private:
  struct Slot {
    std::vector<uint32_t> resident;   // ids the slot's session holds (valid only)
    std::vector<uint32_t> prompt;     // the prompt being prefilled
    bool valid = false;
    bool decoded = false;             // decode wrote the resident session's last rows
    bool left = false;                // leaving() has copied what the store needs: begin() copies nothing more
    bool filling = false;             // begin()'s restore is still on its way: no page of it is shared, nothing stored
    bool reading = false;             // begin() waits for files: as filling, and the pages it holds are nobody's rows
    PrefixCache::Reads reads;         // ... their entries, held
    std::chrono::steady_clock::time_point asked;   // when begin() first looked for the prompt
    uint64_t session = 0;             // counts the sessions the place has held (evict, a begin that does not continue)
    uint32_t pass_end = 0;            // resident[0:pass_end) the prompt pass wrote
    uint32_t system_at = 0;           // system_point's
    PrefixReport report;
    bool again = false;               // the prompt was seen before (seen_)
    bool whole = false;               // prompt_end's: the prompt's end is stored with its head image
    void* head = nullptr;             // ... which the prefill call leaves here (head_bytes() of the store's allocator)
  };
  // evicted sessions' ids and their held entries (PrefixCache::keep), oldest first, as many as slots.
  struct Held {
    std::vector<uint32_t> ids;
    uint64_t handle = 0;
  };
  std::deque<Held> held_;
  // paused requests' sessions by handle (park)
  struct Parked {
    Slot slot;
    uint32_t pos = 0;
    PrefixCache::Aside aside;
  };
  std::map<uint64_t, Parked> parked_;
  uint64_t next_park_ = 0;
  // snapshots whose copies run beside the engine's next work: reserved in the store, committed by settle()
  struct Open {
    uint32_t slot = 0, end = 0;
    PrefixCache::Slot entries;
    bool request_end = false;
    uint64_t session = 0;        // the place's session then (Slot::session): by settle() another chat may hold the place
    std::vector<uint32_t> ids;   // a request end's: the line stored, for a prompt that asks once the session has left
    uint64_t after = 0, upto = 0;   // its copies' numbers: behind `after`, up to `upto` (PlaceEngine::saves)
  };
  std::vector<Open> open_;       // in their order
  bool copied(const Open& o) { return engine_.saves_ended(o.slot, o.after, o.upto); }
  void close(size_t n, bool done);   // the first `n`: committed, or given up where a copy failed
  void stored(uint32_t slot, uint32_t end) const;   // says so when the request end is not in the store
  void release_plan();
  uint32_t filling_ = 0;            // the slots whose restore is on its way: the store's entries they read stay pinned
  void filled(uint32_t slot);       // the slot's restore has ended, waited for where it still ran
  // The copies may run on beside the engine's next work (then open_ holds the entries). `head`: the prompt's end, with
  // its head image.
  void store(uint32_t slot, uint32_t end, bool anywhere, bool request_end, bool head = false, bool fill = false);
  void ended() noexcept;          // every copy to the store has ended, whatever became of it
  void to_store(uint32_t slot);   // a session about to leave its card: the rows of its hollow blocks go to the store
  bool passing_ = false;   // passing()'s store: the state is the running call's at its snapshot point
  int donor_of(uint32_t slot, const std::vector<uint32_t>& prompt, uint32_t upto) const;

  PlaceEngine& engine_;
  bool recompute_;
  PrefixCache cache_;
  void* heads_ = nullptr;   // the slots' head images, slot after slot (prompt_end)
  static constexpr size_t kSeen = 256;
  std::deque<size_t> seen_;   // the last kSeen different prompts, hashed, the latest first
  std::vector<Slot> slots_;
};

}  // namespace mqb::mnemosyne
