#pragma once
// A copy of the model as the scheduler serves it: the rounds of its requests (mqb::berghain::Round), their pages, and their
// chats on the cards (PlaceEngine, its places numbered from 0). It names no model, no number of cards and no drafter.
// A server has one or several copies; Places numbers the places of all of them through.
//
// Threads: one thread calls a copy at a time; a round that runs keeps every other call away. pages() and refused() alone
// may be asked by any thread at any time.
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "mqb/berghain/round.h"
#include "mqb/media_tower/media.h"
#include "mqb/mnemosyne/mqb_mnemosyne.h"

namespace mqb::serve {

class ServedCopy : public mnemosyne::PlaceEngine {
 public:
  virtual berghain::Round& rounds() = 0;
  // What a request may reach (its prompt and its answer), and the rows a step writes for one request at most.
  virtual uint32_t max_len() = 0;
  virtual uint32_t step_rows() = 0;
  // The logits of a row, and the ids below which they stand for a token.
  virtual uint32_t vocab() = 0;
  virtual uint32_t vocab_used() = 0;
  // What is wrong with a prompt and its images, before it waits for a place; empty where it is read. Any thread may ask at
  // any time.
  virtual std::string refused(std::span<const uint32_t> prompt, const media_tower::Placed* media) = 0;
  // Of a prompt that ends at `end`: the next point behind `pos` where a prompt call is cut and the state is kept; `end`
  // where none lies before it.
  virtual uint32_t next_point(uint32_t pos, uint32_t end) = 0;

  // `prompt` waits for its turn and will be read from `from` on: what its first call needs from the drive may be read
  // meanwhile (XMXCaesar::expect). Letting go the return ends what has not begun.
  virtual std::shared_ptr<void> expect(std::span<const uint32_t> /*prompt*/, uint32_t /*from*/) { return {}; }

  // The copy's K/V pages: those it has now, the free ones, those borrowed from another part of the cards' memory, and
  // the most they may grow to.
  struct Pages {
    uint32_t now = 0, free = 0, borrowed = 0, ceiling = 0;
  };
  virtual Pages pages() = 0;
  virtual uint32_t pages_held(uint32_t slot) = 0;
  // The request's pages reach `upto`; false, and nothing changed, where the free ones do not cover it.
  virtual bool take_pages(uint32_t slot, uint32_t upto) = 0;
  // More pages from the lender; false: none left. give_back(): the last borrowed ones go back; false: one of them is in
  // use, and pages_in_last() says how many of them a place holds.
  virtual bool borrow_pages() { return false; }
  virtual bool give_back_pages() { return false; }
  virtual uint32_t pages_in_last(uint32_t /*slot*/) { return 0; }
  virtual std::string_view lender() { return {}; }

  // Between requests: the copy as its start left it, no chat on its places and every borrowed page back.
  virtual void reset_to_load() = 0;

  // A failed call took the request's state; the cards are well.
  virtual bool state_lost(uint32_t slot) = 0;
  // The request's image rows and positions (null: none, positions are the index).
  virtual void set_media(uint32_t /*slot*/, std::shared_ptr<const media_tower::Placed> rows) {
    if (rows) throw std::logic_error("this model takes no images");
  }
  // The head image load_head() handed back for this place, until the place's next call.
  virtual std::span<const float> head(uint32_t slot) = 0;
  // Who is told of a snapshot point inside a prompt call that runs, on the thread that runs it (null: nobody).
  virtual void on_stored(std::function<void(uint32_t slot, uint32_t at)> stored) = 0;
};

// The places of every copy, copy after copy.
class Places final : public mnemosyne::PlaceEngine {
 public:
  explicit Places(std::span<ServedCopy* const> copies) : copies_(copies.begin(), copies.end()) {
    if (copies_.empty()) throw std::invalid_argument("a server has a copy of its model");
    for (uint32_t c = 0; c < copies_.size(); ++c)
      for (uint32_t r = 0; r < copies_[c]->slots(); ++r) at_.push_back({c, r});
  }
  uint32_t copies() const { return uint32_t(copies_.size()); }
  ServedCopy& copy(uint32_t c) { return *copies_.at(c); }
  ServedCopy& of(uint32_t slot) { return *copies_[at_.at(slot).copy]; }
  uint32_t request(uint32_t slot) const { return at_.at(slot).request; }

  uint32_t slots() override { return uint32_t(at_.size()); }
  uint32_t copy_of(uint32_t slot) override { return at_.at(slot).copy; }
  uint32_t pos(uint32_t s) override { return of(s).pos(request(s)); }
  void reset(uint32_t s) override { of(s).reset(request(s)); }
  uint32_t block() override { return copies_[0]->block(); }
  uint32_t restore_grid() override { return copies_[0]->restore_grid(); }
  size_t state_bytes() override { return copies_[0]->state_bytes(); }
  size_t kv_bytes(uint32_t n) override { return copies_[0]->kv_bytes(n); }
  uint64_t kv_form() override { return copies_[0]->kv_form(); }
  uint64_t drafter_key() override { return copies_[0]->drafter_key(); }
  size_t head_bytes() override { return copies_[0]->head_bytes(); }
  void load_head(uint32_t s, const void* host) override { of(s).load_head(request(s), host); }
  void save_state(uint32_t s, void* host) override { of(s).save_state(request(s), host); }
  void save_snapshot(uint32_t s, uint32_t at, void* host) override { of(s).save_snapshot(request(s), at, host); }
  void save_kv(uint32_t s, uint32_t b, uint32_t e, void* host) override { of(s).save_kv(request(s), b, e, host); }
  bool saved() override {
    bool all = true;
    for (ServedCopy* c : copies_) all = c->saved() && all;
    return all;
  }
  void save_wait() override {
    for (ServedCopy* c : copies_) c->save_wait();
  }
  uint64_t saves(uint32_t s) override { return of(s).saves(request(s)); }
  bool saves_ended(uint32_t s, uint64_t after, uint64_t upto) override {
    return of(s).saves_ended(request(s), after, upto);
  }
  void load_state(uint32_t s, const void* host, uint32_t pos) override { of(s).load_state(request(s), host, pos); }
  void load_kv(uint32_t s, uint32_t b, uint32_t e, const void* host) override { of(s).load_kv(request(s), b, e, host); }
  void restore_beside(uint32_t s, bool on) override { of(s).restore_beside(request(s), on); }
  bool restore_done(uint32_t s) override { return of(s).restore_done(request(s)); }
  void restore_wait(uint32_t s) override { of(s).restore_wait(request(s)); }
  void keep_pages(uint32_t s, uint32_t upto) override { of(s).keep_pages(request(s), upto); }
  bool share_page(uint32_t s, uint32_t index, uint32_t from) override {
    return copy_of(s) == copy_of(from) && of(s).share_page(request(s), index, request(from));
  }

 private:
  struct At {
    uint32_t copy = 0, request = 0;
  };
  std::vector<ServedCopy*> copies_;
  std::vector<At> at_;
};

}  // namespace mqb::serve
