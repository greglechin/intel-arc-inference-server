#pragma once
// The prompts' encode memos, kept by chat. A memo holds the last prompt it encoded, so a chat's next prompt keeps the
// ids of what it shares with its last one. With one memo, every request beside another chat's finds that chat's text
// and encodes its whole prompt again; here each chat finds its own.
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <vector>

namespace server {

// `slots` memos of type M. take() hands one out for a prompt and marks it in use until the lease ends, so several
// threads encode at once, each on a memo of its own.
template <class M>
class MemoTable {
 public:
  // 16: the most requests at once (two cards).
  explicit MemoTable(size_t slots = 16) : slots_(slots) {}

  class Lease {
   public:
    Lease() = default;
    Lease(MemoTable* table, size_t slot) : table_(table), slot_(slot) {}
    Lease(Lease&& o) noexcept : table_(o.table_), slot_(o.slot_) { o.table_ = nullptr; }
    Lease& operator=(Lease&&) = delete;
    ~Lease() {
      if (table_ == nullptr) return;
      const std::lock_guard<std::mutex> lock(table_->mutex_);
      table_->slots_[slot_].busy = false;
    }
    // false: every memo is in use by another thread; the caller encodes without one
    explicit operator bool() const { return table_ != nullptr; }
    M& operator*() const { return table_->slots_[slot_].memo; }

   private:
    MemoTable* table_ = nullptr;
    size_t slot_ = 0;
  };

  // The memo for a prompt. `shared(memo)`: how much of the prompt the memo already holds (its text's leading bytes,
  // its leading pieces); `own(memo, n)`: whether a memo that shares n is the prompt's own chat's (the prompt keeps all
  // of it but its end). The memo that shares the most, when it is the chat's own: the prompt goes on in place.
  // Otherwise it is another chat's with the same start (a system prompt): the prompt starts from a copy of it in the
  // memo used longest ago, and the other chat keeps its own. Nothing shared: the memo used longest ago, empty.
  template <class Shared, class Own>
  Lease take(Shared&& shared, Own&& own) {
    const std::lock_guard<std::mutex> lock(mutex_);
    size_t best = kNone, most = 0, oldest = kNone;
    for (size_t i = 0; i < slots_.size(); ++i) {
      if (slots_[i].busy) continue;
      if (oldest == kNone || slots_[i].used < slots_[oldest].used) oldest = i;
      const size_t n = slots_[i].used == 0 ? 0 : shared(slots_[i].memo);
      if (n > most) best = i, most = n;
    }
    if (oldest == kNone) {
      ++misses_;
      return {};
    }
    size_t slot = oldest;
    if (best != kNone && own(slots_[best].memo, most)) {
      slot = best;
      ++hits_;
    } else if (best != kNone) {
      if (slot != best) slots_[slot].memo = slots_[best].memo;
      ++copies_;
    } else {
      slots_[slot].memo = M{};
      ++misses_;
    }
    slots_[slot].busy = true;
    slots_[slot].used = ++clock_;
    return {this, slot};
  }

  // Prompts that went on from their chat's memo, that started from a copy of another chat's, and that found nothing.
  uint64_t hits() const { return hits_; }
  uint64_t copies() const { return copies_; }
  uint64_t misses() const { return misses_; }

 private:
  static constexpr size_t kNone = std::numeric_limits<size_t>::max();
  struct Slot {
    M memo;
    uint64_t used = 0;   // the clock at its last use; 0: never used
    bool busy = false;
  };
  std::mutex mutex_;
  std::vector<Slot> slots_;
  uint64_t clock_ = 0;
  std::atomic<uint64_t> hits_{0}, copies_{0}, misses_{0};
};

}  // namespace server
