#include "mqb/mnemosyne/prefix_cache.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <format>
#include <iterator>
#include <map>
#include <optional>
#include <print>
#include <ranges>
#include <stdexcept>
#include <string>
#include <utility>

#include "mqb/prefill/prefill_chunks.h"

namespace mqb::mnemosyne {

struct PrefixCache::Entry {
  bool is_block = true;
  Entry* parent = nullptr;               // nullptr only for the root
  uint64_t hash = 0;                     // the chain: hash(parent->hash, ids)
  uint64_t id = 0;                       // the disk tier's chain (disk_chain), set when the tier is on
  uint32_t begin = 0, end = 0;           // KV [begin, end); a snapshot's pos is `end`
  std::vector<uint32_t> ids;             // ids [begin, end), exact
  void* state = nullptr;                 // snapshot only
  void* kv = nullptr;                    // KV [begin, end) in save_kv's layout (may be null)
  void* head = nullptr;                  // a prompt-end snapshot's head image (may be null)
  size_t bytes = 0;                      // everything it holds
  // A snapshot's allocations: `state`, `head` (the head image, where it keeps one) and `kv`, the tail's KV.
  // `state_alloc` is the state's and the head's bytes together, as its file holds them in a row; the rest of `bytes`
  // is the KV. A block's one allocation is `kv`.
  size_t state_alloc = 0;
  std::vector<Entry*> children;
  uint64_t lru = 0;
  int pins = 0;
  int held = 0;                          // keep()'s: it may become a stub, never leave the tree
  bool ready = false;
  // The disk tier. A stub (resident false) is an entry only its file holds: its ids, sizes and place in the tree stay
  // (`bytes` and `state_alloc` are what a promotion allocates), its memory is gone.
  bool resident = true;
  // A block whose memory a full store took while a card held its rows (on_card): not resident, no file, its ids and
  // its place in the tree stay. `cards`: the holders whose line it is on.
  bool hollow = false;
  int cards = 0;
  bool with_head = false;                // a snapshot that keeps a head image
  bool anywhere = false;                 // a restore point off the grid (reserve's `anywhere`)
  bool on_disk = false;                  // its file is complete
  bool writing = false;                  // queued for the writer: its memory must stay as it is
  bool reading = false;                  // queued for the reader, which fills its memory: resident, and no hit yet
  double read_ms = 0;                    // what its last read took
  bool dead = false;                     // its file is gone (or its parent's is): never a hit again
  bool in_plan = false;                  // plan() holds a pointer to it: it may become a stub, never leave the tree
  int res_kids = 0;                      // children that are resident
  std::string file;
  // A snapshot's: the end of a system prompt and tools that a second chat brought (used()).
  bool system = false;
  // A snapshot's place among the resident ones of its line, as mark_old() last found it.
  Entry* next = nullptr;                 // a restore point that follows it with none between
  uint32_t lines = 0;                    // how many such there are: above 1 chats part here
  uint32_t behind = 0;                   // the restore points behind it on its longest line
  bool pass_behind = false;              // one of them is the prompt pass's
  int old = 0;                           // 0: kept until the least recently used goes; 2 goes before 1
};

namespace {
uint64_t splitmix(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

// The marker of a zero-byte snapshot's storage (reserve()); never read or written.
uint8_t kNoBytes = 0;

bool same_ids(const std::vector<uint32_t>& a, const uint32_t* b) {
  return std::memcmp(a.data(), b, a.size() * sizeof(uint32_t)) == 0;
}

// Children are in the order of their ids, so those that go on from a snapshot's ids follow it (mark_old).
void add_child(PrefixCache::Entry* parent, PrefixCache::Entry* e) {
  parent->children.insert(std::ranges::upper_bound(parent->children, e->ids, {}, &PrefixCache::Entry::ids), e);
}
}  // namespace

const char* plan_kind_name(PrefixCache::Plan::Kind k) {
  switch (k) {
    case PrefixCache::Plan::Cold: return "cold";
    case PrefixCache::Plan::Continue: return "continue";
    case PrefixCache::Plan::Restore: return "restore";
  }
  return "?";
}

uint64_t store_root(uint64_t kv_form, uint64_t drafter_key) {
  if (drafter_key == 0) return kv_form;
  return splitmix(kv_form ^ splitmix(drafter_key ^ 0xD5A61266F0C9392Cull));
}

PrefixCache::PrefixCache(size_t budget_bytes, size_t state_bytes, size_t kv_bytes_per_pos,
                         uint32_t block, HostAlloc& alloc, HashFn hash, uint64_t kv_form, uint32_t grid)
    : PrefixCache(budget_bytes, state_bytes, [kv_bytes_per_pos](uint32_t n) { return kv_bytes_per_pos * n; },
                  block, alloc, std::move(hash), kv_form, 0, grid) {}

PrefixCache::PrefixCache(size_t budget_bytes, size_t state_bytes, KvBytesFn kv_bytes, uint32_t block,
                         HostAlloc& alloc, HashFn hash, uint64_t kv_form, size_t head_bytes, uint32_t grid)
    : asked_(budget_bytes),
      budget_(std::min(budget_bytes, alloc.held_bytes())),
      state_bytes_(state_bytes),
      head_bytes_(head_bytes),
      kv_bytes_(std::move(kv_bytes)),
      block_(block),
      grid_(grid),
      alloc_(alloc),
      hash_(std::move(hash)),
      root_(std::make_unique<Entry>()) {
  root_->ready = true;
  root_->hash = kv_form;   // every chain starts from the KV form (0 = bf16)
  root_->id = kv_form;
}

PrefixCache::~PrefixCache() {
  disk_.reset();   // the writer finishes before the memory it reads from goes back
  for (auto& e : all_) everybody_wants_a_backstage_pass(*e);
}

std::array<HostAlloc::Held, 3> PrefixCache::allocations(const Entry& e) const {
  if (!e.resident) return {};
  const size_t hb = e.with_head ? head_bytes_ : 0, sb = e.state_alloc - hb, kv = e.bytes - e.state_alloc;
  return {{{sb ? e.state : nullptr, sb}, {hb ? e.head : nullptr, hb}, {kv ? e.kv : nullptr, kv}}};
}

bool PrefixCache::makes_room(const Entry& e, size_t bytes) const {
  std::array<HostAlloc::Held, 3> gone = allocations(e);
  const auto end = std::remove_if(gone.begin(), gone.end(), [](const HostAlloc::Held& h) { return h.p == nullptr; });
  return alloc_.fits_without(bytes, {gone.begin(), end});
}

// The entry's memory, each allocation counted in used_ as it is made so that the budget holds them all: all of it
// or none.
bool PrefixCache::take(Entry& e) {
  const size_t hb = e.with_head ? head_bytes_ : 0, sb = e.state_alloc - hb, kv = e.bytes - e.state_alloc;
  // an engine without recurrent state has an empty snapshot at a block end - a restore point that costs nothing. It
  // gets no allocation (a HostAlloc need not hand out zero bytes) and a non-null marker, so the slot is still filled
  // (save_state of zero bytes) and plan() still hands it to load_state, which restores pos alone.
  void* got[3] = {e.is_block || sb != 0 ? nullptr : static_cast<void*>(&kNoBytes), nullptr, nullptr};
  const size_t want[3] = {sb, hb, kv};
  for (int i = 0; i < 3; ++i) {
    if (want[i] == 0) continue;
    if ((got[i] = alloc(want[i])) == nullptr) {
      for (int j = 0; j < i; ++j)
        if (want[j] != 0) {
          alloc_.free(got[j], want[j]);
          used_ -= want[j];
        }
      return false;
    }
    used_ += want[i];
  }
  e.state = got[0];
  e.head = got[1];
  e.kv = got[2];
  return true;
}

void PrefixCache::everybody_wants_a_backstage_pass(const Entry& e) {
  if (!e.resident) return;
  for (const HostAlloc::Held& h : allocations(e))
    if (h.p) alloc_.free(const_cast<void*>(h.p), h.bytes);
}

size_t PrefixCache::entries() const { return n_resident_; }

uint64_t PrefixCache::hash(uint64_t parent, const uint32_t* ids, size_t n) const {
  if (hash_) return hash_(parent, ids, n);
  uint64_t h = splitmix(parent ^ 0x5851F42D4C957F2Dull);
  for (size_t i = 0; i < n; ++i) h = splitmix(h ^ ids[i]);
  return splitmix(h ^ n);
}

PrefixCache::Entry* PrefixCache::find_block(Entry* parent, const uint32_t* ids, bool reserved) const {
  const uint64_t h = hash(parent->hash, ids, block_);
  for (Entry* c : parent->children)
    if (c->is_block && (c->ready || reserved) && !c->dead && c->hash == h && same_ids(c->ids, ids)) return c;
  return nullptr;
}

PrefixCache::Entry* PrefixCache::find_snap(Entry* parent, const uint32_t* ids,
                                           uint32_t end) const {
  const uint32_t n = end - parent->end;
  const uint64_t h = hash(parent->hash, ids, n);
  for (Entry* c : parent->children)
    if (!c->is_block && !c->dead && c->end == end && c->hash == h && same_ids(c->ids, ids)) return c;
  return nullptr;
}

void PrefixCache::pin(Entry* e) {
  ++e->pins;
  pinned_.push_back(e);
}

void PrefixCache::but_a_rooms_too_small_cant_fit_that_mass(Entry* e) {
  Entry* p = e->parent;
  p->children.erase(std::find(p->children.begin(), p->children.end(), e));
  everybody_wants_a_backstage_pass(*e);
  if (e->resident) {
    used_ -= e->bytes;
    --n_resident_;
    --p->res_kids;
  }
  if (e->dead) --n_dead_;
  if (const auto f = by_file_.find(e->file); f != by_file_.end() && f->second == e) by_file_.erase(f);
  if (e->cards != 0)
    for (auto& [holder, line] : card_) std::erase(line, e);
  auto it = std::find_if(all_.begin(), all_.end(), [e](const auto& u) { return u.get() == e; });
  all_.erase(it);
  // a hollow block nothing hangs off and no card holds leads nowhere
  if (p->hollow && !p->resident && p->children.empty() && p->cards == 0 && p->pins == 0 && !p->in_plan)
    but_a_rooms_too_small_cant_fit_that_mass(p);
}

bool PrefixCache::evictable(const Entry& e) const {
  return e.pins == 0 && e.ready && !e.writing && !e.reading &&
         ((!e.in_plan && e.held == 0) || (e.on_disk && !e.dead));   // else it would leave the tree under plan(), keep()
}

// Which snapshots go first when room is needed: one with two or more restore points behind it on its line, whose chat
// starts its next turn from the last of them. The last two of every line are kept, a snapshot where chats part, the end
// of a system prompt and tools that a second chat brought, and one used since the point behind it was (a chat that goes
// on from it has stored none of its own yet). Of those that go, the one before the last prompt's own points goes last
// (`old` 1): a turn that rewrites the end of its last message starts there. The KV blocks stay, the later points need
// them.
// One walk over the tree, each snapshot's ids compared with those of the ones open before it.
void PrefixCache::mark_old() {
  for (const auto& e : all_) e->old = 0;
  std::vector<std::pair<Entry*, Entry*>> found;   // a snapshot, the one before it on its line; in the tree's order
  std::vector<Entry*> open;                       // the snapshots whose ids the walk's place starts with
  const auto walk = [&](this const auto& self, const Entry& node) -> void {
    const size_t above = open.size();
    for (Entry* c : node.children) {
      if (c->dead || (!c->is_block && !(c->ready && c->resident))) continue;
      while (open.size() > above &&
             (open.back()->ids.size() > c->ids.size() || !same_ids(open.back()->ids, c->ids.data())))
        open.pop_back();
      if (c->is_block) {
        self(*c);
        continue;
      }
      c->next = nullptr;
      c->lines = c->behind = 0;
      c->pass_behind = false;
      found.emplace_back(c, open.empty() ? nullptr : open.back());
      open.push_back(c);
    }
    open.resize(above);
  };
  walk(*root_);
  for (const auto& [e, before] : found | std::views::reverse) {   // what is behind a snapshot is done before it
    const bool point = e->anywhere ? !prompt_pass_only_ : e->end % grid_ == 0;   // plan(): a longer prompt starts there
    if (e->lines == 1 && !e->system && e->lru < e->next->lru)
      e->old = !point || e->next->pass_behind ? 2 : e->behind > 1 ? 1 : 0;
    if (before == nullptr) continue;
    if (point) {
      ++before->lines;
      before->next = e;
    } else if (e->lines != 0) {   // only the same prompt whole starts there: the one before gets what is behind it
      before->lines += e->lines;
      before->next = e->next;
    }
    before->behind = std::max(before->behind, e->behind + (point ? 1 : 0));
    before->pass_behind |= e->pass_behind || (point && !e->anywhere);
  }
}

bool PrefixCache::evict_one(size_t room) {
  reap();
  mark_old();
  Entry* victim = nullptr;
  Entry* held = nullptr;   // the least recently used block whose rows a card holds
  // `room`: only an entry whose memory, once free, lets the allocator place that many bytes - the first such in the
  // order below. Where none does, the order alone decides, as for the budget.
  const auto serves = [&](const Entry& e) { return room == 0 || makes_room(e, room); };
  for (auto& u : all_) {
    Entry* e = u.get();
    if (!e->resident || !evictable(*e)) continue;
    if (e->is_block && e->cards != 0 && (!disk_ || e->on_disk) && (held == nullptr || e->lru < held->lru) && serves(*e))
      held = e;
    if (e->res_kids != 0) continue;
    if ((victim == nullptr || e->old > victim->old || (e->old == victim->old && e->lru < victim->lru)) && serves(*e))
      victim = e;
  }
  if (room != 0 && victim == nullptr && held == nullptr) return evict_one(0);
  if (room != 0) ++room_drops_;
  // what the entry goes for: the store's size, or a free run long enough in its pieces
  const char* const why = room != 0 ? "for a new entry's room in the pieces" : "for a new entry";
  // After the snapshots nothing starts from any more (old 2) and what restores nothing (mark_dead, on_card), before
  // any other entry: the memory of a block a card holds the rows of. What hangs off it stays; the rows come back to
  // the store when their session leaves the card (reserve's `fill`), which costs their copy, beside the steps, and no
  // prompt's reading.
  if (held != nullptr && (victim == nullptr || (victim->old < 2 && victim->lru != 0))) {
    std::print(stderr, "prefix cache: full - dropped the rows of a block ending at {:d} ids ({:.1f} MB), which a card "
                       "holds, {}; {:d} entries left, {:.2f} of {:.2f} GB\n",
               held->end, held->bytes / 1e6, why, n_resident_ - 1, (used_ - held->bytes) / 1e9, budget_ / 1e9);
    if (held->on_disk) evict(held);
    else hollow(held);
    return true;
  }
  if (victim == nullptr) return false;
  // A dropped snapshot is a prefix cache miss for the next prompt that would have restored from it: say so.
  const bool kept = victim->on_disk && !victim->dead;
  std::print(stderr, "prefix cache: full - dropped {} {} ending at {:d} ids ({:.1f} MB) {}{}; "
                     "{:d} entries left, {:.2f} of {:.2f} GB\n",
             victim->old ? "an earlier" : "the least recently used", victim->is_block ? "block" : "snapshot",
             victim->end, victim->bytes / 1e6, why,
             !disk_ ? "" : kept ? " (still on disk)" : victim->children.empty() ? " (not on disk)"
                                                     : " (not on disk, nor the entries under it)", n_resident_ - 1,
             (used_ - victim->bytes) / 1e9, budget_ / 1e9);
  evict(victim);
  return true;
}

void PrefixCache::evict(Entry* victim) {
  if (victim->on_disk && !victim->dead) {
    to_stub(victim);
  } else if (victim->children.empty()) {
    but_a_rooms_too_small_cant_fit_that_mass(victim);
  } else {
    // Stubs hang off an entry with no file (its write was skipped or its file pruned): only it leads to them, and
    // after a restart their files have no parent. Its memory goes now; it and they are dead until reap_dead() drops
    // them, so a parent that is never written does not hold the RAM tier.
    to_stub(victim);
    mark_dead(victim);
    reap_dead();
  }
}

void PrefixCache::hollow(Entry* e) {
  to_stub(e);
  e->hollow = true;
}

void PrefixCache::on_card(uint32_t holder, const std::vector<uint32_t>& ids, uint32_t end) {
  std::vector<Entry*> line;
  for (Entry* node = root_.get(); node->end + block_ <= end && node->end + block_ <= ids.size();) {
    node = find_block(node, ids.data() + node->end, /*reserved=*/true);
    if (node == nullptr) break;
    line.push_back(node);
  }
  for (Entry* b : line) ++b->cards;
  std::vector<Entry*> left = std::exchange(card_[holder], std::move(line));
  // Behind a hollow block no card holds any more, nothing restores: the snapshots there are the first to go.
  bool lost = false;
  for (Entry* b : left) {
    --b->cards;
    lost = lost || (b->hollow && !b->resident && b->cards == 0);
    if (lost && b->cards == 0)
      for (Entry* c : b->children)
        if (!c->is_block) c->lru = 0;
  }
  // the line's last block, hollow with nothing under it: it and the hollow ones before it leave the tree
  if (Entry* b = left.empty() ? nullptr : left.back();
      b != nullptr && b->hollow && !b->resident && b->children.empty() && b->cards == 0 && b->pins == 0 && !b->in_plan)
    but_a_rooms_too_small_cant_fit_that_mass(b);
}

std::optional<size_t> PrefixCache::oldest_region() const {
  const size_t n = alloc_.regions();
  std::vector<size_t> ours(n, 0);
  std::vector<uint64_t> newest(n, 0);
  std::vector<bool> used(n, false);
  // an entry goes with the entries under it: whether all of them may, and the last use among them (mark_old's: none)
  std::map<const Entry*, std::pair<bool, uint64_t>> under;
  const auto look = [&](this const auto& self, const Entry& e) -> std::pair<bool, uint64_t> {
    if (const auto it = under.find(&e); it != under.end()) return it->second;
    std::pair<bool, uint64_t> r{evictable(e), e.old ? 0 : e.lru};
    for (const Entry* c : e.children) {
      if (!c->resident) continue;
      const auto [may, lru] = self(*c);
      r = {r.first && may, std::max(r.second, lru)};
    }
    return under[&e] = r;
  };
  for (const auto& u : all_) {
    if (!u->resident) continue;
    const auto [may, lru] = look(*u);
    for (const HostAlloc::Held& h : allocations(*u)) {
      const void* const p = h.p;
      if (p == nullptr) continue;
      const size_t r = alloc_.region_of(p);
      ++ours[r];
      newest[r] = std::max(newest[r], lru);
      if (!may) used[r] = true;
    }
  }
  std::optional<size_t> best;
  for (size_t r = 0; r < n; ++r)   // an allocation that is no entry's is a paused request's session
    if (alloc_.region_bytes(r) != 0 && !used[r] && ours[r] == alloc_.region_live(r) && (!best || newest[r] < newest[*best]))
      best = r;
  return best;
}

bool PrefixCache::ease() {
  if (alloc_.regions() == 0) return false;
  const auto now = std::chrono::steady_clock::now();
  if (!look_ && now < next_look_) return false;
  if (alloc_.moving()) return false;   // what the last look did is not in the numbers yet
  const common::HostMemory m = look_ ? look_() : common::host_memory(alloc_.held_bytes());
  const bool low = pressure_.look(m, look_ ? common::HostSwap{} : common::host_swap());
  next_look_ = now + (low ? std::chrono::milliseconds(100) : std::chrono::seconds(1));
  if (!low) {
    if (alloc_.held_bytes() < asked_ && m.available >= common::kHostKept + common::kHostLow && alloc_.take_back()) {
      budget_ = std::min(asked_, alloc_.held_bytes());
      std::print(stderr, "prefix cache: {:.1f} GiB of host memory are free again, the cache is back to {:.2f} GB\n",
                 double(m.available) / double(uint64_t(1) << 30), budget_ / 1e9);
    }
    return false;
  }
  reap();
  mark_old();
  const std::optional<size_t> r = oldest_region();
  if (!r) return true;
  const size_t before = n_resident_;
  const auto in_it = [&](const Entry& e) {
    return std::ranges::any_of(allocations(e),
                               [&](const HostAlloc::Held& h) { return h.p && alloc_.region_of(h.p) == *r; });
  };
  for (;;) {   // looked up again each time: an eviction may drop other entries
    const auto it = std::ranges::find_if(all_, [&](const auto& u) { return in_it(*u); });
    if (it == all_.end()) break;
    Entry* e = it->get();
    while (e->res_kids != 0) e = *std::ranges::find_if(e->children, [](const Entry* c) { return c->resident; });
    evict(e);
  }
  const size_t bytes = alloc_.region_bytes(*r);
  alloc_.give_back(*r);
  budget_ = std::min(asked_, alloc_.held_bytes());
  std::print(stderr, "prefix cache: only {:.1f} GiB of host memory are free - gave {:.1f} GiB back to the machine, {:d} "
                     "entries dropped{}; {:.2f} GB left\n",
             double(m.available) / double(uint64_t(1) << 30), double(bytes) / double(uint64_t(1) << 30),
             before - n_resident_, disk_ ? " from RAM" : "", budget_ / 1e9);
  return false;
}

bool PrefixCache::evict_unpinned(size_t bytes) {
  if (bytes > budget_) return false;
  while (used_ + bytes > budget_)
    if (!evict_one()) return false;
  return true;
}

void* PrefixCache::hold(size_t bytes) {
  void* const p = alloc(bytes);
  if (p) used_ += bytes;
  return p;
}

void PrefixCache::unhold(void* p, size_t bytes) {
  alloc_.free(p, bytes);
  used_ -= bytes;
}

void* PrefixCache::alloc(size_t bytes) {
  if (!evict_unpinned(bytes)) return nullptr;
  for (;;) {
    if (void* p = alloc_.alloc(bytes)) return p;
    if (!evict_one(bytes)) return nullptr;   // the budget holds it, the pieces have no room: an entry whose room serves
  }
}

bool PrefixCache::hollow_line(const std::vector<uint32_t>& ids, uint32_t end) const {
  for (Entry* node = root_.get(); node->end + block_ <= end;) {
    node = find_block(node, ids.data() + node->end);
    if (node == nullptr) break;
    if (node->hollow) return true;
  }
  return false;
}

PrefixCache::Slot PrefixCache::reserve(const std::vector<uint32_t>& ids, uint32_t end, bool is_block_end, bool head,
                                       bool anywhere, bool fill, bool rows_only) {
  reap();
  Slot slot;
  if (end == 0 || ids.size() < end) return slot;
  contract_assert(is_block_end == (end % block_ == 0));
  const uint32_t base = end / block_ * block_;
  // The chain of present blocks, pinned so that making room cannot evict it: also those an earlier snapshot reserved
  // whose copies still run (committed or dropped together with this one's).
  Entry* node = root_.get();
  uint32_t at = 0;
  bool hollow = false;   // the chain has a hollow block: the rows of the blocks behind it restore nothing from here
  while (at < base) {
    Entry* b = find_block(node, ids.data() + at, /*reserved=*/true);
    if (b == nullptr) break;
    b->lru = ++clock_;
    pin(b);
    maybe_write(b);
    touch(b);
    if (b->hollow && !b->resident && fill) {   // its rows come back: memory as a new block's, hollow until commit()
      if (void* p = alloc(b->bytes)) {
        b->kv = p;
        b->resident = true;
        used_ += b->bytes;
        ++n_resident_;
        ++b->parent->res_kids;
        slot.kv.push_back({b->begin, b->end, p});
        slot.entries.push_back(b);
      } else {   // all of the line's blocks or none: a part of them restores nothing
        for (Entry* e : slot.entries) to_stub(e);
        slot = {};
        fill = false;
      }
    }
    hollow = hollow || (b->hollow && !b->resident);
    node = b;
    at += block_;
  }
  // The missing blocks, in order; a block that cannot be stored ends the chain. Behind a hollow block they are hollow:
  // the snapshot at `end` is then one for the card that holds these rows.
  while (at < base) {
    const size_t bytes = kv_bytes_(block_);
    void* p = hollow ? nullptr : alloc(bytes);
    if (p == nullptr && !hollow) return slot;
    auto e = std::make_unique<Entry>();
    e->parent = node;
    e->begin = at;
    e->end = at + block_;
    e->ids.assign(ids.begin() + at, ids.begin() + at + block_);
    e->hash = hash(node->hash, e->ids.data(), block_);
    if (disk_) e->id = disk_chain(node->id, e->ids.data(), block_);
    e->kv = p;
    e->bytes = bytes;
    e->lru = ++clock_;
    add_child(node, e.get());
    pin(e.get());
    if (hollow) {
      e->resident = false;
      e->hollow = e->ready = true;
    } else {
      used_ += bytes;
      ++node->res_kids;
      ++n_resident_;
      slot.kv.push_back({at, at + block_, p});
      slot.entries.push_back(e.get());
    }
    node = e.get();
    all_.push_back(std::move(e));
    at += block_;
  }
  if (rows_only) return slot;
  // The snapshot at `end`, under the block that ends at base.
  if (Entry* s = find_snap(node, ids.data() + base, end)) {
    s->lru = ++clock_;
    maybe_write(s);
    touch(s);
    return slot;
  }
  const size_t kv = end > base ? kv_bytes_(end - base) : 0;
  const size_t hb = head ? head_bytes_ : 0;
  // The state, the head image and the tail's KV are allocations of their own. Every state is the same size, so a
  // dropped snapshot's room holds any new one's state, with or without a head image.
  auto e = std::make_unique<Entry>();
  e->is_block = false;
  e->parent = node;
  e->begin = base;
  e->end = end;
  e->ids.assign(ids.begin() + base, ids.begin() + end);
  e->hash = hash(node->hash, e->ids.data(), end - base);
  if (disk_) e->id = disk_chain(node->id, e->ids.data(), end - base);
  e->with_head = hb != 0;
  e->state_alloc = state_bytes_ + hb;
  e->bytes = e->state_alloc + kv;
  if (!take(*e)) return slot;
  e->anywhere = anywhere;
  e->system = std::ranges::any_of(
      systems_, [&](const System& s) { return s.again && s.end == end && s.hash == hash(end, ids.data(), end); });
  e->lru = ++clock_;
  add_child(node, e.get());
  ++node->res_kids;
  ++n_resident_;
  pin(e.get());
  slot.state = e->state;
  slot.head = e->head;
  if (kv) slot.kv.push_back({base, end, e->kv});
  slot.entries.push_back(e.get());
  all_.push_back(std::move(e));
  return slot;
}

void PrefixCache::commit(const Slot& slot, bool past_queue) {
  for (Entry* e : slot.entries) {
    e->ready = true;
    e->hollow = false;
    maybe_write(e, past_queue);
  }
}

void PrefixCache::release() {
  for (Entry* e : pinned_) --e->pins;
  pinned_.clear();
  for (auto& u : all_)   // a hollow block whose rows never came back (reserve's `fill`, no commit)
    if (u->hollow && u->resident && u->pins == 0) to_stub(u.get());
  // Reserved and never committed (the engine threw while filling): drop, deepest first.
  for (bool again = true; again;) {
    again = false;
    for (auto& u : all_) {
      Entry* e = u.get();
      if (!e->ready && e->children.empty()) {
        but_a_rooms_too_small_cant_fit_that_mass(e);
        again = true;
        break;
      }
    }
  }
}

uint64_t PrefixCache::keep(const std::vector<uint32_t>& ids, uint32_t end, uint32_t* restore_at) {
  if (restore_at) *restore_at = 0;
  std::vector<Entry*> held;
  Entry* node = root_.get();
  while (node->end + block_ <= end) {
    Entry* b = find_block(node, ids.data() + node->end);
    if (b != nullptr && b->hollow && !b->resident) return 0;   // behind it nothing restores from host memory
    if (b == nullptr || !b->ready) break;
    held.push_back(b);
    node = b;
  }
  if (end != 0)   // its snapshot hangs off the block at its base (the chain's end when the store has every block)
    if (Entry* s = find_snap(node, ids.data() + node->end, end); s != nullptr && s->ready) {
      held.push_back(s);
      if (restore_at) *restore_at = end;
    }
  if (held.empty()) return 0;
  for (Entry* e : held) ++e->held;
  kept_[++next_keep_] = std::move(held);
  return next_keep_;
}

uint32_t PrefixCache::holds(const std::vector<uint32_t>& ids, uint32_t end, bool* snapshot) const {
  uint32_t n = 0;
  Entry* node = root_.get();
  while (node->end + block_ <= end) {
    Entry* b = find_block(node, ids.data() + node->end);
    if (b == nullptr) break;
    n += !b->hollow;
    node = b;
  }
  const Entry* s = end != 0 ? find_snap(node, ids.data() + node->end, end) : nullptr;
  *snapshot = s != nullptr && s->ready;
  return n;
}

PrefixCache::Restores PrefixCache::restores(const std::vector<uint32_t>& prompt, bool whole) const {
  Restores out;
  const uint32_t len = uint32_t(prompt.size());
  if (len == 0) return out;
  const uint32_t top = whole ? len : len - 1;
  bool disk = false;   // a block of the chain so far is a stub
  const Entry* node = root_.get();
  for (;;) {   // plan()'s walk
    for (const Entry* c : node->children) {
      if (c->is_block || !c->ready || c->dead) continue;
      const uint32_t e = c->end;
      if (e <= out.at || (e > len - 1 && (e > top || !c->with_head))) continue;
      if (c->anywhere ? prompt_pass_only_ : e < len && e % grid_ != 0) continue;
      if (c->hash != hash(node->hash, prompt.data() + node->end, e - node->end)) continue;
      if (!same_ids(c->ids, prompt.data() + node->end)) continue;
      out = {e, disk || !c->resident || c->reading};
    }
    if (node->end + block_ > top) break;
    const Entry* b = find_block(const_cast<Entry*>(node), prompt.data() + node->end);
    if (b == nullptr) break;
    disk = disk || (!b->resident && !b->hollow) || b->reading;
    node = b;
  }
  return out;
}

void PrefixCache::unkeep(uint64_t handle) {
  const auto it = kept_.find(handle);
  if (it == kept_.end()) return;
  for (Entry* e : it->second) --e->held;
  kept_.erase(it);
}

size_t PrefixCache::aside_bytes(uint32_t end) const {
  size_t bytes = state_bytes_;
  for (uint32_t at = 0; at < end; at += block_) bytes += kv_bytes_(std::min(end - at, block_));
  return bytes;
}

bool PrefixCache::set_aside(uint32_t end, Aside* aside) {
  reap();
  if (aside_bytes(end) > budget_) return false;
  // pieces of the entries' sizes, so each fits the hole an evicted one leaves (reserve)
  void* p = state_bytes_ != 0 ? alloc(state_bytes_) : static_cast<void*>(&kNoBytes);
  if (p == nullptr) return false;
  aside->state = p;
  used_ += state_bytes_;
  for (uint32_t at = 0; at < end; at += block_) {
    const uint32_t to = std::min(end, at + block_);
    const size_t bytes = kv_bytes_(to - at);
    void* q = bytes != 0 ? alloc(bytes) : static_cast<void*>(&kNoBytes);
    if (q == nullptr) {
      free_aside(aside);
      return false;
    }
    aside->kv.push_back({at, to, q});
    used_ += bytes;
  }
  return true;
}

void PrefixCache::free_aside(Aside* aside) {
  const auto give = [&](void* p, size_t bytes) {
    if (p == nullptr || bytes == 0) return;
    alloc_.free(p, bytes);
    used_ -= bytes;
  };
  give(aside->state, state_bytes_);
  for (const Piece& p : aside->kv) give(p.host, kv_bytes_(p.end - p.begin));
  *aside = {};
}

bool PrefixCache::used(const std::vector<uint32_t>& ids, uint32_t end) {
  if (end == 0) return false;
  const uint64_t h = hash(end, ids.data(), end);
  const auto it = std::ranges::find(systems_, h, &System::hash);
  const bool known = it != systems_.end();
  if (known) systems_.erase(it);
  systems_.push_front({h, end, known});
  if (systems_.size() > kSystems) systems_.pop_back();
  Entry* node = root_.get();
  while (node->end + block_ <= end) {
    Entry* b = find_block(node, ids.data() + node->end);
    if (b == nullptr) return known;
    node = b;
  }
  if (Entry* s = find_snap(node, ids.data() + node->end, end); s != nullptr && s->ready) {
    s->lru = ++clock_;
    s->system |= known;
    touch(s);
  }
  return known;
}

PrefixCache::Plan PrefixCache::plan(const std::vector<uint32_t>& prompt,
                                    const std::vector<uint32_t>& resident, bool resident_valid,
                                    bool whole, bool continues) {
  Reads reads;
  for (;;) {
    Plan out = plan(prompt, resident, resident_valid, whole, continues, reads);
    if (!out.reading) return out;
    while (!read_in(reads, /*wait=*/true)) {
    }
  }
}

PrefixCache::Plan PrefixCache::plan(const std::vector<uint32_t>& prompt,
                                    const std::vector<uint32_t>& resident, bool resident_valid,
                                    bool whole, bool continues, Reads& reads) {
  Plan out;
  const uint32_t len = uint32_t(prompt.size());
  if (len == 0) return out;
  reap();
  // what this plan asked for and is still read: counted with the plan's reads where it goes on waiting for it
  std::vector<Entry*> waited;
  std::ranges::copy_if(reads.asked, std::back_inserter(waited), &Entry::reading);
  let_go(reads);                         // nothing is evicted before the entries this plan needs are held again
  reap_dead();                           // what was read behind a bad file leaves before the next point asks for room
  const auto told = [&] {
    out.disk_entries = reads.n;
    out.disk_bytes = reads.bytes;
    out.disk_ms = reads.ms;
  };
  uint32_t lcp = 0;
  if (resident_valid) {
    const size_t n = std::min(prompt.size(), resident.size());
    while (lcp < n && prompt[lcp] == resident[lcp]) ++lcp;
  }
  const bool cont = continues && resident_valid && !resident.empty() && resident.size() <= len - 1 &&
                    lcp == resident.size();

  // The snapshots whose ids are prompt[0:p], p <= len - 1 - or with `whole` p == len for one that keeps a head
  // image - each with the number of matched blocks below it; the deepest that can be restored is the restore point.
  // Below len a prompt-pass snapshot counts only at a multiple of the grid: the prefill from there computes the rest
  // as a cold run does. The prompt end it also keeps (at most grid - 1 further) serves the same prompt whole.
  const uint32_t top = whole ? len : len - 1;
  std::vector<Entry*> chain;             // matched blocks, root excluded
  struct Candidate {
    Entry* snap;
    size_t blocks;
  };
  std::vector<Candidate> candidates;
  Entry* node = root_.get();
  for (;;) {
    for (Entry* c : node->children) {
      if (c->is_block || !c->ready || c->dead) continue;
      const uint32_t e = c->end;
      if (e > len - 1 && (e > top || !c->with_head)) continue;
      if (c->anywhere ? prompt_pass_only_ : e < len && e % grid_ != 0) continue;
      if (c->hash != hash(node->hash, prompt.data() + node->end, e - node->end)) continue;
      if (!same_ids(c->ids, prompt.data() + node->end)) continue;
      candidates.push_back({c, chain.size()});
    }
    if (node->end + block_ > top) break;
    Entry* b = find_block(node, prompt.data() + node->end);
    if (b == nullptr) break;
    chain.push_back(b);
    node = b;
  }
  std::stable_sort(candidates.begin(), candidates.end(),
                   [](const Candidate& a, const Candidate& b) { return a.snap->end > b.snap->end; });
  // Every candidate and the chain stay in the tree until plan() returns: reading one in makes room by evicting, which
  // frees a leaf that has no file (a shallower candidate the plan may fall back to), and a prune reaped meanwhile can
  // mark one dead. Making them stubs stays allowed, so a deeper restore point can still push out the shallower ones.
  const auto hold = [&](bool on) {
    for (Entry* b : chain) b->in_plan = on;
    for (const Candidate& c : candidates) c.snap->in_plan = on;
  };
  hold(true);

  // The deepest one whose entries are all in RAM or can be read into it; a file that is gone or fails its checks
  // sends the plan to the next best, and with none left it continues the resident session or starts cold.
  for (const Candidate& cand : candidates) {
    Entry* best = cand.snap;
    if (cont && best->end <= resident.size()) break;
    if (best->dead) continue;
    const uint32_t d = std::min(lcp, best->end);
    std::vector<Entry*> need;            // what the restore reads
    for (size_t i = 0; i < cand.blocks; ++i)
      if (chain[i]->end > d) need.push_back(chain[i]);
    need.push_back(best);
    if (!gimme_dat(need, reads)) continue;
    out.restart = best->end;
    if (reads.behind || !reads.entries.empty()) {
      for (Entry* e : waited)
        if (std::ranges::contains(reads.entries, e)) reads.asked.push_back(e);
      hold(false);
      reap_dead();
      out.reading = true;
      return out;
    }
    out.kind = Plan::Restore;
    out.state = best->state;
    if (best->end == len) out.head = best->head;
    out.kv_from = best->end;
    for (size_t i = 0; i < cand.blocks; ++i) {   // blocks below the snapshot's base only
      Entry* b = chain[i];
      if (b->end > d) {
        out.kv.push_back({b->begin, b->end, b->kv});
        out.kv_from = std::min(out.kv_from, b->begin);
      }
      b->lru = ++clock_;
      pin(b);
      maybe_write(b);
      touch(b);
    }
    if (best->end > best->begin && best->end > d) {
      out.kv.push_back({best->begin, best->end, best->kv});
      out.kv_from = std::min(out.kv_from, best->begin);
    }
    best->lru = ++clock_;
    pin(best);
    maybe_write(best);
    touch(best);
    hold(false);
    reap_dead();                         // best and its blocks are pinned now
    told();
    return out;
  }
  hold(false);
  reap_dead();
  if (cont) {
    out.kind = Plan::Continue;
    out.restart = uint32_t(resident.size());
    out.kv_from = out.restart;
  }
  told();
  return out;
}

bool PrefixCache::read_in(const Reads& reads, bool wait) {
  if (wait && disk_) disk_->await_read(kReadWait);
  reap();
  if (reads.behind) return reading_ == 0 && holders_ == 0;
  return std::ranges::none_of(reads.entries, &Entry::reading);
}

void PrefixCache::let_go(Reads& reads) {
  for (const Entry* e : reads.asked) {
    if (e->reading || e->dead) continue;
    ++reads.n;
    reads.bytes += e->bytes;
    reads.ms += e->read_ms;
  }
  if (!reads.entries.empty()) --holders_;
  for (Entry* e : reads.entries) --e->pins;
  reads.entries.clear();
  reads.asked.clear();
  reads.behind = false;
}

// ---- the disk tier -----------------------------------------------------------------

DiskMeta PrefixCache::meta_of(const Entry& e) const {
  DiskMeta m;
  m.is_block = e.is_block;
  m.begin = e.begin;
  m.end = e.end;
  m.id = e.id;
  m.parent_id = e.parent->id;
  m.state_bytes = e.state_alloc;
  m.kv_bytes = e.bytes - e.state_alloc;
  m.head = e.with_head;
  m.anywhere = e.anywhere;
  m.ids = e.ids;
  return m;
}

void PrefixCache::enable_disk(const DiskConfig& cfg) {
  DiskIdentity id;
  id.model = cfg.model;
  id.root = root_->hash;
  id.state_bytes = state_bytes_;
  id.kv_block_bytes = kv_bytes_(block_);
  id.head_bytes = head_bytes_;
  id.block = block_;
  disk_ = std::make_unique<PrefixDisk>(cfg, id);
  std::vector<PrefixDisk::File> files = disk_->scan();
  // Parents before their children: by end, a block before the snapshot that ends where it does.
  std::sort(files.begin(), files.end(), [](const PrefixDisk::File& a, const PrefixDisk::File& b) {
    return a.meta.end != b.meta.end ? a.meta.end < b.meta.end : a.meta.is_block && !b.meta.is_block;
  });
  // A block is found by its end and id; two files with both (an id collision) are neither believed.
  std::map<std::pair<uint32_t, uint64_t>, int> twins;
  for (const auto& f : files)
    if (f.meta.is_block) ++twins[{f.meta.end, f.meta.id}];
  std::map<std::pair<uint32_t, uint64_t>, Entry*> blocks;
  size_t found = 0, bytes = 0, dropped = 0;
  for (auto& f : files) {
    DiskMeta& m = f.meta;
    Entry* parent = nullptr;
    if (m.begin == 0) {
      parent = root_.get();
    } else if (const auto it = blocks.find({m.begin, m.parent_id}); it != blocks.end()) {
      parent = it->second;
    }
    const uint32_t n = m.end - m.begin;
    bool ok = parent != nullptr && parent->id == m.parent_id && m.ids.size() == n &&
              (!m.is_block || twins[{m.end, m.id}] == 1) &&
              disk_chain(parent->id, m.ids.data(), m.ids.size()) == m.id;
    if (ok && m.is_block)
      ok = m.begin % block_ == 0 && n == block_ && m.state_bytes == 0 && !m.head && m.kv_bytes == kv_bytes_(block_);
    else if (ok)
      ok = m.end != 0 && m.begin == m.end / block_ * block_ && (!m.head || head_bytes_ != 0) &&
           m.state_bytes == state_bytes_ + (m.head ? head_bytes_ : 0) && m.kv_bytes == (n ? kv_bytes_(n) : 0);
    if (!ok) {
      disk_->remove(f.name);
      ++dropped;
      continue;
    }
    auto e = std::make_unique<Entry>();
    e->is_block = m.is_block;
    e->parent = parent;
    e->begin = m.begin;
    e->end = m.end;
    e->ids = std::move(m.ids);
    e->hash = hash(parent->hash, e->ids.data(), e->ids.size());
    e->id = m.id;
    e->state_alloc = m.state_bytes;
    e->bytes = m.state_bytes + m.kv_bytes;
    e->with_head = m.head;
    e->anywhere = m.anywhere;
    e->resident = false;
    e->ready = true;
    e->on_disk = true;
    e->file = f.name;
    add_child(parent, e.get());
    by_file_[f.name] = e.get();
    if (e->is_block) blocks[{e->end, e->id}] = e.get();
    all_.push_back(std::move(e));
    ++found;
    bytes += f.bytes;
  }
  std::print(stderr, "prefix cache disk: {} (namespace {}), cap {:.1f} GB ({}); {:d} entries, {:.2f} GB found{}\n",
             cfg.dir.c_str(), disk_->ns().substr(0, 8).c_str(), cfg.cap_bytes / 1e9, cfg.cap_why.c_str(), found,
             bytes / 1e9, dropped ? std::format("; {:d} unusable files deleted", dropped).c_str() : "");
}

void PrefixCache::forget_disk() {
  if (disk_) disk_->forget();
}

size_t PrefixCache::disk_entries() {
  reap();
  return size_t(std::count_if(all_.begin(), all_.end(), [](const auto& e) { return e->on_disk; }));
}

void PrefixCache::reap() {
  if (!disk_) return;
  std::vector<PrefixDisk::Done> done;
  std::vector<std::string> pruned;
  disk_->reap(done, pruned);
  for (const PrefixDisk::Done& d : done) {
    Entry* e = static_cast<Entry*>(d.token);
    e->writing = false;
    e->on_disk = d.ok;
    // its parent went while it was written: the file goes too, unless a newer entry of the same ids owns the name
    if (d.ok && e->dead && !by_file_.contains(e->file)) disk_->remove(e->file);
    if (!d.ok) {
      if (const auto f = by_file_.find(e->file); f != by_file_.end() && f->second == e) by_file_.erase(f);
      e->file.clear();
    }
  }
  for (const PrefixDisk::ReadDone& d : disk_->ended_reads()) {
    Entry* e = static_cast<Entry*>(d.token);
    e->reading = false;
    --reading_;
    e->read_ms = d.ms;
    if (e->dead) continue;               // its parent went meanwhile: reap_dead() takes it once nobody holds it
    if (d.read == PrefixDisk::Read::Ok) {
      e->lru = ++clock_;
      continue;
    }
    std::print(stderr, "prefix cache disk: the file of the {} ending at {:d} ids is {}; restoring from an earlier "
                       "point\n", e->is_block ? "block" : "snapshot", e->end,
               d.read == PrefixDisk::Read::Missing ? "gone (pruned?)" : "damaged and was deleted");
    to_stub(e);
    e->on_disk = false;                  // nothing to delete; mark_dead() takes its name out of by_file_
    mark_dead(e);
  }
  for (const std::string& name : pruned) {
    const auto f = by_file_.find(name);
    if (f == by_file_.end()) continue;
    Entry* e = f->second;
    by_file_.erase(f);
    e->on_disk = false;
    e->file.clear();
    if (!e->resident) mark_dead(e);   // only the disk held it
  }
  reap_dead();
}

void PrefixCache::maybe_write(Entry* e, bool past_queue) {
  if (!disk_ || !e->ready || !e->resident || e->on_disk || e->writing || e->reading || e->dead) return;
  const DiskMeta m = meta_of(*e);
  const std::string name = disk_file_name(m);
  if (!disk_->write(name, m, e->state, e->head, e->kv, e, past_queue)) return;
  e->writing = true;
  e->file = name;
  by_file_[name] = e;
}

void PrefixCache::abandon(const Slot& slot) {
  for (Entry* e : slot.entries) {
    mark_dead(e);
    e->ready = true;                     // release() drops what was reserved and never committed
    ++e->pins;                           // for good: nothing says when the copies end
  }
}

void PrefixCache::touch(Entry* e) {
  if (disk_ && e->on_disk) disk_->touch(e->file);
}

void PrefixCache::to_stub(Entry* e) {
  everybody_wants_a_backstage_pass(*e);
  used_ -= e->bytes;
  --n_resident_;
  --e->parent->res_kids;
  e->resident = false;
  e->state = e->kv = e->head = nullptr;
}

// An entry that was dropped and a restore needs again gets its memory as a store does: the same allocator (so the
// pinned, locked pieces) and the same eviction of what has been used least.
bool PrefixCache::map_in(Entry* e) {
  if (!take(*e)) return false;
  e->resident = true;
  ++n_resident_;
  ++e->parent->res_kids;
  return true;
}

bool PrefixCache::gimme_dat(const std::vector<Entry*>& need, Reads& reads) {
  size_t total = 0;
  for (const Entry* e : need) total += e->bytes;
  if (total > budget_) return false;     // more than the RAM tier can hold at once
  if (std::ranges::any_of(need, [](const Entry* e) { return !e->resident && e->hollow; })) return false;
  // One plan's files at a time, as the reader takes them: a second restore's memory would be held beside the first
  // one's for as long as its files wait their turn, and a third would find no room in a tier that holds each of them.
  if ((reading_ != 0 || holders_ != 0) && !std::ranges::all_of(need, &Entry::resident)) {
    reads.behind = true;
    return true;
  }
  for (Entry* e : need) ++e->pins;       // no entry of this restore is evicted for the next one's room
  std::vector<Entry*> stubs;
  bool ok = true;
  for (Entry* e : need) {
    if (e->resident) continue;
    ok = map_in(e);
    if (!ok) break;
    stubs.push_back(e);
  }
  // making room takes in what the pruner and the reader did meanwhile: a file may be gone
  ok = ok && std::ranges::all_of(need, [](const Entry* e) { return e->resident && !e->dead; }) &&
       std::ranges::all_of(stubs, &Entry::on_disk);
  if (!ok) {
    for (Entry* e : stubs) {
      to_stub(e);
      if (!e->on_disk) mark_dead(e);
    }
  } else {
    for (Entry* e : stubs) {
      e->reading = true;
      ++reading_;
      disk_->read_beside(e->file, meta_of(*e), e->state, e->head, e->kv, e);
    }
    if (std::ranges::any_of(need, &Entry::reading)) {   // this plan's reads, or another's of the same entries
      reads.entries = need;
      reads.asked = std::move(stubs);
      ++holders_;
      return true;
    }
  }
  for (Entry* e : need) --e->pins;
  return ok;
}

void PrefixCache::mark_dead(Entry* e) {
  if (e->dead) return;
  e->dead = true;
  ++n_dead_;
  e->lru = 0;                            // the first to go when it is in RAM
  if (!e->file.empty()) {
    if (disk_ && e->on_disk) disk_->remove(e->file);
    if (const auto f = by_file_.find(e->file); f != by_file_.end() && f->second == e) by_file_.erase(f);
  }
  e->on_disk = false;
  for (Entry* c : e->children) mark_dead(c);
}

void PrefixCache::reap_dead() {
  for (bool again = n_dead_ != 0; again;) {
    again = false;
    for (auto& u : all_) {
      Entry* e = u.get();
      if (e->dead && e->children.empty() && e->pins == 0 && e->held == 0 && !e->writing && !e->reading && !e->in_plan) {
        but_a_rooms_too_small_cant_fit_that_mass(e);
        again = true;
        break;
      }
    }
  }
}

}  // namespace mqb::mnemosyne
