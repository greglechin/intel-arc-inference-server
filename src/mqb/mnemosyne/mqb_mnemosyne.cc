// The chats' side of the KV memory (mqb_mnemosyne.h): the prefix cache per place on the cards, and the one call that
// gives a place away.
#include "mqb/mnemosyne/mqb_mnemosyne.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <format>
#include <iterator>
#include <print>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "mqb/prefill/prefill_chunks.h"

namespace mqb::mnemosyne {
namespace {
double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
}  // namespace

// ---- PrefixSlots: prefix cache per slot ---------------------------------------------------------

PrefixSlots::PrefixSlots(PlaceEngine& engine, size_t budget_bytes, HostAlloc& alloc, const DiskConfig* disk,
                         bool recompute_answers)
    : engine_(engine),
      recompute_(recompute_answers),
      cache_(budget_bytes, engine.state_bytes(), PrefixCache::KvBytesFn([this](uint32_t n) {
               return engine_.kv_bytes(n);
             }),
             engine.block(), alloc, /*hash=*/{}, store_root(engine.kv_form(), engine.drafter_key()),
             engine.head_bytes(), engine.restore_grid()),
      slots_(engine.slots()) {
  cache_.prompt_pass_only(recompute_);
  if (disk != nullptr) cache_.enable_disk(*disk);
}

uint32_t PrefixSlots::match(uint32_t slot, const std::vector<uint32_t>& prompt) {
  const Slot& s = slots_.at(slot);
  if (!s.valid) return 0;
  const size_t n = std::min(prompt.size(), s.resident.size());
  uint32_t lcp = 0;
  while (lcp < n && prompt[lcp] == s.resident[lcp]) ++lcp;
  return lcp;
}

SlotCacheIface::Known PrefixSlots::known(uint32_t slot, const std::vector<uint32_t>& prompt) {
  Known k;
  k.here = match(slot, prompt);
  for (uint32_t q = 0; q < slots_.size(); ++q) {   // donor_of's sessions
    const Slot& o = slots_[q];
    if (q == slot || !o.valid || o.filling || o.reading) continue;
    if (engine_.copy_of(q) != engine_.copy_of(slot)) continue;   // pages never cross copies
    const size_t n = std::min({prompt.size(), o.resident.size(), recompute_ ? size_t(o.pass_end) : SIZE_MAX});
    uint32_t lcp = 0;
    while (lcp < n && prompt[lcp] == o.resident[lcp]) ++lcp;
    if (lcp > k.on_cards) {
      k.on_cards = lcp;
      k.donor = static_cast<int>(q);
    }
  }
  const PrefixCache::Restores r = cache_.restores(prompt);
  k.in_store = r.at;
  k.from_disk = r.from_disk;
  return k;
}

// Every pin of the store goes at once: none while copies to the store run, or a restore still reads its entries.
void PrefixSlots::release_plan() {
  if (open_.empty() && filling_ == 0) cache_.release();
}

void PrefixSlots::filled(uint32_t slot) {
  Slot& s = slots_.at(slot);
  if (!s.filling) return;
  s.filling = false;
  --filling_;
  try {
    engine_.restore_wait(slot);
  } catch (...) {
    s.valid = false;
    cache_.on_card(slot, {}, 0);
    release_plan();
    throw;
  }
  release_plan();
}

bool PrefixSlots::reading(uint32_t slot, bool wait) {
  const Slot& s = slots_.at(slot);
  if (!s.reading || !cache_.read_in(s.reads, wait)) return s.reading;
  // one whose files waited for another's also waits for the restores that still run: the store holds their entries
  // until they have ended, and its own would find no room beside them
  return s.reads.behind && filling_ != 0;
}

bool PrefixSlots::filling(uint32_t slot, bool wait) {
  Slot& s = slots_.at(slot);
  if (!s.filling) return false;
  bool done = wait;
  try {
    done = done || engine_.restore_done(slot);
  } catch (...) {
    filled(slot);   // throws the copy's error
    throw;
  }
  if (done) filled(slot);
  return !done;
}

uint32_t PrefixSlots::begin(uint32_t slot, const std::vector<uint32_t>& prompt, bool whole, bool beside) {
  filled(slot);
  // Copies that still run stay beside the steps: their rows are kept on the cards until they end (MQBMnemosyne), and
  // the store's entries stay reserved. A prompt waits for them only where it would restore from them (below).
  settle_ended();
  Slot& s = slots_.at(slot);
  const bool again = s.reading;   // behind the reads the last call began
  if (!again) s.report = {};
  // another chat takes the place: this one's may come back (after leaving() its last pages may be gone from the card)
  if (!std::exchange(s.left, false) && s.valid && match(slot, prompt) < turn_from(slot)) {
    to_store(slot);
    settle();
  }
  if (!again) {
    s.asked = std::chrono::steady_clock::now();
    s.reads = {};
  }
  const auto make_plan = [&] {
    // a resident prompt alone (no id fed) off the grid is not continued: the prompt restores its grid snapshot instead;
    // recompute_answers: neither is a session decode wrote into, and only its prompt-pass rows count as on the card
    const bool on_grid = s.resident.size() % engine_.restore_grid() == 0;
    PrefixCache::Plan plan =
        recompute_ && s.decoded
            ? cache_.plan(prompt, std::vector<uint32_t>(s.resident.begin(), s.resident.begin() + s.pass_end), s.valid,
                          whole, false, s.reads)
            : cache_.plan(prompt, s.resident, s.valid, whole, recompute_ ? on_grid : s.decoded || on_grid, s.reads);
    // A drafter's row at a position may pair it with the id behind it: where the two texts part at the end of the rows
    // kept, the last of them is the old text's, and the prompt pass from a point further on does not write it again
    if (const uint32_t common = match(slot, prompt);
        plan.kind == PrefixCache::Plan::Restore && plan.restart > common && common != 0 && plan.kv_from == common) {
      release_plan();
      plan = cache_.plan(prompt, std::vector<uint32_t>(s.resident.begin(), s.resident.begin() + common - 1), true,
                         whole, false, s.reads);
    }
    return plan;
  };
  PrefixCache::Plan plan = make_plan();
  // A line still on its way to the store that reaches a block or more past the plan's restore point: the prompt waits
  // for those copies and restores from them, the chat that left and comes back as a chat with the same start.
  if (!open_.empty()) {
    uint32_t reach = 0;
    for (const Open& o : open_) {
      const Slot& from = slots_[o.slot];
      const std::vector<uint32_t>& line = from.session == o.session ? from.resident : o.ids;
      const size_t n = std::min({line.size(), prompt.size(), size_t(o.end)});
      uint32_t lcp = 0;
      while (lcp < n && prompt[lcp] == line[lcp]) ++lcp;
      reach = std::max(reach, lcp);
    }
    if (reach >= uint64_t(plan.restart) + cache_.block()) {
      settle();   // commits their entries and releases the plan's pins
      plan = make_plan();
    }
  }
  s.reading = plan.reading;
  if (plan.reading) {
    s.left = true;   // the store has what it needs of the chat before
    return kFromDisk;
  }
  const size_t ids = std::hash<std::string_view>{}(
      {reinterpret_cast<const char*>(prompt.data()), prompt.size() * sizeof(uint32_t)});
  const auto known = std::ranges::find(seen_, ids);
  s.again = known != seen_.end();
  if (s.again) seen_.erase(known);
  seen_.push_front(ids);
  if (seen_.size() > kSeen) seen_.pop_back();
  s.whole = false;
  if (plan.kind != PrefixCache::Plan::Continue) ++s.session;   // another session takes the place
  s.report.kind = plan.kind;
  s.report.restart = plan.restart;
  s.report.disk_entries = plan.disk_entries;
  s.report.disk_bytes = plan.disk_bytes;
  s.report.disk_ms = plan.disk_ms;
  s.report.plan_ms = ms_since(s.asked);
  const auto t_restore = std::chrono::steady_clock::now();
  if (plan.disk_entries != 0)
    std::print(stderr, "prefix: slot {:d} read {:d} entries ({:.1f} MB) back from disk in {:.1f} ms\n", slot,
               plan.disk_entries, plan.disk_bytes / 1e6, plan.disk_ms);
  // an evicted session's entries are held no longer once it comes back (plan() pinned what it restores).
  for (auto it = held_.begin(); it != held_.end();) {
    const bool back = it->ids.size() <= prompt.size() && std::equal(it->ids.begin(), it->ids.end(), prompt.begin());
    if (!back) {
      ++it;
      continue;
    }
    cache_.unkeep(it->handle);
    it = held_.erase(it);
  }
  s.valid = false;
  bool fills = false;   // the copies from host memory run on beside the other slots' steps
  try {
    if (plan.kind == PrefixCache::Plan::Cold) {
      engine_.reset(slot);
    } else if (plan.kind == PrefixCache::Plan::Restore) {
      // the rows on the card the prompt goes on from. Before the state's copies start: what the place waits for here
      // is an earlier restore of its own, never the copies of this one behind another place's on the card's list
      engine_.keep_pages(slot, std::min(plan.restart, plan.kv_from));
      fills = beside;
      engine_.restore_beside(slot, beside);
      engine_.load_state(slot, plan.state, plan.restart);
      // a whole block another slot's session holds on this card is shared (its page mapped, read-only
      // until one of them writes there) instead of copied in from host memory. The donor's ids must also agree on the
      // id after the block when the restore goes past it - the MTP head's KV row at the block's last position pairs
      // it with that id.
      uint32_t shared = 0, donor = 0;
      for (const auto& run : plan.kv) {
        const uint32_t blk = cache_.block();
        if (run.begin % blk == 0 && run.end - run.begin == blk) {
          const int d = donor_of(slot, prompt, run.end < plan.restart ? run.end + 1 : run.end);
          if (d >= 0 && engine_.share_page(slot, run.begin / blk, uint32_t(d))) {
            ++shared;
            donor = uint32_t(d);
            continue;
          }
        }
        engine_.load_kv(slot, run.begin, run.end, run.host);
        s.report.kv_bytes += engine_.kv_bytes(run.end - run.begin);
      }
      if (shared != 0)
        std::print(stderr, "prefix: slot {:d} shares {:d} KV pages with slot {:d} (no copy from host memory)\n", slot,
                   shared, donor);
      if (plan.head) engine_.load_head(slot, plan.head);   // the prompt's end: no pass
      engine_.restore_beside(slot, false);
    }
  } catch (...) {
    if (fills) {   // copies may still read the store's entries
      engine_.restore_beside(slot, false);
      try {
        engine_.restore_wait(slot);
      } catch (...) {
      }
    }
    cache_.on_card(slot, {}, 0);   // its pages are cut and its state is part written: the next prompt starts from none
    release_plan();
    throw;
  }
  if (fills) {
    s.filling = true;
    ++filling_;
  }
  release_plan();
  s.report.restore_ms = ms_since(t_restore);
  s.resident.assign(prompt.begin(), prompt.begin() + plan.restart);
  s.prompt = prompt;
  s.valid = true;
  s.decoded = false;
  s.pass_end = plan.restart;
  s.system_at = 0;
  cache_.on_card(slot, s.resident, plan.restart);
  return plan.restart;
}

uint32_t PrefixSlots::system_point(uint32_t slot, uint32_t system, uint32_t pass_end) {
  Slot& s = slots_.at(slot);
  const uint32_t at = prefill::system_end_point(system, cache_.block(), cache_.grid());
  const bool again = cache_.used(s.prompt, at);   // an earlier chat had this system prompt and these tools
  s.system_at = again ? prefill::system_point(at, uint32_t(s.resident.size()), pass_end, cache_.block(), cache_.grid()) : 0;
  return s.system_at;
}

void* PrefixSlots::prompt_end(uint32_t slot, bool alone) {
  Slot& s = slots_.at(slot);
  const size_t bytes = engine_.head_bytes();
  s.whole = bytes != 0 && s.valid && (alone || s.again);
  if (!s.whole) return nullptr;
  // every slot's head image in one allocation of the store's, inside its budget
  if (heads_ == nullptr) heads_ = cache_.hold(slots_.size() * bytes);
  s.head = heads_ ? static_cast<uint8_t*>(heads_) + slot * bytes : nullptr;
  s.whole = s.head != nullptr;
  return s.head;
}

// a slot other than `slot` whose resident session holds prompt[0:upto] (-1: none).
int PrefixSlots::donor_of(uint32_t slot, const std::vector<uint32_t>& prompt, uint32_t upto) const {
  for (uint32_t q = 0; q < slots_.size(); ++q) {
    const Slot& k = slots_[q];
    // recompute_answers: a page the prompt pass wrote, not decode
    if (q == slot || !k.valid || k.filling || k.reading || k.resident.size() < upto || prompt.size() < upto ||
        (recompute_ && k.pass_end < upto))
      continue;
    if (engine_.copy_of(q) != engine_.copy_of(slot)) continue;   // pages never cross copies
    if (std::equal(prompt.begin(), prompt.begin() + upto, k.resident.begin())) return int(q);
  }
  return -1;
}

void PrefixSlots::prefilled(uint32_t slot, uint32_t end, bool last, uint32_t pass_end) {
  Slot& s = slots_.at(slot);
  if (!s.valid) return;
  s.resident.assign(s.prompt.begin(), s.prompt.begin() + end);
  s.pass_end = end;
  const uint32_t g = cache_.grid();
  // a block end, the grid point, the end of the system prompt and tools, --prefix-split-last's prompt end (len - 1,
  // restored there wherever it sits), and the prompt's end with its head image (prompt_end); without one a prompt end
  // off the grid is never a restore point, so it is not stored
  const bool split_end = last && end != s.prompt.size(), head = s.whole && end == s.prompt.size();
  if (end % cache_.block() == 0 || end == prefill::restore_grid_point(pass_end, g) || end == s.system_at || split_end || head)
    store(slot, end, split_end && !recompute_, /*request_end=*/false, head);
}

void PrefixSlots::passing(uint32_t slot, uint32_t end, uint32_t pass_end) {
  passing_ = true;
  try {
    prefilled(slot, end, false, pass_end);
  } catch (...) {
    passing_ = false;
    throw;
  }
  passing_ = false;
}

void PrefixSlots::fed(uint32_t slot, uint32_t id) {
  Slot& s = slots_.at(slot);
  if (s.valid) {
    s.resident.push_back(id);
    s.decoded = true;
  }
}

void PrefixSlots::end(uint32_t slot) {
  filled(slot);
  Slot& s = slots_.at(slot);
  if (!s.valid) return;
  const uint32_t pos = engine_.pos(slot);   // the engine's pos is the truth
  if (s.resident.size() > pos) s.resident.resize(pos);
  if (s.resident.size() != pos) {
    std::print(stderr, "prefix cache: slot {:d}'s request end not stored: the cache saw {:d} ids, the slot holds {:d}\n",
               slot, s.resident.size(), pos);
    s.valid = false;
    return;
  }
  if (recompute_ && s.decoded) return;   // the prompt pass's snapshots are stored already; decode's rows never are
  store(slot, pos, s.decoded, /*request_end=*/true);
  if (open_.empty() || open_.back().slot != slot) stored(slot, pos);   // else settle() says it
}

void PrefixSlots::settle() {
  if (open_.empty()) return;
  bool done = true;
  try {
    engine_.save_wait();
  } catch (const std::exception& e) {
    done = false;
    std::print(stderr, "prefix cache: {:d} snapshots not stored: {}\n", open_.size(), e.what());
  }
  close(open_.size(), done);
}

void PrefixSlots::close(size_t n, bool done) {
  const auto end = open_.begin() + ptrdiff_t(n);
  const std::vector<Open> open(std::make_move_iterator(open_.begin()), std::make_move_iterator(end));
  open_.erase(open_.begin(), end);
  for (const Open& o : open) {
    if (done) {
      cache_.commit(o.entries, /*past_queue=*/!o.request_end);
    } else {   // a copy may still write there: no other entry gets that memory
      cache_.abandon(o.entries);
      if (slots_[o.slot].session == o.session) slots_[o.slot].valid = false;   // (another chat's session there stays)
    }
  }
  release_plan();
  if (done)
    for (const Open& o : open)
      if (o.request_end && slots_[o.slot].session == o.session) stored(o.slot, o.end);
}

void PrefixSlots::settle_ended() {
  // In their order: an entry may stand on the blocks of one stored before it.
  size_t n = 0;
  try {
    while (n < open_.size() && copied(open_[n])) ++n;
  } catch (const std::exception&) {
    return settle();   // says it
  }
  if (n != 0) close(n, true);
}

void PrefixSlots::stored(uint32_t slot, uint32_t pos) const {
  const Slot& s = slots_.at(slot);
  if (!s.valid || s.resident.size() < pos) return;
  bool snap = false;
  const uint32_t blocks = cache_.holds(s.resident, pos, &snap);
  if (!snap)   // a store that did not fit (or no store at all): say so, a later turn will prefill again
    std::print(stderr, "prefix cache: slot {:d}'s request end ({:d} ids) not stored: {:d} of its {:d} blocks and no "
                       "snapshot; the store has {:d} entries, {:.2f} of {:.2f} GB\n",
               slot, pos, blocks, pos / cache_.block(), cache_.entries(), cache_.bytes_used() / 1e9,
               cache_.budget() / 1e9);
}

void PrefixSlots::fail(uint32_t slot) {
  try {
    filled(slot);
  } catch (const std::exception&) {   // the session is unknown either way
  }
  Slot& s = slots_.at(slot);
  if (std::exchange(s.reading, false)) cache_.let_go(s.reads);
  s.valid = false;
  cache_.on_card(slot, {}, 0);
}

uint32_t PrefixSlots::evict(uint32_t slot, uint32_t upto) {
  filled(slot);
  settle_ended();   // the entries of copies that have ended may make room; the others run on
  Slot& s = slots_.at(slot);
  if (std::exchange(s.reading, false)) cache_.let_go(s.reads);   // a start that failed while its files were read
  uint32_t restore_at = 0;
  to_store(slot);   // it may come back
  // Given up for a request that continues only resident[0:upto): that request restores at once (begin pins what it
  // restores) and nothing past upto is ever restored by a prompt that ends before it (a recurrent state does not
  // rewind) - held, the session's end would only push out the snapshots other prompts restore from.
  if (s.valid && upto >= s.resident.size()) {
    bool snap = false;
    const uint32_t blocks = cache_.holds(s.resident, uint32_t(s.resident.size()), &snap);
    // a prompt whose reading stopped between two snapshots goes on from the last one
    const uint32_t end = snap || s.decoded ? uint32_t(s.resident.size()) : cache_.restores(s.resident).at;
    const uint64_t h = cache_.keep(s.resident, end, &restore_at);
    if (h != 0) held_.push_back({s.resident, h});
    if (restore_at == 0) {   // what the store has of it instead
      std::print(stderr, "prefix cache: slot {:d}'s session ({:d} ids): {:d} of its {:d} blocks stored, no snapshot at "
                         "its end; the store has {:d} entries, {:.2f} of {:.2f} GB\n",
                 slot, s.resident.size(), blocks, s.resident.size() / cache_.block(), cache_.entries(),
                 cache_.bytes_used() / 1e9, cache_.budget() / 1e9);
    }
    if (held_.size() > slots_.size()) {   // bounded: as many held sessions as slots, the oldest let go first
      cache_.unkeep(held_.front().handle);
      held_.pop_front();
    }
  }
  s.valid = false;
  ++s.session;
  cache_.on_card(slot, {}, 0);
  return restore_at;
}

// A request of another chat, one that is not the session's next turn (turn_from), takes the slot: the session may
// come back.
void PrefixSlots::leaving(uint32_t slot, uint32_t upto) {
  filled(slot);
  settle_ended();   // the entries of copies that have ended may make room
  if (upto < turn_from(slot)) to_store(slot);
  slots_.at(slot).left = true;
}

bool PrefixSlots::vacating(uint32_t slot, uint32_t upto) {
  settle_ended();
  // the place's own copies alone: another chat's may run on, also those that were started before
  const auto reads = [&] {
    return std::ranges::any_of(open_, [&](const Open& o) { return o.slot == slot && !copied(o); });
  };
  if (!reads() && slots_.at(slot).valid && upto < turn_from(slot)) to_store(slot);
  return reads();
}

PrefixSlots::~PrefixSlots() {
  for (uint32_t slot = 0; slot < slots_.size(); ++slot) {
    try {
      filled(slot);
    } catch (const std::exception&) {
    }
  }
  settle();
  if (heads_) cache_.unhold(heads_, slots_.size() * engine_.head_bytes());
  for (auto& [handle, p] : parked_) cache_.free_aside(&p.aside);
}

uint64_t PrefixSlots::park(uint32_t slot) {
  filled(slot);
  settle();
  Slot& s = slots_.at(slot);
  Parked p;
  p.pos = engine_.pos(slot);   // the engine's pos is the truth
  if (cache_.aside_bytes(p.pos) > cache_.budget()) return 0;
  while (!cache_.set_aside(p.pos, &p.aside)) {   // the idle sessions held (evict) make room, the oldest first
    if (held_.empty()) return 0;
    cache_.unkeep(held_.front().handle);
    held_.pop_front();
  }
  try {
    engine_.save_state(slot, p.aside.state);   // every copy at once, waited for together
    for (const PrefixCache::Piece& k : p.aside.kv) engine_.save_kv(slot, k.begin, k.end, k.host);
    engine_.save_wait();
  } catch (...) {   // copies may run: nothing is freed before they end
    ended();
    cache_.free_aside(&p.aside);
    throw;
  }
  p.slot = std::move(s);
  s = {};
  cache_.on_card(slot, {}, 0);
  s.head = std::exchange(p.slot.head, nullptr);   // the slot's own memory
  if (p.slot.resident.size() > p.pos) p.slot.resident.resize(p.pos);
  if (p.slot.resident.size() != p.pos) p.slot.valid = false;
  parked_.emplace(++next_park_, std::move(p));
  return next_park_;
}

void PrefixSlots::unpark(uint32_t slot, uint64_t handle) {
  filled(slot);
  settle();
  Parked p = std::move(parked_.extract(handle).mapped());
  Slot& s = slots_.at(slot);
  s.valid = false;
  try {
    engine_.reset(slot);
    engine_.load_state(slot, p.aside.state, p.pos);
    for (const PrefixCache::Piece& k : p.aside.kv) engine_.load_kv(slot, k.begin, k.end, k.host);
  } catch (...) {
    cache_.free_aside(&p.aside);
    throw;
  }
  cache_.free_aside(&p.aside);
  p.slot.head = s.head;
  s = std::move(p.slot);
}

void PrefixSlots::drop(uint64_t handle) {
  const auto it = parked_.find(handle);
  if (it == parked_.end()) return;
  cache_.free_aside(&it->second.aside);
  parked_.erase(it);
}

void PrefixSlots::ease() {
  if (!cache_.ease() || held_.empty()) return;
  cache_.unkeep(held_.front().handle);   // the idle session held longest: the next look may drop it
  held_.pop_front();
}

uint32_t PrefixSlots::held(uint32_t slot) {
  const Slot& s = slots_.at(slot);
  return s.valid ? static_cast<uint32_t>(s.resident.size()) : 0;
}

uint32_t PrefixSlots::turn_from(uint32_t slot) {
  const Slot& s = slots_.at(slot);
  if (!s.valid) return 0;
  const uint32_t at = uint32_t(prefill::restore_grid_point(s.pass_end, engine_.restore_grid()));
  return std::min(at != 0 ? at : s.pass_end, uint32_t(s.resident.size()));
}

// Where a full store took the memory of the session's blocks while the card held their rows (PrefixCache::on_card),
// nothing of it restores once the card holds them no more: the rows go to the store first. The copies run beside the
// next steps: the engine keeps the rows they read as they are until they end (their pages are handed out after them),
// and a request waits for them only when the pool has no other free page, or on an engine of one request.
void PrefixSlots::to_store(uint32_t slot) {
  Slot& s = slots_.at(slot);
  // recompute_answers: the prompt pass's rows alone
  const uint32_t end = recompute_ && s.decoded ? s.pass_end : uint32_t(s.resident.size());
  if (!s.valid || !cache_.hollow_line(s.resident, end)) return;
  try {
    store(slot, end, s.decoded, /*request_end=*/true, /*head=*/false, /*fill=*/true);
  } catch (const std::exception& e) {
    std::print(stderr, "prefix cache: slot {:d}'s rows did not go to the store before its session left the card: {}\n",
               slot, e.what());
  }
}

void PrefixSlots::store(uint32_t slot, uint32_t end, bool anywhere, bool request_end, bool head, bool fill) {
  Slot& s = slots_.at(slot);
  const auto t0 = std::chrono::steady_clock::now();
  bool copies = false;
  try {
    PrefixCache::Slot r =
        cache_.reserve(s.resident, end, end % cache_.block() == 0, head, anywhere, fill,
                       /*rows_only=*/end < s.resident.size());   // the state is the session's end's
    if (fill && !r.kv.empty())
      std::print(stderr, "prefix cache: slot {:d}'s session leaves the card: the rows of {:d} blocks ({:.1f} MB) go to "
                         "the store first\n", slot, r.kv.size(), r.kv.size() * engine_.kv_bytes(cache_.block()) / 1e6);
    cache_.on_card(slot, s.resident, end);   // the card holds these rows
    if (!r.empty()) {
      if (r.head) std::memcpy(r.head, s.head, engine_.head_bytes());
      copies = true;
      const uint64_t after = engine_.saves(slot);
      if (r.state) passing_ ? engine_.save_snapshot(slot, end, r.state) : engine_.save_state(slot, r.state);
      for (const auto& p : r.kv) engine_.save_kv(slot, p.begin, p.end, p.host);
      // a request end's line is kept: the session may have left the place when the next prompt asks
      open_.push_back({slot, end, std::move(r), request_end, s.session,
                       request_end ? std::vector<uint32_t>(s.resident.begin(), s.resident.begin() + end)
                                   : std::vector<uint32_t>{},
                       after, engine_.saves(slot)});
      s.report.store_ms += ms_since(t0);
      return;
    }
  } catch (...) {
    if (copies) ended();   // copies of this one may run: nothing is freed before they end
    settle();
    s.valid = false;
    release_plan();
    throw;
  }
  release_plan();   // with copies open settle() does
  s.report.store_ms += ms_since(t0);
}

void PrefixSlots::ended() noexcept {
  try {
    engine_.save_wait();
  } catch (const std::exception&) {   // the error that led here is the one thrown on
  }
}

// ---- a place given away ---------------------------------------------------------------------

GivenAway give_away(PlaceEngine& engine, SlotCacheIface* cache, uint32_t slot, uint32_t continues, bool grant,
                    bool rows_stay) {
  if (grant && cache) {
    cache->leaving(slot, continues);
    if (continues >= cache->held(slot)) return {};                                   // the session's next turn
    if (rows_stay && continues != 0) {   // cut behind what it continues
      engine.keep_pages(slot, continues);
      return {};
    }
  }
  // the cache first: it may copy the session's rows before they go. The slot's next grant plans anew.
  GivenAway g{true, cache ? cache->evict(slot, continues) : 0};
  engine.reset(slot);
  return g;
}

}  // namespace mqb::mnemosyne
