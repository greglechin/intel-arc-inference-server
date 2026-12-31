#pragma once
// the prefix cache, host side. Pure host code: no device calls,
// testable without a GPU (tests/mqb/mnemosyne/prefix_cache_test.cc, C4).
//
// The store holds two kinds of entry in pinned host memory, in a tree:
//   * a KV block: positions [b*block, (b+1)*block), K and V of every FA layer, in the
//     engine's save_kv host layout. Its parent is the block before it (the root for b = 0).
//   * a snapshot at position `end`: the recurrent state (save_state) plus the KV of
//     [base, end), base = the last block boundary <= end. Its parent is the block that ends
//     at base (the root when base = 0).
// Every entry stores the exact ids it covers and a 64-bit hash chain over them; a lookup
// matches the hash and then compares the ids, so a collision never produces a wrong hit.
// A full store drops snapshots first that later ones of the same chat stand in for and nothing starts from
// (mark_old), then takes the memory of blocks whose rows a card holds (on_card: a block stays in the tree, hollow, the
// snapshots under it restore on that card from their state alone, and the rows come back before their session leaves
// the card), then drops the other earlier snapshots and then the least recently used leaf (a block with a child is
// not dropped, so no snapshot outlives its blocks). Entries in use by the current request are pinned until release().
//
// PrefixSlots (mqb/scheduler/mqb_scheduler.h) is the request path over it: plan, restore, the tail's prompt passes with a store at
// each snapshot point, and the request-end snapshot. With
// `split_last` (b70-serve --prefix-split-last, chat only; off by default) the prompt passes end at len - 1
// and the last prompt id goes through one decode replay, so the prompt-end snapshot sits
// at len - 1: the next turn's history usually diverges exactly there (the template's
// "<think>\n" becomes "<think>\n\n</think>" when the client does not send the reasoning
// back), and the same prompt again restores at len - 1. The price: the
// last prompt id goes through decode's kernels, not prefill's, so a near-tie first token
// can differ from a cold run's, and on the synthetic C3 replay two such differences fail
// the tie rule. Without it (the default) the
// tail is one prefill and the prompt-end snapshot is at len. The prompt pass also stores a
// snapshot at the grid point, the last multiple of the engine's grid at least mqb::prefill::kGridMargin ids before the
// prompt's end (PlaceEngine::restore_grid, mqb::prefill::restore_grid_point: before a chat prompt's generation prompt),
// and a prompt-pass snapshot is a restore point for a longer prompt only on that grid: the prefill from there computes
// the rest as a cold run does (at most grid - 1 + kGridMargin positions again), so the hit reproduces a cold run bitwise. A restore of state decode
// wrote (the blocks of an earlier reply, its request-end snapshot, a resident session) carries
// decode's numerics, so the next turn can part from a cold run at a near tie: the one hit that
// keeps no such promise.
//
// The disk tier (prefix_disk.h; PrefixCache::enable_disk, off by default) keeps every committed entry in a directory as
// well: a writer thread copies it out after commit(), an entry evicted from RAM stays in the tree as a stub that only
// the disk holds, and plan() has the stubs its restore needs read back into pinned RAM (allocating as a store does)
// before it hands out the pointers: a reader thread fills them while the caller goes on (Reads), and plan() is asked
// again behind it. The tree is rebuilt from the files' headers at start, so a restarted server restores a
// session from disk. RAM stays the gateway: nothing is restored from disk without passing through it.
//
// without the split the prompt-end snapshot also keeps the engine's head image
// (PlaceEngine::load_head: the last prompt row's logits and the first generated id), so the
// same prompt again restores the whole of it - pos == len, the first id pending, no prefill.
// Only such a snapshot is a restore point at len; every other one stays at <= len - 1.
#include <chrono>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

#include "common/host_memory.h"
#include "mqb/mnemosyne/prefix_disk.h"

namespace mqb::mnemosyne {

struct HostAlloc {                       // pinned host memory in b70_serve, malloc in tests
  virtual ~HostAlloc() = default;
  virtual void* alloc(size_t bytes) = 0;  // nullptr when it cannot
  virtual void free(void* p, size_t bytes) = 0;
  // Whether alloc(bytes) would find room once the allocations `gone` are freed. An allocator without a layout says
  // yes: any freed memory serves.
  struct Held {
    const void* p;
    size_t bytes;
  };
  virtual bool fits_without(size_t /*bytes*/, std::span<const Held> /*gone*/) { return true; }
  // Memory held in regions that go back to the system one at a time (PrefixCache::ease). None (the default): it stays.
  virtual size_t regions() const { return 0; }
  virtual size_t held_bytes() const { return SIZE_MAX; }              // what the regions present hold
  virtual size_t region_of(const void* /*p*/) const { return 0; }     // the region an allocation lies in
  virtual size_t region_live(size_t /*r*/) const { return 0; }        // its allocations
  virtual size_t region_bytes(size_t /*r*/) const { return 0; }       // its size; 0: given back
  virtual void give_back(size_t /*r*/) {}   // a region without allocations goes back to the system
  virtual bool take_back() { return false; }   // a region given back is taken again; true once it is there
  virtual bool moving() { return false; }      // one is on its way, either way
};

class PrefixCache {
 public:
  // hash(parent_hash, ids, n): the hash chain step. Empty = the default (splitmix over the
  // ids); the tests inject a constant to force collisions.
  using HashFn = std::function<uint64_t(uint64_t, const uint32_t*, size_t)>;
  // `kv_form`: the engine's KV cache form (PlaceEngine::kv_form, 0 = bf16), the
  // root of every hash chain - an entry's bytes are save_kv's host layout IN THAT FORM, so
  // the same ids under another form are another key and never a hit. 0 adds nothing to a hash.
  // `grid`: PlaceEngine::restore_grid - a snapshot the prompt pass wrote is a restore point that a prefill continues
  // from only at a multiple of it (or as a whole-prompt restore, which prefills nothing); one written with
  // `anywhere` (reserve) at any position. 1: every snapshot anywhere.
  PrefixCache(size_t budget_bytes, size_t state_bytes, size_t kv_bytes_per_pos, uint32_t block,
              HostAlloc& alloc, HashFn hash = {}, uint64_t kv_form = 0, uint32_t grid = 1);
  // `kv_bytes(n)`: the bytes save_kv writes for n positions from a block start - the engine's own
  // kv_bytes(n), which need not be n x kv_bytes(1): blocks may carry one compressed
  // indexer key every 4 positions (kv_bytes(1) holds none), so sizing by kv_bytes(1) x n under-allocates
  // an entry and save_kv would overrun it into the next. The server's constructor.
  using KvBytesFn = std::function<size_t(uint32_t)>;
  // `head_bytes`: PlaceEngine::head_bytes, the image a prompt-end snapshot may keep beside its state and
  // KV (0: none).
  PrefixCache(size_t budget_bytes, size_t state_bytes, KvBytesFn kv_bytes, uint32_t block,
              HostAlloc& alloc, HashFn hash = {}, uint64_t kv_form = 0, size_t head_bytes = 0, uint32_t grid = 1)
    pre(block != 0 && grid != 0 && kv_bytes != nullptr);
  ~PrefixCache();
  // Turns the disk tier on, before the first use: creates cfg.dir's namespace for this cache's sizes and chain root,
  // rebuilds the tree's disk-only entries from the files' headers and says what it found. Throws std::runtime_error
  // naming what to do when the directory cannot be used.
  void enable_disk(const DiskConfig& cfg);
  // Deletes this cache's files (after the queued writes are done): the cache is dropped next, as reset does.
  void forget_disk();
  PrefixCache(const PrefixCache&) = delete;
  PrefixCache& operator=(const PrefixCache&) = delete;

  struct Entry;                          // opaque
  // One KV range to fill: engine.save_kv(begin, end, host).
  struct Piece {
    uint32_t begin, end;
    void* host;
  };
  // What a store call must copy: engine.save_state(state) if non-null, then every piece, then
  // engine.save_head(head) if non-null. Empty (state == nullptr, kv empty) when nothing is to be stored.
  struct Slot {
    void* state = nullptr;
    void* head = nullptr;                // a new snapshot asked for with `head`
    std::vector<Piece> kv;
    std::vector<Entry*> entries;         // for commit()
    bool empty() const { return state == nullptr && kv.empty(); }
  };
  // The block hook's store call. `ids` are the session's ids, at least `end` of them; the
  // card holds exactly ids[0:end). Stores every block of ids[0:floor(end/block)*block) the
  // store lacks (as many as the budget fits, in order) and a snapshot at `end` (if it is
  // not present and its blocks are). Entries reserved here are pinned until release().
  // `head`: the snapshot keeps the engine's head image too (head_bytes > 0 only) - the
  // prompt end's, so a later plan() may restore all of ids[0:end]. `anywhere`: the snapshot is a restore point off the
  // grid too - decode wrote its last rows (a request end), or --prefix-split-last's prompt end; neither is a cold run's
  // state, so neither restore promises a cold run's ids. A snapshot already present at `end` is kept as it is.
  // `is_block_end`: whether `end` is a multiple of the block.
  // `fill`: the hollow blocks of the line (on_card) take their rows again, all of them or none; a block is hollow
  // until commit(). `rows_only`: no snapshot at `end`.
  Slot reserve(const std::vector<uint32_t>& ids, uint32_t end, bool is_block_end, bool head = false,
               bool anywhere = false, bool fill = false,
               bool rows_only = false);
  // after the engine has filled it. `past_queue`: its files are queued whatever the disk's queue holds
  // (PrefixDisk::write): a prompt's points come faster than a steady flow of stores
  void commit(const Slot& slot, bool past_queue = false);
  // The entries of a slot when the engine cannot say that its copies into them ended: never a hit and never written to
  // disk, and their memory stays theirs, so a late copy lands in no other entry. Before release().
  void abandon(const Slot& slot);

  struct Plan {
    enum Kind { Cold, Continue, Restore } kind = Cold;
    uint32_t restart = 0;                // positions [0, restart) are reused
    uint32_t kv_from = 0;                // Restore: KV [kv_from, restart) comes from the host
    const void* state = nullptr;         // Restore
    const void* head = nullptr;          // Restore of the whole prompt: engine.load_head(head)
    struct Run {
      uint32_t begin, end;
      const void* host;
    };
    std::vector<Run> kv;                 // Restore: load_kv runs covering [kv_from, restart)
    bool reading = false;                // what it would restore up to `restart` is on its way from disk (Reads)
    uint32_t disk_entries = 0;           // the entries read back from disk for this plan, their bytes and the time
    size_t disk_bytes = 0;
    double disk_ms = 0;
  };
  // `resident` = the ids whose state and KV the card holds (resident.size() == pos),
  // `resident_valid` false after a failure. Pins the entries it returns until release().
  // `whole`: a snapshot at len that keeps a head image may be the restore point
  // (restart == len); otherwise restart <= len - 1. Below len a snapshot is a restore point at a multiple of the grid,
  // or anywhere when it was stored so (reserve's `anywhere`). `continues`: the resident session may be continued where
  // it ends; without it only its KV counts (the rows below a restore point it shares are not copied in again).
  // Entries of it that only the disk holds are read here, and the call waits for them: for a caller that has no plan
  // with Reads under way, behind whose files it would wait for good.
  Plan plan(const std::vector<uint32_t>& prompt, const std::vector<uint32_t>& resident,
            bool resident_valid, bool whole = false, bool continues = true);
  // The entries a plan waits for while the reader fills them, held until the next plan() with them or let_go(), and
  // what has been read for the plan so far.
  struct Reads {
    std::vector<Entry*> entries;
    std::vector<Entry*> asked;           // of them, those whose reads this plan queued
    bool behind = false;                 // it holds none yet: another plan's files are read first
    uint32_t n = 0;
    size_t bytes = 0;
    double ms = 0;
  };
  // plan() that waits for no file: where its restore needs some it queues their reads and returns with `reading` set
  // and nothing pinned. It is asked again, with the same `reads`, once read_in() says they have ended. A file that was
  // gone or failed its checks is out of the tree then, and the plan goes to the next best point, which may be on disk
  // too.
  // The files of one plan are read at a time. One that needs files while another holds or reads its own returns with
  // `reading` set as well and holds nothing (Reads::behind): its entries get their memory when it is asked again behind
  // that one. So restores that come together hold the room of one of them while their files wait for the reader.
  Plan plan(const std::vector<uint32_t>& prompt, const std::vector<uint32_t>& resident, bool resident_valid, bool whole,
            bool continues, Reads& reads);
  // Whether every read of `reads` has ended - for one that is behind, whether no plan holds or reads files any more.
  // `wait`: waits for the next read to end first, kReadWait at the longest.
  bool read_in(const Reads& reads, bool wait = false);
  static constexpr std::chrono::milliseconds kReadWait{5};
  // Holds them no longer. Reads that still run go on: their entries are in RAM then, as any other.
  void let_go(Reads& reads);
  // Only snapshots the prompt pass wrote are restore points: one stored `anywhere` (decode wrote its last rows, or
  // --prefix-split-last's replay) never is (PrefixSlots' `recompute_answers`).
  void prompt_pass_only(bool on) { prompt_pass_only_ = on; }
  // The snapshot at `end` of ids[0:end) (0: none), as far as the store has it, counts as used now. A request path calls
  // it with the end of the chat's system prompt and tools at every turn, also one that restores further on, so the
  // point every new chat restores from is not evicted before the middles of chats that have moved past theirs; once a
  // second chat has named it, no later snapshot stands in for it.
  // True when an earlier call named the same ids (the last kSystems different ones are known): only then is the
  // snapshot worth taking, since a system prompt with a date or a folder in it comes in one chat alone.
  bool used(const std::vector<uint32_t>& ids, uint32_t end)
    pre(end <= ids.size());
  static constexpr size_t kSystems = 64;
  // Unpins everything plan() and reserve() pinned; drops reserved entries never committed.
  void release();
  // an evicted session's entries - the blocks of ids[0:end) and the snapshot at `end`, as far as the store
  // has them - held until unkeep(handle), so its next turn restores them: meanwhile an entry leaves RAM only when its
  // file is complete, and plan() reads it back. release() leaves them held. Returns the handle (0: nothing held);
  // `restore_at` gets the position a later plan() can restore it to from what is held - the snapshot's end, 0 when the
  // store has none for it (its blocks alone restore nothing).
  uint64_t keep(const std::vector<uint32_t>& ids, uint32_t end, uint32_t* restore_at = nullptr)
    pre(end <= ids.size());
  // What the store holds of ids[0:end): its blocks from the start (how many) and whether the snapshot at `end`.
  uint32_t holds(const std::vector<uint32_t>& ids, uint32_t end, bool* snapshot) const
    pre(end <= ids.size() && snapshot != nullptr);
  void unkeep(uint64_t handle);
  // Where plan() would restore `prompt` from the store alone, asked without pinning or reading anything: the end of the
  // deepest snapshot of prompt[0:p] that is a restore point (plan()'s rules; `whole` as there), 0 with none, and whether
  // it or a block below it is only on disk. plan() may still fall back to a shallower one (a file that fails its
  // checks).
  struct Restores {
    uint32_t at = 0;
    bool from_disk = false;
  };
  Restores restores(const std::vector<uint32_t>& prompt, bool whole = false) const;
  // The line whose rows a card holds for `holder` (a request's place on the cards): ids[0:end), none with end 0. A
  // snapshot of such a line restores there from its state alone, so a full store takes the memory of the line's blocks
  // (the least recently used first; they stay in the tree, hollow) before it drops any chat's last snapshots. The
  // blocks stored behind a hollow one are hollow too. Where no card holds the line, what is under its hollow blocks
  // restores nothing, so those snapshots go first once the last holder has left: a holder about to leave gives the
  // rows back first (hollow_line, reserve's `fill`).
  void on_card(uint32_t holder, const std::vector<uint32_t>& ids, uint32_t end);
  bool hollow_line(const std::vector<uint32_t>& ids, uint32_t end) const   // ids[0:end) has a hollow block
    pre(end <= ids.size());
  // Memory for a session set aside whole: its state and its KV [0, end) in block pieces, the budget's as the entries'
  // are but no entry - nothing restores it by its ids. False, and nothing held, when the budget cannot make the room;
  // nothing is evicted for one the budget could never hold (aside_bytes).
  struct Aside {
    void* state = nullptr;
    std::vector<Piece> kv;
  };
  size_t aside_bytes(uint32_t end) const;
  // The machine is short of host memory (common::HostPressure, looked at once a second, ten times a second while it is
  // short): the region whose newest entry is the oldest (one a full store drops first counts for none) goes back to the
  // system, its entries dropped, one a call; with room again a region is taken back. Called between engine calls. True
  // when memory is short and every region holds something in use.
  bool ease();
  // A test's memory in place of the machine's, looked at on every call.
  void set_host_memory(std::function<common::HostMemory()> look) { look_ = std::move(look); }
  bool set_aside(uint32_t end, Aside* aside)
    pre(aside != nullptr && aside->state == nullptr && aside->kv.empty());
  void free_aside(Aside* aside);

  size_t bytes_used() const { return used_; }
  // Entries dropped although the budget held the new one: the pieces had no place for it.
  uint64_t room_drops() const { return room_drops_; }
  // Host memory of the store's for its owner (the slots' head images): inside the budget, entries make room for it.
  void* hold(size_t bytes);
  void unhold(void* p, size_t bytes);
  size_t budget() const { return budget_; }
  size_t entries() const;                // in RAM
  size_t disk_entries();                 // with a complete file (in RAM as well, or only on disk)
  uint32_t block() const { return block_; }
  uint32_t grid() const { return grid_; }

 private:
  uint64_t hash(uint64_t parent, const uint32_t* ids, size_t n) const;
  Entry* find_block(Entry* parent, const uint32_t* ids, bool reserved = false) const;   // `reserved`: not committed too
  Entry* find_snap(Entry* parent, const uint32_t* ids, uint32_t end) const;
  bool evict_unpinned(size_t bytes);     // makes room for `bytes`
  // evicts one: an earlier snapshot of a line (mark_old), the rows of a block a card holds, else the LRU leaf
  bool evict_one(size_t room = 0);       // `room`: for an allocation of that size the pieces have no place for
  std::array<HostAlloc::Held, 3> allocations(const Entry& e) const;   // a resident entry's (null: not one of its)
  bool makes_room(const Entry& e, size_t bytes) const;   // freeing it lets the allocator place `bytes`
  bool take(Entry& e);                   // allocates what its sizes say
  void mark_old();                       // Entry::old, for every entry
  bool evictable(const Entry& e) const;  // not in use, nor being written
  void evict(Entry* e);                  // a resident entry without resident children
  void hollow(Entry* e);                 // a block's memory goes, its place in the tree stays
  std::optional<size_t> oldest_region() const;   // ease()'s choice; none: every region holds something in use
  void* alloc(size_t bytes);             // alloc with eviction retries
  void everybody_wants_a_backstage_pass(const Entry& e);   // frees an entry: a block's one allocation, a snapshot's two
  void but_a_rooms_too_small_cant_fit_that_mass(Entry* e);   // unlinks an entry and frees it
  void pin(Entry* e);
  // the disk tier
  void reap();                           // the finished writes and reads and the pruner's deletions, into the tree
  void maybe_write(Entry* e, bool past_queue = false);   // queues a committed entry that has no file
  void touch(Entry* e);
  DiskMeta meta_of(const Entry& e) const;
  bool map_in(Entry* e);                 // gives a stub its memory
  // every stub of `need` gets its memory and its read is queued, `need` held in `reads` while one of them is read
  bool gimme_dat(const std::vector<Entry*>& need, Reads& reads);
  void to_stub(Entry* e);                // frees an entry that has a file and keeps it in the tree
  void mark_dead(Entry* e);              // an entry whose file is gone, and what hangs off it: never a hit again
  void reap_dead();

  const size_t asked_;                   // the constructor's budget; budget_ is less while regions are given back
  size_t budget_, state_bytes_, head_bytes_;
  uint64_t room_drops_ = 0;
  KvBytesFn kv_bytes_;
  uint32_t block_, grid_;
  bool prompt_pass_only_ = false;
  HostAlloc& alloc_;
  HashFn hash_;
  std::unique_ptr<Entry> root_;
  std::vector<std::unique_ptr<Entry>> all_;
  std::vector<Entry*> pinned_;
  std::map<uint64_t, std::vector<Entry*>> kept_;   // keep()'s entries by handle
  std::map<uint32_t, std::vector<Entry*>> card_;   // on_card()'s lines by holder: their blocks, from the root on
  struct System {
    uint64_t hash;
    uint32_t end;
    bool again;                          // named by more than one call
  };
  std::deque<System> systems_;                     // used()'s ids, hashed, the latest first
  uint64_t next_keep_ = 0;
  size_t used_ = 0;
  uint64_t clock_ = 0;
  std::function<common::HostMemory()> look_;       // set_host_memory
  common::HostPressure pressure_;
  std::chrono::steady_clock::time_point next_look_{};
  size_t n_resident_ = 0, n_dead_ = 0;
  std::unique_ptr<PrefixDisk> disk_;
  std::map<std::string, Entry*> by_file_;   // file name -> the entry it belongs to
  size_t reading_ = 0;                   // the entries queued for the reader
  size_t holders_ = 0;                   // the Reads that hold entries
};

// What a request's prefix cache did: the plan's kind and the times.
struct PrefixReport {
  PrefixCache::Plan::Kind kind = PrefixCache::Plan::Cold;
  uint32_t restart = 0;                // usage.prompt_tokens_details.cached_tokens
  size_t kv_bytes = 0;                 // host to device for the restore
  double restore_ms = 0, prefill_ms = 0, store_ms = 0;   // prefill_ms: the tail's prompt passes and the last id's replay
  double plan_ms = 0;                  // the cache lookup (the prompt's block hashes against the entries)
  uint32_t disk_entries = 0;           // entries read back from disk for the restore, their bytes and the time
  size_t disk_bytes = 0;               // (in plan_ms)
  double disk_ms = 0;
};

const char* plan_kind_name(PrefixCache::Plan::Kind k);

// the root of every hash chain (PrefixCache's `kv_form` argument) for an engine's KV form and drafter
// (PlaceEngine::kv_form / drafter_key): `kv_form` itself without a drafter -
// and with one a mix of both, so neither a KV form nor a drafter ever restores another's bytes.
uint64_t store_root(uint64_t kv_form, uint64_t drafter_key);

}  // namespace mqb::mnemosyne
