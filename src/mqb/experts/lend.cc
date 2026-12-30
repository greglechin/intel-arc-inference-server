#include "mqb/experts/lend.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <format>
#include <stdexcept>
#include <utility>

#include "l0/cmdlist.h"
#include "l0/error.h"

namespace mqb::experts {

Lend::Lend(l0::Context& c, const Part& part, const Tier& tier, Walks walks, const std::vector<Region>& regions,
           ze_command_list_handle_t l, const std::vector<std::vector<std::pair<void*, size_t>>>& segments,
           uint32_t borrowed)
    : ctx(c), list(l), walks_(walks) {
  const uint32_t n = uint32_t(part.layers.size()), E = part.shape.experts;
  table = part.table;
  std::vector<uint64_t>& orig = at[0];
  orig.resize(size_t(n) * 2 * E);
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  imm.copy(orig.data(), table, orig.size() * 8);
  ev = std::make_unique<l0::SyncEventPool>(ctx, std::vector<const l0::Context*>{&ctx}, 2);
  for (auto& t : at) t = orig;
  cur_ = orig;
  host_ = orig;
  tier_ = &tier;
  layers_ = n;
  E_ = E;
  placed_.assign(size_t(n) * E, 0);
  if (tier.rank.empty() || !part.in_host()) return;   // nothing to lend to
  if (l0::written_once::on()) {
    regions_ = regions;
    held_ = std::make_unique<l0::written_once::Source>(ctx, [this](const auto& say) { name_held(say); });
  }
  for (const Layer& x : part.layers) {
    gu_.push_back(x.gate_up);
    dn_.push_back(x.down);
  }
  // the pool's segments first, each in its arena, copied in now (the borrowed ones when they come back)
  if (!segments.empty()) {
    seg_ev_ = std::make_unique<l0::SyncEventPool>(ctx, std::vector<const l0::Context*>{&ctx}, 2);
    seg_ops_.list = list;
    seg_ops_.ev = seg_ev_.get();
    ret_ = std::make_unique<mnemosyne::SegmentReturns>(seg_ops_, kBatchBytes);
    seg_t0_.resize(segments.size());
  }
  for (size_t j = 0; j < segments.size(); ++j) {
    std::vector<Region> rg;
    for (const auto& [ptr, bytes] : segments[j]) rg.push_back({ptr, bytes});
    segs_.push_back(place(rg));
    if (j + borrowed >= segments.size()) continue;
    for (const Copy& cp : segs_.back().copies)
      ZE_CHECK(zeCommandListAppendMemoryCopy(list, cp.dst, cp.src, cp.bytes, nullptr, 0, nullptr));
    set_rows(segs_.back(), true);
    segs_.back().lent = true;
  }
  if (!segs_.empty()) {   // the copies landed: the table at them
    ZE_CHECK(zeCommandListHostSynchronize(list, UINT64_MAX));
    write_table();
  }
  // Where the kept regions alone hold every expert left, they do: only a prompt that reads ahead takes those back,
  // whatever the width of its walks.
  std::vector<Region> kept;
  for (const Region& x : regions)
    if (x.keep) kept.push_back(x);
  const std::vector<uint8_t> before = placed_;
  Group whole = this->place(kept);
  in_kept_ = !whole.copies.empty();
  for (uint32_t i = 0; in_kept_ && i < n; ++i)
    for (uint32_t e = 0; in_kept_ && e < E; ++e) in_kept_ = placed_[size_t(i) * E + e] || tier.resident(i, e);
  if (in_kept_) {
    copies = std::move(whole.copies);
    for (Copy& c : copies) c.cls = 3;
    for (const auto& [i, v] : whole.rows)
      for (uint32_t L = 1; L < 5; ++L) at[L][i] = v;
    return;
  }
  placed_ = before;
  size_t r = 0, off = 0;   // the region and the offset in it the next block goes to
  uint8_t cls = 3;         // the expert's class so far: the lowest of its blocks' regions
  const auto place = [&](size_t bytes) -> void* {
    while (r < regions.size() && off + bytes > regions[r].bytes) {
      ++r;
      off = 0;
    }
    if (r == regions.size()) return nullptr;
    void* p = static_cast<uint8_t*>(regions[r].ptr) + off;
    off += (bytes + 255) / 256 * 256;
    cls = std::min<uint8_t>(cls, regions[r].far ? 3 : regions[r].tail ? 2 : regions[r].keep ? 1 : 0);
    return p;
  };
  std::vector<uint32_t> next(n, 0);   // each layer's position in its rank
  for (bool any = true; any;) {
    any = false;
    for (uint32_t i = 0; i < n; ++i) {
      const uint16_t* rk = tier.rank.data() + size_t(i) * E;
      while (next[i] < E && (tier.resident(i, rk[next[i]]) || placed_[size_t(i) * E + rk[next[i]]]))
        ++next[i];
      if (next[i] == E) continue;
      const uint32_t e = rk[next[i]++];
      const size_t a = size_t(i) * 2 * E + e, b = a + E;   // its gate||up and down rows
      cls = 3;
      void* pg = place(gu_[i]);
      void* pd = pg ? place(dn_[i]) : nullptr;
      if (!pd) {   // the scratch is full
        any = false;
        break;
      }
      copies.push_back({pg, reinterpret_cast<const void*>(orig[a]), gu_[i], cls, a});
      copies.push_back({pd, reinterpret_cast<const void*>(orig[b]), dn_[i], cls, b});
      placed_[size_t(i) * E + e] = 1;
      for (uint32_t L = 4 - cls; L < 5; ++L) {   // the levels that hold this class
        at[L][a] = reinterpret_cast<uint64_t>(pg);
        at[L][b] = reinterpret_cast<uint64_t>(pd);
      }
      any = true;
    }
  }
}
void Lend::append_batch() {
  const uint32_t slot = (head_ + inflight_) % 2;
  ev->host_reset(slot);
  size_t bytes = 0;
  for (; next_ < copies.size() && bytes < kBatchBytes; ++next_) {
    const Copy& c = copies[next_];
    if (c.cls >= 4 - level_) continue;   // in place: the table's level holds it
    ZE_CHECK(zeCommandListAppendMemoryCopy(list, c.dst, c.src, c.bytes, nullptr, 0, nullptr));
    bytes += c.bytes;
  }
  end_[slot] = next_;
  ZE_CHECK(zeCommandListAppendBarrier(list, ev->handle(slot), 0, nullptr));
  ++inflight_;
}
void Lend::set_level(uint32_t level) {
  level_ = level;
  write_table();
}
void Lend::write_table() {
  cur_ = at[level_];
  if (filling_)   // the landed batches' copies (those the level does not hold already)
    for (size_t i = 0; i < pub_; ++i)
      if (copies[i].cls < 4 - level_) cur_[copies[i].row] = reinterpret_cast<uint64_t>(copies[i].dst);
  for (const Group& g : reqs_)
    if (g.lent)
      for (const auto& [i, v] : g.rows) cur_[i] = v;
  l0::CmdList::immediate(ctx).copy(table, cur_.data(), cur_.size() * 8);
}
Lend::Group Lend::place(const std::vector<Region>& regions) {
  Group g;
  if (tier_->rank.empty()) return g;
  size_t r = 0, off = 0;
  const auto place = [&](size_t bytes) -> void* {
    while (r < regions.size() && off + bytes > regions[r].bytes) {
      ++r;
      off = 0;
    }
    if (r == regions.size()) return nullptr;
    void* p = static_cast<uint8_t*>(regions[r].ptr) + off;
    off += (bytes + 255) / 256 * 256;
    return p;
  };
  std::vector<uint32_t> next(layers_, 0);   // each layer's position in its rank, layers in turn (the scratch's walk)
  for (bool any = true; any;) {
    any = false;
    for (uint32_t i = 0; i < layers_; ++i) {
      const uint16_t* rk = tier_->rank.data() + size_t(i) * E_;
      while (next[i] < E_ && (tier_->resident(i, rk[next[i]]) || placed_[size_t(i) * E_ + rk[next[i]]]))
        ++next[i];
      if (next[i] == E_) continue;
      const uint32_t e = rk[next[i]];
      void* pg = place(gu_[i]);
      void* pd = pg ? place(dn_[i]) : nullptr;
      if (!pd) {   // the regions are full
        any = false;
        break;
      }
      const size_t a = size_t(i) * 2 * E_ + e, b = a + E_;
      g.copies.push_back({pg, reinterpret_cast<const void*>(host_[a]), gu_[i], 0, a});
      g.copies.push_back({pd, reinterpret_cast<const void*>(host_[b]), dn_[i], 0, b});
      g.rows.push_back({a, reinterpret_cast<uint64_t>(pg)});
      g.rows.push_back({b, reinterpret_cast<uint64_t>(pd)});
      placed_[size_t(i) * E_ + e] = 1;
      ++next[i];
      any = true;
    }
  }
  return g;
}
uint32_t Lend::add_request(const std::vector<Region>& regions) {
  reqs_.push_back(place(regions));
  return uint32_t(reqs_.size() - 1);
}
void Lend::set_rows(const Group& g, bool in) {
  for (const auto& [i, v] : g.rows)
    for (auto& t : at) t[i] = in ? v : host_[i];
}
Lend::~Lend() {
  if (segments_copying()) zeCommandListHostSynchronize(list, UINT64_MAX);
}
void Lend::SegOps::copy(void* dst, const void* src, size_t bytes) {
  ZE_CHECK(zeCommandListAppendMemoryCopy(list, dst, src, bytes, nullptr, 0, nullptr));
}
void Lend::SegOps::fence(uint32_t slot) {
  ev->host_reset(slot);
  ZE_CHECK(zeCommandListAppendBarrier(list, ev->handle(slot), 0, nullptr));
}
bool Lend::SegOps::landed(uint32_t slot) { return ev->signalled(slot); }
void Lend::SegOps::wait(uint32_t slot) {
  if (!ev->host_wait(slot, UINT64_MAX))
    throw std::runtime_error("mqb::experts::Lend: a segment's expert copy did not land");
}
bool Lend::land(const std::vector<uint32_t>& done) {
  for (const uint32_t j : done) {
    segs_[j].lent = true;
    set_rows(segs_[j], true);
    std::fprintf(stderr, "experts: segment %u's %zu experts landed %.1f ms after it went back (copied beside the "
                 "steps), their rows at them\n", j, segs_[j].copies.size() / 2,
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - seg_t0_[j]).count());
  }
  if (done.empty()) return false;
  replan = true;
  write_table();
  return true;
}
void Lend::unlend_segment(uint32_t j) {
  if (j >= segs_.size()) return;   // nothing placed (a tier without a rank)
  if (ret_ && ret_->copying(j)) land(ret_->cancel(j));   // its copy in waited for or dropped: the arena unmaps next
  Group& g = segs_[j];
  if (!g.lent) return;
  g.lent = false;
  set_rows(g, false);
  replan = true;
  write_table();
}
void Lend::lend_segment(uint32_t j) {
  if (j >= segs_.size() || segs_[j].lent || ret_->copying(j)) return;
  Group& g = segs_[j];
  if (g.copies.empty()) return;
  std::vector<mnemosyne::SegmentReturns::Copy> copies;
  for (const Copy& c : g.copies) copies.push_back({c.dst, c.src, c.bytes});
  ret_->begin(j, std::move(copies));
  seg_t0_[j] = std::chrono::steady_clock::now();
}
void Lend::lend_request(uint32_t g) {
  Group& q = reqs_.at(g);
  if (q.lent || q.copies.empty()) return;
  for (const Copy& c : q.copies) ZE_CHECK(zeCommandListAppendMemoryCopy(list, c.dst, c.src, c.bytes, nullptr, 0, nullptr));
  ZE_CHECK(zeCommandListHostSynchronize(list, UINT64_MAX));
  q.lent = true;
  write_table();
}
void Lend::reclaim_request(uint32_t g) {
  Group& q = reqs_.at(g);
  if (!q.lent) return;
  q.lent = false;
  write_table();
}
void Lend::fill() {
  if (copies.empty() || filling_ || level_ == 4) return;
  next_ = pub_ = 0;
  head_ = inflight_ = 0;
  filling_ = true;
}
void Lend::fill_now() {
  if (copies.empty() || filling_ || level_ == 4) return;
  for (const Copy& c : copies)
    if (c.cls < 4 - level_) ZE_CHECK(zeCommandListAppendMemoryCopy(list, c.dst, c.src, c.bytes, nullptr, 0, nullptr));
  ZE_CHECK(zeCommandListHostSynchronize(list, UINT64_MAX));
  set_level(4);
}
bool Lend::ready() const {
  return (filling_ && (inflight_ == 0 || ev->signalled(head_))) || (ret_ && ret_->due());
}
bool Lend::lend() {
  const bool landed = ret_ && land(ret_->poll());   // the segments whose copies have all landed: their rows in
  const size_t was = pub_;
  if (filling_ && inflight_ == 0) {   // a fill's first batches
    append_batch();
    if (next_ < copies.size()) append_batch();
  }
  while (filling_ && inflight_ > 0 && ev->signalled(head_)) {   // each landed batch: its rows in, the next on the list
    pub_ = end_[head_];
    head_ = (head_ + 1) % 2;
    --inflight_;
    if (next_ < copies.size()) append_batch();
  }
  if (filling_ && inflight_ == 0) {
    filling_ = false;
    set_level(4);
    return true;
  }
  if (pub_ == was) return landed;
  write_table();
  return true;
}
uint32_t Lend::most_left(bool staged, uint32_t walk) const {
  if (in_kept_) return staged ? 0 : 1;
  return walk > walks_.wide ? 0 : walk > walks_.narrow ? 1 : staged ? 2 : 3;
}
bool Lend::holds_all(uint32_t walk) const {
  const uint32_t left = most_left(false, walk);
  if (tier_ == nullptr || tier_->rank.empty() || level_ < left) return false;
  for (uint32_t i = 0; i < layers_; ++i)
    for (uint32_t e = 0; e < E_; ++e)
      if (const size_t row = size_t(i) * 2 * E_ + e; at[left][row] == host_[row] && !tier_->resident(i, e)) return false;
  return true;
}
bool Lend::reclaim(bool staged, uint32_t walk) {
  // the most a prefill of this kind leaves lent
  const uint32_t cap = most_left(staged, walk);
  uint32_t level = std::min(level_, cap);
  bool landed = false;   // the table holds a fill's landed batches past its level
  if (filling_) {   // the batches in flight land first: the table holds the fill's first level and its landed batches
    ZE_CHECK(zeCommandListHostSynchronize(list, UINT64_MAX));
    landed = pub_ > 0;
    filling_ = false;
    inflight_ = 0;
    // the copies are placed by class, highest first: the ones level `cap` holds are in place once the fill passed them
    size_t need = 0;
    while (need < copies.size() && copies[need].cls >= 4 - cap) ++need;
    if (cap > level_ && need > 0 && next_ >= need) level = cap;
  }
  if (level == level_ && !landed) return false;
  set_level(level);
  return true;
}
const std::vector<uint64_t>& Lend::rows() const { return cur_; }
void Lend::name_held(const l0::written_once::Source::Say& say) const {
  say({"the experts' addresses", table, cur_.size() * 8, cur_.data()});
  const auto each = [&](const std::vector<Copy>& of, const char* where) {
    for (const Copy& c : of) {
      if (cur_[c.row] != reinterpret_cast<uint64_t>(c.dst)) continue;
      const size_t layer = c.row / (size_t(2) * E_), at = c.row % (size_t(2) * E_);
      const auto* const p = static_cast<const uint8_t*>(c.dst);
      std::string in = where;
      for (const Region& r : regions_)
        if (const auto* const q = static_cast<const uint8_t*>(r.ptr); p >= q && p < q + r.bytes)
          in = std::format("{} from byte {}", r.buffer, r.from + size_t(p - q));
      say({std::format("layer {}'s expert {}, its {}, lent {}", layer, at % E_, at < E_ ? "gate and up" : "down", in), c.dst,
           c.bytes, c.src});
    }
  };
  each(copies, "a buffer");
  for (const Group& g : reqs_) each(g.copies, "an idle request's buffers");
  for (const Group& g : segs_) each(g.copies, "the K/V pool's memory");
}

std::vector<Lend::Region> tail_regions(const std::vector<WalkBytes>& bufs, std::vector<Lend::Region> base) {
  const auto page = [](size_t b) { return (b + 4095) & ~size_t(4095); };
  std::vector<Lend::Region> r;
  for (const WalkBytes& w : bufs)
    if (w.m->size() > page(w.wide))
      r.push_back({static_cast<uint8_t*>(w.m->ptr()) + page(w.wide), w.m->size() - page(w.wide), false, false, true, w.name,
                   page(w.wide)});
  for (const WalkBytes& w : bufs) {
    const size_t to = std::min(w.m->size(), page(w.wide));
    if (to > page(w.narrow))
      r.push_back({static_cast<uint8_t*>(w.m->ptr()) + page(w.narrow), to - page(w.narrow), false, true, false, w.name,
                   page(w.narrow)});
  }
  for (Lend::Region g : base) {
    for (const WalkBytes& w : bufs)
      if (w.m->ptr() == g.ptr) g.bytes = std::min(g.bytes, w.narrow), g.buffer = w.name;
    r.push_back(g);
  }
  return r;
}

}  // namespace mqb::experts
