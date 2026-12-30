#include "mqb/experts/ahead.h"

#include <algorithm>
#include <utility>

#include "l0/cmdlist.h"
#include "l0/error.h"

namespace mqb::experts {

Ahead::Ahead(l0::Context& c, const Part& part, size_t piece_bytes) : piece(piece_bytes), ctx(c) {
  const uint32_t n = uint32_t(part.layers.size());
  E = part.shape.experts;
  for (const Layer& l : part.layers) {
    gu.push_back(l.gate_up);
    dn.push_back(l.down);
    mirror.push_back(l.host.base);
    mirror_bytes.push_back(l.host.bytes);
    buffer = std::max(buffer, l.host.bytes);
  }
  std::vector<uint64_t> t(size_t(n) * 2 * E);
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  imm.copy(t.data(), part.table, t.size() * 8);
  if (buffer > 0)
    for (auto& b : stage) b = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, buffer);
  for (uint32_t L = 0; L < 5; ++L) plan(L, t);   // no lend yet: every level the load's table
  rows = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, t.size() * 8);
  imm.copy(rows->ptr(), rows_at[0].data(), t.size() * 8);
  ev = std::make_unique<l0::SyncEventPool>(ctx, std::vector<const l0::Context*>{&ctx}, 2 * n);
  const std::vector<l0::CopyEngine> ce = ctx.copy_engines();
  ze_command_queue_desc_t qd{};
  qd.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
  qd.ordinal = ce.empty() ? 0 : ce[0].ordinal;   // no copy-only engine: the compute group (correct, no overlap)
  qd.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
  qd.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
  qd.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
  ZE_CHECK(zeCommandListCreateImmediate(ctx.handle(), ctx.device(), &qd, &list));
}
// The level's staged rows over `t`: each layer's blocks the table reads from its mirror, in mirror order, moved into
// the buffer (it holds the whole mirror); the contiguous ones copied as one run.
void Ahead::plan(uint32_t lv, std::vector<uint64_t> t) {
  std::vector<std::vector<Run>>& segs = segs_at[lv];
  segs.assign(mirror.size(), {});
  for (uint32_t i = 0; i < mirror.size(); ++i) {
    if (!mirror[i]) continue;
    const uint64_t base = reinterpret_cast<uint64_t>(mirror[i]), to = reinterpret_cast<uint64_t>(stage[i & 1]->ptr());
    std::vector<std::pair<uint64_t, uint32_t>> host;   // each block read from the mirror: its address and table index
    for (uint32_t e = 0; e < 2 * E; ++e) {
      const uint64_t a = t[size_t(i) * 2 * E + e];
      if (a >= base && a + (e < E ? gu[i] : dn[i]) <= base + mirror_bytes[i]) host.push_back({a, e});
    }
    std::sort(host.begin(), host.end());
    size_t off = 0;
    for (const auto& [a, e] : host) {
      const size_t b = e < E ? gu[i] : dn[i];
      contract_assert(off + b <= buffer);   // a layer's mirror fits a stage
      if (!segs[i].empty() && reinterpret_cast<uint64_t>(segs[i].back().src) + segs[i].back().bytes == a)
        segs[i].back().bytes += b;
      else
        segs[i].push_back({reinterpret_cast<const void*>(a), off, b});
      t[size_t(i) * 2 * E + e] = to + off;
      off += b;
    }
  }
  rows_at[lv] = std::move(t);
}
void Ahead::plan_levels(const std::array<std::vector<uint64_t>, 5>& at) {
  for (uint32_t L = 0; L < 5; ++L) plan(L, at[L]);
  level = 5;   // the device's rows are the load's: the next use_level writes its level's
}
void Ahead::use_level(uint32_t lv) {
  if (lv == level) return;
  l0::CmdList::immediate(ctx).copy(rows->ptr(), rows_at[lv].data(), rows_at[lv].size() * 8);
  level = lv;
}
Ahead::~Ahead() {
  if (list) {
    zeCommandListHostSynchronize(list, UINT64_MAX);
    zeCommandListDestroy(list);
  }
}
View Ahead::view(bool issue_first, bool issue_rest, bool deferred) {
  View r;
  if (deferred) r.defer = &defer;
  if (issue_first) defer.clear();   // a set's walk consumes its own pieces: none left but a failed walk's
  r.stage[0] = stage[0] ? stage[0]->ptr() : nullptr;
  r.stage[1] = stage[1] ? stage[1]->ptr() : nullptr;
  r.rows = rows->as<uint8_t>();
  r.segs = segs_at[level < 5 ? level : 0].data();
  r.piece = piece;
  r.list = list;
  r.ev = ev.get();
  r.issue_first = issue_first;
  r.issue_rest = issue_rest;
  return r;
}
void Reader::begin() {
  if (!v_.issue_first) return;
  for (uint32_t l = first_; l < std::min(end_, first_ + 2); ++l) copy(l, nullptr);
}
const void* Reader::arrived(uint32_t l, blocks::Recorder& to) {
  if (!copied(l)) return nullptr;
  feed(ready(l));
  to.wait(ready(l));
  return v_.rows + size_t(l - first_) * 2 * experts_ * 8;
}
void Reader::release(uint32_t l, blocks::Recorder& to) {
  if (!v_.issue_rest) return;
  ze_event_handle_t released = v_.ev->handle(2 * (l - first_) + 1);
  to.signal(released);
  if (l + 2 < end_) copy(l + 2, released);
}
// Layer l's copies into its buffer behind `wait` (null: none), the last one signalling ready(l): on the view's list, or in
// pieces on the crossings'.
void Reader::copy(uint32_t l, ze_event_handle_t wait) {
  if (!copied(l)) return;
  uint8_t* const stage = static_cast<uint8_t*>(v_.stage[(l - first_) & 1u]);
  const std::vector<Run>& segs = v_.segs[l - first_];
  if (v_.defer && wait) {
    std::deque<Piece>& q = *v_.defer;
    const size_t at = q.size();
    for (const Run& g : segs)
      for (size_t o = 0; o < g.bytes; o += v_.piece)
        q.push_back({stage + g.off + o, static_cast<const uint8_t*>(g.src) + o, std::min(v_.piece, g.bytes - o), nullptr, nullptr});
    q[at].wait = wait;
    q.back().done = ready(l);
    return;
  }
  for (const Run& g : segs) {
    const bool waits = &g == &segs.front() && wait;
    ZE_CHECK(zeCommandListAppendMemoryCopy(v_.list, stage + g.off, g.src, g.bytes, &g == &segs.back() ? ready(l) : nullptr,
                                           waits ? 1 : 0, waits ? &wait : nullptr));
  }
}
// Up to a piece's bytes, or, with `until`, up to the piece that signals it: in front of a layer's wait its copy is on a list.
void Reader::feed(ze_event_handle_t until) {
  if (!v_.defer) return;
  std::deque<Piece>& q = *v_.defer;
  if (until && std::ranges::none_of(q, [&](const Piece& p) { return p.done == until; })) return;
  for (size_t sent = 0; !q.empty() && (until || sent < v_.piece);) {
    Piece p = q.front();
    q.pop_front();
    crossings_([&](ze_command_list_handle_t on) {
      ZE_CHECK(zeCommandListAppendMemoryCopy(on, p.dst, p.src, p.bytes, p.done, p.wait ? 1 : 0, p.wait ? &p.wait : nullptr));
    });
    sent += p.bytes;
    if (until && p.done == until) break;
  }
}

void Ahead::reset() {
  for (uint32_t i = 0; i < ev->size(); ++i) ev->host_reset(i);
}
void Ahead::read_all() {
  use_level(0);
  for (size_t i = 0; i < segs_at[0].size(); ++i)
    for (const Run& g : segs_at[0][i])
      ZE_CHECK(zeCommandListAppendMemoryCopy(list, static_cast<uint8_t*>(stage[i & 1u]->ptr()) + g.off, g.src, g.bytes,
                                             nullptr, 0, nullptr));
}

}  // namespace mqb::experts
