#include "mqb/prefill/cut.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace mqb::prefill {
namespace {

uint32_t up(uint32_t v, uint32_t m) { return m <= 1 ? v : (v + m - 1) / m * m; }

// A chunk's most rows for a prompt that had `to_read` rows to read.
uint32_t chunk_rows(const Cut& cut, uint32_t to_read, uint32_t scratch) {
  uint32_t rows = scratch;
  for (const Cut::Rows& r : cut.rows)
    if (r.from <= to_read) rows = r.rows;
  return std::min(rows, scratch);
}

// One run while the plan is made.
struct Left {
  uint32_t base = 0, end = 0;   // its rows of the call, as positions
  uint32_t at = 0;              // the first position no chunk holds yet
  uint32_t reach = 0;
  size_t snap = 0;              // its first snapshot point past `at`
  uint32_t stop = 0;            // the point without an image at which this walk ends for it (0: none)
  uint32_t to_read = 0;         // the rows its prompt had to read when its reading began
};

}  // namespace

uint32_t next_point(const Facts& f, uint32_t pos, uint32_t end) {
  if (f.block == 0 || pos >= end) return end;
  const uint64_t stride = f.stride != 0 ? f.stride : f.block;
  uint64_t next = std::min<uint64_t>(end, (pos / stride + 1) * stride);
  if (stride > f.block && f.tail != 0) {
    const uint64_t from = end > f.tail ? uint64_t(end - f.tail) / f.block * f.block : 0;
    if (pos >= from)
      next = std::min<uint64_t>(end, (uint64_t(pos) / f.block + 1) * f.block);
    else
      next = std::min(next, from);
  }
  if (f.margin != 0 && f.grid > 1) {
    const uint64_t g = end > f.margin ? uint64_t(end - f.margin) / f.grid * f.grid : 0;
    if (pos < g) next = std::min(next, g);
  }
  return uint32_t(next);
}

Cut cut_of(const model::Settings& settings, uint32_t cards, Pass pass, bool deterministic) {
  const model::Cut& c = settings.prompt.cut.at(cards);
  const model::CutPass& own = c.pass(pass == Pass::L0Int8, deterministic);
  Cut out;
  const bool wide = pass == Pass::L0Int8 && c.wide_l0_int8;   // the pass's own table, whatever its rounding
  const auto& rows = wide ? c.wide_l0_int8->rows : c.rows;
  for (size_t i = 0; i < rows.size(); ++i) out.rows.push_back({rows[i].from, rows[i].rows});
  out.slack = c.slack;
  if (cards > 1) {
    const model::Exchange& x = settings.prompt.exchange.at(cards);
    out.lanes = x.lanes;
  }
  out.joined = c.joined;
  out.even = c.even, out.even_from = c.even_from;
  out.multiple = own.multiple, out.whole = own.whole;
  out.runs = c.runs;
  if (own.image_back != 0) out.image_back = own.image_back;
  out.least = own.least;
  out.block = c.block, out.grid = c.grid, out.stride = c.stride, out.tail = own.tail, out.margin = own.margin;
  return out;
}

Facts facts(const Cut& cut, const Room& room) {
  const uint32_t scratch_rows = room.rows, requests = room.requests;
  uint32_t rows = cut.rows.empty() ? scratch_rows : 0;
  for (const Cut::Rows& r : cut.rows) rows = std::max(rows, std::min(r.rows, scratch_rows));
  return {.most_rows = cut.lanes * rows,
          .least_rows = cut.least,
          .grid = cut.grid,
          .block = cut.block,
          .stride = cut.stride != 0 ? cut.stride : up(cut.lanes * rows, cut.block),
          .tail = cut.tail,
          .margin = cut.margin,
          .requests = std::min(cut.runs, cut.lanes * requests),
          .reads_on = cut.joined,
          .sets = room.sets,
          .reads = room.reads,
          .whole_rows = room.sets || room.reads ? room.rows : 0};
}

std::string refused(const PlanAsk& ask, const Cut& cut) {
  const auto name = [](const RunAt& r) { return "request " + std::to_string(r.request); };
  if (ask.runs.empty() || ask.runs.size() > cut.runs)
    return std::to_string(ask.runs.size()) + " runs (1 to " + std::to_string(cut.runs) + ")";
  if (ask.room.rows == 0 || cut.lanes == 0) return "the copy has no prompt pass";
  for (size_t k = 0; k < ask.runs.size(); ++k) {
    const RunAt& r = ask.runs[k];
    if (r.n == 0) return name(r) + "'s run has no ids";
    for (size_t j = 0; j < k; ++j)
      if (ask.runs[j].request == r.request) return name(r) + " has two runs";
    if (uint64_t(r.pos) + r.n > ask.max_len)
      return name(r) + ": position " + std::to_string(r.pos) + " and " + std::to_string(r.n) + " ids exceed its " +
             std::to_string(ask.max_len) + " positions";
    if (r.whole && r.n > ask.room.rows)
      return name(r) + "'s " + std::to_string(r.n) + " rows are read in one chunk, which holds " +
             std::to_string(ask.room.rows);
    if (r.whole && !r.snaps.empty()) return name(r) + " is read in one chunk and has snapshot points";
    uint32_t before = r.pos;
    for (uint32_t p : r.snaps) {
      if (p <= before || p >= r.pos + r.n)
        return name(r) + "'s snapshot point " + std::to_string(p) + " in the rows " + std::to_string(r.pos) + " to " +
               std::to_string(r.pos + r.n);
      before = p;
    }
    if (r.cut_end != 0 && (r.cut_from > r.pos || r.cut_end < r.pos + r.n))
      return name(r) + "'s rows lie outside the cut they are named a part of";
  }
  return {};
}

Waiting waiting(const Cut& cut, const Room& room) {
  constexpr uint32_t kAny = std::numeric_limits<uint32_t>::max();
  const uint32_t behind = !room.image ? 0 : cut.joined ? room.image_tail : cut.image_back, lanes = std::max(cut.lanes, 1u);
  if (behind == 0) return {};
  const uint32_t points = room.images == kAny ? 2 * room.requests   // two a run
                          : cut.joined ? std::max(room.images / lanes, 1u) : room.images;
  // and no more than the rows of the chunk, or of the walk
  uint32_t chunk = room.rows;
  for (const auto& r : cut.rows) chunk = std::max(chunk, r.rows);
  const uint64_t walk = uint64_t(chunk) * (cut.joined ? 1 : lanes);
  const uint64_t all = uint64_t(cut.joined ? points : 1) * behind;   // a point's, or the walk's together
  return {points, uint32_t(std::min({all, walk, uint64_t(kAny)}))};
}

Plan plan(const PlanAsk& ask, const Cut& cut,
          const std::function<fiber::UbersMeerFiber(uint32_t rows, uint32_t chunks)>& split) {
  Plan p;
  p.pass = ask.pass;
  p.cards = ask.cards;
  p.runs = uint32_t(ask.runs.size());
  const uint32_t K = p.runs, lanes = std::max<uint32_t>(cut.lanes, 1);

  p.tap_from.assign(K, 0);
  std::vector<Left> left(K);
  for (uint32_t k = 0; k < K; ++k) {
    const RunAt& r = ask.runs[k];
    left[k] = {.base = r.pos, .end = r.pos + r.n, .at = r.pos, .reach = std::max(r.reach, r.pos + r.n)};
    left[k].to_read = r.to_read != 0 ? r.to_read : left[k].reach - r.pos;
    p.tap_from[k] = r.pos + r.n;
  }

  struct Slot {   // a chunk while it is filled: [part0, part0 + parts) of p.parts
    uint32_t walk, index, part0, parts, rows;
  };
  std::vector<Slot> slots;
  const auto rows_left = [&] {
    for (const Left& l : left)
      if (l.at < l.end) return true;
    return false;
  };
  for (uint32_t w = 0; rows_left(); ++w) {
    // what each run gives this walk: up to the first point where the cards must end
    std::vector<uint32_t> lim(K, 0);
    uint32_t walk_images = 0, behind = 0;   // the images it takes, and the rows behind the runs' first ones
    uint64_t rows = 0;
    uint32_t to_read = 0;
    for (uint32_t k = 0; k < K; ++k) {
      Left& l = left[k];
      if (l.at >= l.end) continue;
      const RunAt& r = ask.runs[k];
      while (l.snap < r.snaps.size() && r.snaps[l.snap] <= l.at) ++l.snap;
      uint32_t to = l.end, imaged_to = l.at;
      l.stop = 0;
      for (size_t s = l.snap; s < r.snaps.size(); ++s) {
        const uint32_t more = s == l.snap ? l.end - r.snaps[s] : 0;   // rows that follow no point of the run yet
        if (!ask.room.image || (!cut.joined && more > cut.image_back - behind)) {   // the state there is read where it lives
          to = l.stop = r.snaps[s];
          break;
        }
        if (cut.joined) continue;
        behind += more;
        if (walk_images == ask.room.images) {   // no image left for it: the walk ends at the last point that has one
          to = imaged_to;
          break;
        }
        ++walk_images;
        imaged_to = r.snaps[s];
      }
      lim[k] = to - l.at;
      rows += lim[k];
      to_read = std::max(to_read, l.to_read);
    }
    uint32_t cap = chunk_rows(cut, to_read, ask.room.rows);
    if (ask.call_rows != 0)
      cap = std::min(cap, std::max<uint32_t>(std::max<uint32_t>(cut.multiple, 1), ask.call_rows / lanes));
    if (!cut.joined) rows = std::min<uint64_t>(rows, uint64_t(lanes) * cap);
    // a chunk's rows: the lanes' even share, or the cap
    const bool evenly = cut.even != 0 && rows >= cut.even_from && rows <= uint64_t(lanes) * cap;
    const uint32_t share = evenly ? std::min(cap, up(uint32_t((rows + lanes - 1) / lanes), cut.even)) : cap;
    uint64_t budget = rows;
    for (uint32_t index = 0; budget != 0 && (cut.joined || index < lanes); ++index) {
      Slot c{w, index, uint32_t(p.parts.size()), 0, 0};
      // An even walk's last chunk takes what is left. A prompt's last chunk may be the slack wider.
      uint32_t room = evenly && index + 1 == lanes ? cap : share;
      if (!evenly && budget <= uint64_t(cap) + cut.slack && budget <= ask.room.rows) room = uint32_t(budget);
      room = uint32_t(std::min<uint64_t>(room, budget));
      uint32_t requests = 0, images = 0;
      const uint32_t chunk_images = cut.joined ? std::max<uint32_t>(ask.room.images / lanes, 1) : ask.room.images;
      for (uint32_t k = 0; k < K && c.rows < room && requests < ask.room.requests; ++k) {
        Left& l = left[k];
        if (lim[k] == 0) continue;
        uint32_t take = std::min(lim[k], room - c.rows);
        if (take < lim[k]) {   // the run goes on in the next chunk
          // on the multiple, counted from the run's first row in this chunk: a chunk counts its sub-chunks from its
          // own first id, so the next chunk goes on as this one would have
          const RunAt& run = ask.runs[k];
          const uint32_t rows_of_cut = run.cut_end != 0 ? run.cut_end - run.cut_from : l.end - l.base;
          const bool whole = run.whole || (rows_of_cut <= cut.whole && lim[k] <= ask.room.rows);
          const uint32_t cut_at = whole ? 0 : take / cut.multiple * cut.multiple;
          if (cut_at != 0)
            take = cut_at;
          else if (whole && c.rows == 0)
            take = lim[k];   // past the chunk's share, inside the scratch
          else if (c.rows != 0)
            continue;   // not in this chunk
        }
        const RunAt& r = ask.runs[k];
        // the snapshot points inside these rows: the first ends the run's rows of a chunk whose image is the state
        // behind it, and a chunk holds no more of them than images wait
        uint32_t imaged_to = 0;   // the rows up to the last point of these that has an image
        for (size_t q = l.snap; q < r.snaps.size(); ++q) {
          if (r.snaps[q] <= l.at) continue;
          if (r.snaps[q] - l.at > take) break;
          if (images == chunk_images) {
            take = imaged_to;
            break;
          }
          ++images;
          imaged_to = r.snaps[q] - l.at;
          if (l.end - r.snaps[q] > ask.room.image_tail) {
            take = r.snaps[q] - l.at;
            break;
          }
        }
        if (take == 0) continue;
        ++requests;
        for (uint32_t done = 0; done < take;) {   // a part ends at each snapshot point
          uint32_t n = take - done;
          bool snap = false;
          for (size_t s = l.snap; s < r.snaps.size(); ++s)
            if (r.snaps[s] > l.at) {
              if (r.snaps[s] - l.at <= n) n = r.snaps[s] - l.at, snap = true;
              break;
            }
          Part t;
          t.run = k, t.request = r.request, t.pos = l.at, t.rows = n, t.row0 = c.rows;
          t.cut_from = r.cut_end != 0 ? r.cut_from : l.base;
          t.cut_end = r.cut_end != 0 ? r.cut_end : l.end;
          t.first = l.at == l.base;
          t.snap = snap;
          t.image = snap && l.at + n != l.stop;
          t.last = r.last && l.at + n == l.end;
          // the taps: the rows inside the window of the next point at or behind the part's end (its own, the run's
          // next one, else its reach)
          t.tap0 = n;
          if (ask.window != 0) {
            uint32_t next = l.reach;
            for (size_t q = l.snap; q < r.snaps.size(); ++q)
              if (r.snaps[q] >= l.at + n) {
                next = r.snaps[q];
                break;
              }
            const uint32_t from = next > ask.window ? next - ask.window : 0;
            t.tap0 = from > l.at ? std::min(n, from - l.at) : 0;
          }
          if (t.tap0 < n) {
            t.stage = p.staged;
            p.staged += n - t.tap0;
            p.tap_from[k] = std::min(p.tap_from[k], l.at + t.tap0);
          }
          p.parts.push_back(t);
          ++c.parts;
          c.rows += n;
          l.at += n;
          done += n;
        }
        lim[k] -= take;
        budget -= std::min<uint64_t>(budget, take);
      }
      if (c.parts == 0) break;
      slots.push_back(c);
    }
    if (slots.empty() || slots.back().walk != w)
      throw std::logic_error("xmx: a prompt call's rows fit no chunk");
  }

  for (size_t i = 0; i < slots.size(); ++i) {
    const Slot& c = slots[i];
    if (c.index == 0) p.walks.push_back({uint32_t(i), 0});
    ++p.walks.back().chunks;
  }
  for (const Slot& c : slots) {
    Chunk ch;
    ch.walk = c.walk, ch.index = c.index, ch.of = p.walks[c.walk].chunks, ch.rows = c.rows;
    ch.parts = std::span<const Part>(p.parts).subspan(c.part0, c.parts);
    ch.split = split(c.rows, ch.of);
    ch.widest = std::ranges::max(slots, {}, &Slot::rows).rows;
    for (const Part& t : ch.parts) {
      ch.heads = ch.heads || t.last;
      ch.lands = ch.lands || t.snap;
    }
    p.chunks.push_back(std::move(ch));
  }
  return p;
}

uint32_t split_call(PlanAsk ask, const Cut& cut,
                    const std::function<fiber::UbersMeerFiber(uint32_t rows, uint32_t chunks)>& split, uint32_t requests,
                    uint32_t in_flight) {
  uint32_t least = 1;
  while (least <= ask.room.rows && !split(least, in_flight).split()) ++least;
  if (least > ask.room.rows) return 0;
  const uint32_t most = std::min(facts(cut, ask.room).most_rows, ask.max_len);
  std::vector<RunAt> runs(requests);
  for (uint32_t n = std::max(least, 2 * requests); n <= most; ++n) {
    for (uint32_t k = 0; k < requests; ++k) runs[k] = {.request = k, .n = start_share(n, requests, k), .last = true};
    ask.runs = runs;
    if (!refused(ask, cut).empty()) return 0;
    const Plan p = plan(ask, cut, split);
    for (const Walk& w : p.walks)
      if (std::ranges::count_if(std::span(p.chunks).subspan(w.chunk0, w.chunks), [&](const Chunk& c) {
            return c.split.split() && (requests == 1 || c.parts.size() > 1);
          }) >= std::ptrdiff_t(in_flight))
        return n;
  }
  return 0;
}

}  // namespace mqb::prefill
